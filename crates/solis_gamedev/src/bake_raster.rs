//! Conservative UV-space triangle rasterizer and GPU buffer layouts for the WGSL baker.
//!
//! Maps every covered texel of a low-poly mesh's UV atlas to `(tri_id, bary_u, bary_v)`
//! and packs both the low-poly shading triangles and the BVH-ordered high-poly triangles
//! into std430-aligned structs.

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use solis_core::bvh::{Bvh, BvhNode};
use solis_core::scene::{Mesh, Triangle};

use crate::decimate::compute_smooth_normals;
use crate::tangent::compute_tangents;

pub const NO_HIT: u32 = u32::MAX;

pub const MAP_FLAG_HEIGHT: u32 = 1 << 0;
pub const MAP_FLAG_THICKNESS: u32 = 1 << 1;
pub const MAP_FLAG_BENT_NORMAL: u32 = 1 << 2;
pub const MAP_FLAG_POSITION: u32 = 1 << 3;
pub const MAP_FLAG_COLOR_ID: u32 = 1 << 4;

/// Uniform parameters for `bake.wgsl` (80 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BakeParams {
    pub width: u32,
    pub height: u32,
    pub ao_samples: u32,
    pub supersample: u32,
    pub cage_offset: f32,
    pub max_ray_dist: f32,
    pub ao_radius: f32,
    pub curv_radius: f32,
    pub curv_strength: f32,
    pub hi_tri_count: u32,
    pub seed: u32,
    /// Bitmask of optional extra baked maps (`MAP_FLAG_*`).
    pub map_flags: u32,
    /// Object-space AABB minimum for Position map normalization.
    pub bmin: [f32; 4],
    /// Reciprocal AABB extent (`1 / max(bmax - bmin, eps)`) for Position map.
    pub inv_extent: [f32; 4],
}

/// High-poly triangle with smooth vertex normals (96 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuHighTri {
    pub v0: [f32; 4],
    pub e1: [f32; 4],
    pub e2: [f32; 4],
    pub n0: [f32; 4],
    pub n1: [f32; 4],
    pub n2: [f32; 4],
}

/// Low-poly triangle attributes for tangent-space normal baking (176 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuLowTri {
    pub p0: [f32; 4],
    pub p1: [f32; 4],
    pub p2: [f32; 4],
    pub n0: [f32; 4],
    pub n1: [f32; 4],
    pub n2: [f32; 4],
    pub t0: [f32; 4],
    pub t1: [f32; 4],
    pub t2: [f32; 4],
    pub uv01: [f32; 4],
    pub uv2: [f32; 4],
}

/// Per-texel low-poly lookup produced by UV rasterization (16 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuTexelSample {
    pub tri_id: u32,
    pub u: f32,
    pub v: f32,
    /// 0 = empty, 1 = strict interior, 2 = conservative 1-texel border clamp.
    pub coverage: u32,
}

/// Uniform parameters for `dilate.wgsl` (16 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DilateParams {
    pub width: u32,
    pub height: u32,
    pub is_normal: u32,
    pub pad: u32,
}

const _: () = assert!(std::mem::size_of::<BakeParams>() == 80);
const _: () = assert!(std::mem::size_of::<GpuHighTri>() == 96);
const _: () = assert!(std::mem::size_of::<GpuLowTri>() == 176);
const _: () = assert!(std::mem::size_of::<GpuTexelSample>() == 16);
const _: () = assert!(std::mem::size_of::<DilateParams>() == 16);
const _: () = assert!(std::mem::size_of::<BvhNode>() == 32);

fn lane(v: Vec3) -> [f32; 4] {
    [v.x, v.y, v.z, 0.0]
}

/// Deterministic vibrant ID color from a material index.
pub fn material_id_color(mat: u32) -> [f32; 3] {
    let h = mat.wrapping_mul(0x9e37_79b9);
    let hue = (h & 0xffff) as f32 / 65536.0;
    let (s, v) = (0.72_f32, 0.88_f32);
    let x = hue * 6.0;
    let c = v * s;
    let m = v - c;
    let f = x - x.floor();
    let (r, g, b) = match (x as u32) % 6 {
        0 => (c, c * f, 0.0),
        1 => (c * (1.0 - f), c, 0.0),
        2 => (0.0, c, c * f),
        3 => (0.0, c * (1.0 - f), c),
        4 => (c * f, 0.0, c),
        _ => (c, 0.0, c * (1.0 - f)),
    };
    [r + m, g + m, b + m]
}

/// Packed high-poly BVH + bounds returned by [`pack_high_poly_ex`].
pub struct PackedHighPoly {
    pub tris: Vec<GpuHighTri>,
    pub nodes: Vec<BvhNode>,
    pub diag: f32,
    pub bmin: Vec3,
    pub inv_extent: Vec3,
}

/// Builds a SAH BVH and GPU triangle array for the high-poly mesh.
/// Optional `tri_colors` supplies per-input-triangle RGB (packed into `v0.w, e1.w, e2.w`).
pub fn pack_high_poly_ex(
    high: &Mesh,
    tri_colors: Option<&[[f32; 3]]>,
) -> Result<PackedHighPoly, String> {
    if high.positions.is_empty() || high.indices.len() < 3 {
        return Err("high-poly mesh has no triangles".to_owned());
    }
    let normals = match &high.normals {
        Some(n) if n.len() == high.positions.len() => n.clone(),
        _ => compute_smooth_normals(&high.positions, &high.indices),
    };
    let mut tris = Vec::with_capacity(high.indices.len() / 3);
    let mut colors = Vec::with_capacity(high.indices.len() / 3);
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for &p in &high.positions {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let ext = (hi - lo).max(Vec3::splat(1e-4));
    let diag = ext.length().max(1e-4);
    let inv_ext = Vec3::ONE / ext;
    let default_col = material_id_color(high.material);

    for (src_ti, tri) in high.indices.as_chunks::<3>().0.iter().enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            high.positions.get(i0),
            high.positions.get(i1),
            high.positions.get(i2),
        ) else {
            return Err("high-poly index out of range".to_owned());
        };
        let Some(face_n) = (v1 - v0).cross(v2 - v0).try_normalize() else {
            continue;
        };
        let n0 = normals[i0].try_normalize().unwrap_or(face_n);
        let n1 = normals[i1].try_normalize().unwrap_or(face_n);
        let n2 = normals[i2].try_normalize().unwrap_or(face_n);
        let col = tri_colors
            .and_then(|c| c.get(src_ti).copied())
            .unwrap_or(default_col);
        tris.push(Triangle {
            v: [v0, v1, v2],
            n: [n0, n1, n2],
            material: 0,
        });
        colors.push(col);
    }
    if tris.is_empty() {
        return Err("high-poly mesh has no non-degenerate triangles".to_owned());
    }

    let bvh = Bvh::build(&tris);
    let mut gpu_tris = Vec::with_capacity(tris.len());
    for &ti in &bvh.order {
        let t = &tris[ti as usize];
        let col = colors[ti as usize];
        let e1 = t.v[1] - t.v[0];
        let e2 = t.v[2] - t.v[0];
        gpu_tris.push(GpuHighTri {
            v0: [t.v[0].x, t.v[0].y, t.v[0].z, col[0]],
            e1: [e1.x, e1.y, e1.z, col[1]],
            e2: [e2.x, e2.y, e2.z, col[2]],
            n0: lane(t.n[0]),
            n1: lane(t.n[1]),
            n2: lane(t.n[2]),
        });
    }
    Ok(PackedHighPoly {
        tris: gpu_tris,
        nodes: bvh.nodes,
        diag,
        bmin: lo,
        inv_extent: inv_ext,
    })
}

/// Builds a SAH BVH and GPU triangle array for the high-poly mesh.
pub fn pack_high_poly(high: &Mesh) -> Result<(Vec<GpuHighTri>, Vec<BvhNode>, f32), String> {
    let p = pack_high_poly_ex(high, None)?;
    Ok((p.tris, p.nodes, p.diag))
}

/// Closest point on 2D segment AB to P, returning `(t in 0..=1, dist_sq)`.
fn closest_on_seg(p: Vec2, a: Vec2, b: Vec2) -> (f32, f32) {
    let ab = b - a;
    let len2 = ab.length_squared();
    let t = if len2 > 1e-12 {
        ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let q = a + ab * t;
    (t, (p - q).length_squared())
}

/// Clamps a point outside a 2D triangle onto its nearest edge; returns `(u, v, dist_sq)`.
fn clamp_to_tri_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> (f32, f32, f32) {
    let (t0, d0) = closest_on_seg(p, a, b); // w = 1 - t0, u = t0, v = 0
    let (t1, d1) = closest_on_seg(p, b, c); // w = 0, u = 1 - t1, v = t1
    let (t2, d2) = closest_on_seg(p, c, a); // w = t2, u = 0, v = 1 - t2
    if d0 <= d1 && d0 <= d2 {
        (t0, 0.0, d0)
    } else if d1 <= d2 {
        (1.0 - t1, t1, d1)
    } else {
        (0.0, 1.0 - t2, d2)
    }
}

/// Packs low-poly triangles and conservatively rasterizes their UV layout into a texel grid.
pub fn rasterize_low_poly(
    low: &Mesh,
    width: u32,
    height: u32,
) -> Result<(Vec<GpuLowTri>, Vec<GpuTexelSample>, usize), String> {
    let mut prepared = low.clone();
    if prepared.uvs.is_none() {
        return Err("low-poly mesh must have UVs before baking".to_owned());
    }
    if prepared.normals.is_none() {
        prepared.normals = Some(compute_smooth_normals(
            &prepared.positions,
            &prepared.indices,
        ));
    }
    if prepared.tangents.is_none() {
        compute_tangents(&mut prepared)?;
    }
    let uvs = prepared.uvs.as_ref().ok_or("missing UVs")?;
    let normals = prepared.normals.as_ref().ok_or("missing normals")?;
    let tangents = prepared.tangents.as_ref().ok_or("missing tangents")?;

    let mut gpu_low = Vec::with_capacity(prepared.indices.len() / 3);
    let n_texels = (width as usize) * (height as usize);
    let mut samples = vec![
        GpuTexelSample {
            tri_id: NO_HIT,
            u: 0.0,
            v: 0.0,
            coverage: 0,
        };
        n_texels
    ];
    let mut best_border_dist = vec![f32::MAX; n_texels];
    let (wf, hf) = (width as f32, height as f32);
    // Conservative half-texel border clamp (0.55 px): fills partially covered edge texels
    // without intruding into neighboring UV islands even at tight margins (margin_px = 2).
    let border_r2 = 0.55 * 0.55;

    for tri in prepared.indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            prepared.positions.get(i0),
            prepared.positions.get(i1),
            prepared.positions.get(i2),
        ) else {
            return Err("low-poly index out of range".to_owned());
        };
        let (uv0, uv1, uv2) = (uvs[i0], uvs[i1], uvs[i2]);
        let tid = gpu_low.len() as u32;
        gpu_low.push(GpuLowTri {
            p0: lane(p0),
            p1: lane(p1),
            p2: lane(p2),
            n0: lane(normals[i0]),
            n1: lane(normals[i1]),
            n2: lane(normals[i2]),
            t0: tangents[i0].to_array(),
            t1: tangents[i1].to_array(),
            t2: tangents[i2].to_array(),
            uv01: [uv0.x, uv0.y, uv1.x, uv1.y],
            uv2: [uv2.x, uv2.y, 0.0, 0.0],
        });

        let a = Vec2::new(uv0.x * wf, uv0.y * hf);
        let b = Vec2::new(uv1.x * wf, uv1.y * hf);
        let c = Vec2::new(uv2.x * wf, uv2.y * hf);
        let e0 = b - a;
        let e1 = c - a;
        let det = e0.x * e1.y - e0.y * e1.x;
        if det.abs() < 1e-8 {
            continue;
        }
        let inv_det = 1.0 / det;

        let min_x = (a.x.min(b.x).min(c.x).floor() as i32 - 1).clamp(0, width as i32 - 1);
        let max_x = (a.x.max(b.x).max(c.x).ceil() as i32 + 1).clamp(0, width as i32 - 1);
        let min_y = (a.y.min(b.y).min(c.y).floor() as i32 - 1).clamp(0, height as i32 - 1);
        let max_y = (a.y.max(b.y).max(c.y).ceil() as i32 + 1).clamp(0, height as i32 - 1);

        for py in min_y..=max_y {
            let cy = py as f32 + 0.5;
            for px in min_x..=max_x {
                let p = Vec2::new(px as f32 + 0.5, cy);
                let d = p - a;
                let u = (d.x * e1.y - d.y * e1.x) * inv_det;
                let v = (e0.x * d.y - e0.y * d.x) * inv_det;
                let w = 1.0 - u - v;
                let idx = (py as usize) * (width as usize) + (px as usize);

                if u >= -1e-5 && v >= -1e-5 && w >= -1e-5 {
                    samples[idx] = GpuTexelSample {
                        tri_id: tid,
                        u: u.clamp(0.0, 1.0),
                        v: v.clamp(0.0, 1.0),
                        coverage: 1,
                    };
                    best_border_dist[idx] = 0.0;
                } else if samples[idx].coverage != 1 {
                    let (cu, cv, d2) = clamp_to_tri_2d(p, a, b, c);
                    if d2 <= border_r2 && d2 < best_border_dist[idx] {
                        best_border_dist[idx] = d2;
                        samples[idx] = GpuTexelSample {
                            tri_id: tid,
                            u: cu,
                            v: cv,
                            coverage: 2,
                        };
                    }
                }
            }
        }
    }

    let covered = samples.iter().filter(|s| s.tri_id != NO_HIT).count();
    Ok((gpu_low, samples, covered))
}
