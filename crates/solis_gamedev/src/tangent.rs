//! MikkTSpace-compatible tangent space computation (glTF 2.0 / OpenGL convention).
//!
//! Tangent `T` follows `+u`, bitangent `B` follows `-v` (up in glTF top-left PNG space,
//! matching Blender's glTF exporter and standard OpenGL green-up normal maps), and
//! handedness `w = sign(dot(cross(N, T), B))` matches `solis_gpu/src/shaders/trace.wgsl`:
//!   `t = normalize(T.xyz - N * dot(N, T.xyz))`
//!   `b = cross(N, t) * select(-1.0, 1.0, T.w >= 0.0)`
//!   `n = normalize(t * tn.x + b * tn.y + N * tn.z)`

use glam::{Vec2, Vec3, Vec4};
use solis_core::scene::Mesh;

/// Arbitrary unit vector orthogonal to `n` (fallback when UV derivatives are degenerate).
pub fn fallback_tangent(n: Vec3) -> Vec3 {
    let ref_v = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    n.cross(ref_v).try_normalize().unwrap_or(Vec3::X)
}

/// Computes per-vertex MikkTSpace-compatible tangents (`Vec4(tx, ty, tz, w)`).
///
/// Assumes UV seam vertices are already split across charts (as produced by `unwrap_uv`).
/// If a vertex still sits on a handedness flip between adjacent triangles, its triangles
/// are split cleanly so no vertex averages opposite-handedness tangents.
pub fn compute_tangents(mesh: &mut Mesh) -> Result<(), String> {
    let uvs = mesh
        .uvs
        .as_ref()
        .ok_or_else(|| "cannot compute tangents without UVs".to_owned())?;
    if uvs.len() != mesh.positions.len() {
        return Err("UV count differs from vertex count".to_owned());
    }
    let normals = match &mesh.normals {
        Some(n) if n.len() == mesh.positions.len() => n.clone(),
        _ => crate::decimate::compute_smooth_normals(&mesh.positions, &mesh.indices),
    };

    let nverts = mesh.positions.len();
    let ntris = mesh.indices.len() / 3;

    // First pass: per-triangle tangent, bitangent, handedness and corner angle weights.
    let mut tri_t = vec![Vec3::ZERO; ntris];
    let mut tri_b = vec![Vec3::ZERO; ntris];
    let mut tri_sign = vec![1.0f32; ntris];
    let mut tri_valid = vec![false; ntris];

    for (ti, tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            mesh.positions.get(i0),
            mesh.positions.get(i1),
            mesh.positions.get(i2),
        ) else {
            return Err("triangle index out of range".to_owned());
        };
        let (uv0, uv1, uv2) = (uvs[i0], uvs[i1], uvs[i2]);
        let dp1 = p1 - p0;
        let dp2 = p2 - p0;
        // Convert glTF v (top-down) to OpenGL/MikkTSpace v (bottom-up: v' = 1 - v).
        let duv1 = Vec2::new(uv1.x - uv0.x, uv0.y - uv1.y);
        let duv2 = Vec2::new(uv2.x - uv0.x, uv0.y - uv2.y);
        let det = duv1.x * duv2.y - duv1.y * duv2.x;
        if det.abs() > 1e-12 {
            let inv = 1.0 / det;
            let t = (dp1 * duv2.y - dp2 * duv1.y) * inv;
            let b = (dp2 * duv1.x - dp1 * duv2.x) * inv;
            if let (Some(tn), Some(bn)) = (t.try_normalize(), b.try_normalize()) {
                let fn_ = dp1.cross(dp2).normalize_or(Vec3::Y);
                tri_t[ti] = tn;
                tri_b[ti] = bn;
                tri_sign[ti] = if fn_.cross(tn).dot(bn) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                tri_valid[ti] = true;
            }
        }
    }

    // Detect vertices with mixed handedness across incident triangles; split those vertices
    // into (+1, -1) copies so MikkTSpace handedness never cancels across mirrored UV seams.
    let mut has_pos = vec![false; nverts];
    let mut has_neg = vec![false; nverts];
    for (ti, tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
        if !tri_valid[ti] {
            continue;
        }
        for &vi in tri {
            if tri_sign[ti] >= 0.0 {
                has_pos[vi as usize] = true;
            } else {
                has_neg[vi as usize] = true;
            }
        }
    }

    let mut neg_clone = vec![u32::MAX; nverts];
    let mut out_normals = normals;
    let mut out_uvs = uvs.clone();
    for vi in 0..nverts {
        if has_pos[vi] && has_neg[vi] {
            let new_idx = mesh.positions.len() as u32;
            mesh.positions.push(mesh.positions[vi]);
            out_normals.push(out_normals[vi]);
            out_uvs.push(out_uvs[vi]);
            neg_clone[vi] = new_idx;
        }
    }
    if mesh.positions.len() > nverts {
        for (ti, tri) in mesh.indices.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            if tri_valid[ti] && tri_sign[ti] < 0.0 {
                for idx in tri.iter_mut() {
                    let c = neg_clone[*idx as usize];
                    if c != u32::MAX {
                        *idx = c;
                    }
                }
            }
        }
    }

    let total_v = mesh.positions.len();
    let mut acc_t = vec![Vec3::ZERO; total_v];
    let mut acc_b = vec![Vec3::ZERO; total_v];

    for (ti, tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
        if !tri_valid[ti] {
            continue;
        }
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p = [mesh.positions[i0], mesh.positions[i1], mesh.positions[i2]];
        let corner_angle = |a: Vec3, b: Vec3, c: Vec3| {
            let u = (b - a).normalize_or_zero();
            let v = (c - a).normalize_or_zero();
            u.dot(v).clamp(-1.0, 1.0).acos()
        };
        let w = [
            corner_angle(p[0], p[1], p[2]),
            corner_angle(p[1], p[2], p[0]),
            corner_angle(p[2], p[0], p[1]),
        ];
        for (k, &vi) in [i0, i1, i2].iter().enumerate() {
            acc_t[vi] += tri_t[ti] * w[k];
            acc_b[vi] += tri_b[ti] * w[k];
        }
    }

    let mut tangents = Vec::with_capacity(total_v);
    for vi in 0..total_v {
        let n = out_normals[vi].try_normalize().unwrap_or(Vec3::Y);
        let t_raw = acc_t[vi];
        let t_ortho = (t_raw - n * n.dot(t_raw))
            .try_normalize()
            .unwrap_or_else(|| fallback_tangent(n));
        let w = if acc_b[vi].length_squared() > 1e-12 {
            if n.cross(t_ortho).dot(acc_b[vi]) >= 0.0 {
                1.0
            } else {
                -1.0
            }
        } else {
            1.0
        };
        tangents.push(Vec4::new(t_ortho.x, t_ortho.y, t_ortho.z, w));
    }

    mesh.normals = Some(out_normals);
    mesh.uvs = Some(out_uvs);
    mesh.tangents = Some(tangents);
    Ok(())
}
