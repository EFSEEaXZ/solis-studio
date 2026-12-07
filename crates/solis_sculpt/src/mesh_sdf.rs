//! Mesh to narrow-band SDF (the OpenVDB meshToVolume idea without a BVH): every triangle
//! writes its exact unsigned distance into the lattice samples of its bounding box grown
//! by the band (minimum wins), and the sign comes from ray parity along +X per lattice
//! column (y, z), using every triangle crossing of that column. Needs a closed mesh;
//! open borders give wrong signs along their columns.

use glam::{IVec3, Vec2, Vec3};

use crate::volume::{Block, Volume, BAND};

fn div(a: f32, b: f32) -> f32 {
    if b.abs() < 1e-30 {
        0.0
    } else {
        a / b
    }
}

/// Closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5).
fn closest_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * div(d1, d1 - d3);
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * div(d2, d2 - d6);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * div(d4 - d3, (d4 - d3) + (d5 - d6));
    }
    let denom = div(1.0, va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

fn edge(a: Vec2, b: Vec2, p: Vec2) -> f32 {
    (b - a).perp_dot(p - a)
}

impl Volume {
    /// Narrow-band SDF of a closed triangle mesh (local space).
    pub fn from_mesh(positions: &[Vec3], indices: &[u32], voxel: f32) -> Result<Self, String> {
        let mut vol = Volume::new(voxel);
        let (v, c) = (vol.voxel, vol.clamp_dist());
        let tris: Vec<[Vec3; 3]> = indices
            .as_chunks::<3>()
            .0
            .iter()
            .filter_map(|t| {
                let p = |i: u32| positions.get(i as usize).copied();
                Some([p(t[0])?, p(t[1])?, p(t[2])?])
            })
            .collect();
        let (lo, hi) = tris.iter().flatten().fold(
            (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)),
            |(a, b), p| (a.min(*p), b.max(*p)),
        );
        if tris.is_empty() || !(lo.is_finite() && hi.is_finite()) {
            return Err("mesh has no triangles".to_owned());
        }
        let pad = BAND as i32 + 2;
        let min = (lo / v).floor().as_ivec3() - pad;
        let size = (hi / v).ceil().as_ivec3() + pad - min + 1;
        if size.max_element() > 1536 {
            return Err(format!("grid {size} too large, raise the voxel size"));
        }
        let mut blk = Block::new(min, size, c);
        let mut columns: Vec<Vec<f32>> = vec![Vec::new(); (size.y * size.z) as usize];
        // Tiny irrational offsets keep the parity rays off shared edges and vertices.
        let jitter = Vec2::new(0.000_123_7, 0.000_271_3) * v;
        for t in &tris {
            let tlo = ((t[0].min(t[1]).min(t[2]) - Vec3::splat(c)) / v).floor();
            let thi = ((t[0].max(t[1]).max(t[2]) + Vec3::splat(c)) / v).ceil();
            let a = (tlo.as_ivec3() - min).max(IVec3::ZERO);
            let b = (thi.as_ivec3() - min).min(size - 1);
            for z in a.z..=b.z {
                for y in a.y..=b.y {
                    for x in a.x..=b.x {
                        let l = IVec3::new(x, y, z);
                        let p = (min + l).as_vec3() * v;
                        let d = p.distance(closest_on_triangle(p, t[0], t[1], t[2]));
                        let i = blk.index(l);
                        blk.data[i] = blk.data[i].min(d);
                    }
                }
            }
            let q = t.map(|p| Vec2::new(p.y, p.z));
            let area = edge(q[0], q[1], q[2]);
            if area.abs() < 1e-20 {
                continue;
            }
            let ya = ((q[0].x.min(q[1].x).min(q[2].x) / v).floor() as i32 - min.y).max(0);
            let yb = ((q[0].x.max(q[1].x).max(q[2].x) / v).ceil() as i32 - min.y).min(size.y - 1);
            let za = ((q[0].y.min(q[1].y).min(q[2].y) / v).floor() as i32 - min.z).max(0);
            let zb = ((q[0].y.max(q[1].y).max(q[2].y) / v).ceil() as i32 - min.z).min(size.z - 1);
            for z in za..=zb {
                for y in ya..=yb {
                    let s = Vec2::new((min.y + y) as f32, (min.z + z) as f32) * v + jitter;
                    let w0 = edge(q[1], q[2], s) / area;
                    let w1 = edge(q[2], q[0], s) / area;
                    let w2 = edge(q[0], q[1], s) / area;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let x = t[0].x * w0 + t[1].x * w1 + t[2].x * w2;
                    if let Some(col) = columns.get_mut((z * size.y + y) as usize) {
                        col.push(x);
                    }
                }
            }
        }
        for z in 0..size.z {
            for y in 0..size.y {
                let Some(col) = columns.get_mut((z * size.y + y) as usize) else {
                    continue;
                };
                col.sort_by(f32::total_cmp);
                let mut k = 0usize;
                for x in 0..size.x {
                    let px = (min.x + x) as f32 * v;
                    while k < col.len() && col[k] < px {
                        k += 1;
                    }
                    let i = blk.index(IVec3::new(x, y, z));
                    if !k.is_multiple_of(2) {
                        blk.data[i] = -blk.data[i];
                    }
                }
            }
        }
        vol.scatter(&blk, min, size, None);
        Ok(vol)
    }
}
