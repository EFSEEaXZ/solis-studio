//! Narrow-band re-distancing of a dense block. Samples next to a sign change get the
//! classic first-order estimate from the axis crossings (1 / sqrt(sum 1 / t_i^2)); all
//! other interior samples are recomputed with the fast sweeping method (Zhao 2005): eight
//! Gauss-Seidel sweeps of the first-order Godunov upwind solution of |grad u| = 1, keeping
//! each sample's sign. The outermost layer is a fixed boundary condition, so a local
//! re-distance blends into the untouched field around it.

use glam::IVec3;

use crate::volume::Block;

fn is_border(l: IVec3, n: IVec3) -> bool {
    l.min_element() == 0 || l.x == n.x - 1 || l.y == n.y - 1 || l.z == n.z - 1
}

/// Godunov upwind update from the smaller neighbour per axis (`h` = grid step).
fn eikonal(mut v: [f32; 3], h: f32) -> f32 {
    v.sort_by(f32::total_cmp);
    let [a, b, c] = v;
    let x = a + h;
    if x <= b {
        return x;
    }
    let d = 2.0 * h * h - (a - b) * (a - b);
    let x = (a + b + d.max(0.0).sqrt()) * 0.5;
    if x <= c {
        return x;
    }
    let s = a + b + c;
    let q = s * s - 3.0 * (a * a + b * b + c * c - h * h);
    (s + q.max(0.0).sqrt()) / 3.0
}

fn crossing_estimate(b: &Block, old: &[f32], l: IVec3, voxel: f32) -> Option<f32> {
    let d = old[b.index(l)];
    let mut inv2 = 0.0f32;
    let mut grad = glam::Vec3::ZERO;
    for axis in 0..3 {
        let mut best = f32::MAX;
        let mut side = [0.0f32; 2];
        for (k, s) in [-1, 1].into_iter().enumerate() {
            let mut o = IVec3::ZERO;
            o[axis] = s;
            let dn = old[b.index(l + o)];
            side[k] = dn;
            if (dn < 0.0) != (d < 0.0) {
                let t = (d / (d - dn)).abs().clamp(0.0, 1.0) * voxel;
                best = best.min(t.max(voxel * 1e-3));
            }
        }
        grad[axis] = (side[1] - side[0]) / (2.0 * voxel);
        if best < f32::MAX {
            inv2 += 1.0 / (best * best);
        }
    }
    if inv2 <= 0.0 {
        return None;
    }
    // d / |grad d| is exact for planes and idempotent on a valid distance field; the
    // crossing estimate is the fallback where the central difference is unreliable.
    let g = grad.length();
    if (0.5..=2.0).contains(&g) {
        Some(d.abs() / g)
    } else {
        Some(1.0 / inv2.sqrt())
    }
}

fn range(n: i32, forward: bool) -> Vec<i32> {
    let r: Vec<i32> = (1..n - 1).collect();
    if forward {
        r
    } else {
        r.into_iter().rev().collect()
    }
}

/// Re-distances `b` in place. `keep[i]` marks samples the edit did not change: when such a
/// sample is next to the surface it keeps its value, so the surface never drifts outside
/// the edited footprint however often a region is re-distanced.
pub fn redistance(b: &mut Block, voxel: f32, clamp: f32, keep: Option<&[bool]>) {
    let n = b.size;
    if n.min_element() < 3 {
        return;
    }
    let old = b.data.clone();
    let mut mag = vec![clamp; old.len()];
    let mut fixed = vec![false; old.len()];
    for z in 0..n.z {
        for y in 0..n.y {
            for x in 0..n.x {
                let l = IVec3::new(x, y, z);
                let i = b.index(l);
                let est = if is_border(l, n) {
                    Some(old[i].abs())
                } else {
                    crossing_estimate(b, &old, l, voxel).map(|m| {
                        if keep.and_then(|k| k.get(i)).copied().unwrap_or(false) {
                            old[i].abs()
                        } else {
                            m
                        }
                    })
                };
                if let Some(m) = est {
                    mag[i] = m.min(clamp);
                    fixed[i] = true;
                }
            }
        }
    }
    let (sx, sy) = (n.x as usize, (n.x * n.y) as usize);
    for dir in 0..8 {
        let (xs, ys, zs) = (
            range(n.x, dir & 1 == 0),
            range(n.y, dir & 2 == 0),
            range(n.z, dir & 4 == 0),
        );
        for &z in &zs {
            for &y in &ys {
                for &x in &xs {
                    let i = b.index(IVec3::new(x, y, z));
                    if fixed[i] {
                        continue;
                    }
                    let u = eikonal(
                        [
                            mag[i - 1].min(mag[i + 1]),
                            mag[i - sx].min(mag[i + sx]),
                            mag[i - sy].min(mag[i + sy]),
                        ],
                        voxel,
                    );
                    if u < mag[i] {
                        mag[i] = u;
                    }
                }
            }
        }
    }
    for z in 1..n.z - 1 {
        for y in 1..n.y - 1 {
            for x in 1..n.x - 1 {
                let i = b.index(IVec3::new(x, y, z));
                let m = mag[i].min(clamp);
                b.data[i] = if old[i] < 0.0 { -m } else { m };
            }
        }
    }
}
