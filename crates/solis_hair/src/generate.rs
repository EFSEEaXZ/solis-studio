//! Guide generation: scatter roots inside the scalp mask, grow each guide along its normal
//! with droop (normal -> outward horizontal -> down), curl around a parallel-transport frame
//! and frizz, keep it outside the head proxy, then apply the preset styling.

use glam::Vec3;

use crate::groom::{collide, segment_lengths, GenParams, Groom, Guide, Mask, Root};
use crate::rng::Pcg;
use crate::surface::Surface;

/// Deterministic roots for `params` (stream 1 of the seed).
pub fn scatter(surf: &Surface, mask: &Mask, n: usize, seed: u32) -> Vec<Root> {
    let mut rng = Pcg::new(u64::from(seed), 1);
    surf.sample_roots(mask, n, &mut rng)
}

/// Least-squares sphere through roots along their normals: p_i = C + R n_i.
pub fn fit_collider(roots: &[Root], fallback: Vec3) -> (Vec3, f32) {
    if roots.len() < 4 {
        return (fallback, 0.0);
    }
    let k = roots.len() as f32;
    let pm = roots.iter().map(|r| r.pos).sum::<Vec3>() / k;
    let nm = roots.iter().map(|r| r.normal).sum::<Vec3>() / k;
    let (mut num, mut den) = (0.0f32, 0.0f32);
    for r in roots {
        num += (r.pos - pm).dot(r.normal - nm);
        den += (r.normal - nm).length_squared();
    }
    if den <= 1e-12 || num <= 0.0 {
        return (fallback, 0.0);
    }
    let rad = num / den;
    (pm - nm * rad, rad * 0.97)
}

/// Rotation-minimising frames (double reflection, Wang et al. 2008) along a polyline.
pub fn transport_frames(p: &[Vec3]) -> Vec<(Vec3, Vec3, Vec3)> {
    let n = p.len();
    let tangent = |i: usize| -> Vec3 {
        let a = p[i.saturating_sub(1)];
        let b = p[(i + 1).min(n - 1)];
        (b - a).try_normalize().unwrap_or(Vec3::Y)
    };
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let t0 = tangent(0);
    let (mut r, _) = t0.any_orthonormal_pair();
    out.push((t0, r, t0.cross(r)));
    for i in 1..n {
        let (t_prev, _, _) = out[i - 1];
        let v1 = p[i] - p[i - 1];
        let c1 = v1.dot(v1);
        let t = tangent(i);
        if c1 > 1e-20 {
            let rl = r - v1 * (2.0 / c1) * v1.dot(r);
            let tl = t_prev - v1 * (2.0 / c1) * v1.dot(t_prev);
            let v2 = t - tl;
            let c2 = v2.dot(v2);
            r = if c2 > 1e-20 {
                rl - v2 * (2.0 / c2) * v2.dot(rl)
            } else {
                rl
            };
        }
        r = (r - t * t.dot(r)).try_normalize().unwrap_or(r);
        out.push((t, r, t.cross(r)));
    }
    out
}

fn outward(n: Vec3, up: Vec3, root: Vec3, centre: Vec3) -> Vec3 {
    let flat = |v: Vec3| (v - up * v.dot(up)).try_normalize();
    flat(n)
        .or_else(|| flat(root - centre))
        .unwrap_or_else(|| up.any_orthonormal_vector())
}

/// Grows one guide (curl and frizz included) and keeps it outside `collider`. The strand
/// leaves the root along the normal, then follows gravity: while above the head proxy's
/// centre it slides along the sphere (hair lies on the scalp), below it hangs straight
/// down. `droop` sets how quickly the normal gives way to gravity.
pub fn grow(root: &Root, p: &GenParams, collider: (Vec3, f32), rng: &mut Pcg) -> Vec<Vec3> {
    let up = p.mask.up.try_normalize().unwrap_or(Vec3::Y);
    let down = Vec3::NEG_Y;
    let n = root.normal;
    let h = outward(n, up, root.pos, collider.0);
    let segs = p.segments.max(1) as usize;
    let seg = p.length.max(1e-6) * (1.0 + 0.1 * rng.signed()) / segs as f32;
    let phase = rng.f32() * std::f32::consts::TAU;
    let mut pts = Vec::with_capacity(segs + 1);
    let mut q = root.pos;
    pts.push(q);
    for i in 1..=segs {
        let t = (i as f32 - 0.5) / segs as f32;
        let w = (p.droop * (0.25 + 3.0 * t)).clamp(0.0, 1.0);
        let rel = q - collider.0;
        let fall = if collider.1 > 0.0 && rel.dot(down) < 0.0 {
            let s = rel.try_normalize().unwrap_or(n);
            (down - s * s.dot(down)).try_normalize().unwrap_or(h)
        } else {
            down
        };
        let dir = n.lerp(fall, w);
        q += dir.try_normalize().unwrap_or(n) * seg;
        pts.push(q);
    }
    if p.curl > 0.0 {
        let frames = transport_frames(&pts);
        for (i, (q, (_, b1, b2))) in pts.iter_mut().zip(frames).enumerate().skip(1) {
            let t = i as f32 / segs as f32;
            let a = std::f32::consts::TAU * p.curl_turns * t + phase;
            *q += (b1 * a.cos() + b2 * a.sin()) * (p.curl * (3.0 * t).min(1.0));
        }
    }
    if p.frizz > 0.0 {
        for (i, q) in pts.iter_mut().enumerate().skip(1) {
            *q += rng.unit() * (p.frizz * i as f32 / segs as f32);
        }
    }
    let len = segment_lengths(&pts);
    collide(&mut pts, &len, collider, p.root_radius * 2.0);
    pts
}

/// Guides for `params` on `surf`, then the preset styling. Bit-identical for equal inputs.
pub fn generate(surf: &Surface, params: &GenParams) -> Groom {
    let roots = scatter(surf, &params.mask, params.guides as usize, params.seed);
    let collider = fit_collider(&roots, params.mask.center);
    let mut rng = Pcg::new(u64::from(params.seed), 2);
    let guides = roots
        .iter()
        .map(|r| Guide {
            root: *r,
            points: grow(r, params, collider, &mut rng),
        })
        .collect();
    let mut groom = Groom {
        params: *params,
        guides,
        collider,
    };
    crate::presets::style(&mut groom);
    groom
}
