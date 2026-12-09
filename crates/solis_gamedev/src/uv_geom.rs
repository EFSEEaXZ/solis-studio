//! 2D UV geometry helpers: signed area, exact triangle-triangle overlap checks,
//! orthographic projection and minimum-bounding-box chart orientation.

use std::collections::{HashMap, HashSet};

use glam::{Vec2, Vec3};

/// 2D signed cross product `(b - a) x (c - a)`.
pub(crate) fn cross2(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

fn segs_intersect_strict(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2, eps: f32) -> bool {
    let d1 = cross2(a0, a1, b0);
    let d2 = cross2(a0, a1, b1);
    let d3 = cross2(b0, b1, a0);
    let d4 = cross2(b0, b1, a1);
    ((d1 > eps && d2 < -eps) || (d1 < -eps && d2 > eps))
        && ((d3 > eps && d4 < -eps) || (d3 < -eps && d4 > eps))
}

fn point_strictly_in_tri(p: Vec2, a: Vec2, b: Vec2, c: Vec2, eps: f32) -> bool {
    let s1 = cross2(a, b, p);
    let s2 = cross2(b, c, p);
    let s3 = cross2(c, a, p);
    (s1 > eps && s2 > eps && s3 > eps) || (s1 < -eps && s2 < -eps && s3 < -eps)
}

/// True if two 2D triangles strictly overlap in interior area (sharing an edge/vertex is ok).
pub(crate) fn tris_overlap_2d(p: [Vec2; 3], q: [Vec2; 3], shared_verts: usize) -> bool {
    let pmin = p[0].min(p[1]).min(p[2]);
    let pmax = p[0].max(p[1]).max(p[2]);
    let qmin = q[0].min(q[1]).min(q[2]);
    let qmax = q[0].max(q[1]).max(q[2]);
    if pmax.x <= qmin.x || qmax.x <= pmin.x || pmax.y <= qmin.y || qmax.y <= pmin.y {
        return false;
    }
    if shared_verts == 3 {
        return true;
    }
    let span = (pmax.max(qmax) - pmin.min(qmin)).max_element().max(1e-6);
    let eps = span * span * 1e-7;
    for i in 0..3 {
        let a0 = p[i];
        let a1 = p[(i + 1) % 3];
        for j in 0..3 {
            if segs_intersect_strict(a0, a1, q[j], q[(j + 1) % 3], eps) {
                return true;
            }
        }
    }
    for v in p {
        if point_strictly_in_tri(v, q[0], q[1], q[2], eps) {
            return true;
        }
    }
    for v in q {
        if point_strictly_in_tri(v, p[0], p[1], p[2], eps) {
            return true;
        }
    }
    false
}

/// Checks that every triangle has positive 2D area and no pair overlaps in UV space.
pub(crate) fn chart_is_valid(uvs: &[Vec2], local_tris: &[[usize; 3]]) -> bool {
    if local_tris.is_empty() {
        return false;
    }
    let mut bmin = Vec2::splat(f32::MAX);
    let mut bmax = Vec2::splat(f32::MIN);
    for &u in uvs {
        if !u.is_finite() {
            return false;
        }
        bmin = bmin.min(u);
        bmax = bmax.max(u);
    }
    let extent = (bmax - bmin).max_element().max(1e-6);
    let min_area2 = extent * extent * 1e-10;
    for &[a, b, c] in local_tris {
        if cross2(uvs[a], uvs[b], uvs[c]) <= min_area2 {
            return false;
        }
    }
    if local_tris.len() <= 1 {
        return true;
    }
    let n_cells = ((local_tris.len() as f32).sqrt().ceil() as i32).clamp(4, 64);
    let scale = n_cells as f32 / extent;
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (ti, &[a, b, c]) in local_tris.iter().enumerate() {
        let lo = ((uvs[a].min(uvs[b]).min(uvs[c]) - bmin) * scale)
            .floor()
            .as_ivec2();
        let hi = ((uvs[a].max(uvs[b]).max(uvs[c]) - bmin) * scale)
            .floor()
            .as_ivec2();
        for gx in lo.x..=hi.x {
            for gy in lo.y..=hi.y {
                grid.entry((gx, gy)).or_default().push(ti);
            }
        }
    }
    let mut tested = HashSet::new();
    for cell in grid.values() {
        for idx_i in 0..cell.len() {
            let i = cell[idx_i];
            let ti = local_tris[i];
            let pi = [uvs[ti[0]], uvs[ti[1]], uvs[ti[2]]];
            for &j in &cell[idx_i + 1..] {
                let key = if i < j { (i, j) } else { (j, i) };
                if !tested.insert(key) {
                    continue;
                }
                let tj = local_tris[j];
                let shared = ti.iter().filter(|v| tj.contains(v)).count();
                let pj = [uvs[tj[0]], uvs[tj[1]], uvs[tj[2]]];
                if tris_overlap_2d(pi, pj, shared) {
                    return false;
                }
            }
        }
    }
    true
}

/// Orthographic projection of a chart onto the plane orthogonal to `n_avg`.
pub(crate) fn project_ortho(positions: &[Vec3], orig_verts: &[u32], n_avg: Vec3) -> Vec<Vec2> {
    let n = n_avg.try_normalize().unwrap_or(Vec3::Y);
    let ref_v = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let u_axis = n.cross(ref_v).normalize_or(Vec3::X);
    let v_axis = n.cross(u_axis).normalize_or(Vec3::Z);
    orig_verts
        .iter()
        .map(|&vi| {
            let p = positions[vi as usize];
            Vec2::new(p.dot(u_axis), p.dot(v_axis))
        })
        .collect()
}

/// Rotates chart UVs to minimize bounding-box area, scales to match `area_3d`, and shifts to origin.
pub(crate) fn normalize_chart_uvs(
    uvs: &mut [Vec2],
    local_tris: &[[usize; 3]],
    area_3d: f32,
) -> Vec2 {
    let mut best_angle = 0.0f32;
    let mut best_box_area = f32::MAX;
    for step in 0..18 {
        let ang = (step as f32) * (std::f32::consts::FRAC_PI_2 / 18.0);
        let (s, c) = ang.sin_cos();
        let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
        for &u in uvs.iter() {
            let r = Vec2::new(c * u.x - s * u.y, s * u.x + c * u.y);
            lo = lo.min(r);
            hi = hi.max(r);
        }
        let sz = hi - lo;
        let area = sz.x * sz.y;
        if area < best_box_area {
            best_box_area = area;
            best_angle = ang;
        }
    }
    let (s, c) = best_angle.sin_cos();
    for u in uvs.iter_mut() {
        *u = Vec2::new(c * u.x - s * u.y, s * u.x + c * u.y);
    }

    let mut uv_area = 0.0f32;
    for &[a, b, c] in local_tris {
        uv_area += 0.5 * cross2(uvs[a], uvs[b], uvs[c]).abs();
    }
    let scale = if uv_area > 1e-12 && area_3d > 1e-12 {
        (area_3d / uv_area).sqrt()
    } else {
        1.0
    };
    let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    for u in uvs.iter_mut() {
        *u *= scale;
        lo = lo.min(*u);
        hi = hi.max(*u);
    }
    for u in uvs.iter_mut() {
        *u -= lo;
    }
    (hi - lo).max(Vec2::splat(1e-6))
}
