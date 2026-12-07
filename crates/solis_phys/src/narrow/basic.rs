//! Sphere and plane contact routines.

use glam::Vec3;

use super::manifold::{closest_on_segment, reduce};
use super::{RawContact, WorldPoly};

pub(crate) fn sphere_sphere(ca: Vec3, ra: f32, cb: Vec3, rb: f32, out: &mut Vec<RawContact>) {
    let d = cb - ca;
    let r = ra + rb;
    let dist2 = d.length_squared();
    if dist2 >= r * r {
        return;
    }
    let dist = dist2.sqrt();
    let n = if dist > 1e-9 { d / dist } else { Vec3::Y };
    let depth = r - dist;
    out.push(RawContact {
        point: ca + n * (ra - depth * 0.5),
        normal: n,
        depth,
        id: 0,
    });
}

/// Plane is A, sphere is B.
pub(crate) fn plane_sphere(n: Vec3, d: f32, c: Vec3, r: f32, out: &mut Vec<RawContact>) {
    let s = n.dot(c) - d;
    if s >= r {
        return;
    }
    out.push(RawContact {
        point: c - n * ((s + r) * 0.5),
        normal: n,
        depth: r - s,
        id: 0,
    });
}

/// Plane is A, polytope is B.
pub(crate) fn plane_poly(n: Vec3, d: f32, p: &WorldPoly, out: &mut Vec<RawContact>) {
    for (i, v) in p.verts.iter().enumerate() {
        let s = n.dot(*v) - d;
        if s < 0.0 {
            out.push(RawContact {
                point: *v - n * (s * 0.5),
                normal: n,
                depth: -s,
                id: i as u32,
            });
        }
    }
    reduce(out);
}

fn inside_face(p: &WorldPoly, f: usize, q: Vec3, n: Vec3) -> bool {
    let fv = p.face_verts(f);
    fv.iter().enumerate().all(|(k, &i)| {
        let a = p.vert(i);
        let b = p.vert(fv.get((k + 1) % fv.len()).copied().unwrap_or(i));
        (b - a).cross(q - a).dot(n) >= 0.0
    })
}

/// Polytope is A, sphere is B (normal from polytope to sphere).
pub(crate) fn poly_sphere(p: &WorldPoly, c: Vec3, r: f32, out: &mut Vec<RawContact>) {
    let mut max_s = f32::MIN;
    let mut max_f = 0usize;
    for (f, (n, o)) in p.normals.iter().zip(&p.offsets).enumerate() {
        let s = n.dot(c) - o;
        if s > max_s {
            max_s = s;
            max_f = f;
        }
    }
    if max_s > r || p.normals.is_empty() {
        return;
    }
    if max_s <= 0.0 {
        let n = p.normal(max_f);
        out.push(RawContact {
            point: c - n * ((max_s + r) * 0.5),
            normal: n,
            depth: r - max_s,
            id: max_f as u32,
        });
        return;
    }
    let mut best = (f32::MAX, Vec3::ZERO, 0usize);
    for (f, (n, o)) in p.normals.iter().zip(&p.offsets).enumerate() {
        let s = n.dot(c) - o;
        if s <= 0.0 {
            continue;
        }
        let q = c - *n * s;
        if inside_face(p, f, q, *n) {
            if s * s < best.0 {
                best = (s * s, q, f);
            }
            continue;
        }
        let fv = p.face_verts(f);
        for (k, &i) in fv.iter().enumerate() {
            let a = p.vert(i);
            let b = p.vert(fv.get((k + 1) % fv.len()).copied().unwrap_or(i));
            let e = closest_on_segment(a, b, c);
            let d2 = e.distance_squared(c);
            if d2 < best.0 {
                best = (d2, e, f);
            }
        }
    }
    let dist = best.0.sqrt();
    if dist >= r || dist < 1e-9 {
        return;
    }
    let n = (c - best.1) / dist;
    out.push(RawContact {
        point: best.1 + n * ((dist - r) * 0.5),
        normal: n,
        depth: r - dist,
        id: best.2 as u32,
    });
}
