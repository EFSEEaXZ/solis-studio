//! Contact manifold construction: face clipping, edge contacts, reduction.

use glam::Vec3;

use super::sat::EdgeQuery;
use super::{RawContact, WorldPoly};

pub(crate) fn closest_on_segment(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let ab = b - a;
    let l2 = ab.length_squared();
    if l2 <= 1e-20 {
        return a;
    }
    a + ab * ((p - a).dot(ab) / l2).clamp(0.0, 1.0)
}

/// Closest points between segments p1-q1 and p2-q2 (Ericson 5.1.9).
fn closest_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    const E: f32 = 1e-12;
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    let (s, t) = if a <= E && e <= E {
        (0.0, 0.0)
    } else if a <= E {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= E {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom > E {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

fn mix(rf: usize, inc: usize, id: u32, flip: bool) -> u32 {
    (rf as u32).wrapping_mul(73_856_093)
        ^ (inc as u32).wrapping_mul(19_349_663)
        ^ id.wrapping_mul(83_492_791)
        ^ u32::from(flip)
}

/// Sutherland-Hodgman clip keeping `n . p <= o`.
fn clip_side(poly: &[(Vec3, u32)], n: Vec3, o: f32, side: u32) -> Vec<(Vec3, u32)> {
    let mut out = Vec::with_capacity(poly.len() + 2);
    for (k, &(a, ia)) in poly.iter().enumerate() {
        let (b, ib) = poly.get((k + 1) % poly.len()).copied().unwrap_or((a, ia));
        let sa = n.dot(a) - o;
        let sb = n.dot(b) - o;
        if sa <= 0.0 {
            out.push((a, ia));
        }
        if (sa <= 0.0) != (sb <= 0.0) {
            let t = sa / (sa - sb);
            let id = 0x8000_0000 | ((side & 0xff) << 16) | ((ia & 0xff) << 8) | (ib & 0xff);
            out.push((a + (b - a) * t, id));
        }
    }
    out
}

/// Face contact with reference face `rf` on `r`; incident polytope `i`.
/// `flip` means `r` is body B (normals are negated to keep A->B).
pub(crate) fn face_contact(
    r: &WorldPoly,
    i: &WorldPoly,
    rf: usize,
    flip: bool,
    out: &mut Vec<RawContact>,
) {
    let n = r.normal(rf);
    let off = r.offset(rf);
    let mut inc = 0usize;
    let mut best = f32::MAX;
    for (k, ni) in i.normals.iter().enumerate() {
        let d = ni.dot(n);
        if d < best {
            best = d;
            inc = k;
        }
    }
    let mut poly: Vec<(Vec3, u32)> = i.face_verts(inc).iter().map(|&v| (i.vert(v), v)).collect();
    let rv = r.face_verts(rf);
    for (k, &v0) in rv.iter().enumerate() {
        let v1 = rv.get((k + 1) % rv.len()).copied().unwrap_or(v0);
        let (p0, p1) = (r.vert(v0), r.vert(v1));
        let side = (p1 - p0).cross(n);
        let len = side.length();
        if len < 1e-12 {
            continue;
        }
        let side = side / len;
        poly = clip_side(&poly, side, side.dot(p0), k as u32);
        if poly.is_empty() {
            return;
        }
    }
    let normal = if flip { -n } else { n };
    for (p, id) in poly {
        let s = n.dot(p) - off;
        if s <= 0.0 {
            out.push(RawContact {
                point: p - n * (s * 0.5),
                normal,
                depth: -s,
                id: mix(rf, inc, id, flip),
            });
        }
    }
    reduce(out);
}

pub(crate) fn edge_contact(a: &WorldPoly, b: &WorldPoly, e: &EdgeQuery, out: &mut Vec<RawContact>) {
    let (Some(ea), Some(eb)) = (a.hull.edges.get(e.ea), b.hull.edges.get(e.eb)) else {
        return;
    };
    let (ca, cb) = closest_segments(a.vert(ea.a), a.vert(ea.b), b.vert(eb.a), b.vert(eb.b));
    out.push(RawContact {
        point: (ca + cb) * 0.5,
        normal: e.normal,
        depth: -e.sep,
        id: 0x4000_0000 | (((e.ea as u32) & 0x3fff) << 14) | ((e.eb as u32) & 0x3fff),
    });
}

/// Keeps at most 4 well-spread contacts (deepest, farthest, max triangle,
/// max quad extension). Deterministic: ties resolve to the lowest index.
pub(crate) fn reduce(out: &mut Vec<RawContact>) {
    if out.len() <= 4 {
        return;
    }
    let pts = std::mem::take(out);
    let pick = |score: &dyn Fn(&RawContact) -> f32| -> usize {
        let mut best = (0usize, f32::MIN);
        for (k, c) in pts.iter().enumerate() {
            let s = score(c);
            if s > best.1 {
                best = (k, s);
            }
        }
        best.0
    };
    let i0 = pick(&|c| c.depth);
    let p0 = pts.get(i0).map_or(Vec3::ZERO, |c| c.point);
    let i1 = pick(&|c| c.point.distance_squared(p0));
    let p1 = pts.get(i1).map_or(Vec3::ZERO, |c| c.point);
    let i2 = pick(&|c| (p1 - p0).cross(c.point - p0).length_squared());
    let p2 = pts.get(i2).map_or(Vec3::ZERO, |c| c.point);
    let i3 = pick(&|c| {
        let q = c.point;
        (p1 - p0).cross(q - p0).length()
            + (p2 - p1).cross(q - p1).length()
            + (p0 - p2).cross(q - p2).length()
    });
    let mut chosen: Vec<usize> = Vec::with_capacity(4);
    for k in [i0, i1, i2, i3] {
        if !chosen.contains(&k) {
            chosen.push(k);
        }
    }
    out.extend(chosen.iter().filter_map(|&k| pts.get(k).copied()));
}
