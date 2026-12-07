//! Separating axis test for convex polytopes (Gregorius-style face and
//! Gauss-map pruned edge queries).

use glam::Vec3;

use super::manifold::{edge_contact, face_contact};
use super::{RawContact, WorldPoly};

/// Absolute tolerance favouring stable face contacts over edge contacts.
const ABS_TOL: f32 = 0.0025;

pub(crate) struct FaceQuery {
    pub sep: f32,
    pub face: usize,
}

pub(crate) struct EdgeQuery {
    pub sep: f32,
    pub normal: Vec3,
    pub ea: usize,
    pub eb: usize,
}

fn face_query(a: &WorldPoly, b: &WorldPoly) -> FaceQuery {
    let mut q = FaceQuery {
        sep: f32::MIN,
        face: 0,
    };
    for (i, (n, o)) in a.normals.iter().zip(&a.offsets).enumerate() {
        let min = b.verts.iter().fold(f32::MAX, |m, v| m.min(n.dot(*v)));
        let s = min - o;
        if s > q.sep {
            q = FaceQuery { sep: s, face: i };
        }
    }
    q
}

fn is_minkowski_face(a: Vec3, b: Vec3, bxa: Vec3, c: Vec3, d: Vec3, dxc: Vec3) -> bool {
    let cba = c.dot(bxa);
    let dba = d.dot(bxa);
    let adc = a.dot(dxc);
    let bdc = b.dot(dxc);
    cba * dba < 0.0 && adc * bdc < 0.0 && cba * bdc > 0.0
}

fn edge_query(a: &WorldPoly, b: &WorldPoly) -> Option<EdgeQuery> {
    let mut best: Option<EdgeQuery> = None;
    for (ia, ea) in a.hull.edges.iter().enumerate() {
        let (pa, qa) = (a.vert(ea.a), a.vert(ea.b));
        let na = a.normal(ea.faces[0] as usize);
        let nb = a.normal(ea.faces[1] as usize);
        let bxa = nb.cross(na);
        for (ib, eb) in b.hull.edges.iter().enumerate() {
            let c = -b.normal(eb.faces[0] as usize);
            let d = -b.normal(eb.faces[1] as usize);
            let dxc = d.cross(c);
            if !is_minkowski_face(na, nb, bxa, c, d, dxc) {
                continue;
            }
            let (pb, qb) = (b.vert(eb.a), b.vert(eb.b));
            let (da, db) = (qa - pa, qb - pb);
            let mut n = da.cross(db);
            let len = n.length();
            if len < 1e-5 * da.length() * db.length() || len < 1e-12 {
                continue;
            }
            n /= len;
            if n.dot(pa - a.center) < 0.0 {
                n = -n;
            }
            let sep = n.dot(pb - pa);
            if best.as_ref().is_none_or(|q| sep > q.sep) {
                best = Some(EdgeQuery {
                    sep,
                    normal: n,
                    ea: ia,
                    eb: ib,
                });
            }
        }
    }
    best
}

/// Polytope/polytope contact manifold (normal from A to B).
pub(crate) fn collide(a: &WorldPoly, b: &WorldPoly, out: &mut Vec<RawContact>) {
    if a.normals.is_empty() || b.normals.is_empty() {
        return;
    }
    let fa = face_query(a, b);
    if fa.sep > 0.0 {
        return;
    }
    let fb = face_query(b, a);
    if fb.sep > 0.0 {
        return;
    }
    let eq = edge_query(a, b);
    if let Some(e) = &eq {
        if e.sep > 0.0 {
            return;
        }
        if e.sep > 0.9 * fa.sep.max(fb.sep) + ABS_TOL {
            edge_contact(a, b, e, out);
            return;
        }
    }
    if fb.sep > 0.95 * fa.sep + ABS_TOL {
        face_contact(b, a, fb.face, true, out);
    } else {
        face_contact(a, b, fa.face, false, out);
    }
}
