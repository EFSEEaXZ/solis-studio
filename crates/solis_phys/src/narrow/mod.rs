//! Narrowphase: contact generation for every collider pair.
//!
//! Contact normals point from body A to body B; `depth` is positive when
//! penetrating; `point` is the midpoint between the two surfaces.

mod basic;
mod manifold;
mod sat;

use glam::{Quat, Vec3};

use crate::body::Body;
use crate::hull::ConvexHull;
use crate::shape::Collider;

#[derive(Clone, Copy, Debug)]
pub(crate) struct RawContact {
    pub point: Vec3,
    pub normal: Vec3,
    pub depth: f32,
    pub id: u32,
}

/// Hull transformed to world space.
pub(crate) struct WorldPoly<'a> {
    pub hull: &'a ConvexHull,
    pub verts: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub offsets: Vec<f32>,
    pub center: Vec3,
}

impl<'a> WorldPoly<'a> {
    fn new(hull: &'a ConvexHull, pos: Vec3, rot: Quat) -> Self {
        let verts = hull.vertices.iter().map(|v| pos + rot * *v).collect();
        let normals: Vec<Vec3> = hull.faces.iter().map(|f| rot * f.normal).collect();
        let offsets = hull
            .faces
            .iter()
            .zip(&normals)
            .map(|(f, n)| f.offset + n.dot(pos))
            .collect();
        Self {
            hull,
            verts,
            normals,
            offsets,
            center: pos,
        }
    }

    pub fn vert(&self, i: u32) -> Vec3 {
        self.verts.get(i as usize).copied().unwrap_or(self.center)
    }

    pub fn normal(&self, f: usize) -> Vec3 {
        self.normals.get(f).copied().unwrap_or(Vec3::Y)
    }

    pub fn offset(&self, f: usize) -> f32 {
        self.offsets.get(f).copied().unwrap_or(0.0)
    }

    pub fn face_verts(&self, f: usize) -> &[u32] {
        self.hull.faces.get(f).map_or(&[], |x| x.verts.as_slice())
    }
}

enum View<'a> {
    Sphere(Vec3, f32),
    Plane(Vec3, f32),
    Poly(WorldPoly<'a>),
}

fn view(b: &Body) -> Option<View<'_>> {
    match &b.collider {
        Collider::Sphere { radius } => Some(View::Sphere(b.pos, *radius)),
        Collider::Plane { normal, offset } => {
            let n = (b.rot * *normal).normalize_or(Vec3::Y);
            Some(View::Plane(n, offset + n.dot(b.pos)))
        }
        Collider::Box { .. } | Collider::Convex(_) => b
            .poly
            .as_deref()
            .filter(|h| !h.faces.is_empty())
            .map(|h| View::Poly(WorldPoly::new(h, b.pos, b.rot))),
    }
}

/// Generates contacts between `a` and `b` into `out` (cleared first).
pub(crate) fn collide(a: &Body, b: &Body, out: &mut Vec<RawContact>) {
    out.clear();
    let (Some(va), Some(vb)) = (view(a), view(b)) else {
        return;
    };
    let mut flip = false;
    match (&va, &vb) {
        (View::Sphere(ca, ra), View::Sphere(cb, rb)) => {
            basic::sphere_sphere(*ca, *ra, *cb, *rb, out)
        }
        (View::Plane(n, d), View::Sphere(c, r)) => basic::plane_sphere(*n, *d, *c, *r, out),
        (View::Sphere(c, r), View::Plane(n, d)) => {
            basic::plane_sphere(*n, *d, *c, *r, out);
            flip = true;
        }
        (View::Plane(n, d), View::Poly(p)) => basic::plane_poly(*n, *d, p, out),
        (View::Poly(p), View::Plane(n, d)) => {
            basic::plane_poly(*n, *d, p, out);
            flip = true;
        }
        (View::Poly(p), View::Sphere(c, r)) => basic::poly_sphere(p, *c, *r, out),
        (View::Sphere(c, r), View::Poly(p)) => {
            basic::poly_sphere(p, *c, *r, out);
            flip = true;
        }
        (View::Poly(pa), View::Poly(pb)) => sat::collide(pa, pb, out),
        (View::Plane(..), View::Plane(..)) => {}
    }
    if flip {
        for c in out.iter_mut() {
            c.normal = -c.normal;
        }
    }
}
