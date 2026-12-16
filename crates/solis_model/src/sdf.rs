//! Compiled signed-distance evaluator for a [`Csg`] tree (rotations precomputed). Every
//! operator keeps the field 1-Lipschitz, which the mesher relies on to skip empty blocks.

use glam::{Mat3, Vec2, Vec3};

use crate::csg::{axis_rotation, Blend, Csg, Primitive, Xform};

enum Node {
    Prim { shape: Primitive, inv: Inv },
    Union(Box<Node>, Box<Node>, Blend),
    Subtract(Box<Node>, Box<Node>, Blend),
    Intersect(Box<Node>, Box<Node>, Blend),
    Transform(Box<Node>, Inv),
    Mirror(Box<Node>, usize),
    Array(Box<Node>, u32, Vec3),
    Radial(Box<Node>, Vec<Mat3>),
    Round(Box<Node>, f32),
    Shell(Box<Node>, f32),
    Extrude(Vec<Vec2>, f32, f32),
    Lathe(Vec<Vec2>, f32),
}

/// Inverse of an `Xform`: p_local = rot^T (p - t) / s, distance scales by s.
struct Inv {
    rot_t: Mat3,
    t: Vec3,
    s: f32,
}

impl Inv {
    fn new(x: &Xform) -> Self {
        Self {
            rot_t: x.rotation().transpose(),
            t: Vec3::from(x.translation),
            s: x.scale(),
        }
    }

    fn local(&self, p: Vec3) -> Vec3 {
        self.rot_t * (p - self.t) / self.s
    }
}

fn compile(c: &Csg) -> Node {
    let b = |n: &Csg| Box::new(compile(n));
    match c {
        Csg::Primitive { shape, xform } => Node::Prim {
            shape: *shape,
            inv: Inv::new(xform),
        },
        Csg::Union { a, b: o, blend } => Node::Union(b(a), b(o), *blend),
        Csg::Subtract { a, b: o, blend } => Node::Subtract(b(a), b(o), *blend),
        Csg::Intersect { a, b: o, blend } => Node::Intersect(b(a), b(o), *blend),
        Csg::Transform { child, xform } => Node::Transform(b(child), Inv::new(xform)),
        Csg::Mirror { child, axis } => Node::Mirror(b(child), (*axis).min(2)),
        Csg::Array {
            child,
            count,
            offset,
        } => Node::Array(b(child), (*count).max(1), Vec3::from(*offset)),
        Csg::Radial { child, count, axis } => {
            let n = (*count).max(1);
            let rots = (0..n)
                .map(|k| axis_rotation(*axis, -(k as f32) * std::f32::consts::TAU / n as f32))
                .collect();
            Node::Radial(b(child), rots)
        }
        Csg::Round { child, radius } => Node::Round(b(child), radius.max(0.0)),
        Csg::Shell { child, thickness } => Node::Shell(b(child), thickness.abs() * 0.5),
        Csg::Extrude {
            profile,
            height,
            bevel,
        } => Node::Extrude(
            profile.iter().copied().map(Vec2::from).collect(),
            height.abs() * 0.5,
            bevel.max(0.0),
        ),
        Csg::Lathe { profile, bevel } => Node::Lathe(
            profile.iter().copied().map(Vec2::from).collect(),
            bevel.max(0.0),
        ),
    }
}

fn sd_box(p: Vec3, h: Vec3) -> f32 {
    let q = p.abs() - h;
    q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
}

fn sd_cylinder(p: Vec3, r: f32, hh: f32, e: f32) -> f32 {
    let e = e.clamp(0.0, r.min(hh) * 0.999);
    let d = Vec2::new(Vec2::new(p.x, p.z).length() - (r - e), p.y.abs() - (hh - e));
    d.max_element().min(0.0) + d.max(Vec2::ZERO).length() - e
}

/// Inigo Quilez, sdCappedCone (half height `h`, bottom radius `r1`, top radius `r2`).
fn sd_cone(p: Vec3, h: f32, r1: f32, r2: f32) -> f32 {
    let q = Vec2::new(Vec2::new(p.x, p.z).length(), p.y);
    let k1 = Vec2::new(r2, h);
    let k2 = Vec2::new(r2 - r1, 2.0 * h);
    let ca = Vec2::new(
        q.x - q.x.min(if q.y < 0.0 { r1 } else { r2 }),
        q.y.abs() - h,
    );
    let cb = q - k1 + k2 * ((k1 - q).dot(k2) / k2.length_squared().max(1e-12)).clamp(0.0, 1.0);
    let s = if cb.x < 0.0 && ca.y < 0.0 { -1.0 } else { 1.0 };
    s * ca.length_squared().min(cb.length_squared()).sqrt()
}

/// Exact 2D polygon SDF (Inigo Quilez), independent of vertex winding.
fn sd_polygon_2d(p: Vec2, pts: &[Vec2]) -> f32 {
    if pts.len() < 3 {
        return 1e6;
    }
    let mut d2 = (p - pts[0]).length_squared();
    let mut s = 1.0f32;
    let n = pts.len();
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let e = b - a;
        let w = p - a;
        let t = (w.dot(e) / e.length_squared().max(1e-12)).clamp(0.0, 1.0);
        let q = w - e * t;
        d2 = d2.min(q.length_squared());
        let c1 = p.y >= a.y;
        let c2 = p.y < b.y;
        let c3 = e.x * w.y > e.y * w.x;
        if (c1 && c2 && c3) || (!c1 && !c2 && !c3) {
            s = -s;
        }
    }
    s * d2.sqrt()
}

fn sd_extrude(p: Vec3, pts: &[Vec2], hh: f32, bevel: f32) -> f32 {
    let d2 = sd_polygon_2d(Vec2::new(p.x, p.y), pts);
    let w = Vec2::new(d2, p.z.abs() - hh);
    w.max(Vec2::ZERO).length() + w.max_element().min(0.0) - bevel
}

fn sd_lathe(p: Vec3, pts: &[Vec2], bevel: f32) -> f32 {
    let q = Vec2::new(Vec2::new(p.x, p.z).length(), p.y);
    sd_polygon_2d(q, pts) - bevel
}

fn prim(shape: &Primitive, p: Vec3) -> f32 {
    match *shape {
        Primitive::Box { size } => sd_box(p, Vec3::from(size) * 0.5),
        Primitive::RoundedBox { size, radius } => {
            let h = Vec3::from(size) * 0.5;
            let r = radius.clamp(0.0, h.min_element() * 0.999);
            sd_box(p, h - Vec3::splat(r)) - r
        }
        Primitive::Cylinder {
            radius,
            height,
            bevel,
        } => sd_cylinder(p, radius, height * 0.5, bevel),
        Primitive::Sphere { radius } => p.length() - radius,
        Primitive::Capsule { radius, height } => {
            let hh = height * 0.5;
            (p - Vec3::new(0.0, p.y.clamp(-hh, hh), 0.0)).length() - radius
        }
        Primitive::Torus { major, minor } => {
            Vec2::new(Vec2::new(p.x, p.z).length() - major, p.y).length() - minor
        }
        Primitive::Cone {
            radius,
            height,
            top_radius,
        } => sd_cone(p, height * 0.5, radius, top_radius),
    }
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

fn union(a: f32, b: f32, blend: Blend) -> f32 {
    match blend {
        Blend::Round { radius } if radius > 0.0 => smin(a, b, radius * 4.0),
        Blend::Chamfer { radius } if radius > 0.0 => a
            .min(b)
            .min((a + b - radius) * std::f32::consts::FRAC_1_SQRT_2),
        _ => a.min(b),
    }
}

fn intersect(a: f32, b: f32, blend: Blend) -> f32 {
    -union(-a, -b, blend)
}

impl Node {
    fn eval(&self, p: Vec3) -> f32 {
        match self {
            Self::Prim { shape, inv } => prim(shape, inv.local(p)) * inv.s,
            Self::Union(a, b, k) => union(a.eval(p), b.eval(p), *k),
            Self::Subtract(a, b, k) => intersect(a.eval(p), -b.eval(p), *k),
            Self::Intersect(a, b, k) => intersect(a.eval(p), b.eval(p), *k),
            Self::Transform(c, inv) => c.eval(inv.local(p)) * inv.s,
            Self::Mirror(c, axis) => {
                let mut q = p;
                q[*axis] = -q[*axis];
                c.eval(p).min(c.eval(q))
            }
            Self::Array(c, n, off) => (0..*n)
                .map(|k| c.eval(p - *off * k as f32))
                .fold(f32::INFINITY, f32::min),
            Self::Radial(c, rots) => rots
                .iter()
                .map(|r| c.eval(*r * p))
                .fold(f32::INFINITY, f32::min),
            Self::Round(c, r) => c.eval(p) - r,
            Self::Shell(c, t) => c.eval(p).abs() - t,
            Self::Extrude(pts, hh, bevel) => sd_extrude(p, pts, *hh, *bevel),
            Self::Lathe(pts, bevel) => sd_lathe(p, pts, *bevel),
        }
    }
}

/// Compiled distance field.
pub struct Sdf {
    root: Node,
}

impl Sdf {
    pub fn new(csg: &Csg) -> Self {
        Self { root: compile(csg) }
    }

    pub fn eval(&self, p: Vec3) -> f32 {
        self.root.eval(p)
    }

    /// Central-difference gradient.
    pub fn gradient(&self, p: Vec3, eps: f32) -> Vec3 {
        let e = |v: Vec3| self.eval(p + v) - self.eval(p - v);
        Vec3::new(e(Vec3::X * eps), e(Vec3::Y * eps), e(Vec3::Z * eps)) / (2.0 * eps)
    }
}
