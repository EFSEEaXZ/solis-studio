//! Sequential impulse velocity solver with accumulated clamping, warm
//! starting, Baumgarte position bias (with slop), Coulomb friction on two
//! tangents and thresholded restitution.

use glam::{Mat3, Vec3};

use crate::body::Body;
use crate::contact::{ContactPoint, Manifold};
use crate::world::Settings;

#[derive(Clone, Copy)]
struct SolverBody {
    v: Vec3,
    w: Vec3,
    im: f32,
    ii: Mat3,
}

impl SolverBody {
    fn from_body(b: &Body) -> Self {
        if b.is_awake() {
            Self {
                v: b.lin_vel,
                w: b.ang_vel,
                im: b.inv_mass,
                ii: b.inv_inertia_world(),
            }
        } else {
            Self {
                v: Vec3::ZERO,
                w: Vec3::ZERO,
                im: 0.0,
                ii: Mat3::ZERO,
            }
        }
    }
}

fn rel_vel(a: &SolverBody, b: &SolverBody, cp: &ContactPoint) -> Vec3 {
    b.v + b.w.cross(cp.r_b) - a.v - a.w.cross(cp.r_a)
}

fn apply(a: &mut SolverBody, b: &mut SolverBody, cp: &ContactPoint, p: Vec3) {
    a.v -= p * a.im;
    a.w -= a.ii * cp.r_a.cross(p);
    b.v += p * b.im;
    b.w += b.ii * cp.r_b.cross(p);
}

fn eff_mass(a: &SolverBody, b: &SolverBody, cp: &ContactPoint, dir: Vec3) -> f32 {
    let ra = cp.r_a.cross(dir);
    let rb = cp.r_b.cross(dir);
    let k = a.im + b.im + ra.dot(a.ii * ra) + rb.dot(b.ii * rb);
    if k > 1e-12 {
        1.0 / k
    } else {
        0.0
    }
}

fn prepare(
    bodies: &[Body],
    sb: &[SolverBody],
    m: &mut Manifold,
    dt: f32,
    s: &Settings,
) -> Option<()> {
    let (ba, bb) = (bodies.get(m.a)?, bodies.get(m.b)?);
    let (a, b) = (sb.get(m.a)?, sb.get(m.b)?);
    let restitution = m.restitution;
    for cp in &mut m.points {
        cp.r_a = cp.point - ba.pos;
        cp.r_b = cp.point - bb.pos;
        let n = cp.normal;
        let (t1, t2) = n.any_orthonormal_pair();
        cp.tangents = [t1, t2];
        cp.normal_mass = eff_mass(a, b, cp, n);
        cp.tangent_mass = [eff_mass(a, b, cp, t1), eff_mass(a, b, cp, t2)];
        let vn = rel_vel(a, b, cp).dot(n);
        let baum = (s.baumgarte / dt * (cp.depth - s.slop).max(0.0)).min(s.max_correction_velocity);
        let rest = if vn < -s.restitution_threshold {
            -restitution * vn
        } else {
            0.0
        };
        cp.bias = baum.max(rest);
        if !s.warm_start {
            cp.normal_impulse = 0.0;
            cp.tangent_impulse = [0.0; 2];
        }
    }
    Some(())
}

fn warm(a: &mut SolverBody, b: &mut SolverBody, m: &Manifold) {
    for cp in &m.points {
        let p = cp.normal * cp.normal_impulse
            + cp.tangents[0] * cp.tangent_impulse[0]
            + cp.tangents[1] * cp.tangent_impulse[1];
        apply(a, b, cp, p);
    }
}

fn iterate(a: &mut SolverBody, b: &mut SolverBody, m: &mut Manifold) {
    let mu = m.friction;
    for cp in &mut m.points {
        for k in 0..2 {
            let t = cp.tangents[k];
            let vt = rel_vel(a, b, cp).dot(t);
            let lambda = -vt * cp.tangent_mass[k];
            let max_f = mu * cp.normal_impulse;
            let old = cp.tangent_impulse[k];
            let new = (old + lambda).clamp(-max_f, max_f);
            cp.tangent_impulse[k] = new;
            apply(a, b, cp, t * (new - old));
        }
        let vn = rel_vel(a, b, cp).dot(cp.normal);
        let lambda = cp.normal_mass * (cp.bias - vn);
        let old = cp.normal_impulse;
        let new = (old + lambda).max(0.0);
        cp.normal_impulse = new;
        apply(a, b, cp, cp.normal * (new - old));
    }
}

fn pair(sb: &[SolverBody], m: &Manifold) -> Option<(SolverBody, SolverBody)> {
    Some((*sb.get(m.a)?, *sb.get(m.b)?))
}

fn store(sb: &mut [SolverBody], m: &Manifold, a: SolverBody, b: SolverBody) {
    if let Some(x) = sb.get_mut(m.a) {
        *x = a;
    }
    if let Some(x) = sb.get_mut(m.b) {
        *x = b;
    }
}

/// Solves all manifolds and writes velocities back to awake bodies.
pub(crate) fn solve(bodies: &mut [Body], manifolds: &mut [Manifold], dt: f32, s: &Settings) {
    let mut sb: Vec<SolverBody> = bodies.iter().map(SolverBody::from_body).collect();
    for m in manifolds.iter_mut() {
        let _ = prepare(bodies, &sb, m, dt, s);
    }
    if s.warm_start {
        for m in manifolds.iter() {
            if let Some((mut a, mut b)) = pair(&sb, m) {
                warm(&mut a, &mut b, m);
                store(&mut sb, m, a, b);
            }
        }
    }
    for _ in 0..s.velocity_iterations {
        for m in manifolds.iter_mut() {
            if let Some((mut a, mut b)) = pair(&sb, m) {
                iterate(&mut a, &mut b, m);
                store(&mut sb, m, a, b);
            }
        }
    }
    for (body, v) in bodies.iter_mut().zip(&sb) {
        if body.is_awake() {
            body.lin_vel = v.v;
            body.ang_vel = v.w;
        }
    }
}
