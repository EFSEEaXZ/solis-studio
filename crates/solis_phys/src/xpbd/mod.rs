//! XPBD deformables: cloth and pressure soft bodies (Macklin, Mueller, Chentanez 2016,
//! small steps variant of Macklin et al. 2019: many substeps, one constraint iteration
//! each). Per substep `h`:
//!
//! 1. external forces: gravity, aerodynamic drag / lift from the wind (evaluated once per
//!    step), velocity damping;
//! 2. predict `x += h v` (pinned particles stay);
//! 3. reset multipliers, project distance, bending (isometric for cloth, dihedral for soft
//!    bodies), volume and tether constraints once
//!    (Gauss-Seidel in a fixed order);
//! 4. collide particles (spheres of radius `thickness`) with the scene: planes, spheres,
//!    capsules, boxes, convex hulls (also used for one-way coupling with rigid bodies)
//!    and static triangle meshes (uniform grid), with static / kinetic friction;
//! 5. `v = (x - x_prev) / h`.
//!
//! Single-threaded and order-stable: identical input gives bit-identical output.
//! Cloth self-collision is not handled.

mod body;
mod collide;
mod constraints;
mod wind;

use glam::Vec3;

pub use body::{grid_mesh, smooth_normals, weld, DeformParams, Deformable};
pub use collide::{closest_on_triangle, Collider, Contact, StaticMesh};
pub use constraints::{dihedral, mesh_volume, Bend, Distance, IsoBend, Tether, Volume};
pub use wind::{add_aero_forces, Aero, Wind};

/// Particle speed limit (m/s): keeps extreme impacts from blowing up the aerodynamics.
pub const MAX_SPEED: f32 = 30.0;

/// Deformable bodies plus the scene they collide with.
#[derive(Debug, Clone)]
pub struct XpbdWorld {
    pub bodies: Vec<Deformable>,
    /// Analytic colliders; rebuilt by the caller when rigid bodies move.
    pub colliders: Vec<(Collider, f32)>,
    pub meshes: Vec<StaticMesh>,
    pub gravity: Vec3,
    pub wind: Wind,
    /// Substeps per [`XpbdWorld::step`].
    pub substeps: u32,
    /// Simulated time (drives the turbulence).
    pub time: f32,
    grad: Vec<Vec3>,
}

impl Default for XpbdWorld {
    fn default() -> Self {
        Self {
            bodies: Vec::new(),
            colliders: Vec::new(),
            meshes: Vec::new(),
            gravity: Vec3::new(0.0, -9.81, 0.0),
            wind: Wind::default(),
            substeps: 10,
            time: 0.0,
            grad: Vec::new(),
        }
    }
}

impl XpbdWorld {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a body and returns its index.
    pub fn add(&mut self, body: Deformable) -> usize {
        self.bodies.push(body);
        self.bodies.len() - 1
    }

    pub fn particle_count(&self) -> usize {
        self.bodies.iter().map(Deformable::len).sum()
    }

    /// Advances by `dt` in `substeps` equal substeps.
    pub fn step(&mut self, dt: f32) {
        let n = self.substeps.clamp(1, 128);
        let h = dt / n as f32;
        if h <= 0.0 || !h.is_finite() {
            return;
        }
        // Aerodynamic forces are evaluated once per step and held over its substeps.
        let (wind, time) = (self.wind, self.time);
        for b in &mut self.bodies {
            b.force.clear();
            b.force.resize(b.x.len(), Vec3::ZERO);
            if wind.is_active() || b.aero.drag > 0.0 {
                add_aero_forces(&b.x, &b.v, &b.tris, &wind, b.aero, time, &mut b.force);
            }
        }
        for _ in 0..n {
            self.substep(h);
            self.time += h;
        }
    }

    fn substep(&mut self, h: f32) {
        let h2 = h * h;
        let gravity = self.gravity;
        for b in &mut self.bodies {
            integrate(b, gravity, h);
            project(b, h2, &mut self.grad);
            collide(b, &self.colliders, &self.meshes);
            for i in 0..b.x.len() {
                if !b.x[i].is_finite() {
                    // Safety net: a degenerate configuration never poisons the mesh.
                    b.x[i] = b.prev[i];
                    b.v[i] = Vec3::ZERO;
                } else if b.w[i] > 0.0 {
                    b.v[i] = (b.x[i] - b.prev[i]) / h;
                }
            }
        }
    }
}

fn integrate(b: &mut Deformable, gravity: Vec3, h: f32) {
    let keep = (1.0 - b.damping * h).clamp(0.0, 1.0);
    for i in 0..b.x.len() {
        b.prev[i] = b.x[i];
        let w = b.w[i];
        if w <= 0.0 {
            b.v[i] = Vec3::ZERO;
            continue;
        }
        let v = (b.v[i] + (gravity + b.force[i] * w) * h) * keep;
        b.v[i] = if v.is_finite() {
            v.clamp_length_max(MAX_SPEED)
        } else {
            Vec3::ZERO
        };
        b.x[i] += b.v[i] * h;
    }
}

/// Stretch, then bending, volume and tethers, in a fixed forward order. (Alternating the
/// sweep direction per substep was tried: it locks conflicting stiff constraints into a
/// period-2 oscillation.)
fn project(b: &mut Deformable, h2: f32, grad: &mut Vec<Vec3>) {
    let (x, w) = (&mut b.x, &b.w);
    b.distance.iter_mut().for_each(|c| {
        c.lambda = 0.0;
        constraints::solve_distance(c, x, w, h2);
    });
    b.iso_bend.iter_mut().for_each(|c| {
        c.lambda = Vec3::ZERO;
        constraints::solve_iso_bend(c, x, w, h2);
    });
    b.bend.iter_mut().for_each(|c| {
        c.lambda = 0.0;
        constraints::solve_bend(c, x, w, h2);
    });
    if let Some(v) = b.volume.as_mut() {
        v.lambda = 0.0;
        constraints::solve_volume(v, &mut b.x, &b.w, &b.tris, grad, h2);
    }
    for t in &b.tethers {
        constraints::solve_tether(t, &mut b.x, &b.w);
    }
}

/// Positional contact with friction on the substep displacement.
fn resolve(x: &mut Vec3, prev: Vec3, c: Contact, mu: f32) {
    *x += c.normal * c.depth;
    let dx = *x - prev;
    let dt = dx - c.normal * dx.dot(c.normal);
    let len = dt.length();
    if len < 1e-12 {
        return;
    }
    let limit = mu * c.depth;
    if len <= limit {
        *x -= dt;
    } else {
        *x -= dt * (limit / len);
    }
}

fn collide(b: &mut Deformable, colliders: &[(Collider, f32)], meshes: &[StaticMesh]) {
    let r = b.thickness;
    for i in 0..b.x.len() {
        if b.w[i] <= 0.0 {
            continue;
        }
        for (c, friction) in colliders {
            if let Some(ct) = c.contact(b.x[i], r) {
                let mu = (b.friction * friction).max(0.0).sqrt();
                resolve(&mut b.x[i], b.prev[i], ct, mu);
            }
        }
        for m in meshes {
            if let Some(ct) = m.contact(b.x[i], r) {
                let mu = (b.friction * m.friction).max(0.0).sqrt();
                resolve(&mut b.x[i], b.prev[i], ct, mu);
            }
        }
    }
}
