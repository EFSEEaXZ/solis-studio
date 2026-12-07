//! Simulation world: fixed-step pipeline, snapshots and reset.

use glam::{Mat4, Quat, Vec3};

use crate::body::{Body, BodyDesc, BodyHandle};
use crate::contact::{self, Manifold};
use crate::{broadphase, sleep, solver};

/// Solver and pipeline settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Fixed step consumed by `World::step` (seconds).
    pub timestep: f32,
    /// Full pipeline runs per fixed step.
    pub substeps: u32,
    pub velocity_iterations: u32,
    /// Baumgarte factor for penetration correction.
    pub baumgarte: f32,
    /// Allowed penetration before correction (metres).
    pub slop: f32,
    pub max_correction_velocity: f32,
    /// Approach speed below which restitution is ignored (m/s).
    pub restitution_threshold: f32,
    pub warm_start: bool,
    pub sleep_enabled: bool,
    pub sleep_linear_threshold: f32,
    pub sleep_angular_threshold: f32,
    pub time_to_sleep: f32,
    /// Upper bound of fixed steps per `World::step` call (spiral-of-death guard).
    pub max_steps_per_call: u32,
    /// Broadphase AABB inflation (metres).
    pub aabb_margin: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            timestep: 1.0 / 120.0,
            substeps: 1,
            velocity_iterations: 10,
            baumgarte: 0.2,
            slop: 0.005,
            max_correction_velocity: 2.0,
            restitution_threshold: 0.5,
            warm_start: true,
            sleep_enabled: true,
            sleep_linear_threshold: 0.05,
            sleep_angular_threshold: 0.05,
            time_to_sleep: 0.5,
            max_steps_per_call: 8,
            aabb_margin: 0.005,
        }
    }
}

/// Full dynamic state for reset/restore.
#[derive(Clone, Debug)]
pub struct Snapshot {
    bodies: Vec<Body>,
    manifolds: Vec<Manifold>,
    accumulator: f32,
    steps: u64,
}

#[derive(Clone, Debug)]
pub struct World {
    pub bodies: Vec<Body>,
    pub gravity: Vec3,
    pub settings: Settings,
    manifolds: Vec<Manifold>,
    accumulator: f32,
    steps: u64,
    initial: Option<Snapshot>,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    pub fn new() -> Self {
        Self::with_settings(Settings::default())
    }

    pub fn with_settings(settings: Settings) -> Self {
        Self {
            bodies: Vec::new(),
            gravity: Vec3::new(0.0, -9.81, 0.0),
            settings,
            manifolds: Vec::new(),
            accumulator: 0.0,
            steps: 0,
            initial: None,
        }
    }

    pub fn add_body(&mut self, desc: BodyDesc) -> BodyHandle {
        self.add(desc.build())
    }

    pub fn add(&mut self, body: Body) -> BodyHandle {
        self.bodies.push(body);
        self.bodies.len() - 1
    }

    pub fn body(&self, h: BodyHandle) -> Option<&Body> {
        self.bodies.get(h)
    }

    pub fn body_mut(&mut self, h: BodyHandle) -> Option<&mut Body> {
        self.bodies.get_mut(h)
    }

    pub fn body_transform(&self, h: BodyHandle) -> Option<Mat4> {
        self.bodies.get(h).map(Body::transform)
    }

    pub fn transforms(&self) -> Vec<Mat4> {
        self.bodies.iter().map(Body::transform).collect()
    }

    pub fn manifolds(&self) -> &[Manifold] {
        &self.manifolds
    }

    pub fn step_count(&self) -> u64 {
        self.steps
    }

    /// True when every dynamic body is asleep.
    pub fn all_sleeping(&self) -> bool {
        self.bodies.iter().all(|b| !b.is_awake())
    }

    /// Advances by `dt` seconds of wall time using fixed steps; returns the
    /// number of fixed steps run. Leftover time is accumulated.
    pub fn step(&mut self, dt: f32) -> u32 {
        if dt.is_nan() || dt <= 0.0 {
            return 0;
        }
        let ts = self.settings.timestep.max(1e-6);
        self.accumulator += dt;
        let mut n = 0;
        while self.accumulator >= ts && n < self.settings.max_steps_per_call {
            self.step_fixed();
            self.accumulator -= ts;
            n += 1;
        }
        if n >= self.settings.max_steps_per_call {
            self.accumulator = self.accumulator.min(ts);
        }
        n
    }

    /// Runs exactly one fixed step (captures the reset snapshot first time).
    pub fn step_fixed(&mut self) {
        if self.initial.is_none() {
            self.initial = Some(self.snapshot());
        }
        let subs = self.settings.substeps.max(1);
        let h = self.settings.timestep.max(1e-6) / subs as f32;
        for _ in 0..subs {
            self.substep(h);
        }
        self.steps += 1;
    }

    fn substep(&mut self, h: f32) {
        let pairs = broadphase::pairs(&self.bodies, self.settings.aabb_margin);
        self.manifolds = contact::update_manifolds(
            &self.bodies,
            &pairs,
            &self.manifolds,
            self.settings.warm_start,
        );
        sleep::wake_touched(&mut self.bodies, &self.manifolds);
        let g = self.gravity;
        for b in self.bodies.iter_mut().filter(|b| b.is_awake()) {
            b.lin_vel += g * h;
            b.lin_vel *= 1.0 / (1.0 + h * b.linear_damping);
            b.ang_vel *= 1.0 / (1.0 + h * b.angular_damping);
        }
        solver::solve(&mut self.bodies, &mut self.manifolds, h, &self.settings);
        for b in self.bodies.iter_mut().filter(|b| b.is_awake()) {
            b.pos += b.lin_vel * h;
            let w = b.ang_vel;
            let dq = Quat::from_xyzw(w.x, w.y, w.z, 0.0) * b.rot;
            b.rot = (b.rot + dq * (0.5 * h)).normalize();
        }
        sleep::update(&mut self.bodies, &self.manifolds, h, &self.settings);
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            bodies: self.bodies.clone(),
            manifolds: self.manifolds.clone(),
            accumulator: self.accumulator,
            steps: self.steps,
        }
    }

    pub fn restore(&mut self, s: &Snapshot) {
        self.bodies = s.bodies.clone();
        self.manifolds = s.manifolds.clone();
        self.accumulator = s.accumulator;
        self.steps = s.steps;
    }

    /// Makes the current state the one `reset` returns to.
    pub fn mark_initial(&mut self) {
        self.initial = Some(self.snapshot());
    }

    /// Restores the state captured by `mark_initial` or before the first step.
    pub fn reset(&mut self) {
        if let Some(s) = self.initial.clone() {
            self.restore(&s);
        }
    }
}
