//! Deterministic particle sources: jittered block lattices and nozzle emitters.

use glam::Vec3;

use crate::config::{Block, Emitter, FluidConfig};

/// PCG-style integer hash.
pub fn hash(x: u32) -> u32 {
    let state = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Uniform value in [0, 1) from a seed and an index.
pub fn hash01(seed: u32, index: u32) -> f32 {
    (hash(index ^ hash(seed)) >> 8) as f32 / 16_777_216.0
}

/// Lattice positions for `block`, layer by layer from the bottom (y outermost) so a
/// capacity-truncated fill keeps the lower part. Points outside the interior are dropped.
pub fn fill_block(cfg: &FluidConfig, block: &Block, seed: u32) -> Vec<Vec3> {
    let s = cfg.dx * 0.5;
    let (lo, hi) = cfg.interior();
    let (bmin, bmax) = block.shape.bounds();
    let (min, max) = (bmin.max(lo), bmax.min(hi));
    if min.cmpge(max).any() {
        return Vec::new();
    }
    let n = ((max - min) / s).ceil();
    let (nx, ny, nz) = (n.x as u32, n.y as u32, n.z as u32);
    let mut out = Vec::new();
    for j in 0..ny {
        for k in 0..nz {
            for i in 0..nx {
                let idx = (j.wrapping_mul(nz).wrapping_add(k))
                    .wrapping_mul(nx)
                    .wrapping_add(i);
                let jitter = Vec3::new(
                    hash01(seed, idx.wrapping_mul(3)),
                    hash01(seed, idx.wrapping_mul(3).wrapping_add(1)),
                    hash01(seed, idx.wrapping_mul(3).wrapping_add(2)),
                ) - 0.5;
                let cell = Vec3::new(i as f32, j as f32, k as f32) + 0.5 + jitter * 0.5;
                let p = min + cell * s;
                if block.shape.contains(p) && p.cmpge(lo).all() && p.cmple(hi).all() {
                    out.push(p);
                }
            }
        }
    }
    out
}

/// Emitter plus its fractional particle budget and emitted count.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmitterState {
    pub emitter: Emitter,
    pub budget: f64,
    pub emitted: u32,
}

impl EmitterState {
    pub fn new(emitter: Emitter) -> Self {
        Self {
            emitter,
            budget: 0.0,
            emitted: 0,
        }
    }

    pub fn reset(&mut self) {
        self.budget = 0.0;
        self.emitted = 0;
    }
}

/// Particles emitted during the next frame. They are added at frame start, each placed
/// upstream of the nozzle by `velocity * t_emit` so that after the frame it sits where a
/// particle emitted at `t_emit` would be (staggered, no overlap within the frame).
pub fn nozzle_particles(
    cfg: &FluidConfig,
    state: &mut EmitterState,
    frame_dt: f32,
    seed: u32,
) -> Vec<Vec3> {
    let e = state.emitter;
    state.budget += e.rate.max(0.0) as f64 * frame_dt as f64;
    let n = state.budget.floor();
    state.budget -= n;
    let n = n as u32;
    let dir = e.velocity.try_normalize().unwrap_or(Vec3::Y);
    let (t1, t2) = dir.any_orthonormal_pair();
    let (lo, hi) = cfg.interior();
    let mut out = Vec::with_capacity(n as usize);
    for k in 0..n {
        let idx = state.emitted.wrapping_add(k);
        let r = e.radius * hash01(seed, idx.wrapping_mul(2)).sqrt();
        let th = std::f32::consts::TAU * hash01(seed, idx.wrapping_mul(2).wrapping_add(1));
        let te = (k as f32 + 0.5) / n as f32 * frame_dt;
        let p = e.origin + (t1 * th.cos() + t2 * th.sin()) * r - e.velocity * te;
        out.push(p.clamp(lo, hi));
    }
    state.emitted = state.emitted.wrapping_add(n);
    out
}
