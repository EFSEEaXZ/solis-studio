//! Frame stepping: emission, CFL substep planning and the single-encoder dispatch loop.

use std::time::Instant;

use anyhow::{bail, Result};

use crate::config::{MASS_SCALE, MAX_SUBSTEPS, MOMENTUM_SCALE};
use crate::emit::nozzle_particles;
use crate::gpu::{groups, map_read, GpuParams, CELL_WG, CLEAR_WG, PARTICLE_WG};
use crate::sim::FluidSim;

/// Speed assumed when the GPU reports a non-finite maximum (keeps planning bounded).
const SPEED_CAP: f32 = 1.0e3;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FluidStats {
    pub alive: u32,
    pub substeps: u32,
    /// Substep length (s).
    pub dt: f32,
    /// Max particle speed at the end of the step (m/s).
    pub max_speed: f32,
    /// GPU time of all substeps from timestamp queries, when available.
    pub gpu_ms: Option<f64>,
    /// Wall time of the step including submit and the blocking stats readback.
    pub wall_ms: f64,
}

impl FluidStats {
    pub fn ms_per_substep(&self) -> f64 {
        self.gpu_ms.unwrap_or(self.wall_ms) / self.substeps.max(1) as f64
    }
}

impl FluidSim {
    /// Substep count and length for a frame: dt <= max_dt,
    /// dt <= cfl * dx / (v_est + c) and dt <= 0.15 dx^2 / nu (explicit viscosity), where
    /// v_est = last max speed + |g| * frame_dt + fastest emitter and c is the largest
    /// sound speed of the materials in use.
    pub fn plan_substeps(&self, frame_dt: f32) -> (u32, f32) {
        let c = &self.cfg;
        let speeds = [
            c.water.sound_speed(),
            c.viscous.sound_speed(),
            c.sand.sound_speed(),
        ];
        let nus = [c.water.viscosity, c.viscous.viscosity, 0.0];
        let mut sound = 0.0f32;
        let mut nu = 0.0f32;
        for m in 0..3 {
            if self.present[m] {
                sound = sound.max(speeds[m]);
                nu = nu.max(nus[m]);
            }
        }
        let emit = self
            .emitters
            .iter()
            .map(|e| e.emitter.velocity.length())
            .fold(0.0f32, f32::max);
        let vmax = if self.vmax.is_finite() {
            self.vmax.min(SPEED_CAP)
        } else {
            SPEED_CAP
        };
        let v_est = vmax + c.gravity.length() * frame_dt + emit;
        let mut dt = c.max_dt.min(c.cfl * c.dx / (v_est + sound).max(1e-6));
        if nu > 0.0 {
            dt = dt.min(0.15 * c.dx * c.dx / nu);
        }
        let n = (frame_dt / dt).ceil().clamp(1.0, MAX_SUBSTEPS as f32) as u32;
        (n, frame_dt / n as f32)
    }

    /// Uniform parameters for substep length `dt` (identical for all substeps of a step,
    /// written once before encoding).
    pub fn params(&self, dt: f32) -> GpuParams {
        let c = &self.cfg;
        let (mu, lambda) = c.sand.lame();
        let (o, g) = (c.origin, c.gravity);
        GpuParams {
            origin_dx: [o.x, o.y, o.z, c.dx],
            dims: [c.dims[0], c.dims[1], c.dims[2], self.alive],
            gravity_dt: [g.x, g.y, g.z, dt],
            water: [c.water.bulk, c.water.viscosity, 0.0, 0.0],
            viscous: [c.viscous.bulk, c.viscous.viscosity, 0.0, 0.0],
            sand: [mu, lambda, c.sand.alpha(), 0.0],
            bounds: [
                c.wall_friction,
                f32::from(u8::from(c.wall_sticky)),
                c.dx / dt,
                self.n_colliders as f32,
            ],
            scale: [
                MASS_SCALE,
                MOMENTUM_SCALE,
                1.0 / MASS_SCALE,
                1.0 / MOMENTUM_SCALE,
            ],
        }
    }

    fn emit(&mut self, queue: &wgpu::Queue, frame_dt: f32) {
        for i in 0..self.emitters.len() {
            let seed = 0x9E37_79B9u32 ^ (i as u32).wrapping_mul(0x85EB_CA6B);
            let Some(state) = self.emitters.get_mut(i) else {
                continue;
            };
            let pts = nozzle_particles(&self.cfg, state, frame_dt, seed);
            let (v, m) = (state.emitter.velocity, state.emitter.material);
            self.append(queue, &pts, v, m);
        }
    }

    /// Advances by `frame_dt`: emits, then encodes all substeps
    /// (clear -> P2G -> grid update -> G2P each) into one compute pass of one encoder,
    /// submits and blocks on a 32-byte stats readback.
    pub fn step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame_dt: f32,
    ) -> Result<FluidStats> {
        if !(frame_dt.is_finite() && frame_dt > 0.0) {
            bail!("frame_dt must be positive");
        }
        let t0 = Instant::now();
        self.emit(queue, frame_dt);
        let (n, dt) = self.plan_substeps(frame_dt);
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params(dt)));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_step"),
        });
        enc.clear_buffer(&self.stats_buf, 0, None);
        let ran = self.alive > 0;
        if ran {
            let timestamp_writes = self
                .timer
                .as_ref()
                .map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: &t.set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mpm_substeps"),
                timestamp_writes,
            });
            pass.set_bind_group(0, &self.bind, &[]);
            let cells = self.cfg.cell_count() as u32;
            let plan = [
                (&self.pipes.clear, groups(cells * 4, CLEAR_WG)),
                (&self.pipes.p2g, groups(self.alive, PARTICLE_WG)),
                (&self.pipes.grid, groups(cells, CELL_WG)),
                (&self.pipes.g2p, groups(self.alive, PARTICLE_WG)),
            ];
            // WebGPU synchronises storage writes between dispatches of a pass.
            for _ in 0..n {
                for (pipe, (gx, gy)) in &plan {
                    pass.set_pipeline(pipe);
                    pass.dispatch_workgroups(*gx, *gy, 1);
                }
            }
        }
        if let (true, Some(t)) = (ran, self.timer.as_ref()) {
            enc.resolve_query_set(&t.set, 0..2, &t.resolve, 0);
            enc.copy_buffer_to_buffer(&t.resolve, 0, &self.readback, 16, 16);
        }
        enc.copy_buffer_to_buffer(&self.stats_buf, 0, &self.readback, 0, 16);
        queue.submit([enc.finish()]);
        let bytes = map_read(device, &self.readback)?;
        if bytes.len() < 32 {
            bail!("fluid stats readback too short");
        }
        let words: [u32; 4] = bytemuck::pod_read_unaligned(&bytes[0..16]);
        let ticks: [u64; 2] = bytemuck::pod_read_unaligned(&bytes[16..32]);
        let max_speed = f32::from_bits(words[0]);
        let gpu_ms = match (ran, &self.timer) {
            (true, Some(_)) => {
                let period = queue.get_timestamp_period() as f64;
                Some(ticks[1].saturating_sub(ticks[0]) as f64 * period * 1e-6)
            }
            _ => None,
        };
        self.vmax = max_speed;
        self.time += frame_dt as f64;
        self.last = FluidStats {
            alive: self.alive,
            substeps: n,
            dt,
            max_speed,
            gpu_ms,
            wall_ms: t0.elapsed().as_secs_f64() * 1e3,
        };
        Ok(self.last)
    }
}
