//! Host-side simulator: GPU buffers, particle sources, colliders and readbacks.

use anyhow::{bail, Result};
use glam::Vec3;

use crate::config::{Block, Collider, Emitter, FluidConfig, Material, MAX_COLLIDERS};
use crate::emit::{fill_block, EmitterState};
use crate::gpu::{
    create_pipelines, create_timer, read_buffer, GpuCollider, GpuParticle, Pipelines, Timer,
};
use crate::step::FluidStats;

const POS_STRIDE: u64 = 16;
const PART_STRIDE: u64 = std::mem::size_of::<GpuParticle>() as u64;

fn bytemuck_collect<T: bytemuck::Pod>(bytes: &[u8]) -> Vec<T> {
    bytes
        .chunks_exact(std::mem::size_of::<T>())
        .map(bytemuck::pod_read_unaligned)
        .collect()
}

/// GPU MLS-MPM simulator. See the crate docs for the pass structure.
pub struct FluidSim {
    pub(crate) cfg: FluidConfig,
    pub(crate) pipes: Pipelines,
    pub(crate) bind: wgpu::BindGroup,
    pub(crate) params_buf: wgpu::Buffer,
    pub(crate) pos: wgpu::Buffer,
    pub(crate) state: wgpu::Buffer,
    pub(crate) grid: wgpu::Buffer,
    pub(crate) colliders_buf: wgpu::Buffer,
    pub(crate) stats_buf: wgpu::Buffer,
    pub(crate) readback: wgpu::Buffer,
    pub(crate) timer: Option<Timer>,
    pub(crate) alive: u32,
    pub(crate) blocks: Vec<Block>,
    pub(crate) emitters: Vec<EmitterState>,
    pub(crate) n_colliders: u32,
    /// Materials present (sets the sound speed used by the CFL condition).
    pub(crate) present: [bool; 3],
    /// Max particle speed reported by the last step.
    pub(crate) vmax: f32,
    pub(crate) time: f64,
    pub(crate) last: FluidStats,
}

fn buffer(d: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    d.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

fn whole(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: b.as_entire_binding(),
    }
}

impl FluidSim {
    pub fn new(device: &wgpu::Device, cfg: FluidConfig) -> Result<Self> {
        cfg.validate()?;
        let cells = cfg.cell_count();
        let max = device.limits().max_storage_buffer_binding_size as u64;
        let grid_bytes = cells * 16;
        let state_bytes = cfg.capacity as u64 * PART_STRIDE;
        if grid_bytes > max || state_bytes > max {
            bail!("fluid buffers exceed max_storage_buffer_binding_size ({max} B)");
        }
        use wgpu::BufferUsages as U;
        let st = U::STORAGE | U::COPY_DST | U::COPY_SRC;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipes = create_pipelines(device);
        let params_buf = buffer(device, "mpm_params", 128, U::UNIFORM | U::COPY_DST);
        let pos_bytes = cfg.capacity as u64 * POS_STRIDE;
        let pos = buffer(device, "mpm_positions", pos_bytes, st | U::VERTEX);
        let state = buffer(device, "mpm_particles", state_bytes, st);
        let grid = buffer(device, "mpm_grid_fixed", grid_bytes, st);
        let gridv = buffer(device, "mpm_grid_v", grid_bytes, st);
        let col_bytes = (MAX_COLLIDERS * std::mem::size_of::<GpuCollider>()) as u64;
        let colliders_buf = buffer(device, "mpm_colliders", col_bytes, st);
        let stats_buf = buffer(device, "mpm_stats", 16, st);
        let readback = buffer(device, "mpm_stats_read", 32, U::MAP_READ | U::COPY_DST);
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mpm"),
            layout: &pipes.layout,
            entries: &[
                whole(0, &params_buf),
                whole(1, &pos),
                whole(2, &state),
                whole(3, &grid),
                whole(4, &gridv),
                whole(5, &colliders_buf),
                whole(6, &stats_buf),
            ],
        });
        let timer = create_timer(device);
        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            bail!("fluid GPU setup failed: {err}");
        }
        Ok(Self {
            cfg,
            pipes,
            bind,
            params_buf,
            pos,
            state,
            grid,
            colliders_buf,
            stats_buf,
            readback,
            timer,
            alive: 0,
            blocks: Vec::new(),
            emitters: Vec::new(),
            n_colliders: 0,
            present: [false; 3],
            vmax: 0.0,
            time: 0.0,
            last: FluidStats::default(),
        })
    }

    pub fn config(&self) -> &FluidConfig {
        &self.cfg
    }

    /// Live particles; entries `0..alive` of the particle buffers are valid.
    pub fn alive(&self) -> u32 {
        self.alive
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    pub fn has_timestamps(&self) -> bool {
        self.timer.is_some()
    }

    pub fn last_stats(&self) -> FluidStats {
        self.last
    }

    /// `array<vec4<f32>>` (xyz position, w material id), usable as STORAGE or VERTEX.
    pub fn positions_buffer(&self) -> &wgpu::Buffer {
        &self.pos
    }

    /// `array<GpuParticle>` (144 B stride).
    pub fn particle_buffer(&self) -> &wgpu::Buffer {
        &self.state
    }

    /// Fills `block` (kept for [`FluidSim::reset`]); returns the particles added.
    pub fn add_block(&mut self, queue: &wgpu::Queue, block: Block) -> u32 {
        let n = self.spawn_block(queue, &block, self.blocks.len() as u32);
        self.blocks.push(block);
        n
    }

    fn spawn_block(&mut self, queue: &wgpu::Queue, block: &Block, seed: u32) -> u32 {
        let pts = fill_block(&self.cfg, block, seed.wrapping_mul(7919).wrapping_add(1));
        self.append(queue, &pts, block.velocity, block.material)
    }

    /// Appends particles up to capacity (uploads at the alive offset).
    pub(crate) fn append(
        &mut self,
        queue: &wgpu::Queue,
        pts: &[Vec3],
        velocity: Vec3,
        material: Material,
    ) -> u32 {
        let room = (self.cfg.capacity - self.alive) as usize;
        let n = pts.len().min(room);
        if n == 0 {
            return 0;
        }
        let pos: Vec<[f32; 4]> = pts[..n]
            .iter()
            .map(|p| [p.x, p.y, p.z, material.id()])
            .collect();
        let parts = vec![GpuParticle::new(velocity, material); n];
        let at = self.alive as u64;
        queue.write_buffer(&self.pos, at * POS_STRIDE, bytemuck::cast_slice(&pos));
        queue.write_buffer(&self.state, at * PART_STRIDE, bytemuck::cast_slice(&parts));
        self.alive += n as u32;
        self.present[material.index()] = true;
        n as u32
    }

    /// Adds a continuous nozzle; returns its index.
    pub fn add_emitter(&mut self, emitter: Emitter) -> usize {
        self.present[emitter.material.index()] = true;
        self.emitters.push(EmitterState::new(emitter));
        self.emitters.len() - 1
    }

    /// Removes all emitters (particles already emitted stay).
    pub fn clear_emitters(&mut self) {
        self.emitters.clear();
    }

    /// Replaces the static collider list (at most [`MAX_COLLIDERS`]).
    pub fn set_colliders(&mut self, queue: &wgpu::Queue, colliders: &[Collider]) -> Result<()> {
        if colliders.len() > MAX_COLLIDERS {
            bail!("at most {MAX_COLLIDERS} fluid colliders");
        }
        let data: Vec<GpuCollider> = colliders.iter().map(GpuCollider::from_collider).collect();
        if !data.is_empty() {
            queue.write_buffer(&self.colliders_buf, 0, bytemuck::cast_slice(&data));
        }
        self.n_colliders = data.len() as u32;
        Ok(())
    }

    /// Removes all particles, rewinds emitters and refills the blocks.
    pub fn reset(&mut self, queue: &wgpu::Queue) {
        self.alive = 0;
        self.time = 0.0;
        self.vmax = 0.0;
        self.present = [false; 3];
        self.last = FluidStats::default();
        for e in &mut self.emitters {
            e.reset();
            self.present[e.emitter.material.index()] = true;
        }
        let blocks = std::mem::take(&mut self.blocks);
        for (i, b) in blocks.iter().enumerate() {
            self.spawn_block(queue, b, i as u32);
        }
        self.blocks = blocks;
    }

    /// Positions (xyz, material id) of the live particles.
    pub fn readback_positions(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<[f32; 4]>> {
        let bytes = read_buffer(device, queue, &self.pos, 0, self.alive as u64 * POS_STRIDE)?;
        Ok(bytemuck_collect(&bytes))
    }

    pub fn readback_particles(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<GpuParticle>> {
        let size = self.alive as u64 * PART_STRIDE;
        let bytes = read_buffer(device, queue, &self.state, 0, size)?;
        Ok(bytemuck_collect(&bytes))
    }

    /// Fixed-point grid of the last P2G: `[mom x, mom y, mom z, mass]` per node.
    pub fn readback_grid(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<[i32; 4]>> {
        let bytes = read_buffer(device, queue, &self.grid, 0, self.cfg.cell_count() * 16)?;
        Ok(bytemuck_collect(&bytes))
    }
}
