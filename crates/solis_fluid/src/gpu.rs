//! GPU data layouts, compute pipelines and readback helpers.

use anyhow::{anyhow, Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::config::{Collider, ColliderShape, Material};

/// `mpm.wgsl` (layout, clear, P2G, grid update) followed by `g2p.wgsl` (SVD, models, G2P).
pub const SHADER: &str = concat!(
    include_str!("shaders/mpm.wgsl"),
    include_str!("shaders/g2p.wgsl")
);
pub const PARTICLE_WG: u32 = 64;
pub const CELL_WG: u32 = 64;
pub const CLEAR_WG: u32 = 256;

/// Per-particle state (144 B, binding 2). Positions live in a separate `vec4` buffer.
/// `v.w` = J, `c` = APIC affine matrix columns (`c[0][3]` = material id),
/// `f` = deformation gradient columns (sand), `tau_*` = specific Kirchhoff stress
/// computed at the end of G2P (diag xx yy zz, off-diag xy xz yz).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuParticle {
    pub v: [f32; 4],
    pub c: [[f32; 4]; 3],
    pub f: [[f32; 4]; 3],
    pub tau_d: [f32; 4],
    pub tau_o: [f32; 4],
}

impl GpuParticle {
    pub fn new(velocity: Vec3, material: Material) -> Self {
        Self {
            v: [velocity.x, velocity.y, velocity.z, 1.0],
            c: [[0.0, 0.0, 0.0, material.id()], [0.0; 4], [0.0; 4]],
            f: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            tau_d: [0.0; 4],
            tau_o: [0.0; 4],
        }
    }

    pub fn velocity(&self) -> Vec3 {
        Vec3::new(self.v[0], self.v[1], self.v[2])
    }

    pub fn material_id(&self) -> f32 {
        self.c[0][3]
    }
}

/// Uniform parameters shared by every substep of one `step` call (128 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuParams {
    /// xyz grid origin, w dx.
    pub origin_dx: [f32; 4],
    /// Grid nodes per axis, w alive particle count.
    pub dims: [u32; 4],
    /// xyz gravity, w substep dt.
    pub gravity_dt: [f32; 4],
    /// Water: bulk, viscosity.
    pub water: [f32; 4],
    /// Viscous fluid: bulk, viscosity.
    pub viscous: [f32; 4],
    /// Sand: mu, lambda, Drucker-Prager alpha.
    pub sand: [f32; 4],
    /// Wall friction, wall sticky (0/1), speed clamp (dx/dt), collider count.
    pub bounds: [f32; 4],
    /// Mass scale, momentum scale and their inverses.
    pub scale: [f32; 4],
}

/// SDF collider (48 B): kind = (type 0 plane / 1 sphere / 2 box, friction, sticky).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuCollider {
    pub kind: [f32; 4],
    pub a: [f32; 4],
    pub b: [f32; 4],
}

impl GpuCollider {
    pub fn from_collider(c: &Collider) -> Self {
        let mut kind = [0.0, c.friction.max(0.0), f32::from(u8::from(c.sticky)), 0.0];
        let (a, b) = match c.shape {
            ColliderShape::Plane { normal, offset } => {
                let n = normal.try_normalize().unwrap_or(Vec3::Y);
                ([n.x, n.y, n.z, offset], [0.0; 4])
            }
            ColliderShape::Sphere { center, radius } => {
                kind[0] = 1.0;
                ([center.x, center.y, center.z, radius], [0.0; 4])
            }
            ColliderShape::Box {
                center,
                half_extents: h,
            } => {
                kind[0] = 2.0;
                ([center.x, center.y, center.z, 0.0], [h.x, h.y, h.z, 0.0])
            }
        };
        Self { kind, a, b }
    }
}

pub struct Pipelines {
    pub layout: wgpu::BindGroupLayout,
    pub clear: wgpu::ComputePipeline,
    pub p2g: wgpu::ComputePipeline,
    pub grid: wgpu::ComputePipeline,
    pub g2p: wgpu::ComputePipeline,
}

fn entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Bindings: 0 params (uniform), 1 positions, 2 particles, 3 fixed-point grid
/// (`atomic<i32>` x4 per node), 4 grid velocity+mass, 5 colliders (read), 6 stats.
pub fn create_pipelines(d: &wgpu::Device) -> Pipelines {
    let rw = wgpu::BufferBindingType::Storage { read_only: false };
    let ro = wgpu::BufferBindingType::Storage { read_only: true };
    let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mpm"),
        entries: &[
            entry(0, wgpu::BufferBindingType::Uniform),
            entry(1, rw),
            entry(2, rw),
            entry(3, rw),
            entry(4, rw),
            entry(5, ro),
            entry(6, rw),
        ],
    });
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mpm.wgsl"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("mpm"),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let make = |name: &str| {
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(&pl),
            module: &module,
            entry_point: Some(name),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    Pipelines {
        clear: make("clear_grid"),
        p2g: make("p2g"),
        grid: make("grid_update"),
        g2p: make("g2p"),
        layout,
    }
}

/// Workgroup counts for `n` items; spills into y beyond 65535 groups (shader flattens).
pub fn groups(n: u32, wg: u32) -> (u32, u32) {
    let g = n.div_ceil(wg);
    if g <= 65_535 {
        (g, 1)
    } else {
        (65_535, g.div_ceil(65_535))
    }
}

pub struct Timer {
    pub set: wgpu::QuerySet,
    pub resolve: wgpu::Buffer,
}

/// Timestamp queries around the step's compute pass, when the device has them.
pub fn create_timer(d: &wgpu::Device) -> Option<Timer> {
    if !d.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        return None;
    }
    Some(Timer {
        set: d.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("mpm_ts"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        }),
        resolve: d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mpm_ts_resolve"),
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }),
    })
}

/// Maps a MAP_READ buffer (blocking poll) and returns its bytes.
pub fn map_read(device: &wgpu::Device, buf: &wgpu::Buffer) -> Result<Vec<u8>> {
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .context("buffer map callback dropped")?
        .map_err(|e| anyhow!("buffer map failed: {e}"))?;
    let data = slice.get_mapped_range().to_vec();
    buf.unmap();
    Ok(data)
}

/// Copies `size` bytes at `offset` of `src` into a staging buffer and reads them.
pub fn read_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    offset: u64,
    size: u64,
) -> Result<Vec<u8>> {
    if size == 0 {
        return Ok(Vec::new());
    }
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fluid_readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("fluid_readback"),
    });
    enc.copy_buffer_to_buffer(src, offset, &staging, 0, size);
    queue.submit([enc.finish()]);
    map_read(device, &staging)
}
