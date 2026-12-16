//! Buffer creation and the trace bind group (kept out of tracer.rs for size).

use solis_core::envmap::EnvMap;

/// Per-pixel rgb sum + sample count.
pub fn create_accum(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Buffer {
    pixel_buffer(device, "accum", width, height, 1)
}

/// Denoiser guides: 3 vec4 per pixel (albedo sum + n, normal sum, luminance moments).
pub fn create_gbuf(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Buffer {
    pixel_buffer(device, "gbuf", width, height, 3)
}

/// Storage buffer of `vec4_per_pixel` vec4<f32> per pixel.
pub fn pixel_buffer(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    vec4_per_pixel: u64,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: u64::from(width) * u64::from(height) * 16 * vec4_per_pixel,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// GPU layout of an HDRI: pixels RGBA | marginal CDF | conditional CDFs (all f32).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EnvLayout {
    pub width: u32,
    pub height: u32,
    pub marg_off: u32,
    pub cond_off: u32,
    /// False for a black map: NEE then never samples it.
    pub sampleable: bool,
}

/// Packs an HDRI for `env.wgsl`; `None` gives a one-float dummy (bindings cannot be empty).
pub fn pack_env(env: Option<&EnvMap>) -> (Vec<f32>, EnvLayout) {
    let Some(env) = env else {
        return (vec![0.0], EnvLayout::default());
    };
    let dist = env.distribution();
    let mut data =
        Vec::with_capacity(env.pixels.len() * 4 + dist.marginal.len() + dist.conditional.len());
    for p in &env.pixels {
        data.extend_from_slice(&[p[0], p[1], p[2], 0.0]);
    }
    let marg_off = data.len() as u32;
    data.extend_from_slice(&dist.marginal);
    let cond_off = data.len() as u32;
    data.extend_from_slice(&dist.conditional);
    let layout = EnvLayout {
        width: env.width,
        height: env.height,
        marg_off,
        cond_off,
        sampleable: dist.total_weight > 0.0,
    };
    (data, layout)
}

/// All buffers bound by the trace kernel, in binding order 0..=13.
pub struct TraceBindings<'a> {
    pub params: &'a wgpu::Buffer,
    /// triangles, nodes, materials, lights, attrs, tex_infos, texels, tables
    pub scene: &'a [wgpu::Buffer; 8],
    pub accum: &'a wgpu::Buffer,
    pub counter: &'a wgpu::Buffer,
    pub env: &'a wgpu::Buffer,
    pub gbuf: &'a wgpu::Buffer,
    pub extra_lights: &'a wgpu::Buffer,
}

pub fn make_bind_group(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    b: &TraceBindings,
) -> wgpu::BindGroup {
    let layout = pipeline.get_bind_group_layout(0);
    let [tris, nodes, mats, lights, attrs, infos, texels, tables] = b.scene;
    let buffers = [
        b.params,
        tris,
        nodes,
        mats,
        lights,
        b.accum,
        b.counter,
        attrs,
        infos,
        texels,
        tables,
        b.env,
        b.gbuf,
        b.extra_lights,
    ];
    let entries: Vec<wgpu::BindGroupEntry> = buffers
        .iter()
        .enumerate()
        .map(|(i, buf)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buf.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("trace"),
        layout: &layout,
        entries: &entries,
    })
}
