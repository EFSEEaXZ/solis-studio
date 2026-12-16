//! GPU edge-aware A-Trous denoiser for the interactive viewport (`shaders/denoise.wgsl`).
//! Guides: accumulated first-non-delta-hit albedo and world normal from the trace kernel.
//! Never used for Cycles comparison renders.

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::buffers::pixel_buffer;
use crate::context::GpuContext;
use crate::tracer::PathTracer;

pub const SHADER: &str = include_str!("shaders/denoise.wgsl");
const WORKGROUP: u32 = 8;
/// Upper bound for the iteration count (hole spacing 1, 2, 4, 8, 16).
pub const MAX_ITERATIONS: u32 = 5;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DnParams {
    width: u32,
    height: u32,
    step: u32,
    mode: u32,
    sigma_l: f32,
    sigma_n: f32,
    sigma_a: f32,
    pad: u32,
}

const _: () = assert!(std::mem::size_of::<DnParams>() == 32);

pub struct Denoiser {
    pipeline: wgpu::ComputePipeline,
    passes: Vec<wgpu::BindGroup>,
    ping: [wgpu::Buffer; 2],
    out: wgpu::Buffer,
    size: (u32, u32),
    iterations: u32,
}

impl Denoiser {
    pub fn new(ctx: &GpuContext, tracer: &PathTracer, iterations: u32) -> Result<Self> {
        let device = &ctx.device;
        let pipeline = ctx.validated("denoise pipeline", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("denoise.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("denoise"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        })?;
        let (w, h) = tracer.size();
        let mut dn = Self {
            pipeline,
            passes: Vec::new(),
            ping: [
                pixel_buffer(device, "denoise_a", w, h, 1),
                pixel_buffer(device, "denoise_b", w, h, 1),
            ],
            out: pixel_buffer(device, "denoise_out", w, h, 1),
            size: (w, h),
            iterations: iterations.clamp(1, MAX_ITERATIONS),
        };
        dn.rebuild(ctx, tracer)?;
        Ok(dn)
    }

    pub fn iterations(&self) -> u32 {
        self.iterations
    }

    /// Display buffer: denoised rgb, w = 1 (same layout as the accumulation buffer).
    pub fn output(&self) -> &wgpu::Buffer {
        &self.out
    }

    pub fn set_iterations(&mut self, ctx: &GpuContext, tracer: &PathTracer, n: u32) -> Result<()> {
        self.iterations = n.clamp(1, MAX_ITERATIONS);
        self.rebuild(ctx, tracer)
    }

    /// Call after the tracer was resized (its accum / guide buffers are new).
    pub fn resize(&mut self, ctx: &GpuContext, tracer: &PathTracer) -> Result<()> {
        let (w, h) = tracer.size();
        let device = &ctx.device;
        self.ping = [
            pixel_buffer(device, "denoise_a", w, h, 1),
            pixel_buffer(device, "denoise_b", w, h, 1),
        ];
        self.out = pixel_buffer(device, "denoise_out", w, h, 1);
        self.size = (w, h);
        self.rebuild(ctx, tracer)
    }

    /// One bind group (with its own uniform) per pass: prepare, N iterations, resolve.
    fn rebuild(&mut self, ctx: &GpuContext, tracer: &PathTracer) -> Result<()> {
        let device = &ctx.device;
        let base = DnParams {
            width: self.size.0,
            height: self.size.1,
            step: 1,
            mode: 0,
            sigma_l: 4.0,
            sigma_n: 128.0,
            sigma_a: 0.1,
            pad: 0,
        };
        let n = self.iterations as usize;
        let mut specs: Vec<(DnParams, usize, usize)> = Vec::with_capacity(n + 2);
        // (params, src index, dst index); index 2 = output buffer.
        specs.push((base, 1, 0));
        for k in 0..n {
            let p = DnParams {
                step: 1 << k,
                mode: 1,
                ..base
            };
            specs.push((p, k % 2, (k + 1) % 2));
        }
        specs.push((DnParams { mode: 2, ..base }, n % 2, 2));
        let layout = self.pipeline.get_bind_group_layout(0);
        let mut passes = Vec::with_capacity(specs.len());
        for (params, s, d) in specs {
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("denoise_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let src = &self.ping[s];
            let dst = if d == 2 { &self.out } else { &self.ping[d] };
            let buffers = [
                &uniform,
                tracer.accum_buffer(),
                tracer.gbuf_buffer(),
                src,
                dst,
            ];
            let entries: Vec<wgpu::BindGroupEntry> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            passes.push(ctx.validated("denoise bind group", || {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("denoise"),
                    layout: &layout,
                    entries: &entries,
                })
            })?);
        }
        self.passes = passes;
        Ok(())
    }

    /// Records all passes (separate compute passes give the needed write -> read barriers).
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        for bg in &self.passes {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("denoise"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(
                self.size.0.div_ceil(WORKGROUP),
                self.size.1.div_ceil(WORKGROUP),
                1,
            );
        }
    }
}
