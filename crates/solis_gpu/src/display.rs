//! Fullscreen pass that tonemaps the accumulation buffer into the swapchain.

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use solis_core::tonemap::ToneMap;

use crate::context::GpuContext;

const SHADER: &str = include_str!("shaders/blit.wgsl");

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DisplayParams {
    pub width: u32,
    pub height: u32,
    pub exposure: f32,
    pub mode: u32,
    pub encode_srgb: u32,
    pub pad: [u32; 3],
}

const _: () = assert!(std::mem::size_of::<DisplayParams>() == 32);

pub struct Display {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    params: DisplayParams,
}

fn bind(
    ctx: &GpuContext,
    pipeline: &wgpu::RenderPipeline,
    uniform: &wgpu::Buffer,
    accum: &wgpu::Buffer,
) -> Result<wgpu::BindGroup> {
    ctx.validated("display bind group", || {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("display"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: accum.as_entire_binding(),
                },
            ],
        })
    })
}

impl Display {
    /// `encode_srgb`: apply the sRGB OETF in the shader (for non-sRGB swapchain formats).
    pub fn new(
        ctx: &GpuContext,
        format: wgpu::TextureFormat,
        accum: &wgpu::Buffer,
        size: (u32, u32),
        encode_srgb: bool,
    ) -> Result<Self> {
        let device = &ctx.device;
        let pipeline = ctx.validated("display pipeline", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("blit.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER.into()),
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("blit"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        })?;
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("display_params"),
            size: std::mem::size_of::<DisplayParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = bind(ctx, &pipeline, &uniform, accum)?;
        let params = DisplayParams {
            width: size.0,
            height: size.1,
            exposure: 0.0,
            mode: ToneMap::Aces.gpu_id(),
            encode_srgb: u32::from(encode_srgb),
            pad: [0; 3],
        };
        Ok(Self {
            pipeline,
            uniform,
            bind_group,
            params,
        })
    }

    pub fn rebind(
        &mut self,
        ctx: &GpuContext,
        accum: &wgpu::Buffer,
        size: (u32, u32),
    ) -> Result<()> {
        self.bind_group = bind(ctx, &self.pipeline, &self.uniform, accum)?;
        self.params.width = size.0;
        self.params.height = size.1;
        Ok(())
    }

    pub fn set_tonemap(&mut self, exposure: f32, mode: ToneMap) {
        self.params.exposure = exposure;
        self.params.mode = mode.gpu_id();
    }

    pub fn draw(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
    ) {
        ctx.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.params));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        // The image covers the top-left width x height region (the viewport); the rest
        // of the frame is left to the UI.
        pass.set_viewport(
            0.0,
            0.0,
            self.params.width as f32,
            self.params.height as f32,
            0.0,
            1.0,
        );
        pass.draw(0..3, 0..1);
    }
}
