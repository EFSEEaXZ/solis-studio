//! Cached WGSL compute pipelines for GPU baking, edge dilation and Smart PBR synthesis.
//!
//! Compiling WGSL modules once per [`GpuContext`] avoids ~100–200 ms shader compilation stalls
//! during repeated bakes and interactive 3D mask painting strokes.

use anyhow::Result;
use solis_gpu::GpuContext;

use crate::bake::{BAKE_SHADER, DILATE_SHADER};
use crate::smart_tex::SMART_TEX_SHADER;

pub struct GpuBakePipelines {
    pub bake: wgpu::ComputePipeline,
    pub dilate: wgpu::ComputePipeline,
    pub smart_tex: wgpu::ComputePipeline,
}

impl GpuBakePipelines {
    pub fn new(ctx: &GpuContext) -> Result<Self> {
        let dev = &ctx.device;
        let compile = |label: &str, wgsl: &str| {
            ctx.validated(label, || {
                let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                });
                dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
        };
        Ok(Self {
            bake: compile("solis_bake", BAKE_SHADER)?,
            dilate: compile("solis_dilate", DILATE_SHADER)?,
            smart_tex: compile("solis_smart_tex", SMART_TEX_SHADER)?,
        })
    }
}
