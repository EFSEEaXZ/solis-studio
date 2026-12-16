//! Fullscreen display pass that runs half-resolution 2-pass separable Gaussian HDR Bloom,
//! Color Grading, Tonemapping, and Vignette, plus an exact CPU mirror (`tonemap_rgba8_post`).

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use solis_core::glam::Vec3;
use solis_core::tonemap::{aces_fitted, agx, srgb_oetf, to_u8, ToneMap};

use crate::buffers::pixel_buffer;
use crate::context::GpuContext;

const SHADER: &str = include_str!("shaders/blit.wgsl");
pub const BLOOM_SHADER: &str = include_str!("shaders/bloom.wgsl");

/// Real-time GPU & PNG-export post-processing parameters.
/// Default values are a strict identity transform (zero change to Cycles baseline).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PostProcess {
    /// Linear HDR bloom mix strength (`0.0` = off).
    pub bloom_strength: f32,
    /// HDR luminance threshold above which highlights bloom.
    pub bloom_threshold: f32,
    /// Halo spread radius multiplier (`0.25..=3.0`).
    pub bloom_radius: f32,
    /// Smooth optical corner darkening (`0.0..=1.0`).
    pub vignette: f32,
    /// Film contrast around 18% mid-gray (`1.0` = neutral).
    pub contrast: f32,
    /// Color saturation (`1.0` = neutral, `0.0` = monochrome).
    pub saturation: f32,
    /// White-balance temperature (`-1.0` cool .. `+1.0` warm).
    pub temperature: f32,
    /// White-balance tint (`-1.0` green .. `+1.0` magenta).
    pub tint: f32,
}

impl Default for PostProcess {
    fn default() -> Self {
        Self {
            bloom_strength: 0.0,
            bloom_threshold: 1.0,
            bloom_radius: 1.0,
            vignette: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            temperature: 0.0,
            tint: 0.0,
        }
    }
}

impl PostProcess {
    pub fn is_identity(self) -> bool {
        self.bloom_strength <= 1e-4
            && self.vignette <= 1e-4
            && (self.contrast - 1.0).abs() <= 1e-4
            && (self.saturation - 1.0).abs() <= 1e-4
            && self.temperature.abs() <= 1e-4
            && self.tint.abs() <= 1e-4
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DisplayParams {
    pub width: u32,
    pub height: u32,
    pub exposure: f32,
    pub mode: u32,
    pub encode_srgb: u32,
    pub bloom_strength: f32,
    pub bloom_threshold: f32,
    pub bloom_radius: f32,
    pub vignette: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub temperature: f32,
    pub tint: f32,
    pub bloom_w: u32,
    pub bloom_h: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BloomParams {
    width: u32,
    height: u32,
    bw: u32,
    bh: u32,
    exposure: f32,
    threshold: f32,
    radius: f32,
    pad: u32,
}

const _: () = assert!(std::mem::size_of::<DisplayParams>() == 64);
const _: () = assert!(std::mem::size_of::<BloomParams>() == 32);

pub struct Display {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    bloom_h_pipe: wgpu::ComputePipeline,
    bloom_v_pipe: wgpu::ComputePipeline,
    bloom_uniform: wgpu::Buffer,
    bloom_tmp: wgpu::Buffer,
    bloom_out: wgpu::Buffer,
    bloom_h_bg: wgpu::BindGroup,
    bloom_v_bg: wgpu::BindGroup,
    params: DisplayParams,
}

fn half_size(size: (u32, u32)) -> (u32, u32) {
    ((size.0 / 2).max(1), (size.1 / 2).max(1))
}

fn bind_display(
    ctx: &GpuContext,
    pipeline: &wgpu::RenderPipeline,
    uniform: &wgpu::Buffer,
    accum: &wgpu::Buffer,
    bloom_out: &wgpu::Buffer,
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
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bloom_out.as_entire_binding(),
                },
            ],
        })
    })
}

fn bind_bloom(
    ctx: &GpuContext,
    pipeline: &wgpu::ComputePipeline,
    uniform: &wgpu::Buffer,
    src: &wgpu::Buffer,
    dst: &wgpu::Buffer,
) -> Result<wgpu::BindGroup> {
    ctx.validated("bloom bind group", || {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst.as_entire_binding(),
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
        let (bloom_h_pipe, bloom_v_pipe) = ctx.validated("bloom pipelines", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("bloom.wgsl"),
                source: wgpu::ShaderSource::Wgsl(BLOOM_SHADER.into()),
            });
            let hp = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("bloom_horiz"),
                layout: None,
                module: &module,
                entry_point: Some("bloom_horiz"),
                compilation_options: Default::default(),
                cache: None,
            });
            let vp = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("bloom_vert"),
                layout: None,
                module: &module,
                entry_point: Some("bloom_vert"),
                compilation_options: Default::default(),
                cache: None,
            });
            (hp, vp)
        })?;
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("display_params"),
            size: std::mem::size_of::<DisplayParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bloom_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom_params"),
            size: std::mem::size_of::<BloomParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (bw, bh) = half_size(size);
        let bloom_tmp = pixel_buffer(device, "bloom_tmp", bw, bh, 1);
        let bloom_out = pixel_buffer(device, "bloom_out", bw, bh, 1);
        let bloom_h_bg = bind_bloom(ctx, &bloom_h_pipe, &bloom_uniform, accum, &bloom_tmp)?;
        let bloom_v_bg = bind_bloom(ctx, &bloom_v_pipe, &bloom_uniform, &bloom_tmp, &bloom_out)?;
        let bind_group = bind_display(ctx, &pipeline, &uniform, accum, &bloom_out)?;
        let post = PostProcess::default();
        let params = DisplayParams {
            width: size.0,
            height: size.1,
            exposure: 0.0,
            mode: ToneMap::Aces.gpu_id(),
            encode_srgb: u32::from(encode_srgb),
            bloom_strength: post.bloom_strength,
            bloom_threshold: post.bloom_threshold,
            bloom_radius: post.bloom_radius,
            vignette: post.vignette,
            contrast: post.contrast,
            saturation: post.saturation,
            temperature: post.temperature,
            tint: post.tint,
            bloom_w: bw,
            bloom_h: bh,
            pad0: 0,
        };
        Ok(Self {
            pipeline,
            uniform,
            bind_group,
            bloom_h_pipe,
            bloom_v_pipe,
            bloom_uniform,
            bloom_tmp,
            bloom_out,
            bloom_h_bg,
            bloom_v_bg,
            params,
        })
    }

    pub fn rebind(
        &mut self,
        ctx: &GpuContext,
        accum: &wgpu::Buffer,
        size: (u32, u32),
    ) -> Result<()> {
        let (bw, bh) = half_size(size);
        if bw != self.params.bloom_w || bh != self.params.bloom_h {
            self.bloom_tmp = pixel_buffer(&ctx.device, "bloom_tmp", bw, bh, 1);
            self.bloom_out = pixel_buffer(&ctx.device, "bloom_out", bw, bh, 1);
            self.params.bloom_w = bw;
            self.params.bloom_h = bh;
        }
        self.bloom_h_bg = bind_bloom(
            ctx,
            &self.bloom_h_pipe,
            &self.bloom_uniform,
            accum,
            &self.bloom_tmp,
        )?;
        self.bloom_v_bg = bind_bloom(
            ctx,
            &self.bloom_v_pipe,
            &self.bloom_uniform,
            &self.bloom_tmp,
            &self.bloom_out,
        )?;
        self.bind_group = bind_display(ctx, &self.pipeline, &self.uniform, accum, &self.bloom_out)?;
        self.params.width = size.0;
        self.params.height = size.1;
        Ok(())
    }

    pub fn set_tonemap(&mut self, exposure: f32, mode: ToneMap) {
        self.params.exposure = exposure;
        self.params.mode = mode.gpu_id();
    }

    pub fn set_post(&mut self, post: PostProcess) {
        self.params.bloom_strength = post.bloom_strength.clamp(0.0, 2.5);
        self.params.bloom_threshold = post.bloom_threshold.clamp(0.05, 10.0);
        self.params.bloom_radius = post.bloom_radius.clamp(0.1, 4.0);
        self.params.vignette = post.vignette.clamp(0.0, 1.5);
        self.params.contrast = post.contrast.clamp(0.3, 2.5);
        self.params.saturation = post.saturation.clamp(0.0, 2.5);
        self.params.temperature = post.temperature.clamp(-1.0, 1.0);
        self.params.tint = post.tint.clamp(-1.0, 1.0);
    }

    pub fn draw(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
    ) {
        if self.params.bloom_strength > 1e-4 {
            let bp = BloomParams {
                width: self.params.width,
                height: self.params.height,
                bw: self.params.bloom_w,
                bh: self.params.bloom_h,
                exposure: self.params.exposure,
                threshold: self.params.bloom_threshold,
                radius: self.params.bloom_radius,
                pad: 0,
            };
            ctx.queue
                .write_buffer(&self.bloom_uniform, 0, bytemuck::bytes_of(&bp));
            let gx = self.params.bloom_w.div_ceil(8);
            let gy = self.params.bloom_h.div_ceil(8);
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bloom_horiz"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.bloom_h_pipe);
                cpass.set_bind_group(0, &self.bloom_h_bg, &[]);
                cpass.dispatch_workgroups(gx, gy, 1);
            }
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bloom_vert"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.bloom_v_pipe);
                cpass.set_bind_group(0, &self.bloom_v_bg, &[]);
                cpass.dispatch_workgroups(gx, gy, 1);
            }
        }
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

fn bright_pass(c: Vec3, thr: f32) -> Vec3 {
    let l = c.max_element();
    let knee = (thr * 0.5).max(0.05);
    let soft = (l - thr + knee).clamp(0.0, 2.0 * knee);
    let contrib = (l - thr).max((soft * soft) / (4.0 * knee + 1e-5));
    c * (contrib / l.max(1e-5))
}

/// CPU exact mirror of `bloom.wgsl` + `blit.wgsl`: half-res 2-pass separable Gaussian bloom,
/// color grading, tonemapping, and optical vignette -> sRGB `RGBA8`.
pub fn tonemap_rgba8_post(
    accum: &[[f32; 4]],
    width: u32,
    height: u32,
    exposure: f32,
    mode: ToneMap,
    post: PostProcess,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let gain = exposure.exp2();
    let mut hdr = Vec::with_capacity(w * h);
    for a in accum.iter().take(w * h) {
        let inv = 1.0 / a[3].max(1.0);
        hdr.push(
            Vec3::new(a[0] * inv * gain, a[1] * inv * gain, a[2] * inv * gain).max(Vec3::ZERO),
        );
    }

    let do_bloom = post.bloom_strength > 1e-4 && w > 0 && h > 0;
    let (bw_u, bh_u) = half_size((width, height));
    let (bw, bh) = (bw_u as usize, bh_u as usize);
    let bloom = if do_bloom {
        let thr = post.bloom_threshold.max(0.05);
        let sigma = (post.bloom_radius * 5.2).max(1.0);
        let inv2s2 = 0.5 / (sigma * sigma);
        let step = post.bloom_radius.max(0.5).round().max(1.0) as i32;
        let mut weights = [0.0f32; 33];
        let mut wsum = 0.0f32;
        for (i, k) in (-16i32..=16).enumerate() {
            let d = (k * step) as f32;
            let wt = (-d * d * inv2s2).exp();
            weights[i] = wt;
            wsum += wt;
        }
        for wt in &mut weights {
            *wt /= wsum.max(1e-6);
        }

        // 2x2 box-downsampled bright-pass
        let mut half = vec![Vec3::ZERO; bw * bh];
        for by in 0..bh {
            let fy0 = (by * 2).min(h - 1);
            let fy1 = (fy0 + 1).min(h - 1);
            for bx in 0..bw {
                let fx0 = (bx * 2).min(w - 1);
                let fx1 = (fx0 + 1).min(w - 1);
                let s = bright_pass(hdr[fy0 * w + fx0], thr)
                    + bright_pass(hdr[fy0 * w + fx1], thr)
                    + bright_pass(hdr[fy1 * w + fx0], thr)
                    + bright_pass(hdr[fy1 * w + fx1], thr);
                half[by * bw + bx] = s * 0.25;
            }
        }
        // Horizontal Gaussian
        let mut tmp = vec![Vec3::ZERO; bw * bh];
        for by in 0..bh {
            for bx in 0..bw {
                let mut sum = Vec3::ZERO;
                for (i, k) in (-16i32..=16).enumerate() {
                    let sx = (bx as i32 + k * step).clamp(0, bw as i32 - 1) as usize;
                    sum += half[by * bw + sx] * weights[i];
                }
                tmp[by * bw + bx] = sum;
            }
        }
        // Vertical Gaussian
        let mut out_b = vec![Vec3::ZERO; bw * bh];
        for by in 0..bh {
            for bx in 0..bw {
                let mut sum = Vec3::ZERO;
                for (i, k) in (-16i32..=16).enumerate() {
                    let sy = (by as i32 + k * step).clamp(0, bh as i32 - 1) as usize;
                    sum += tmp[sy * bw + bx] * weights[i];
                }
                out_b[by * bw + bx] = sum;
            }
        }
        out_b
    } else {
        Vec::new()
    };

    let wb = Vec3::new(
        1.0 + post.temperature * 0.22 + post.tint * 0.08,
        1.0 - post.tint * 0.14,
        1.0 - post.temperature * 0.22 + post.tint * 0.08,
    )
    .max(Vec3::splat(0.2));
    let do_wb = post.temperature.abs() > 1e-4 || post.tint.abs() > 1e-4;
    let do_con = (post.contrast - 1.0).abs() > 1e-4;
    let do_sat = (post.saturation - 1.0).abs() > 1e-4;
    let do_vig = post.vignette > 1e-4;

    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        let ny = (y as f32 + 0.5) / height.max(1) as f32 * 2.0 - 1.0;
        let byf = (y as f32 + 0.5) * 0.5 - 0.5;
        let y0 = (byf.floor() as i32).clamp(0, bh as i32 - 1) as usize;
        let y1 = (y0 + 1).min(bh - 1);
        let ty = (byf - byf.floor()).clamp(0.0, 1.0);
        for x in 0..w {
            let mut c = hdr[y * w + x];
            if do_bloom {
                let bxf = (x as f32 + 0.5) * 0.5 - 0.5;
                let x0 = (bxf.floor() as i32).clamp(0, bw as i32 - 1) as usize;
                let x1 = (x0 + 1).min(bw - 1);
                let tx = (bxf - bxf.floor()).clamp(0.0, 1.0);
                let c00 = bloom[y0 * bw + x0];
                let c10 = bloom[y0 * bw + x1];
                let c01 = bloom[y1 * bw + x0];
                let c11 = bloom[y1 * bw + x1];
                let b = c00.lerp(c10, tx).lerp(c01.lerp(c11, tx), ty);
                c += b * post.bloom_strength;
            }
            if do_wb {
                c = (c * wb).max(Vec3::ZERO);
            }
            if do_con {
                c = Vec3::new(
                    (c.x / 0.18).max(0.0).powf(post.contrast) * 0.18,
                    (c.y / 0.18).max(0.0).powf(post.contrast) * 0.18,
                    (c.z / 0.18).max(0.0).powf(post.contrast) * 0.18,
                );
            }
            if do_sat {
                let lum = c.dot(Vec3::new(0.2126, 0.7152, 0.0722));
                c = Vec3::splat(lum).lerp(c, post.saturation).max(Vec3::ZERO);
            }
            let mut m = match mode {
                ToneMap::Standard => c.clamp(Vec3::ZERO, Vec3::ONE),
                ToneMap::Aces => Vec3::from(aces_fitted(c.to_array())),
                ToneMap::Agx => Vec3::from(agx(c.to_array())),
            };
            if do_vig {
                let nx = (x as f32 + 0.5) / width.max(1) as f32 * 2.0 - 1.0;
                let r2 = (nx * nx + ny * ny) * 0.5;
                m *= (1.0 - post.vignette * r2).clamp(0.0, 1.0);
            }
            out.extend_from_slice(&[
                to_u8(srgb_oetf(m.x)),
                to_u8(srgb_oetf(m.y)),
                to_u8(srgb_oetf(m.z)),
                255,
            ]);
        }
    }
    out
}
