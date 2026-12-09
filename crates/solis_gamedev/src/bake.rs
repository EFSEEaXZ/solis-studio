//! GPU baking orchestrator (`bake.wgsl` + `dilate.wgsl`) producing Tangent-Space
//! Normal, Ambient Occlusion and Curvature maps as `solis_core::scene::Texture`s.

use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use solis_core::scene::{Mesh, Texture};
use solis_gpu::GpuContext;
use wgpu::util::DeviceExt;

use crate::bake_raster::{pack_high_poly, rasterize_low_poly, BakeParams, DilateParams};

pub const BAKE_SHADER: &str = include_str!("shaders/bake.wgsl");
pub const DILATE_SHADER: &str = include_str!("shaders/dilate.wgsl");

const WORKGROUP: u32 = 8;

/// Settings for high-to-low GPU map baking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakeConfig {
    pub width: u32,
    pub height: u32,
    /// Outward ray-start offset along the low-poly normal (`None` = auto `0.03 * diag`).
    pub cage_offset: Option<f32>,
    /// Maximum inward ray distance (`None` = auto `0.04 * diag`).
    pub max_ray_dist: Option<f32>,
    /// Cosine-weighted hemisphere AO rays per sub-sample (default 64).
    pub ao_samples: u32,
    /// AO ray length (`None` = auto `0.25 * diag`).
    pub ao_radius: Option<f32>,
    /// Tangent-plane curvature probe radius (`None` = auto `0.012 * diag`).
    pub curvature_radius: Option<f32>,
    /// Curvature contrast multiplier (`None` = auto `0.03 * diag`).
    pub curvature_strength: Option<f32>,
    /// Sub-texel supersampling per axis (`1` = 1x, `2` = 2x2 = 4x AA).
    pub supersample: u32,
    /// Edge dilation passes applied after baking to eliminate mip/seam bleed.
    pub margin_px: u32,
    pub seed: u32,
}

impl Default for BakeConfig {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            cage_offset: None,
            max_ray_dist: None,
            ao_samples: 64,
            ao_radius: None,
            curvature_radius: None,
            curvature_strength: None,
            supersample: 2,
            margin_px: 4,
            seed: 0,
        }
    }
}

/// Metrics produced by [`bake_maps`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakeStats {
    pub width: u32,
    pub height: u32,
    pub covered_texels: usize,
    pub coverage: f32,
    pub high_tris: usize,
    pub low_tris: usize,
    pub cage_offset: f32,
    pub ao_samples: u32,
    pub dilation_passes: u32,
    pub elapsed_ms: f64,
}

/// Baked PBR maps ready for Solis Studio materials, PNG export or `.glb` embedding.
#[derive(Debug, Clone)]
pub struct BakedMaps {
    pub normal: Texture,
    pub ao: Texture,
    pub curvature: Texture,
    pub stats: BakeStats,
}

impl BakedMaps {
    /// Saves `normal.png`, `ao.png`, `curvature.png` and `baked_sheet.png` (side-by-side) into `dir`.
    pub fn save_pngs(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        for (name, tex) in [
            ("normal.png", &self.normal),
            ("ao.png", &self.ao),
            ("curvature.png", &self.curvature),
        ] {
            let p = dir.join(name);
            image::save_buffer(
                &p,
                &tex.rgba8,
                tex.width,
                tex.height,
                image::ExtendedColorType::Rgba8,
            )
            .with_context(|| format!("cannot write {}", p.display()))?;
        }
        let sheet = self.contact_sheet();
        let sp = dir.join("baked_sheet.png");
        image::save_buffer(
            &sp,
            &sheet.rgba8,
            sheet.width,
            sheet.height,
            image::ExtendedColorType::Rgba8,
        )
        .with_context(|| format!("cannot write {}", sp.display()))?;
        Ok(())
    }

    /// Composes Normal | AO | Curvature side by side into one inspection PNG texture.
    pub fn contact_sheet(&self) -> Texture {
        let (w, h) = (self.normal.width, self.normal.height);
        let total_w = w * 3;
        let mut rgba = vec![0u8; (total_w as usize) * (h as usize) * 4];
        for y in 0..h as usize {
            for (panel, tex) in [&self.normal, &self.ao, &self.curvature].iter().enumerate() {
                let src_off = y * (w as usize) * 4;
                let dst_off = (y * (total_w as usize) + panel * (w as usize)) * 4;
                let row_bytes = (w as usize) * 4;
                rgba[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&tex.rgba8[src_off..src_off + row_bytes]);
            }
        }
        Texture {
            name: "baked_sheet".to_owned(),
            width: total_w,
            height: h,
            srgb: false,
            rgba8: rgba,
        }
    }
}

fn storage_ro(device: &wgpu::Device, label: &str, data: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: data,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn storage_rw(device: &wgpu::Device, label: &str, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(4),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn read_u32_buf(ctx: &GpuContext, buf: &wgpu::Buffer, count: usize) -> Result<Vec<u32>> {
    let bytes = (count * 4) as u64;
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bake_readback"),
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buf, 0, &staging, 0, bytes);
    ctx.queue.submit([enc.finish()]);

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|_| anyhow!("GPU readback channel closed"))??;
    let data = slice.get_mapped_range();
    let words: Vec<u32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    staging.unmap();
    Ok(words)
}

fn unpack_opaque_rgba(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        let [r, g, b, _] = w.to_le_bytes();
        out.extend_from_slice(&[r, g, b, 255]);
    }
    out
}

/// Bakes Normal, AO and Curvature maps from `high` onto UV-unwrapped `low` on the GPU.
pub fn bake_maps(ctx: &GpuContext, high: &Mesh, low: &Mesh, cfg: &BakeConfig) -> Result<BakedMaps> {
    let t0 = Instant::now();
    let width = cfg.width.clamp(32, 4096);
    let height = cfg.height.clamp(32, 4096);
    let n_texels = (width as usize) * (height as usize);

    let (hi_tris, hi_nodes, diag) = pack_high_poly(high).map_err(anyhow::Error::msg)?;
    let (low_tris, samples, covered) =
        rasterize_low_poly(low, width, height).map_err(anyhow::Error::msg)?;
    if low_tris.is_empty() || covered == 0 {
        anyhow::bail!("low-poly mesh has no covered UV texels to bake");
    }

    let cage_offset = cfg.cage_offset.unwrap_or(diag * 0.035).max(1e-5);
    let max_ray_dist = cfg.max_ray_dist.unwrap_or(diag * 0.045).max(1e-5);
    let ao_radius = cfg.ao_radius.unwrap_or(diag * 0.25).max(1e-4);
    let curv_radius = cfg.curvature_radius.unwrap_or(diag * 0.012).max(1e-5);
    let curv_strength = cfg.curvature_strength.unwrap_or(diag * 0.085).max(1e-5);
    let ao_samples = cfg.ao_samples.clamp(4, 256);
    let supersample = cfg.supersample.clamp(1, 2);

    let params = BakeParams {
        width,
        height,
        ao_samples,
        supersample,
        cage_offset,
        max_ray_dist,
        ao_radius,
        curv_radius,
        curv_strength,
        hi_tri_count: hi_tris.len() as u32,
        seed: cfg.seed,
        pad: 0,
    };

    let dev = &ctx.device;
    let bake_pipe = ctx.validated("bake pipeline", || {
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bake.wgsl"),
            source: wgpu::ShaderSource::Wgsl(BAKE_SHADER.into()),
        });
        dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("solis_bake"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    })?;

    let dilate_pipe = ctx.validated("dilate pipeline", || {
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dilate.wgsl"),
            source: wgpu::ShaderSource::Wgsl(DILATE_SHADER.into()),
        });
        dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("solis_dilate"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    })?;

    let params_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("bake_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let hi_tri_buf = storage_ro(dev, "bake_hi_tris", bytemuck::cast_slice(&hi_tris));
    let hi_node_buf = storage_ro(dev, "bake_hi_nodes", bytemuck::cast_slice(&hi_nodes));
    let low_tri_buf = storage_ro(dev, "bake_low_tris", bytemuck::cast_slice(&low_tris));
    let sample_buf = storage_ro(dev, "bake_samples", bytemuck::cast_slice(&samples));

    let map_bytes = (n_texels * 4) as u64;
    let out_normal_a = storage_rw(dev, "bake_normal_a", map_bytes);
    let out_ao_a = storage_rw(dev, "bake_ao_a", map_bytes);
    let out_curv_a = storage_rw(dev, "bake_curv_a", map_bytes);
    let scratch = storage_rw(dev, "bake_dilate_scratch", map_bytes);

    let bake_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bake_bg"),
        layout: &bake_pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: hi_tri_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: hi_node_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: low_tri_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: sample_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: out_normal_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: out_ao_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: out_curv_a.as_entire_binding(),
            },
        ],
    });

    let gx = width.div_ceil(WORKGROUP);
    let gy = height.div_ceil(WORKGROUP);
    let mut enc = dev.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&bake_pipe);
        pass.set_bind_group(0, &bake_bg, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }

    // Ping-pong edge dilation for each of the 3 maps (even pass count keeps result in `buf_a`).
    let passes = (cfg.margin_px + 2).div_ceil(2) * 2;
    let dilate_layout = dilate_pipe.get_bind_group_layout(0);
    let dp_normal = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dilate_params_normal"),
        contents: bytemuck::bytes_of(&DilateParams {
            width,
            height,
            is_normal: 1,
            pad: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let dp_scalar = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dilate_params_scalar"),
        contents: bytemuck::bytes_of(&DilateParams {
            width,
            height,
            is_normal: 0,
            pad: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    for (buf_a, dp) in [
        (&out_normal_a, &dp_normal),
        (&out_ao_a, &dp_scalar),
        (&out_curv_a, &dp_scalar),
    ] {
        let bg_ab = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dilate_ab"),
            layout: &dilate_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dp.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scratch.as_entire_binding(),
                },
            ],
        });
        let bg_ba = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dilate_ba"),
            layout: &dilate_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dp.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scratch.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buf_a.as_entire_binding(),
                },
            ],
        });
        for step in 0..passes {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&dilate_pipe);
            pass.set_bind_group(0, if step % 2 == 0 { &bg_ab } else { &bg_ba }, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
    }

    ctx.queue.submit([enc.finish()]);

    let normal_words = read_u32_buf(ctx, &out_normal_a, n_texels)?;
    let ao_words = read_u32_buf(ctx, &out_ao_a, n_texels)?;
    let curv_words = read_u32_buf(ctx, &out_curv_a, n_texels)?;

    let stem = &low.name;
    let normal = Texture {
        name: format!("{stem}_normal"),
        width,
        height,
        srgb: false,
        rgba8: unpack_opaque_rgba(&normal_words),
    };
    let ao = Texture {
        name: format!("{stem}_ao"),
        width,
        height,
        srgb: false,
        rgba8: unpack_opaque_rgba(&ao_words),
    };
    let curvature = Texture {
        name: format!("{stem}_curvature"),
        width,
        height,
        srgb: false,
        rgba8: unpack_opaque_rgba(&curv_words),
    };

    Ok(BakedMaps {
        normal,
        ao,
        curvature,
        stats: BakeStats {
            width,
            height,
            covered_texels: covered,
            coverage: covered as f32 / n_texels.max(1) as f32,
            high_tris: hi_tris.len(),
            low_tris: low_tris.len(),
            cage_offset,
            ao_samples,
            dilation_passes: passes,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        },
    })
}
