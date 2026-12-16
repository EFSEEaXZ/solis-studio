//! GPU baking orchestrator (`bake.wgsl` + `dilate.wgsl`) producing Tangent-Space
//! Normal, Ambient Occlusion and Curvature maps as `solis_core::scene::Texture`s.

use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use solis_core::scene::{Mesh, Texture};
use solis_gpu::GpuContext;
use wgpu::util::DeviceExt;

use crate::bake_cache::GpuBakePipelines;
use crate::bake_raster::{
    pack_high_poly_ex, rasterize_low_poly, BakeParams, DilateParams, MAP_FLAG_BENT_NORMAL,
    MAP_FLAG_COLOR_ID, MAP_FLAG_HEIGHT, MAP_FLAG_POSITION, MAP_FLAG_THICKNESS,
};

pub const BAKE_SHADER: &str = include_str!("shaders/bake.wgsl");
pub const DILATE_SHADER: &str = include_str!("shaders/dilate.wgsl");

const WORKGROUP: u32 = 8;

/// Settings for high-to-low GPU map baking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakeConfig {
    pub width: u32,
    pub height: u32,
    /// Outward ray-start offset along the low-poly normal (`None` = auto `0.035 * diag`).
    pub cage_offset: Option<f32>,
    /// Maximum inward ray distance (`None` = auto `0.045 * diag`).
    pub max_ray_dist: Option<f32>,
    /// Cosine-weighted hemisphere AO rays per sub-sample (default 64).
    pub ao_samples: u32,
    /// AO ray length (`None` = auto `0.25 * diag`).
    pub ao_radius: Option<f32>,
    /// Tangent-plane curvature probe radius (`None` = auto `0.012 * diag`).
    pub curvature_radius: Option<f32>,
    /// Curvature contrast multiplier (`None` = auto `0.085 * diag`).
    pub curvature_strength: Option<f32>,
    /// Sub-texel supersampling per axis (`1` = 1x, `2` = 2x2 = 4x AA).
    pub supersample: u32,
    /// Edge dilation passes applied after baking to eliminate mip/seam bleed.
    pub margin_px: u32,
    pub seed: u32,
    /// Optional auxiliary maps baked in the same GPU pass.
    pub bake_height: bool,
    pub bake_thickness: bool,
    pub bake_bent_normal: bool,
    pub bake_position: bool,
    pub bake_color_id: bool,
}

impl BakeConfig {
    pub fn map_flags(&self) -> u32 {
        let mut f = 0u32;
        if self.bake_height {
            f |= MAP_FLAG_HEIGHT;
        }
        if self.bake_thickness {
            f |= MAP_FLAG_THICKNESS;
        }
        if self.bake_bent_normal {
            f |= MAP_FLAG_BENT_NORMAL;
        }
        if self.bake_position {
            f |= MAP_FLAG_POSITION;
        }
        if self.bake_color_id {
            f |= MAP_FLAG_COLOR_ID;
        }
        f
    }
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
            bake_height: false,
            bake_thickness: false,
            bake_bent_normal: false,
            bake_position: false,
            bake_color_id: false,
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
    pub height: Option<Texture>,
    pub thickness: Option<Texture>,
    pub bent_normal: Option<Texture>,
    pub position: Option<Texture>,
    pub color_id: Option<Texture>,
    pub stats: BakeStats,
}

impl BakedMaps {
    /// Saves baked PNGs (Normal, AO, Curvature, plus any optional extra maps) and contact sheet.
    pub fn save_pngs(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        let extra: [(&str, Option<&Texture>); 8] = [
            ("normal.png", Some(&self.normal)),
            ("ao.png", Some(&self.ao)),
            ("curvature.png", Some(&self.curvature)),
            ("height.png", self.height.as_ref()),
            ("thickness.png", self.thickness.as_ref()),
            ("bent_normal.png", self.bent_normal.as_ref()),
            ("position.png", self.position.as_ref()),
            ("color_id.png", self.color_id.as_ref()),
        ];
        for (name, opt) in extra {
            let Some(tex) = opt else { continue };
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

struct DilatePass<'a> {
    dev: &'a wgpu::Device,
    pipe: &'a wgpu::ComputePipeline,
    layout: &'a wgpu::BindGroupLayout,
    scratch: &'a wgpu::Buffer,
    passes: u32,
    gx: u32,
    gy: u32,
}

impl DilatePass<'_> {
    fn run(&self, enc: &mut wgpu::CommandEncoder, dp: &wgpu::Buffer, buf_a: &wgpu::Buffer) {
        let bg_ab = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dilate_ab"),
            layout: self.layout,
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
                    resource: self.scratch.as_entire_binding(),
                },
            ],
        });
        let bg_ba = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dilate_ba"),
            layout: self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dp.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.scratch.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buf_a.as_entire_binding(),
                },
            ],
        });
        for step in 0..self.passes {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(self.pipe);
            pass.set_bind_group(0, if step % 2 == 0 { &bg_ab } else { &bg_ba }, &[]);
            pass.dispatch_workgroups(self.gx, self.gy, 1);
        }
    }
}

/// Bakes Normal, AO, Curvature (and any enabled extra maps) using compiled `pipes`.
pub fn bake_maps_with(
    ctx: &GpuContext,
    pipes: &GpuBakePipelines,
    high: &Mesh,
    low: &Mesh,
    high_tri_colors: Option<&[[f32; 3]]>,
    cfg: &BakeConfig,
) -> Result<BakedMaps> {
    let t0 = Instant::now();
    let width = cfg.width.clamp(32, 4096);
    let height = cfg.height.clamp(32, 4096);
    let n_texels = (width as usize) * (height as usize);
    let map_flags = cfg.map_flags();

    let packed = pack_high_poly_ex(high, high_tri_colors).map_err(anyhow::Error::msg)?;
    let (hi_tris, hi_nodes, diag, bmin, inv_ext) = (
        packed.tris,
        packed.nodes,
        packed.diag,
        packed.bmin,
        packed.inv_extent,
    );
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
        map_flags,
        bmin: [bmin.x, bmin.y, bmin.z, 0.0],
        inv_extent: [inv_ext.x, inv_ext.y, inv_ext.z, 0.0],
    };

    let dev = &ctx.device;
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
    let extra_bytes = if map_flags != 0 { map_bytes * 5 } else { 4 };
    let out_extra = storage_rw(dev, "bake_extra", extra_bytes);
    let scratch = storage_rw(dev, "bake_dilate_scratch", map_bytes);

    let bake_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bake_bg"),
        layout: &pipes.bake.get_bind_group_layout(0),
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
            wgpu::BindGroupEntry {
                binding: 8,
                resource: out_extra.as_entire_binding(),
            },
        ],
    });

    let gx = width.div_ceil(WORKGROUP);
    let gy = height.div_ceil(WORKGROUP);
    let mut enc = dev.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipes.bake);
        pass.set_bind_group(0, &bake_bg, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }

    // Ping-pong edge dilation for each core map (even pass count keeps result in `buf_a`).
    let passes = (cfg.margin_px + 2).div_ceil(2) * 2;
    let dilate_layout = pipes.dilate.get_bind_group_layout(0);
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

    let dilate = DilatePass {
        dev,
        pipe: &pipes.dilate,
        layout: &dilate_layout,
        scratch: &scratch,
        passes,
        gx,
        gy,
    };
    for (buf_a, dp) in [
        (&out_normal_a, &dp_normal),
        (&out_ao_a, &dp_scalar),
        (&out_curv_a, &dp_scalar),
    ] {
        dilate.run(&mut enc, dp, buf_a);
    }

    // Dilate each enabled extra plane in-place via a temporary single-plane buffer.
    let extra_work = (map_flags != 0).then(|| storage_rw(dev, "bake_extra_work", map_bytes));
    let plane_specs = [
        (0u64, MAP_FLAG_HEIGHT, &dp_scalar),
        (1, MAP_FLAG_THICKNESS, &dp_scalar),
        (2, MAP_FLAG_BENT_NORMAL, &dp_normal),
        (3, MAP_FLAG_POSITION, &dp_scalar),
        (4, MAP_FLAG_COLOR_ID, &dp_scalar),
    ];
    if let Some(work) = &extra_work {
        for (plane, flag, dp) in plane_specs {
            if (map_flags & flag) == 0 {
                continue;
            }
            let off = plane * map_bytes;
            enc.copy_buffer_to_buffer(&out_extra, off, work, 0, map_bytes);
            dilate.run(&mut enc, dp, work);
            enc.copy_buffer_to_buffer(work, 0, &out_extra, off, map_bytes);
        }
    }

    ctx.queue.submit([enc.finish()]);

    let normal_words = read_u32_buf(ctx, &out_normal_a, n_texels)?;
    let ao_words = read_u32_buf(ctx, &out_ao_a, n_texels)?;
    let curv_words = read_u32_buf(ctx, &out_curv_a, n_texels)?;
    let extra_words = if map_flags != 0 {
        read_u32_buf(ctx, &out_extra, n_texels * 5)?
    } else {
        Vec::new()
    };

    let stem = &low.name;
    let make_tex = |suffix: &str, words: &[u32]| Texture {
        name: format!("{stem}_{suffix}"),
        width,
        height,
        srgb: false,
        rgba8: unpack_opaque_rgba(words),
    };
    let plane_tex = |plane: usize, flag: u32, suffix: &str| {
        if (map_flags & flag) == 0 {
            return None;
        }
        let s = plane * n_texels;
        Some(make_tex(suffix, &extra_words[s..s + n_texels]))
    };

    Ok(BakedMaps {
        normal: make_tex("normal", &normal_words),
        ao: make_tex("ao", &ao_words),
        curvature: make_tex("curvature", &curv_words),
        height: plane_tex(0, MAP_FLAG_HEIGHT, "height"),
        thickness: plane_tex(1, MAP_FLAG_THICKNESS, "thickness"),
        bent_normal: plane_tex(2, MAP_FLAG_BENT_NORMAL, "bent_normal"),
        position: plane_tex(3, MAP_FLAG_POSITION, "position"),
        color_id: plane_tex(4, MAP_FLAG_COLOR_ID, "color_id"),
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

/// Bakes Normal, AO and Curvature (plus optional extra maps) from `high` onto `low` on the GPU.
pub fn bake_maps(ctx: &GpuContext, high: &Mesh, low: &Mesh, cfg: &BakeConfig) -> Result<BakedMaps> {
    let pipes = GpuBakePipelines::new(ctx)?;
    bake_maps_with(ctx, &pipes, high, low, None, cfg)
}
