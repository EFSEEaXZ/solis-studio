//! GPU Smart Material PBR texture generator (`smart_tex.wgsl` + `dilate.wgsl`).

use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use glam::Vec3;
use solis_core::scene::{Material, MaterialKind, Mesh, Texture};
use solis_gpu::GpuContext;
use wgpu::util::DeviceExt;

use crate::bake::{BakedMaps, DILATE_SHADER};
use crate::bake_raster::{rasterize_low_poly, DilateParams};
use crate::smart_mat::{GpuMaterialLayer, GpuSmartParams, MaterialStack, MAX_SMART_LAYERS};

pub const SMART_TEX_SHADER: &str = include_str!("shaders/smart_tex.wgsl");

const WORKGROUP: u32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmartTexConfig {
    pub width: u32,
    pub height: u32,
    pub margin_px: u32,
}

impl Default for SmartTexConfig {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            margin_px: 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmartTexStats {
    pub width: u32,
    pub height: u32,
    pub layers: usize,
    pub covered_texels: usize,
    pub dilation_passes: u32,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone)]
pub struct SmartPbrMaps {
    pub base_color: Texture,
    pub metallic_roughness: Texture,
    pub normal: Texture,
    pub ao: Texture,
    pub stats: SmartTexStats,
}

impl SmartPbrMaps {
    /// Returns `[base_color, metallic_roughness, normal, ao]` in texture-slot order.
    pub fn as_textures(&self) -> [Texture; 4] {
        [
            self.base_color.clone(),
            self.metallic_roughness.clone(),
            self.normal.clone(),
            self.ao.clone(),
        ]
    }

    /// Configures `mat` as Principled PBR with glTF 2.0 texture bindings starting at `tex_offset`.
    pub fn apply_to_material(&self, mat: &mut Material, tex_offset: u32) {
        mat.kind = MaterialKind::Principled;
        mat.albedo = Vec3::ONE;
        mat.metallic = 1.0;
        mat.roughness = 1.0;
        mat.base_tex = Some(tex_offset);
        mat.mr_tex = Some(tex_offset + 1);
        mat.normal_tex = Some(tex_offset + 2);
        mat.normal_scale = 1.0;
        mat.ao_tex = Some(tex_offset + 3);
    }

    /// Composes a 2x2 inspection sheet: Top-Left BaseColor, Top-Right Roughness (G),
    /// Bottom-Left Metallic (B), Bottom-Right Combined Normal.
    pub fn contact_sheet_2x2(&self) -> Texture {
        let (w, h) = (
            self.base_color.width as usize,
            self.base_color.height as usize,
        );
        let total_w = w * 2;
        let total_h = h * 2;
        let mut rgba = vec![0u8; total_w * total_h * 4];

        for y in 0..h {
            for x in 0..w {
                let s = (y * w + x) * 4;
                // Top-left: BaseColor
                let tl = (y * total_w + x) * 4;
                rgba[tl..tl + 4].copy_from_slice(&self.base_color.rgba8[s..s + 4]);
                // Top-right: Roughness (G channel of metallic_roughness)
                let tr = (y * total_w + (w + x)) * 4;
                let rough = self.metallic_roughness.rgba8[s + 1];
                rgba[tr..tr + 4].copy_from_slice(&[rough, rough, rough, 255]);
                // Bottom-left: Metallic (B channel of metallic_roughness)
                let bl = ((h + y) * total_w + x) * 4;
                let metal = self.metallic_roughness.rgba8[s + 2];
                rgba[bl..bl + 4].copy_from_slice(&[metal, metal, metal, 255]);
                // Bottom-right: Combined Normal
                let br = ((h + y) * total_w + (w + x)) * 4;
                rgba[br..br + 4].copy_from_slice(&self.normal.rgba8[s..s + 4]);
            }
        }

        Texture {
            name: "smart_pbr_sheet_2x2".to_owned(),
            width: total_w as u32,
            height: total_h as u32,
            srgb: true,
            rgba8: rgba,
        }
    }

    pub fn save_pngs(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        for (name, tex) in [
            ("base_color.png", &self.base_color),
            ("metallic_roughness.png", &self.metallic_roughness),
            ("normal.png", &self.normal),
            ("ao.png", &self.ao),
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
        let sheet = self.contact_sheet_2x2();
        let sp = dir.join("pbr_sheet_2x2.png");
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
}

/// CPU mirror of WGSL Reoriented Normal Mapping (RNM) in tangent space.
pub fn rnm_blend(base_in: Vec3, detail_in: Vec3) -> Vec3 {
    let b = Vec3::new(base_in.x, base_in.y, base_in.z.max(1e-4)).normalize_or(Vec3::Z);
    let d = Vec3::new(detail_in.x, detail_in.y, detail_in.z.max(1e-4)).normalize_or(Vec3::Z);
    let t = b + Vec3::Z;
    let u = Vec3::new(-d.x, -d.y, d.z);
    let r = t * (t.dot(u) / t.z.max(1e-4)) - u;
    r.try_normalize().unwrap_or(Vec3::Z)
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
        label: Some("smart_tex_readback"),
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

fn pack_tex_words(tex: &Texture, width: u32, height: u32) -> Vec<u32> {
    let n = (width as usize) * (height as usize);
    if tex.width == width && tex.height == height && tex.rgba8.len() == n * 4 {
        return tex
            .rgba8
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| u32::from_le_bytes(*px))
            .collect();
    }
    let mut out = Vec::with_capacity(n);
    let sw = tex.width.max(1) as usize;
    let sh = tex.height.max(1) as usize;
    for y in 0..height as usize {
        let sy = (y * sh / height as usize).min(sh - 1);
        for x in 0..width as usize {
            let sx = (x * sw / width as usize).min(sw - 1);
            let off = (sy * sw + sx) * 4;
            let px = [
                tex.rgba8.get(off).copied().unwrap_or(128),
                tex.rgba8.get(off + 1).copied().unwrap_or(128),
                tex.rgba8.get(off + 2).copied().unwrap_or(128),
                tex.rgba8.get(off + 3).copied().unwrap_or(255),
            ];
            out.push(u32::from_le_bytes(px));
        }
    }
    out
}

fn unpack_opaque_rgba(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        let [r, g, b, _] = w.to_le_bytes();
        out.extend_from_slice(&[r, g, b, 255]);
    }
    out
}

fn mesh_bounds_isotropic(mesh: &Mesh) -> (Vec3, f32) {
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for &p in &mesh.positions {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    if !lo.is_finite() || !hi.is_finite() {
        return (Vec3::ZERO, 1.0);
    }
    let max_dim = (hi - lo).max_element().max(1e-4);
    (lo, 1.0 / max_dim)
}

/// Synthesizes per-texel fallback curvature & AO from low-poly vertex normal divergence
/// when no high-to-low baked maps exist, so EdgeWear and CavityDirt still work gracefully.
fn synthesize_low_poly_maps(
    low: &Mesh,
    samples: &[crate::bake_raster::GpuTexelSample],
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let n_verts = low.positions.len();
    let normals = match &low.normals {
        Some(n) if n.len() == n_verts => n.clone(),
        _ => crate::decimate::compute_smooth_normals(&low.positions, &low.indices),
    };
    let mut curv_acc = vec![0.0f32; n_verts];
    let mut curv_cnt = vec![0u32; n_verts];
    for tri in low.indices.as_chunks::<3>().0 {
        let idx = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        for k in 0..3 {
            let a = idx[k];
            let b = idx[(k + 1) % 3];
            let (Some(&pa), Some(&pb), Some(&na), Some(&nb)) = (
                low.positions.get(a),
                low.positions.get(b),
                normals.get(a),
                normals.get(b),
            ) else {
                continue;
            };
            let dir = (pb - pa).try_normalize().unwrap_or(Vec3::ZERO);
            let k_ab = (nb - na).dot(dir);
            curv_acc[a] += k_ab;
            curv_cnt[a] += 1;
            curv_acc[b] += k_ab;
            curv_cnt[b] += 1;
        }
    }
    let v_curv: Vec<f32> = (0..n_verts)
        .map(|i| {
            let mean = if curv_cnt[i] > 0 {
                curv_acc[i] / curv_cnt[i] as f32
            } else {
                0.0
            };
            (0.5 + 0.5 * (mean * 1.6).tanh()).clamp(0.0, 1.0)
        })
        .collect();

    let n = samples.len();
    let norm_w = vec![u32::from_le_bytes([128, 128, 255, 255]); n];
    let mut ao_w = vec![u32::from_le_bytes([255, 255, 255, 255]); n];
    let mut curv_w = vec![u32::from_le_bytes([128, 128, 128, 255]); n];
    let tris = low.indices.as_chunks::<3>().0;

    for (i, s) in samples.iter().enumerate() {
        if let Some(tri) = tris.get(s.tri_id as usize) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let w = 1.0 - s.u - s.v;
            let c = (v_curv.get(i0).copied().unwrap_or(0.5) * w
                + v_curv.get(i1).copied().unwrap_or(0.5) * s.u
                + v_curv.get(i2).copied().unwrap_or(0.5) * s.v)
                .clamp(0.0, 1.0);
            let ao = (1.0 - (0.5 - c).max(0.0) * 1.2).clamp(0.35, 1.0);
            let cb = (c * 255.0).round() as u8;
            let ab = (ao * 255.0).round() as u8;
            curv_w[i] = u32::from_le_bytes([cb, cb, cb, 255]);
            ao_w[i] = u32::from_le_bytes([ab, ab, ab, 255]);
        }
    }
    (norm_w, ao_w, curv_w)
}

/// Generates a complete glTF 2.0 PBR texture set on the GPU from `stack` and optional `baked` maps.
pub fn bake_smart_textures(
    ctx: &GpuContext,
    low: &Mesh,
    baked: Option<&BakedMaps>,
    stack: &MaterialStack,
    cfg: &SmartTexConfig,
) -> Result<SmartPbrMaps> {
    let t0 = Instant::now();
    let width = cfg.width.clamp(32, 4096);
    let height = cfg.height.clamp(32, 4096);
    let n_texels = (width as usize) * (height as usize);

    let (low_tris, samples, covered) =
        rasterize_low_poly(low, width, height).map_err(anyhow::Error::msg)?;
    if low_tris.is_empty() || covered == 0 {
        anyhow::bail!("mesh has no covered UV texels for smart texturing");
    }

    let mut gpu_layers: Vec<GpuMaterialLayer> = stack
        .layers
        .iter()
        .take(MAX_SMART_LAYERS)
        .map(|l| l.to_gpu())
        .collect();
    if gpu_layers.is_empty() {
        gpu_layers.push(crate::smart_mat::MaterialLayer::default().to_gpu());
    }

    let (bmin, inv_ext) = mesh_bounds_isotropic(low);
    let params = GpuSmartParams {
        width,
        height,
        layer_count: gpu_layers.len() as u32,
        seed: stack.seed,
        bmin: [bmin.x, bmin.y, bmin.z, 0.0],
        inv_extent: [inv_ext, inv_ext, inv_ext, 0.0],
        micro_normal_strength: stack.micro_normal_strength.clamp(0.0, 4.0),
        ao_cavity_darken: stack.ao_cavity_darken.clamp(0.0, 1.0),
        grad_eps: (1.0 / width.max(height) as f32).clamp(2e-4, 4e-3),
        has_baked: 1,
    };

    let (in_norm_w, in_ao_w, in_curv_w) = match baked {
        Some(b) => (
            pack_tex_words(&b.normal, width, height),
            pack_tex_words(&b.ao, width, height),
            pack_tex_words(&b.curvature, width, height),
        ),
        None => synthesize_low_poly_maps(low, &samples),
    };

    let dev = &ctx.device;
    let smart_pipe = ctx.validated("smart_tex pipeline", || {
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smart_tex.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SMART_TEX_SHADER.into()),
        });
        dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("solis_smart_tex"),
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
            label: Some("solis_smart_dilate"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    })?;

    let params_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("smart_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let low_tri_buf = storage_ro(dev, "smart_low_tris", bytemuck::cast_slice(&low_tris));
    let sample_buf = storage_ro(dev, "smart_samples", bytemuck::cast_slice(&samples));
    let layer_buf = storage_ro(dev, "smart_layers", bytemuck::cast_slice(&gpu_layers));
    let in_norm_buf = storage_ro(dev, "smart_in_norm", bytemuck::cast_slice(&in_norm_w));
    let in_ao_buf = storage_ro(dev, "smart_in_ao", bytemuck::cast_slice(&in_ao_w));
    let in_curv_buf = storage_ro(dev, "smart_in_curv", bytemuck::cast_slice(&in_curv_w));

    let map_bytes = (n_texels * 4) as u64;
    let out_base = storage_rw(dev, "smart_out_base", map_bytes);
    let out_mr = storage_rw(dev, "smart_out_mr", map_bytes);
    let out_norm = storage_rw(dev, "smart_out_norm", map_bytes);
    let out_ao = storage_rw(dev, "smart_out_ao", map_bytes);
    let scratch = storage_rw(dev, "smart_dilate_scratch", map_bytes);

    let smart_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("smart_tex_bg"),
        layout: &smart_pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: low_tri_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sample_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: layer_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: in_norm_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: in_ao_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: in_curv_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: out_base.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: out_mr.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: out_norm.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: out_ao.as_entire_binding(),
            },
        ],
    });

    let gx = width.div_ceil(WORKGROUP);
    let gy = height.div_ceil(WORKGROUP);
    let mut enc = dev.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&smart_pipe);
        pass.set_bind_group(0, &smart_bg, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }

    let passes = (cfg.margin_px + 2).div_ceil(2) * 2;
    let dilate_layout = dilate_pipe.get_bind_group_layout(0);
    let dp_normal = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("smart_dilate_normal"),
        contents: bytemuck::bytes_of(&DilateParams {
            width,
            height,
            is_normal: 1,
            pad: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let dp_scalar = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("smart_dilate_scalar"),
        contents: bytemuck::bytes_of(&DilateParams {
            width,
            height,
            is_normal: 0,
            pad: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    for (buf_a, dp) in [
        (&out_base, &dp_scalar),
        (&out_mr, &dp_scalar),
        (&out_norm, &dp_normal),
        (&out_ao, &dp_scalar),
    ] {
        let bg_ab = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smart_dilate_ab"),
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
            label: Some("smart_dilate_ba"),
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
        for _ in 0..(passes / 2) {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&dilate_pipe);
            pass.set_bind_group(0, &bg_ab, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
            pass.set_bind_group(0, &bg_ba, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
    }

    ctx.queue.submit([enc.finish()]);

    let base_w = read_u32_buf(ctx, &out_base, n_texels)?;
    let mr_w = read_u32_buf(ctx, &out_mr, n_texels)?;
    let norm_w = read_u32_buf(ctx, &out_norm, n_texels)?;
    let ao_w = read_u32_buf(ctx, &out_ao, n_texels)?;

    let prefix = &stack.name;
    Ok(SmartPbrMaps {
        base_color: Texture {
            name: format!("{prefix}_BaseColor"),
            width,
            height,
            srgb: true,
            rgba8: unpack_opaque_rgba(&base_w),
        },
        metallic_roughness: Texture {
            name: format!("{prefix}_MetallicRoughness"),
            width,
            height,
            srgb: false,
            rgba8: unpack_opaque_rgba(&mr_w),
        },
        normal: Texture {
            name: format!("{prefix}_Normal"),
            width,
            height,
            srgb: false,
            rgba8: unpack_opaque_rgba(&norm_w),
        },
        ao: Texture {
            name: format!("{prefix}_AO"),
            width,
            height,
            srgb: false,
            rgba8: unpack_opaque_rgba(&ao_w),
        },
        stats: SmartTexStats {
            width,
            height,
            layers: gpu_layers.len(),
            covered_texels: covered,
            dilation_passes: passes,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        },
    })
}
