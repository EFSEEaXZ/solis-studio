//! Biome 4-channel splatmap generation and PBR terrain texture baking (BaseColor,
//! MetallicRoughness, Tangent-Space Normal, AO, Heightmap + 2x2 inspection sheet).

use std::path::Path;

use anyhow::{Context, Result};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use solis_core::scene::{Material, MaterialKind, Texture};

use crate::noise::{fbm2, smoothstep, worley2};
use crate::terrain::{BiomePreset, Heightfield};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SplatChannel {
    Grass = 0,
    Rock = 1,
    Sand = 2,
    Snow = 3,
}

impl SplatChannel {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "grass" | "moss" | "r" => Some(Self::Grass),
            "rock" | "cliff" | "stone" | "g" => Some(Self::Rock),
            "sand" | "dirt" | "sediment" | "b" => Some(Self::Sand),
            "snow" | "peak" | "a" => Some(Self::Snow),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TerrainTexConfig {
    pub width: u32,
    pub height: u32,
    pub tile_scale: f32,
    pub normal_strength: f32,
}

impl Default for TerrainTexConfig {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            tile_scale: 16.0,
            normal_strength: 6.5,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Splatmap {
    pub width: u32,
    pub height: u32,
    /// Normalized weights `[grass, rock, sand, snow]` summing to `1.0` per texel.
    pub weights: Vec<[f32; 4]>,
    /// RGBA8 splatmap (`R=Grass, G=Rock, B=Sand, A=Snow`, `R+G+B+A == 255`).
    pub texture: Texture,
}

impl Splatmap {
    /// Bilinearly samples the normalized 4-channel biome weights at terrain UV `(u, v)`.
    pub fn sample_weights(&self, u: f32, v: f32) -> [f32; 4] {
        let fx = (u.clamp(0.0, 1.0) * (self.width - 1) as f32).clamp(0.0, (self.width - 1) as f32);
        let fy =
            (v.clamp(0.0, 1.0) * (self.height - 1) as f32).clamp(0.0, (self.height - 1) as f32);
        let x0 = (fx.floor() as usize).min(self.width as usize - 2);
        let y0 = (fy.floor() as usize).min(self.height as usize - 2);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let w = self.width as usize;
        let w00 = self.weights[y0 * w + x0];
        let w10 = self.weights[y0 * w + x0 + 1];
        let w01 = self.weights[(y0 + 1) * w + x0];
        let w11 = self.weights[(y0 + 1) * w + x0 + 1];
        let mut out = [0.0f32; 4];
        for c in 0..4 {
            let a = w00[c] + (w10[c] - w00[c]) * tx;
            let b = w01[c] + (w11[c] - w01[c]) * tx;
            out[c] = (a + (b - a) * ty).max(0.0);
        }
        let sum: f32 = out.iter().sum();
        if sum > 1e-6 {
            for v in &mut out {
                *v /= sum;
            }
        } else {
            out = [1.0, 0.0, 0.0, 0.0];
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct TerrainPbrMaps {
    pub splatmap: Splatmap,
    pub base_color: Texture,
    pub metallic_roughness: Texture,
    pub normal: Texture,
    pub ao: Texture,
    pub heightmap: Texture,
}

impl TerrainPbrMaps {
    /// Applies baked terrain PBR maps to `mat`.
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

    pub fn as_textures(&self) -> [Texture; 4] {
        [
            self.base_color.clone(),
            self.metallic_roughness.clone(),
            self.normal.clone(),
            self.ao.clone(),
        ]
    }

    /// 2x2 inspection sheet: Top-Left Heightmap, Top-Right Splatmap (color-coded),
    /// Bottom-Left Terrain BaseColor, Bottom-Right Terrain Normal.
    pub fn maps_sheet_2x2(&self) -> Texture {
        let w = self.base_color.width as usize;
        let h = self.base_color.height as usize;
        let gw = w * 2;
        let gh = h * 2;
        let mut rgba = vec![0u8; gw * gh * 4];

        let hm = &self.heightmap;
        let hm_w = hm.width.max(1) as usize;
        let hm_h = hm.height.max(1) as usize;

        for y in 0..h {
            let hy = (y * hm_h / h).min(hm_h - 1);
            for x in 0..w {
                let hx = (x * hm_w / w).min(hm_w - 1);
                let h_off = (hy * hm_w + hx) * 4;
                let s = (y * w + x) * 4;

                // Top-Left: Heightmap
                let tl = (y * gw + x) * 4;
                rgba[tl..tl + 4].copy_from_slice(&hm.rgba8[h_off..h_off + 4]);

                // Top-Right: Splatmap visualized (Grass=green, Rock=slate, Sand=ochre, Snow=white)
                let wt = self.splatmap.weights[y * w + x];
                let vis = Vec3::new(0.20, 0.56, 0.22) * wt[0]
                    + Vec3::new(0.42, 0.42, 0.45) * wt[1]
                    + Vec3::new(0.84, 0.70, 0.40) * wt[2]
                    + Vec3::new(0.95, 0.97, 1.00) * wt[3];
                let tr = (y * gw + (w + x)) * 4;
                rgba[tr] = (vis.x.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba[tr + 1] = (vis.y.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba[tr + 2] = (vis.z.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba[tr + 3] = 255;

                // Bottom-Left: Terrain BaseColor
                let bl = ((h + y) * gw + x) * 4;
                rgba[bl..bl + 4].copy_from_slice(&self.base_color.rgba8[s..s + 4]);

                // Bottom-Right: Terrain Normal
                let br = ((h + y) * gw + (w + x)) * 4;
                rgba[br..br + 4].copy_from_slice(&self.normal.rgba8[s..s + 4]);
            }
        }

        Texture {
            name: "terrain_maps_sheet_2x2".to_owned(),
            width: gw as u32,
            height: gh as u32,
            srgb: true,
            rgba8: rgba,
        }
    }

    pub fn save_pngs(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        for (name, tex) in [
            ("heightmap.png", &self.heightmap),
            ("splatmap.png", &self.splatmap.texture),
            ("terrain_base_color.png", &self.base_color),
            ("terrain_metallic_roughness.png", &self.metallic_roughness),
            ("terrain_normal.png", &self.normal),
            ("terrain_ao.png", &self.ao),
            ("terrain_sheet_2x2.png", &self.maps_sheet_2x2()),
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
        Ok(())
    }
}

/// Quantizes 4 normalized float weights to `[u8; 4]` with exact sum `255` via largest-remainder.
fn quantize_splat_rgba(w: [f32; 4]) -> [u8; 4] {
    let scaled = w.map(|x| x.clamp(0.0, 1.0) * 255.0);
    let mut base = scaled.map(|x| x.floor() as i32);
    let sum: i32 = base.iter().sum();
    let mut rem = 255 - sum;
    let mut frac: [(usize, f32); 4] = [
        (0, scaled[0] - base[0] as f32),
        (1, scaled[1] - base[1] as f32),
        (2, scaled[2] - base[2] as f32),
        (3, scaled[3] - base[3] as f32),
    ];
    frac.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut idx = 0usize;
    while rem > 0 {
        let ch = frac[idx % 4].0;
        if base[ch] < 255 {
            base[ch] += 1;
            rem -= 1;
        }
        idx += 1;
        if idx > 16 {
            break;
        }
    }
    while rem < 0 {
        let ch = frac[3 - (idx % 4)].0;
        if base[ch] > 0 {
            base[ch] -= 1;
            rem += 1;
        }
        idx += 1;
        if idx > 16 {
            break;
        }
    }
    [
        base[0].clamp(0, 255) as u8,
        base[1].clamp(0, 255) as u8,
        base[2].clamp(0, 255) as u8,
        base[3].clamp(0, 255) as u8,
    ]
}

pub fn generate_splatmap(hf: &Heightfield, width: u32, height: u32) -> Splatmap {
    let w = width.clamp(16, 4096);
    let h = height.clamp(16, 4096);
    let (min_h, max_h) = hf.min_max_height();
    let inv_h = 1.0 / (max_h - min_h).max(1e-4);

    let max_flow = hf.flow.iter().copied().fold(0.0f32, f32::max).max(1e-4);
    let max_dep = hf.deposit.iter().copied().fold(0.0f32, f32::max).max(1e-4);

    let mut weights = Vec::with_capacity((w * h) as usize);
    let mut rgba8 = Vec::with_capacity((w * h * 4) as usize);

    for py in 0..h {
        let v = py as f32 / (h - 1) as f32;
        let gz = v * (hf.depth - 1) as f32;
        for px in 0..w {
            let u = px as f32 / (w - 1) as f32;
            let gx = u * (hf.width - 1) as f32;

            let elev_raw = hf.sample_grid_bilinear(&hf.heights, gx, gz);
            let h_norm = ((elev_raw - min_h) * inv_h).clamp(0.0, 1.0);
            let (normal, curv) = hf.sample_smooth_normal_and_curvature(u, v);
            let slope = (1.0 - normal.y).clamp(0.0, 1.0);
            let flow = (hf.sample_grid_bilinear(&hf.flow, gx, gz) / max_flow).clamp(0.0, 1.0);
            let dep = (hf.sample_grid_bilinear(&hf.deposit, gx, gz) / max_dep).clamp(0.0, 1.0);
            let n_var = fbm2(u * 9.0, v * 9.0, 3, 2.0, 0.5, hf.seed + 911) * 0.10;

            let (snow_start, rock_slope, sand_elev) = match hf.preset {
                BiomePreset::Alpine => (0.64, 0.16, 0.20),
                BiomePreset::Canyon => (0.98, 0.14, 0.44),
                BiomePreset::Highland => (0.86, 0.22, 0.18),
                BiomePreset::Volcanic => (0.94, 0.15, 0.36),
                BiomePreset::Archipelago => (0.92, 0.18, 0.28),
            };

            let w_rock_slope =
                smoothstep(rock_slope * 0.65, rock_slope * 1.45, slope + n_var * 0.5);
            let w_rock_ridge = smoothstep(0.02, 0.16, -curv) * 0.45;
            let mut w_rock = (w_rock_slope + w_rock_ridge).clamp(0.0, 1.0);

            let w_snow_elev = smoothstep(snow_start, snow_start + 0.16, h_norm + n_var);
            let w_snow_flat = 1.0 - smoothstep(0.20, 0.38, slope);
            let w_snow = (w_snow_elev * w_snow_flat).clamp(0.0, 1.0);

            let w_sand_low = 1.0 - smoothstep(sand_elev * 0.6, sand_elev + 0.14, h_norm + n_var);
            let w_sand_gully = smoothstep(0.06, 0.38, flow * 0.6 + dep * 0.8);
            let mut w_sand =
                (w_sand_low.max(w_sand_gully * 0.85) * (1.0 - w_rock * 0.65)).clamp(0.0, 1.0);

            let w_grass = ((1.0 - w_rock) * (1.0 - w_snow) * (1.0 - w_sand)).max(0.02);

            if hf.preset == BiomePreset::Canyon || hf.preset == BiomePreset::Volcanic {
                w_rock = (w_rock + 0.22 * (1.0 - w_sand)).min(1.0);
                w_sand = (w_sand + 0.18 * (1.0 - w_rock)).min(1.0);
            }

            let sum = (w_grass + w_rock + w_sand + w_snow).max(1e-6);
            let norm = [w_grass / sum, w_rock / sum, w_sand / sum, w_snow / sum];
            weights.push(norm);
            rgba8.extend_from_slice(&quantize_splat_rgba(norm));
        }
    }

    Splatmap {
        width: w,
        height: h,
        weights,
        texture: Texture {
            name: "terrain_splatmap".to_owned(),
            width: w,
            height: h,
            srgb: false,
            rgba8,
        },
    }
}

#[inline]
fn linear_to_srgb_u8(c: f32) -> u8 {
    let x = c.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

struct Palette {
    grass: (Vec3, f32),
    rock: (Vec3, f32),
    sand: (Vec3, f32),
    snow: (Vec3, f32),
}

fn biome_palette(preset: BiomePreset) -> Palette {
    match preset {
        BiomePreset::Alpine => Palette {
            grass: (Vec3::new(0.11, 0.24, 0.08), 0.86),
            rock: (Vec3::new(0.26, 0.26, 0.28), 0.74),
            sand: (Vec3::new(0.32, 0.26, 0.18), 0.90),
            snow: (Vec3::new(0.86, 0.90, 0.95), 0.56),
        },
        BiomePreset::Canyon => Palette {
            grass: (Vec3::new(0.24, 0.26, 0.12), 0.90),
            rock: (Vec3::new(0.44, 0.20, 0.12), 0.78),
            sand: (Vec3::new(0.62, 0.39, 0.22), 0.88),
            snow: (Vec3::new(0.78, 0.72, 0.65), 0.75),
        },
        BiomePreset::Highland => Palette {
            grass: (Vec3::new(0.13, 0.29, 0.09), 0.84),
            rock: (Vec3::new(0.28, 0.29, 0.27), 0.76),
            sand: (Vec3::new(0.28, 0.22, 0.14), 0.92),
            snow: (Vec3::new(0.84, 0.87, 0.92), 0.62),
        },
        BiomePreset::Volcanic => Palette {
            grass: (Vec3::new(0.14, 0.15, 0.10), 0.92),
            rock: (Vec3::new(0.12, 0.12, 0.13), 0.72),
            sand: (Vec3::new(0.22, 0.19, 0.17), 0.94),
            snow: (Vec3::new(0.55, 0.22, 0.10), 0.80),
        },
        BiomePreset::Archipelago => Palette {
            grass: (Vec3::new(0.10, 0.30, 0.12), 0.84),
            rock: (Vec3::new(0.30, 0.31, 0.33), 0.74),
            sand: (Vec3::new(0.72, 0.63, 0.42), 0.86),
            snow: (Vec3::new(0.85, 0.88, 0.92), 0.60),
        },
    }
}

/// Bakes splatmap + procedural tileable PBR maps (`BaseColor`, `MetallicRoughness`, `Normal`, `AO`).
pub fn bake_terrain_pbr(hf: &Heightfield, cfg: &TerrainTexConfig) -> TerrainPbrMaps {
    let w = cfg.width.clamp(16, 4096);
    let h = cfg.height.clamp(16, 4096);
    let splatmap = generate_splatmap(hf, w, h);
    let pal = biome_palette(hf.preset);
    let tile = cfg.tile_scale.max(1.0);
    let seed = hf.seed;

    let count = (w * h) as usize;
    let max_flow = hf.flow.iter().copied().fold(0.0f32, f32::max).max(1e-4);
    let mut detail_height = vec![0.0f32; count];
    let mut base_rgba = vec![0u8; count * 4];
    let mut mr_rgba = vec![0u8; count * 4];
    let mut ao_rgba = vec![0u8; count * 4];

    for py in 0..h {
        let v = py as f32 / (h - 1) as f32;
        let gz = v * (hf.depth - 1) as f32;
        for px in 0..w {
            let u = px as f32 / (w - 1) as f32;
            let gx = u * (hf.width - 1) as f32;
            let idx = (py * w + px) as usize;
            let wt = splatmap.weights[idx];

            let tu = u * tile;
            let tv = v * tile;

            // Grass / Moss micro-detail
            let g_n = fbm2(tu * 3.2, tv * 3.2, 3, 2.0, 0.5, seed + 17) * 0.5 + 0.5;
            let g_tuft = fbm2(tu * 11.0, tv * 11.0, 2, 2.0, 0.5, seed + 23) * 0.5 + 0.5;
            let g_col = pal.grass.0 * (0.76 + 0.44 * g_n);
            let g_h = g_n * 0.35 + g_tuft * 0.25;

            // Rock / Cliff Worley fracture cracks + strata
            let (wf1, wedge) = worley2(tu * 2.4, tv * 2.4, seed + 53);
            let r_n = fbm2(tu * 4.5, tv * 4.5, 3, 2.0, 0.5, seed + 79) * 0.5 + 0.5;
            let crack = smoothstep(0.02, 0.18, wedge);
            let r_col = pal.rock.0 * (0.62 + 0.46 * r_n) * (0.66 + 0.34 * crack);
            let r_h = (1.0 - wf1 * 0.65) * crack * 0.85 + r_n * 0.35;

            // Sand / Dirt ripples + silt grain
            let ripple =
                ((tu * 7.5 + fbm2(tu * 1.5, tv * 1.5, 2, 2.0, 0.5, seed + 113) * 2.0).sin() * 0.5
                    + 0.5)
                    * 0.70;
            let s_n = fbm2(tu * 5.5, tv * 5.5, 2, 2.0, 0.5, seed + 149) * 0.5 + 0.5;
            let s_col = pal.sand.0 * (0.82 + 0.34 * s_n);
            let s_h = ripple * 0.45 + s_n * 0.20;

            // Snow drifts
            let sn_n = fbm2(tu * 2.4, tv * 2.4, 3, 2.0, 0.5, seed + 193) * 0.5 + 0.5;
            let sn_col = pal.snow.0 * (0.90 + 0.12 * sn_n);
            let sn_h = sn_n * 0.40;

            let mut albedo = g_col * wt[0] + r_col * wt[1] + s_col * wt[2] + sn_col * wt[3];
            let rough = (pal.grass.1 * wt[0]
                + pal.rock.1 * wt[1]
                + pal.sand.1 * wt[2]
                + pal.snow.1 * wt[3])
                .clamp(0.08, 0.98);
            let h_det = g_h * wt[0] + r_h * wt[1] + s_h * wt[2] + sn_h * wt[3];
            detail_height[idx] = h_det;

            let (_, curv) = hf.sample_smooth_normal_and_curvature(u, v);
            // Positive Laplacian = concave valley (darker AO), negative = convex ridge (brighter).
            let macro_ao = (0.86 - 0.14 * (curv * 4.0).tanh()).clamp(0.45, 1.0);
            let micro_ao = (0.82 + 0.18 * (h_det * 1.2).clamp(0.0, 1.0)).clamp(0.5, 1.0);
            let ao = (macro_ao * micro_ao).clamp(0.35, 1.0);
            albedo *= 0.85 + 0.15 * ao;

            let flow_norm = hf.sample_grid_bilinear(&hf.flow, gx, gz) / max_flow;
            if flow_norm > 0.05 {
                let wet = (flow_norm * 0.6).min(0.25);
                albedo *= 1.0 - wet * 0.35;
            }

            let off = idx * 4;
            base_rgba[off] = linear_to_srgb_u8(albedo.x);
            base_rgba[off + 1] = linear_to_srgb_u8(albedo.y);
            base_rgba[off + 2] = linear_to_srgb_u8(albedo.z);
            base_rgba[off + 3] = 255;

            let ao_b = (ao * 255.0).round() as u8;
            let rough_b = (rough * 255.0).round() as u8;
            mr_rgba[off] = ao_b;
            mr_rgba[off + 1] = rough_b;
            mr_rgba[off + 2] = 0;
            mr_rgba[off + 3] = 255;

            ao_rgba[off] = ao_b;
            ao_rgba[off + 1] = ao_b;
            ao_rgba[off + 2] = ao_b;
            ao_rgba[off + 3] = 255;
        }
    }

    // Tangent-space detail normal map (OpenGL green-up: +T = +px, +B = -py).
    let mut norm_rgba = vec![0u8; count * 4];
    let strength = cfg.normal_strength.clamp(0.0, 8.0);
    for py in 0..h {
        let ym = py.saturating_sub(1);
        let yp = (py + 1).min(h - 1);
        for px in 0..w {
            let xm = px.saturating_sub(1);
            let xp = (px + 1).min(w - 1);

            let hl = detail_height[(py * w + xm) as usize];
            let hr = detail_height[(py * w + xp) as usize];
            let hu = detail_height[(ym * w + px) as usize];
            let hd = detail_height[(yp * w + px) as usize];

            let dh_dt = (hr - hl) * 0.5 * strength;
            let dh_db = (hu - hd) * 0.5 * strength;
            let n = Vec3::new(-dh_dt, -dh_db, 1.0)
                .try_normalize()
                .unwrap_or(Vec3::Z);

            let off = ((py * w + px) * 4) as usize;
            norm_rgba[off] = ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            norm_rgba[off + 1] = ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            norm_rgba[off + 2] = ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            norm_rgba[off + 3] = 255;
        }
    }

    TerrainPbrMaps {
        splatmap,
        base_color: Texture {
            name: "terrain_base_color".to_owned(),
            width: w,
            height: h,
            srgb: true,
            rgba8: base_rgba,
        },
        metallic_roughness: Texture {
            name: "terrain_metallic_roughness".to_owned(),
            width: w,
            height: h,
            srgb: false,
            rgba8: mr_rgba,
        },
        normal: Texture {
            name: "terrain_normal".to_owned(),
            width: w,
            height: h,
            srgb: false,
            rgba8: norm_rgba,
        },
        ao: Texture {
            name: "terrain_ao".to_owned(),
            width: w,
            height: h,
            srgb: false,
            rgba8: ao_rgba,
        },
        heightmap: hf.to_heightmap_texture(),
    }
}
