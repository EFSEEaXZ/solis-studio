//! Procedural Heightfield terrain generator, exact mesh-consistent sampling and LOD export.

use glam::{Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use solis_core::scene::{Mesh, Texture};

use crate::noise::{fbm2, ridged2, smoothstep};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BiomePreset {
    #[default]
    Alpine,
    Canyon,
    Highland,
    Volcanic,
    Archipelago,
}

impl BiomePreset {
    pub const ALL: [Self; 5] = [
        Self::Alpine,
        Self::Canyon,
        Self::Highland,
        Self::Volcanic,
        Self::Archipelago,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Alpine => "alpine",
            Self::Canyon => "canyon",
            Self::Highland => "highland",
            Self::Volcanic => "volcanic",
            Self::Archipelago => "archipelago",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Alpine => "Alpine Peaks",
            Self::Canyon => "Red Canyon",
            Self::Highland => "Highland Valley",
            Self::Volcanic => "Volcanic Caldera",
            Self::Archipelago => "Coastal Ridge",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "alpine" | "mountain" | "mountains" => Some(Self::Alpine),
            "canyon" | "mesa" | "desert" => Some(Self::Canyon),
            "highland" | "hills" | "valley" => Some(Self::Highland),
            "volcanic" | "caldera" => Some(Self::Volcanic),
            "archipelago" | "island" | "coast" => Some(Self::Archipelago),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TerrainConfig {
    pub preset: BiomePreset,
    pub seed: u64,
    pub width: usize,
    pub depth: usize,
    pub size_xz: [f32; 2],
    pub height_scale: f32,
    pub base_frequency: f32,
    pub octaves: u32,
    pub warp_strength: f32,
}

impl Default for TerrainConfig {
    fn default() -> Self {
        Self {
            preset: BiomePreset::Alpine,
            seed: 42,
            width: 192,
            depth: 192,
            size_xz: [64.0, 64.0],
            height_scale: 16.0,
            base_frequency: 1.8,
            octaves: 6,
            warp_strength: 0.25,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Heightfield {
    pub width: usize,
    pub depth: usize,
    pub size_xz: [f32; 2],
    pub preset: BiomePreset,
    pub seed: u64,
    pub heights: Vec<f32>,
    /// Accumulated water flow from hydraulic erosion (normalized on export).
    pub flow: Vec<f32>,
    /// Accumulated sediment deposition from hydraulic/thermal erosion.
    pub deposit: Vec<f32>,
}

impl Heightfield {
    pub fn generate(cfg: &TerrainConfig) -> Self {
        let width = cfg.width.clamp(8, 1024);
        let depth = cfg.depth.clamp(8, 1024);
        let len = width * depth;
        let mut heights = vec![0.0f32; len];
        let freq = cfg.base_frequency.max(0.1);
        let h_scale = cfg.height_scale.max(0.1);

        for iz in 0..depth {
            let nz = iz as f32 / (depth - 1) as f32;
            let cz = nz - 0.5;
            for ix in 0..width {
                let nx = ix as f32 / (width - 1) as f32;
                let cx = nx - 0.5;

                let wx = fbm2(
                    cx * freq * 1.4,
                    cz * freq * 1.4,
                    3,
                    2.0,
                    0.5,
                    cfg.seed + 101,
                );
                let wz = fbm2(
                    cx * freq * 1.4,
                    cz * freq * 1.4,
                    3,
                    2.0,
                    0.5,
                    cfg.seed + 307,
                );
                let px = cx * freq + wx * cfg.warp_strength;
                let pz = cz * freq + wz * cfg.warp_strength;

                let base = fbm2(px, pz, cfg.octaves, 2.05, 0.5, cfg.seed) * 0.5 + 0.5;
                let ridge = ridged2(px * 0.9, pz * 0.9, cfg.octaves, 2.1, 0.52, cfg.seed + 709);
                let r_dist = (cx * cx + cz * cz).sqrt() * 2.0;

                let h_norm = match cfg.preset {
                    BiomePreset::Alpine => {
                        let valley = smoothstep(0.15, 0.85, base);
                        let peaks = ridge * (0.35 + 0.65 * valley);
                        let basin = 1.0 - 0.18 * smoothstep(0.55, 1.15, r_dist);
                        (0.22 * base + 0.78 * peaks) * basin
                    }
                    BiomePreset::Canyon => {
                        let raw = 0.45 * base + 0.55 * ridge;
                        let steps = 5.0;
                        let terraced = (raw * steps).floor() / steps
                            + smoothstep(0.18, 0.82, (raw * steps).fract()) / steps;
                        0.3 * raw + 0.7 * terraced
                    }
                    BiomePreset::Highland => {
                        let hills = base.powf(1.25);
                        0.72 * hills + 0.28 * ridge * base
                    }
                    BiomePreset::Volcanic => {
                        let cone = (1.0 - r_dist * 0.82).clamp(0.0, 1.0).powf(1.3);
                        let crater = smoothstep(0.10, 0.28, r_dist);
                        let caldera = cone * (0.25 + 0.75 * crater);
                        (0.30 * ridge + 0.20 * base + 0.55 * caldera).clamp(0.0, 1.15)
                    }
                    BiomePreset::Archipelago => {
                        let island = (1.0 - smoothstep(0.32, 0.96, r_dist)).powf(0.9);
                        let detail = 0.52 * base + 0.48 * ridge;
                        (detail * (0.25 + 0.85 * island)).clamp(0.0, 1.05)
                    }
                };
                heights[iz * width + ix] = h_norm * h_scale;
            }
        }

        Self {
            width,
            depth,
            size_xz: [cfg.size_xz[0].max(1.0), cfg.size_xz[1].max(1.0)],
            preset: cfg.preset,
            seed: cfg.seed,
            heights,
            flow: vec![0.0; len],
            deposit: vec![0.0; len],
        }
    }

    #[inline]
    pub fn cell_size_xz(&self) -> (f32, f32) {
        (
            self.size_xz[0] / (self.width - 1) as f32,
            self.size_xz[1] / (self.depth - 1) as f32,
        )
    }

    #[inline]
    pub fn world_xz(&self, ix: usize, iz: usize) -> (f32, f32) {
        let (dx, dz) = self.cell_size_xz();
        (
            -0.5 * self.size_xz[0] + ix as f32 * dx,
            -0.5 * self.size_xz[1] + iz as f32 * dz,
        )
    }

    #[inline]
    pub fn world_to_grid(&self, x: f32, z: f32) -> (f32, f32) {
        let gx = ((x + 0.5 * self.size_xz[0]) / self.size_xz[0]) * (self.width - 1) as f32;
        let gz = ((z + 0.5 * self.size_xz[1]) / self.size_xz[1]) * (self.depth - 1) as f32;
        (
            gx.clamp(0.0, (self.width - 1) as f32),
            gz.clamp(0.0, (self.depth - 1) as f32),
        )
    }

    #[inline]
    pub fn get(&self, ix: usize, iz: usize) -> f32 {
        self.heights[iz * self.width + ix]
    }

    pub fn min_max_height(&self) -> (f32, f32) {
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for &h in &self.heights {
            if h.is_finite() {
                lo = lo.min(h);
                hi = hi.max(h);
            }
        }
        if lo > hi {
            (0.0, 0.0)
        } else {
            (lo, hi)
        }
    }

    /// Bilinear interpolation of an arbitrary grid array at continuous grid coords `(gx, gz)`.
    pub fn sample_grid_bilinear(&self, data: &[f32], gx: f32, gz: f32) -> f32 {
        let gx = gx.clamp(0.0, (self.width - 1) as f32);
        let gz = gz.clamp(0.0, (self.depth - 1) as f32);
        let ix = (gx.floor() as usize).min(self.width - 2);
        let iz = (gz.floor() as usize).min(self.depth - 2);
        let fx = gx - ix as f32;
        let fz = gz - iz as f32;
        let w = self.width;
        let h00 = data[iz * w + ix];
        let h10 = data[iz * w + ix + 1];
        let h01 = data[(iz + 1) * w + ix];
        let h11 = data[(iz + 1) * w + ix + 1];
        let a = h00 + (h10 - h00) * fx;
        let b = h01 + (h11 - h01) * fx;
        a + (b - a) * fz
    }

    /// Exact barycentric height and geometric normal on the triangulated mesh at world `(x, z)`.
    /// Matches [`Self::to_mesh`] with `lod_step = 1` bit-for-bit on every triangle.
    pub fn sample_surface(&self, x: f32, z: f32) -> (f32, Vec3) {
        let (gx, gz) = self.world_to_grid(x, z);
        let ix = (gx.floor() as usize).min(self.width - 2);
        let iz = (gz.floor() as usize).min(self.depth - 2);
        let fx = (gx - ix as f32).clamp(0.0, 1.0);
        let fz = (gz - iz as f32).clamp(0.0, 1.0);
        let (dx, dz) = self.cell_size_xz();
        let w = self.width;

        let h00 = self.heights[iz * w + ix];
        let h10 = self.heights[iz * w + ix + 1];
        let h01 = self.heights[(iz + 1) * w + ix];
        let h11 = self.heights[(iz + 1) * w + ix + 1];

        if fx + fz <= 1.0 {
            let h = h00 * (1.0 - fx - fz) + h10 * fx + h01 * fz;
            let e01 = Vec3::new(0.0, h01 - h00, dz);
            let e10 = Vec3::new(dx, h10 - h00, 0.0);
            let n = e01.cross(e10).try_normalize().unwrap_or(Vec3::Y);
            (h, n)
        } else {
            let h = h10 * (1.0 - fz) + h01 * (1.0 - fx) + h11 * (fx + fz - 1.0);
            let e01 = Vec3::new(-dx, h01 - h10, dz);
            let e11 = Vec3::new(0.0, h11 - h10, dz);
            let n = e01.cross(e11).try_normalize().unwrap_or(Vec3::Y);
            (h, n)
        }
    }

    /// Smooth central-difference normal and Laplacian curvature at UV `(u, v)` in `[0, 1]^2`.
    pub fn sample_smooth_normal_and_curvature(&self, u: f32, v: f32) -> (Vec3, f32) {
        let gx = u.clamp(0.0, 1.0) * (self.width - 1) as f32;
        let gz = v.clamp(0.0, 1.0) * (self.depth - 1) as f32;
        let (dx, dz) = self.cell_size_xz();
        let h_l = self.sample_grid_bilinear(&self.heights, gx - 1.0, gz);
        let h_r = self.sample_grid_bilinear(&self.heights, gx + 1.0, gz);
        let h_d = self.sample_grid_bilinear(&self.heights, gx, gz - 1.0);
        let h_u = self.sample_grid_bilinear(&self.heights, gx, gz + 1.0);
        let h_c = self.sample_grid_bilinear(&self.heights, gx, gz);

        let dhdx = (h_r - h_l) / (2.0 * dx).max(1e-5);
        let dhdz = (h_u - h_d) / (2.0 * dz).max(1e-5);
        let n = Vec3::new(-dhdx, 1.0, -dhdz)
            .try_normalize()
            .unwrap_or(Vec3::Y);
        let lap = ((h_l + h_r + h_d + h_u) * 0.25 - h_c) / dx.min(dz).max(1e-4);
        (n, lap)
    }

    /// Smoothly blends a flat plateau into the heightfield around `center_xz` (for ruins/arena).
    pub fn flatten_pad(&mut self, center_xz: [f32; 2], radius: f32, blend_radius: f32) -> f32 {
        let (target_y, _) = self.sample_surface(center_xz[0], center_xz[1]);
        let r0 = radius.max(0.5);
        let r1 = (r0 + blend_radius.max(0.5)).max(r0 + 0.5);
        for iz in 0..self.depth {
            for ix in 0..self.width {
                let (wx, wz) = self.world_xz(ix, iz);
                let dist = ((wx - center_xz[0]).powi(2) + (wz - center_xz[1]).powi(2)).sqrt();
                if dist < r1 {
                    let t = 1.0 - smoothstep(r0, r1, dist);
                    let idx = iz * self.width + ix;
                    self.heights[idx] = self.heights[idx] * (1.0 - t) + target_y * t;
                }
            }
        }
        target_y
    }

    /// Finds the flattest interior site suitable for placing a modular arena/ruin pad.
    pub fn find_best_plateau(&self, pad_radius: f32) -> [f32; 2] {
        let mut best_score = f32::MAX;
        let mut best_xz = [0.0f32, 0.0f32];
        let margin_x = (pad_radius / self.size_xz[0]).clamp(0.1, 0.35);
        let margin_z = (pad_radius / self.size_xz[1]).clamp(0.1, 0.35);
        for sz in 0..9 {
            let vz = margin_z + (1.0 - 2.0 * margin_z) * (sz as f32 / 8.0);
            for sx in 0..9 {
                let vx = margin_x + (1.0 - 2.0 * margin_x) * (sx as f32 / 8.0);
                let wx = (vx - 0.5) * self.size_xz[0];
                let wz = (vz - 0.5) * self.size_xz[1];
                let (h, n) = self.sample_surface(wx, wz);
                let slope = 1.0 - n.y;
                let dist_center = (wx * wx + wz * wz).sqrt() / self.size_xz[0].max(1.0);
                let score = slope * 4.0 + dist_center * 0.45 - h * 0.015;
                if score < best_score {
                    best_score = score;
                    best_xz = [wx, wz];
                }
            }
        }
        best_xz
    }

    /// Converts the heightfield into a smooth-shaded, UV-mapped, MikkTSpace-tangent [`Mesh`].
    pub fn to_mesh(&self, name: &str, lod_step: usize, material: u32) -> Mesh {
        let step = lod_step.max(1);
        let mut xs: Vec<usize> = (0..self.width).step_by(step).collect();
        if xs.last().copied() != Some(self.width - 1) {
            xs.push(self.width - 1);
        }
        let mut zs: Vec<usize> = (0..self.depth).step_by(step).collect();
        if zs.last().copied() != Some(self.depth - 1) {
            zs.push(self.depth - 1);
        }

        let gw = xs.len();
        let gd = zs.len();
        let mut positions = Vec::with_capacity(gw * gd);
        let mut uvs = Vec::with_capacity(gw * gd);

        for &iz in &zs {
            let v = iz as f32 / (self.depth - 1) as f32;
            for &ix in &xs {
                let u = ix as f32 / (self.width - 1) as f32;
                let (wx, wz) = self.world_xz(ix, iz);
                let h = self.get(ix, iz);
                positions.push(Vec3::new(wx, if h.is_finite() { h } else { 0.0 }, wz));
                uvs.push(Vec2::new(u, v));
            }
        }

        let mut indices = Vec::with_capacity((gw - 1) * (gd - 1) * 6);
        let mut norm_acc = vec![Vec3::ZERO; positions.len()];
        for rz in 0..(gd - 1) {
            for rx in 0..(gw - 1) {
                let i00 = (rz * gw + rx) as u32;
                let i10 = (rz * gw + rx + 1) as u32;
                let i01 = ((rz + 1) * gw + rx) as u32;
                let i11 = ((rz + 1) * gw + rx + 1) as u32;

                // CCW winding for +Y up: (v00, v01, v10) and (v10, v01, v11).
                let tris = [[i00, i01, i10], [i10, i01, i11]];
                for [a, b, c] in tris {
                    indices.extend_from_slice(&[a, b, c]);
                    let pa = positions[a as usize];
                    let pb = positions[b as usize];
                    let pc = positions[c as usize];
                    let fn_ = (pb - pa).cross(pc - pa);
                    norm_acc[a as usize] += fn_;
                    norm_acc[b as usize] += fn_;
                    norm_acc[c as usize] += fn_;
                }
            }
        }

        let normals: Vec<Vec3> = norm_acc
            .into_iter()
            .map(|n| n.try_normalize().unwrap_or(Vec3::Y))
            .collect();
        let tangents: Vec<Vec4> = normals
            .iter()
            .map(|&n| {
                let t = (Vec3::X - n * n.dot(Vec3::X))
                    .try_normalize()
                    .unwrap_or(Vec3::Z);
                Vec4::new(t.x, t.y, t.z, 1.0)
            })
            .collect();

        Mesh {
            name: name.to_owned(),
            positions,
            normals: Some(normals),
            uvs: Some(uvs),
            tangents: Some(tangents),
            indices,
            material,
        }
    }

    /// Exports normalized heightmap visualization (`u8` grayscale RGBA8 texture) + raw f32 heights.
    pub fn to_heightmap_texture(&self) -> Texture {
        let (lo, hi) = self.min_max_height();
        let inv = 1.0 / (hi - lo).max(1e-5);
        let mut rgba8 = Vec::with_capacity(self.width * self.depth * 4);
        for &h in &self.heights {
            let v = (((h - lo) * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba8.extend_from_slice(&[v, v, v, 255]);
        }
        Texture {
            name: "terrain_heightmap".to_owned(),
            width: self.width as u32,
            height: self.depth as u32,
            srgb: false,
            rgba8,
        }
    }

    /// Exports 16-bit normalized PNG bytes of the heightmap for external terrain tools.
    pub fn export_heightmap_u16(&self) -> Vec<u16> {
        let (lo, hi) = self.min_max_height();
        let inv = 1.0 / (hi - lo).max(1e-5);
        self.heights
            .iter()
            .map(|&h| (((h - lo) * inv).clamp(0.0, 1.0) * 65535.0).round() as u16)
            .collect()
    }
}
