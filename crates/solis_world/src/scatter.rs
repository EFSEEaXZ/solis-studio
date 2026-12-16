//! Deterministic Bridson Poisson-disk prop scattering on [`Heightfield`] with slope,
//! height, biome splatmap filtering, normal alignment and slope-aware terrain grounding.

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use solis_core::graph::Transform;

use crate::biome::{SplatChannel, Splatmap};
use crate::noise::Rng;
use crate::terrain::Heightfield;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScatterConfig {
    pub seed: u64,
    pub min_distance: f32,
    pub max_count: usize,
    /// Normalized terrain elevation bounds `[0, 1]`.
    pub min_height_frac: f32,
    pub max_height_frac: f32,
    pub max_slope_deg: f32,
    pub biome_mask: Option<SplatChannel>,
    pub min_biome_weight: f32,
    /// 0.0 = vertical (+Y), 1.0 = full terrain normal alignment.
    pub align_to_normal: f32,
    pub scale_range: [f32; 2],
    pub sink_offset: f32,
    pub footprint_radius: f32,
    /// Local-space bottom Y of the prop mesh (shifted to sit at terrain Y).
    pub mesh_min_y: f32,
    /// Axis-aligned `[min_x, min_z, max_x, max_z]` exclusion zones (e.g. level blockouts).
    pub exclude_rects: Vec<[f32; 4]>,
    /// Existing 2D positions `[x, z]` from earlier scatter passes to keep clear of.
    pub existing_xz: Vec<[f32; 2]>,
}

impl Default for ScatterConfig {
    fn default() -> Self {
        Self {
            seed: 777,
            min_distance: 2.5,
            max_count: 100,
            min_height_frac: 0.05,
            max_height_frac: 0.90,
            max_slope_deg: 32.0,
            biome_mask: None,
            min_biome_weight: 0.30,
            align_to_normal: 0.35,
            scale_range: [0.80, 1.30],
            sink_offset: 0.06,
            footprint_radius: 0.50,
            mesh_min_y: 0.0,
            exclude_rects: Vec::new(),
            existing_xz: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PropInstance {
    pub transform: Transform,
    pub terrain_y: f32,
    pub slope_deg: f32,
}

fn in_excluded_rect(x: f32, z: f32, rects: &[[f32; 4]]) -> bool {
    rects
        .iter()
        .any(|r| x >= r[0] && x <= r[2] && z >= r[1] && z <= r[3])
}

/// Runs Bridson Poisson-disk sampling over `hf` and returns grounded [`PropInstance`]s.
pub fn scatter_on_terrain(
    hf: &Heightfield,
    splat: Option<&Splatmap>,
    cfg: &ScatterConfig,
) -> Vec<PropInstance> {
    let min_dist = cfg.min_distance.max(0.25);
    let max_count = cfg.max_count;
    if max_count == 0 {
        return Vec::new();
    }

    let (min_h, max_h) = hf.min_max_height();
    let h_span = (max_h - min_h).max(1e-4);
    let max_slope_rad = cfg.max_slope_deg.clamp(0.0, 89.0).to_radians();
    let min_ny = max_slope_rad.cos();
    let align = cfg.align_to_normal.clamp(0.0, 1.0);
    let s_lo = cfg.scale_range[0].max(0.05);
    let s_hi = cfg.scale_range[1].max(s_lo);

    let margin = (min_dist * 0.6).min(hf.size_xz[0].min(hf.size_xz[1]) * 0.15);
    let x_min = -0.5 * hf.size_xz[0] + margin;
    let x_max = 0.5 * hf.size_xz[0] - margin;
    let z_min = -0.5 * hf.size_xz[1] + margin;
    let z_max = 0.5 * hf.size_xz[1] - margin;
    if x_min >= x_max || z_min >= z_max {
        return Vec::new();
    }

    let cell_size = (min_dist / std::f32::consts::SQRT_2).max(0.1);
    let gw = (((x_max - x_min) / cell_size).ceil() as usize).max(1);
    let gd = (((z_max - z_min) / cell_size).ceil() as usize).max(1);
    let mut grid: Vec<Vec<usize>> = vec![Vec::new(); gw * gd];
    let mut all_pts: Vec<[f32; 2]> = Vec::new();

    for &[ex, ez] in &cfg.existing_xz {
        if ex >= x_min - min_dist
            && ex <= x_max + min_dist
            && ez >= z_min - min_dist
            && ez <= z_max + min_dist
        {
            let cx =
                (((ex - x_min) / cell_size).floor() as isize).clamp(0, gw as isize - 1) as usize;
            let cz =
                (((ez - z_min) / cell_size).floor() as isize).clamp(0, gd as isize - 1) as usize;
            let idx = all_pts.len();
            all_pts.push([ex, ez]);
            grid[cz * gw + cx].push(idx);
        }
    }

    let can_place = |x: f32, z: f32, grid: &[Vec<usize>], pts: &[[f32; 2]]| -> bool {
        if x < x_min || x > x_max || z < z_min || z > z_max {
            return false;
        }
        if in_excluded_rect(x, z, &cfg.exclude_rects) {
            return false;
        }
        let cx = (((x - x_min) / cell_size) as isize).clamp(0, gw as isize - 1);
        let cz = (((z - z_min) / cell_size) as isize).clamp(0, gd as isize - 1);
        let d2_min = min_dist * min_dist;
        for dz in -2..=2 {
            let nz = cz + dz;
            if nz < 0 || nz >= gd as isize {
                continue;
            }
            for dx in -2..=2 {
                let nx = cx + dx;
                if nx < 0 || nx >= gw as isize {
                    continue;
                }
                for &pi in &grid[nz as usize * gw + nx as usize] {
                    let p = pts[pi];
                    let dist2 = (x - p[0]) * (x - p[0]) + (z - p[1]) * (z - p[1]);
                    if dist2 < d2_min {
                        return false;
                    }
                }
            }
        }
        true
    };

    let mut rng = Rng::new(cfg.seed);
    let mut active: Vec<[f32; 2]> = Vec::new();
    let mut out: Vec<PropInstance> = Vec::new();

    // Seed Bridson active list with multiple candidate darts across valid biome/slope zones.
    let mut attempts = 0usize;
    let max_attempts = (max_count * 40).max(512);

    while out.len() < max_count && attempts < max_attempts {
        if active.is_empty() {
            let x = rng.range(x_min, x_max);
            let z = rng.range(z_min, z_max);
            attempts += 1;
            if let Some(inst) = try_accept(
                hf, splat, cfg, x, z, min_h, h_span, min_ny, align, s_lo, s_hi, &mut rng,
                &can_place, &grid, &all_pts,
            ) {
                let cx = (((x - x_min) / cell_size) as usize).min(gw - 1);
                let cz = (((z - z_min) / cell_size) as usize).min(gd - 1);
                let idx = all_pts.len();
                all_pts.push([x, z]);
                grid[cz * gw + cx].push(idx);
                active.push([x, z]);
                out.push(inst);
            }
            continue;
        }

        let pick = (rng.next_u64() as usize) % active.len();
        let base = active[pick];
        let mut found = false;
        for _ in 0..24 {
            attempts += 1;
            let ang = rng.f32() * std::f32::consts::TAU;
            let r = rng.range(min_dist, min_dist * 2.0);
            let x = base[0] + ang.cos() * r;
            let z = base[1] + ang.sin() * r;
            if let Some(inst) = try_accept(
                hf, splat, cfg, x, z, min_h, h_span, min_ny, align, s_lo, s_hi, &mut rng,
                &can_place, &grid, &all_pts,
            ) {
                let cx = (((x - x_min) / cell_size) as usize).min(gw - 1);
                let cz = (((z - z_min) / cell_size) as usize).min(gd - 1);
                let idx = all_pts.len();
                all_pts.push([x, z]);
                grid[cz * gw + cx].push(idx);
                active.push([x, z]);
                out.push(inst);
                found = true;
                if out.len() >= max_count {
                    break;
                }
            }
        }
        if !found {
            active.swap_remove(pick);
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn try_accept<F>(
    hf: &Heightfield,
    splat: Option<&Splatmap>,
    cfg: &ScatterConfig,
    x: f32,
    z: f32,
    min_h: f32,
    h_span: f32,
    min_ny: f32,
    align: f32,
    s_lo: f32,
    s_hi: f32,
    rng: &mut Rng,
    can_place: &F,
    grid: &[Vec<usize>],
    all_pts: &[[f32; 2]],
) -> Option<PropInstance>
where
    F: Fn(f32, f32, &[Vec<usize>], &[[f32; 2]]) -> bool,
{
    if !can_place(x, z, grid, all_pts) {
        return None;
    }
    let (h, n) = hf.sample_surface(x, z);
    let h_frac = (h - min_h) / h_span;
    if h_frac < cfg.min_height_frac || h_frac > cfg.max_height_frac {
        return None;
    }
    if n.y < min_ny {
        return None;
    }
    if let (Some(ch), Some(sp)) = (cfg.biome_mask, splat) {
        let u = ((x + 0.5 * hf.size_xz[0]) / hf.size_xz[0]).clamp(0.0, 1.0);
        let v = ((z + 0.5 * hf.size_xz[1]) / hf.size_xz[1]).clamp(0.0, 1.0);
        let w = sp.sample_weights(u, v)[ch as usize];
        if w < cfg.min_biome_weight {
            return None;
        }
    }

    let scale = rng.range(s_lo, s_hi);
    let yaw = rng.range(0.0, std::f32::consts::TAU);
    let tilt = Quat::IDENTITY.slerp(Quat::from_rotation_arc(Vec3::Y, n), align);
    let rot = (tilt * Quat::from_rotation_y(yaw)).normalize();

    // Sink uphill/downhill footprint into steep slopes so no corner ever hovers in midair.
    let slope_sin = (1.0 - n.y * n.y).max(0.0).sqrt();
    let slope_sink = cfg.footprint_radius.max(0.0) * scale * slope_sin * (1.0 - align * 0.5) * 0.65;
    let total_sink = cfg.sink_offset.max(0.0) * scale + slope_sink;
    let y = h - cfg.mesh_min_y * scale - total_sink;

    let mut tf = Transform::at(Vec3::new(x, y, z));
    tf.set_rotation(rot);
    tf.scale = Vec3::splat(scale);

    let slope_deg = n.y.clamp(-1.0, 1.0).acos().to_degrees();
    Some(PropInstance {
        transform: tf,
        terrain_y: h,
        slope_deg,
    })
}
