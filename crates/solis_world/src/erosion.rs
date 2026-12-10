//! Particle-based hydraulic erosion (droplet advection/deposition) and Jacobi thermal erosion.

use serde::{Deserialize, Serialize};

use crate::noise::Rng;
use crate::terrain::Heightfield;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErosionConfig {
    pub seed: u64,
    pub droplets: usize,
    pub max_steps: usize,
    pub inertia: f32,
    pub sediment_capacity: f32,
    pub min_slope: f32,
    pub erode_speed: f32,
    pub deposit_speed: f32,
    pub evaporate_speed: f32,
    pub gravity: f32,
    pub erosion_radius: i32,
    pub thermal_iterations: usize,
    pub talus_angle_deg: f32,
    pub thermal_rate: f32,
}

impl Default for ErosionConfig {
    fn default() -> Self {
        Self {
            seed: 1337,
            droplets: 50_000,
            max_steps: 48,
            inertia: 0.12,
            sediment_capacity: 5.5,
            min_slope: 0.012,
            erode_speed: 0.28,
            deposit_speed: 0.30,
            evaporate_speed: 0.02,
            gravity: 4.0,
            erosion_radius: 3,
            thermal_iterations: 28,
            talus_angle_deg: 36.0,
            thermal_rate: 0.42,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErosionStats {
    pub droplets: usize,
    pub thermal_iterations: usize,
    pub mean_abs_delta: f32,
    pub max_abs_delta: f32,
    pub min_height: f32,
    pub max_height: f32,
}

struct BrushWeight {
    dx: i32,
    dz: i32,
    weight: f32,
}

fn build_brush(radius: i32) -> Vec<BrushWeight> {
    let r = radius.clamp(1, 6);
    let mut raw = Vec::new();
    let mut sum = 0.0f32;
    for dz in -r..=r {
        for dx in -r..=r {
            let d = ((dx * dx + dz * dz) as f32).sqrt();
            if d < r as f32 {
                let w = r as f32 - d;
                sum += w;
                raw.push((dx, dz, w));
            }
        }
    }
    let inv = if sum > 1e-6 { 1.0 / sum } else { 1.0 };
    raw.into_iter()
        .map(|(dx, dz, w)| BrushWeight {
            dx,
            dz,
            weight: w * inv,
        })
        .collect()
}

fn height_and_grad(hf: &Heightfield, gx: f32, gz: f32) -> (f32, f32, f32) {
    let w = hf.width;
    let d = hf.depth;
    let cx = gx.clamp(0.0, (w - 1) as f32);
    let cz = gz.clamp(0.0, (d - 1) as f32);
    let ix = (cx.floor() as usize).min(w - 2);
    let iz = (cz.floor() as usize).min(d - 2);
    let fx = cx - ix as f32;
    let fz = cz - iz as f32;

    let h00 = hf.heights[iz * w + ix];
    let h10 = hf.heights[iz * w + ix + 1];
    let h01 = hf.heights[(iz + 1) * w + ix];
    let h11 = hf.heights[(iz + 1) * w + ix + 1];

    let grad_x = (h10 - h00) * (1.0 - fz) + (h11 - h01) * fz;
    let grad_z = (h01 - h00) * (1.0 - fx) + (h11 - h10) * fx;
    let h = h00 * (1.0 - fx) * (1.0 - fz)
        + h10 * fx * (1.0 - fz)
        + h01 * (1.0 - fx) * fz
        + h11 * fx * fz;
    (h, grad_x, grad_z)
}

fn deposit_bilinear(hf: &mut Heightfield, gx: f32, gz: f32, amount: f32) {
    if !amount.is_finite() || amount <= 0.0 {
        return;
    }
    let w = hf.width;
    let ix = (gx.floor() as usize).min(w - 2);
    let iz = (gz.floor() as usize).min(hf.depth - 2);
    let fx = (gx - ix as f32).clamp(0.0, 1.0);
    let fz = (gz - iz as f32).clamp(0.0, 1.0);
    let weights = [
        (iz * w + ix, (1.0 - fx) * (1.0 - fz)),
        (iz * w + ix + 1, fx * (1.0 - fz)),
        ((iz + 1) * w + ix, (1.0 - fx) * fz),
        ((iz + 1) * w + ix + 1, fx * fz),
    ];
    for (idx, wt) in weights {
        let delta = amount * wt;
        hf.heights[idx] = (hf.heights[idx] + delta).clamp(-2000.0, 2000.0);
        hf.deposit[idx] += delta;
    }
}

/// Applies particle-based hydraulic erosion followed by Jacobi thermal talus erosion.
pub fn erode_heightfield(hf: &mut Heightfield, cfg: &ErosionConfig) -> ErosionStats {
    let orig = hf.heights.clone();
    let w = hf.width;
    let d = hf.depth;
    let (cell_x, cell_z) = hf.cell_size_xz();
    let cell = 0.5 * (cell_x + cell_z);
    let brush = build_brush(cfg.erosion_radius);
    let mut rng = Rng::new(cfg.seed ^ hf.seed);

    let inertia = cfg.inertia.clamp(0.0, 0.98);
    let min_slope = cfg.min_slope.max(1e-4);
    let erode_speed = cfg.erode_speed.clamp(0.0, 1.0);
    let deposit_speed = cfg.deposit_speed.clamp(0.0, 1.0);
    let evap = cfg.evaporate_speed.clamp(0.001, 0.5);
    let cap_mul = cfg.sediment_capacity.max(0.1);
    let grav = cfg.gravity.max(0.1);

    // 1. Hydraulic droplet simulation.
    for _ in 0..cfg.droplets {
        let mut px = rng.range(1.0, (w - 2) as f32);
        let mut pz = rng.range(1.0, (d - 2) as f32);
        let mut dx = 0.0f32;
        let mut dz = 0.0f32;
        let mut speed = 1.0f32;
        let mut water = 1.0f32;
        let mut sediment = 0.0f32;

        for _step in 0..cfg.max_steps.max(1) {
            let (old_h, gx, gz) = height_and_grad(hf, px, pz);
            if !old_h.is_finite() || !gx.is_finite() || !gz.is_finite() {
                break;
            }
            // Convert gradient to grid-unit slope so cell aspect is accounted for.
            let grad_x = gx / cell_x.max(1e-4);
            let grad_z = gz / cell_z.max(1e-4);

            dx = dx * inertia - grad_x * (1.0 - inertia);
            dz = dz * inertia - grad_z * (1.0 - inertia);
            let len = (dx * dx + dz * dz).sqrt();
            if len > 1e-6 {
                dx /= len;
                dz /= len;
            } else {
                let ang = rng.f32() * std::f32::consts::TAU;
                dx = ang.cos();
                dz = ang.sin();
            }

            let nx = px + dx;
            let nz = pz + dz;
            if nx < 0.5 || nx >= (w - 1) as f32 - 0.5 || nz < 0.5 || nz >= (d - 1) as f32 - 0.5 {
                deposit_bilinear(hf, px, pz, sediment * 0.5);
                break;
            }

            let (new_h, _, _) = height_and_grad(hf, nx, nz);
            let delta_h = (new_h - old_h) / cell.max(1e-4);
            let capacity = (-delta_h).max(min_slope) * speed * water * cap_mul;

            if sediment > capacity || delta_h > 0.0 {
                let amount = if delta_h > 0.0 {
                    (delta_h * cell).min(sediment)
                } else {
                    (sediment - capacity) * deposit_speed
                }
                .max(0.0);
                sediment = (sediment - amount).max(0.0);
                deposit_bilinear(hf, px, pz, amount);
            } else {
                let erode_amt = ((capacity - sediment) * erode_speed)
                    .min((-delta_h * cell).max(0.0))
                    .max(0.0);
                let cx = px.round() as i32;
                let cz = pz.round() as i32;
                let mut total_eroded = 0.0f32;
                for bw in &brush {
                    let tx = cx + bw.dx;
                    let tz = cz + bw.dz;
                    if tx < 1 || tx >= (w as i32 - 1) || tz < 1 || tz >= (d as i32 - 1) {
                        continue;
                    }
                    let idx = tz as usize * w + tx as usize;
                    let delta = erode_amt * bw.weight;
                    if delta.is_finite() && delta > 0.0 {
                        hf.heights[idx] = (hf.heights[idx] - delta).clamp(-2000.0, 2000.0);
                        hf.flow[idx] += water * bw.weight;
                        total_eroded += delta;
                    }
                }
                sediment += total_eroded;
            }

            speed = (speed * speed + (-delta_h).max(0.0) * grav)
                .sqrt()
                .clamp(0.05, 16.0);
            water *= 1.0 - evap;
            px = nx;
            pz = nz;
            if water < 1e-3 {
                break;
            }
        }
    }

    // 2. Jacobi thermal talus erosion (order-independent, zero scanline bias).
    let talus_tan = cfg.talus_angle_deg.clamp(10.0, 80.0).to_radians().tan();
    let rate = cfg.thermal_rate.clamp(0.01, 0.5);
    let diag = (cell_x * cell_x + cell_z * cell_z).sqrt();
    let nbrs: [(i32, i32, f32); 8] = [
        (-1, 0, cell_x),
        (1, 0, cell_x),
        (0, -1, cell_z),
        (0, 1, cell_z),
        (-1, -1, diag),
        (1, -1, diag),
        (-1, 1, diag),
        (1, 1, diag),
    ];

    let mut delta_buf = vec![0.0f32; w * d];
    for _ in 0..cfg.thermal_iterations {
        delta_buf.fill(0.0);
        for iz in 1..(d - 1) {
            for ix in 1..(w - 1) {
                let idx = iz * w + ix;
                let h = hf.heights[idx];
                if !h.is_finite() {
                    continue;
                }
                let mut max_excess = 0.0f32;
                let mut sum_excess = 0.0f32;
                let mut excesses = [0.0f32; 8];
                for (k, &(ox, oz, dist)) in nbrs.iter().enumerate() {
                    let ni = (iz as i32 + oz) as usize * w + (ix as i32 + ox) as usize;
                    let diff = h - hf.heights[ni];
                    let thresh = dist * talus_tan;
                    if diff > thresh {
                        let ex = diff - thresh;
                        excesses[k] = ex;
                        sum_excess += ex;
                        max_excess = max_excess.max(ex);
                    }
                }
                if sum_excess > 1e-6 {
                    let move_total = rate * 0.5 * max_excess;
                    delta_buf[idx] -= move_total;
                    for (k, &(ox, oz, _)) in nbrs.iter().enumerate() {
                        if excesses[k] > 0.0 {
                            let ni = (iz as i32 + oz) as usize * w + (ix as i32 + ox) as usize;
                            let share = move_total * (excesses[k] / sum_excess);
                            delta_buf[ni] += share;
                            hf.deposit[ni] += share * 0.5;
                        }
                    }
                }
            }
        }
        for (h, &dh) in hf.heights.iter_mut().zip(delta_buf.iter()) {
            let next = *h + dh;
            if next.is_finite() {
                *h = next.clamp(-2000.0, 2000.0);
            }
        }
    }

    let mut sum_abs = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&a, &b) in orig.iter().zip(hf.heights.iter()) {
        let diff = (b - a).abs();
        sum_abs += f64::from(diff);
        max_abs = max_abs.max(diff);
    }
    let (min_height, max_height) = hf.min_max_height();
    ErosionStats {
        droplets: cfg.droplets,
        thermal_iterations: cfg.thermal_iterations,
        mean_abs_delta: (sum_abs / orig.len().max(1) as f64) as f32,
        max_abs_delta: max_abs,
        min_height,
        max_height,
    }
}
