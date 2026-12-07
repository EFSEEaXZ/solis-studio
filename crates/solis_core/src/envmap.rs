//! Equirectangular HDRI environment with a 2D CDF for importance sampling.
//!
//! Mapping is the Cycles one (`kernel/camera/projection.h`, range (-2pi, pi, -pi, pi)):
//! with a Blender Z-up direction `b`, `u = 0.5 - atan2(b.y, b.x) / 2pi` and
//! `v = 1 - acos(b.z) / pi` (v = 1 is the top image row). Our scene is Y-up, so
//! `b = (x, -z, y)`. `rotation` is the Z angle of a Blender Mapping node (POINT) placed
//! before the Environment Texture node: the lookup uses `Rz(rotation) * b`.
//! The WGSL mirror is `solis_gpu/src/shaders/env.wgsl`.
//!
//! ```
//! use solis_core::envmap::{dir_to_image, EnvMap};
//! use glam::Vec3;
//! // Blender +X (ours +X) is the image centre column, zenith is the top row.
//! let (fx, _, _) = dir_to_image(Vec3::X, 0.0, 64, 32);
//! assert!((fx - 32.0).abs() < 1e-4);
//! let (_, fy, _) = dir_to_image(Vec3::Y, 0.0, 64, 32);
//! assert!(fy.abs() < 1e-4);
//! let env = EnvMap::constant(8, 4, [1.0, 1.0, 1.0]);
//! assert_eq!(env.width, 8);
//! ```

use std::f32::consts::PI;
use std::path::Path;

use glam::Vec3;

/// Linear RGB equirectangular image, row 0 = top (as stored in the file).
#[derive(Debug, Clone, PartialEq)]
pub struct EnvMap {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 3]>,
}

/// Piecewise-constant 2D distribution over the image pixels.
/// `marginal` has `height + 1` entries, `conditional` `height * (width + 1)`; both are
/// inclusive CDFs that start at 0 and end at 1 (rows with zero weight stay uniform).
#[derive(Debug, Clone, PartialEq)]
pub struct EnvDistribution {
    pub marginal: Vec<f32>,
    pub conditional: Vec<f32>,
    /// Sum of the sampling weights; 0 means the map is black (no env sampling).
    pub total_weight: f64,
}

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Error type for HDR loading.
#[derive(Debug)]
pub struct EnvError(pub String);

impl std::fmt::Display for EnvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EnvError {}

impl EnvMap {
    /// Uniform environment (tests and fallbacks).
    pub fn constant(width: u32, height: u32, rgb: [f32; 3]) -> Self {
        Self {
            width,
            height,
            pixels: vec![rgb; (width * height) as usize],
        }
    }

    /// Loads a Radiance `.hdr` (or any format the `image` crate decodes to float).
    pub fn load(path: &Path) -> Result<Self, EnvError> {
        let img = image::open(path)
            .map_err(|e| EnvError(format!("cannot read {}: {e}", path.display())))?
            .into_rgb32f();
        let (width, height) = img.dimensions();
        if width < 2 || height < 2 {
            return Err(EnvError(format!("{} is too small", path.display())));
        }
        let pixels = img
            .as_raw()
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p.map(|x| if x.is_finite() { x.max(0.0) } else { 0.0 }))
            .collect();
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    fn texel(&self, x: i64, y: i64) -> [f32; 3] {
        let w = i64::from(self.width);
        let h = i64::from(self.height);
        let xi = x.rem_euclid(w);
        let yi = y.clamp(0, h - 1);
        self.pixels[(yi * w + xi) as usize]
    }

    /// Bilinear radiance in direction `d` (pixel centres at +0.5, wrap in x, clamp in y).
    pub fn eval(&self, d: Vec3, rotation: f32) -> [f32; 3] {
        let (fx, fy, _) = dir_to_image(d, rotation, self.width, self.height);
        let (x, y) = (fx - 0.5, fy - 0.5);
        let (x0, y0) = (x.floor(), y.floor());
        let (tx, ty) = (x - x0, y - y0);
        let (xi, yi) = (x0 as i64, y0 as i64);
        let mut out = [0.0f32; 3];
        for (dx, dy, w) in [
            (0, 0, (1.0 - tx) * (1.0 - ty)),
            (1, 0, tx * (1.0 - ty)),
            (0, 1, (1.0 - tx) * ty),
            (1, 1, tx * ty),
        ] {
            let t = self.texel(xi + dx, yi + dy);
            for (o, c) in out.iter_mut().zip(t) {
                *o += w * c;
            }
        }
        out
    }

    /// Sampling weights: max luminance of the 3x3 neighbourhood (covers the bilinear
    /// footprint, so the pdf is never 0 where `eval` is not) times sin(theta).
    pub fn distribution(&self) -> EnvDistribution {
        let (w, h) = (self.width as usize, self.height as usize);
        let lum: Vec<f32> = self.pixels.iter().map(|&p| luminance(p)).collect();
        let mut marginal = Vec::with_capacity(h + 1);
        let mut conditional = Vec::with_capacity(h * (w + 1));
        let mut row_sums = Vec::with_capacity(h);
        for y in 0..h {
            let sin_t = (PI * (y as f32 + 0.5) / h as f32).sin();
            let mut acc = 0.0f64;
            let start = conditional.len();
            conditional.push(0.0);
            for x in 0..w {
                let mut m = 0.0f32;
                for dy in -1i64..=1 {
                    let yy = (y as i64 + dy).clamp(0, h as i64 - 1) as usize;
                    for dx in -1i64..=1 {
                        let xx = (x as i64 + dx).rem_euclid(w as i64) as usize;
                        m = m.max(lum[yy * w + xx]);
                    }
                }
                acc += f64::from(m * sin_t);
                conditional.push(acc as f32);
            }
            normalize_cdf(&mut conditional[start..], acc);
            row_sums.push(acc);
        }
        let total: f64 = row_sums.iter().sum();
        marginal.push(0.0);
        let mut acc = 0.0f64;
        for s in &row_sums {
            acc += s;
            marginal.push(acc as f32);
        }
        normalize_cdf(&mut marginal, total);
        EnvDistribution {
            marginal,
            conditional,
            total_weight: total,
        }
    }
}

/// Scales an unnormalized running sum to [0, 1]; a zero total becomes uniform.
fn normalize_cdf(cdf: &mut [f32], total: f64) {
    let n = cdf.len().saturating_sub(1).max(1);
    for (i, c) in cdf.iter_mut().enumerate() {
        *c = if total > 0.0 {
            (f64::from(*c) / total) as f32
        } else {
            i as f32 / n as f32
        };
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }
}

/// Blender Z-up direction after the Mapping rotation.
fn to_blender(d: Vec3, rotation: f32) -> Vec3 {
    let b = Vec3::new(d.x, -d.z, d.y);
    let (s, c) = rotation.sin_cos();
    Vec3::new(c * b.x - s * b.y, s * b.x + c * b.y, b.z)
}

fn from_blender(b: Vec3, rotation: f32) -> Vec3 {
    let (s, c) = rotation.sin_cos();
    let r = Vec3::new(c * b.x + s * b.y, -s * b.x + c * b.y, b.z);
    Vec3::new(r.x, r.z, -r.y)
}

/// Continuous image coordinates `(fx, fy_from_top, sin_theta)` of direction `d`.
pub fn dir_to_image(d: Vec3, rotation: f32, width: u32, height: u32) -> (f32, f32, f32) {
    let b = to_blender(d.normalize_or_zero(), rotation);
    let u = 0.5 - b.y.atan2(b.x) / (2.0 * PI);
    let theta = b.z.clamp(-1.0, 1.0).acos();
    let fx = u.rem_euclid(1.0) * width as f32;
    let fy = theta / PI * height as f32;
    (fx, fy, theta.sin())
}

/// Direction for continuous image coordinates (inverse of [`dir_to_image`]).
pub fn image_to_dir(fx: f32, fy: f32, rotation: f32, width: u32, height: u32) -> Vec3 {
    let phi = (0.5 - fx / width as f32) * 2.0 * PI;
    let theta = fy / height as f32 * PI;
    let b = Vec3::new(
        theta.sin() * phi.cos(),
        theta.sin() * phi.sin(),
        theta.cos(),
    );
    from_blender(b, rotation)
}

/// Index `i` with `cdf[i] <= u < cdf[i + 1]` (binary search, same as WGSL).
fn find_interval(cdf: &[f32], u: f32) -> usize {
    let (mut lo, mut hi) = (0usize, cdf.len().saturating_sub(2));
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if cdf[mid] <= u {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

impl EnvDistribution {
    /// Samples a direction; returns `(direction, solid-angle pdf)`.
    pub fn sample(&self, env: &EnvMap, rotation: f32, u: [f32; 2]) -> (Vec3, f32) {
        let (w, h) = (env.width as usize, env.height as usize);
        let row = find_interval(&self.marginal, u[0]);
        let (m0, m1) = (self.marginal[row], self.marginal[row + 1]);
        let ty = ((u[0] - m0) / (m1 - m0).max(1e-12)).clamp(0.0, 0.999_999);
        let cond = &self.conditional[row * (w + 1)..(row + 1) * (w + 1)];
        let col = find_interval(cond, u[1]);
        let (c0, c1) = (cond[col], cond[col + 1]);
        let tx = ((u[1] - c0) / (c1 - c0).max(1e-12)).clamp(0.0, 0.999_999);
        let (fx, fy) = (col as f32 + tx, row as f32 + ty);
        let d = image_to_dir(fx, fy, rotation, env.width, env.height);
        let sin_t = (fy / h as f32 * PI).sin();
        let p = (m1 - m0) * (c1 - c0) * (w * h) as f32;
        (d, p / (2.0 * PI * PI * sin_t.max(1e-6)))
    }

    /// Solid-angle pdf of [`EnvDistribution::sample`] producing direction `d`.
    pub fn pdf(&self, env: &EnvMap, rotation: f32, d: Vec3) -> f32 {
        let (w, h) = (env.width as usize, env.height as usize);
        let (fx, fy, sin_t) = dir_to_image(d, rotation, env.width, env.height);
        let col = (fx as usize).min(w - 1);
        let row = (fy as usize).min(h - 1);
        let pm = self.marginal[row + 1] - self.marginal[row];
        let base = row * (w + 1);
        let pc = self.conditional[base + col + 1] - self.conditional[base + col];
        pm * pc * (w * h) as f32 / (2.0 * PI * PI * sin_t.max(1e-6))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash(i: u32) -> f32 {
        let v = crate::sobol::pcg(i);
        (v >> 8) as f32 / 16_777_216.0
    }

    fn spotty(w: u32, h: u32) -> EnvMap {
        let mut env = EnvMap::constant(w, h, [0.05, 0.05, 0.05]);
        env.pixels[(5 * w + 20) as usize] = [400.0, 300.0, 200.0];
        env.pixels[(12 * w + 3) as usize] = [0.0, 50.0, 0.0];
        env
    }

    #[test]
    fn round_trip_with_rotation() {
        for (i, rot) in [0.0f32, 0.7, -2.1, 3.0].into_iter().enumerate() {
            for k in 0..64u32 {
                let fx = hash(k * 7 + i as u32) * 64.0;
                let fy = 0.5 + hash(k * 13 + 1) * 31.0;
                let d = image_to_dir(fx, fy, rot, 64, 32);
                let (gx, gy, _) = dir_to_image(d, rot, 64, 32);
                let dx = (gx - fx).abs().min(64.0 - (gx - fx).abs());
                assert!(
                    dx < 1e-2 && (gy - fy).abs() < 1e-2,
                    "{fx} {fy} -> {gx} {gy}"
                );
            }
        }
    }

    #[test]
    fn rotation_matches_blender_mapping_z() {
        // Rz(90 deg) maps Blender +X to +Y, so the lookup for ours +X lands on u = 0.25.
        let (fx, _, _) = dir_to_image(Vec3::X, PI / 2.0, 100, 50);
        assert!((fx - 25.0).abs() < 1e-3, "{fx}");
        // Blender +Y is ours -Z: u = 0.25 without rotation.
        let (fx, _, _) = dir_to_image(Vec3::NEG_Z, 0.0, 100, 50);
        assert!((fx - 25.0).abs() < 1e-3, "{fx}");
    }

    #[test]
    fn pdf_matches_sample_and_integrates_to_one() {
        let env = spotty(32, 16);
        let dist = env.distribution();
        for rot in [0.0f32, 1.3] {
            for k in 0..2000u32 {
                let (d, p) = dist.sample(&env, rot, [hash(2 * k), hash(2 * k + 1)]);
                let q = dist.pdf(&env, rot, d);
                assert!((p - q).abs() <= 2e-3 * p.max(1.0), "{p} vs {q}");
            }
        }
        // Midpoint quadrature over the sphere in (u, v).
        let n = 256u32;
        let mut integral = 0.0f64;
        for j in 0..n {
            for i in 0..2 * n {
                let fx = (i as f32 + 0.5) / (2 * n) as f32 * 32.0;
                let fy = (j as f32 + 0.5) / n as f32 * 16.0;
                let d = image_to_dir(fx, fy, 0.0, 32, 16);
                let theta = (j as f64 + 0.5) / f64::from(n) * std::f64::consts::PI;
                let dw = theta.sin() * (std::f64::consts::PI / f64::from(n)).powi(2);
                integral += f64::from(dist.pdf(&env, 0.0, d)) * dw;
            }
        }
        assert!((integral - 1.0).abs() < 1e-2, "{integral}");
    }

    #[test]
    fn importance_sampling_estimates_irradiance() {
        // E = integral L(w) cos(w, up) dw over the upper hemisphere, by IS vs quadrature.
        let env = spotty(32, 16);
        let dist = env.distribution();
        let lum = |c: [f32; 3]| f64::from(luminance(c));
        let mut is = 0.0f64;
        let samples = 20000u32;
        for k in 0..samples {
            let (d, p) = dist.sample(&env, 0.4, [hash(3 * k), hash(3 * k + 1)]);
            if d.y > 0.0 && p > 0.0 {
                is += lum(env.eval(d, 0.4)) * f64::from(d.y) / f64::from(p);
            }
        }
        is /= f64::from(samples);
        let n = 512u32;
        let mut quad = 0.0f64;
        for j in 0..n {
            for i in 0..2 * n {
                let fx = (i as f32 + 0.5) / (2 * n) as f32 * 32.0;
                let fy = (j as f32 + 0.5) / n as f32 * 16.0;
                let d = image_to_dir(fx, fy, 0.4, 32, 16);
                if d.y > 0.0 {
                    let theta = (j as f64 + 0.5) / f64::from(n) * std::f64::consts::PI;
                    let dw = theta.sin() * (std::f64::consts::PI / f64::from(n)).powi(2);
                    quad += lum(env.eval(d, 0.4)) * f64::from(d.y) * dw;
                }
            }
        }
        assert!(
            (is / quad - 1.0).abs() < 0.03,
            "IS {is} vs quadrature {quad}"
        );
    }
}
