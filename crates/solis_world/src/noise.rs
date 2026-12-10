//! Deterministic PRNG, gradient/value noise, FBM, Ridged Multifractal and Worley cellular noise.

use glam::Vec2;

/// Deterministic SplitMix64 + xorshift PRNG.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        Self { state: s.max(1) }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)`.
    pub fn f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / 16_777_216.0)
    }

    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
}

#[inline]
pub fn hash2(ix: i32, iz: i32, seed: u64) -> u64 {
    let mut h = (ix as i64 as u64).wrapping_mul(0x9E37_79B1_85EB_CA87)
        ^ (iz as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ seed.wrapping_mul(0x1656_67B1_9E37_79F9);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[inline]
fn hash_f32(ix: i32, iz: i32, seed: u64) -> f32 {
    let bits = (hash2(ix, iz, seed) >> 40) as u32;
    (bits as f32) * (1.0 / 16_777_216.0)
}

#[inline]
fn grad2(ix: i32, iz: i32, seed: u64) -> Vec2 {
    let angle = hash_f32(ix, iz, seed) * std::f32::consts::TAU;
    Vec2::new(angle.cos(), angle.sin())
}

#[inline]
fn quintic(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Smooth 2D gradient noise in roughly `[-1, 1]`.
pub fn perlin2(x: f32, z: f32, seed: u64) -> f32 {
    let x0 = x.floor() as i32;
    let z0 = z.floor() as i32;
    let fx = x - x0 as f32;
    let fz = z - z0 as f32;
    let u = quintic(fx);
    let v = quintic(fz);

    let d00 = grad2(x0, z0, seed).dot(Vec2::new(fx, fz));
    let d10 = grad2(x0 + 1, z0, seed).dot(Vec2::new(fx - 1.0, fz));
    let d01 = grad2(x0, z0 + 1, seed).dot(Vec2::new(fx, fz - 1.0));
    let d11 = grad2(x0 + 1, z0 + 1, seed).dot(Vec2::new(fx - 1.0, fz - 1.0));

    let nx0 = d00 + (d10 - d00) * u;
    let nx1 = d01 + (d11 - d01) * u;
    (nx0 + (nx1 - nx0) * v) * std::f32::consts::SQRT_2
}

/// Multi-octave Fractional Brownian Motion in `[-1, 1]`.
pub fn fbm2(x: f32, z: f32, octaves: u32, lacunarity: f32, gain: f32, seed: u64) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut freq = 1.0f32;
    for o in 0..octaves.max(1) {
        let s = seed.wrapping_add((o as u64).wrapping_mul(7919));
        sum += perlin2(x * freq, z * freq, s) * amp;
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    if norm > 1e-6 {
        sum / norm
    } else {
        0.0
    }
}

/// Ridged multifractal noise in `[0, 1]` producing sharp mountain spines and valleys.
pub fn ridged2(x: f32, z: f32, octaves: u32, lacunarity: f32, gain: f32, seed: u64) -> f32 {
    let mut sum = 0.0f32;
    let mut freq = 1.0f32;
    let mut amp = 0.5f32;
    let mut weight = 1.0f32;
    let mut norm = 0.0f32;
    for o in 0..octaves.max(1) {
        let s = seed.wrapping_add((o as u64).wrapping_mul(10_472));
        let mut n = 1.0 - perlin2(x * freq, z * freq, s).abs();
        n = (n * n).clamp(0.0, 1.0);
        n *= weight;
        weight = (n * 1.8).clamp(0.0, 1.0);
        sum += n * amp;
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    if norm > 1e-6 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Worley cellular distance `(f1, f2 - f1)` in `[0, ~1.5]`.
pub fn worley2(x: f32, z: f32, seed: u64) -> (f32, f32) {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let mut f1 = f32::MAX;
    let mut f2 = f32::MAX;
    for dz in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cz = iz + dz;
            let jx = cx as f32 + hash_f32(cx, cz, seed ^ 0xA5A5_5A5A);
            let jz = cz as f32 + hash_f32(cx, cz, seed ^ 0x5A5A_A5A5);
            let d = ((x - jx) * (x - jx) + (z - jz) * (z - jz)).sqrt();
            if d < f1 {
                f2 = f1;
                f1 = d;
            } else if d < f2 {
                f2 = d;
            }
        }
    }
    (f1, (f2 - f1).max(0.0))
}

#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    if span.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
