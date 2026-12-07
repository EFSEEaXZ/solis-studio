//! GGX microfacet helpers and the energy-compensation lookup tables uploaded to the GPU.
//!
//! Mirrors `solis_gpu/src/shaders/bsdf.wgsl`. Tables follow the Cycles layout idea
//! (`rough = sqrt(alpha)`, `mu = cos(theta_o)`, `z = sqrt((ior - 1) / (ior + 1))`):
//! - `e`: directional albedo of single-scatter GGX with F = 1, [rough][mu], 32 x 32
//! - `e_avg`: cosine-weighted average of `e`, [rough], 32
//! - `f_avg`: cosine-weighted average dielectric Fresnel, [z], 16
//! - `e_diel`: albedo of the energy-compensated dielectric specular lobe, [z][rough][mu], 16^3
//!
//! Energy compensation is the Kulla-Conty / Turquin albedo scaling that Cycles uses for
//! "Multiscatter GGX": `scale = 1 + Fms * (1 - E) / E`, `Fms = Fss * Eavg / (1 - Fss * (1 - Eavg))`.

use std::f32::consts::PI;
use std::sync::OnceLock;

use glam::Vec3;

pub const N_E: usize = 32;
pub const N_D: usize = 16;
/// Stratified VNDF samples per axis for each table cell.
const STRATA: usize = 24;

#[derive(Debug, Clone)]
pub struct Luts {
    pub e: Vec<f32>,
    pub e_avg: Vec<f32>,
    pub f_avg: Vec<f32>,
    pub e_diel: Vec<f32>,
}

pub fn ggx_d(cos_h: f32, a2: f32) -> f32 {
    let c2 = cos_h * cos_h;
    let d = c2 * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d)
}

pub fn lambda(cos: f32, a2: f32) -> f32 {
    let c2 = (cos * cos).max(1e-12);
    let t2 = (1.0 - c2).max(0.0) / c2;
    0.5 * (-1.0 + (1.0 + a2 * t2).sqrt())
}

/// Visible-normal sample (Dupuy & Benyoub 2023, spherical caps) in the local frame (z = n).
pub fn sample_vndf(wo: Vec3, alpha: f32, u1: f32, u2: f32) -> Vec3 {
    let wi = Vec3::new(wo.x * alpha, wo.y * alpha, wo.z).normalize();
    let phi = 2.0 * PI * u1;
    let z = (1.0 - u2) * (1.0 + wi.z) - wi.z;
    let s = (1.0 - z * z).clamp(0.0, 1.0).sqrt();
    let h = Vec3::new(s * phi.cos(), s * phi.sin(), z) + wi;
    Vec3::new(h.x * alpha, h.y * alpha, h.z.max(0.0)).normalize()
}

/// Exact unpolarised dielectric Fresnel; `eta = n_incident / n_transmitted`.
pub fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    let rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    0.5 * (rs * rs + rp * rp)
}

pub fn ior_from_z(z: f32) -> f32 {
    let z2 = (z * z).min(0.998);
    (1.0 + z2) / (1.0 - z2)
}

pub fn energy_scale(e: f32, e_avg: f32, f_ss: f32) -> f32 {
    let f_ms = f_ss * e_avg / (1.0 - f_ss * (1.0 - e_avg)).max(1e-6);
    1.0 + f_ms * (1.0 - e) / e.max(1e-4)
}

/// Directional albedo of single-scatter GGX reflection weighted by `fresnel(cos_oh)`.
pub fn albedo(mu: f32, rough: f32, fresnel: impl Fn(f32) -> f32) -> f32 {
    let alpha = (rough * rough).max(1e-6);
    let a2 = alpha * alpha;
    let mu = mu.clamp(1e-3, 1.0);
    let wo = Vec3::new((1.0 - mu * mu).sqrt(), 0.0, mu);
    let g1o = 1.0 / (1.0 + lambda(mu, a2));
    let mut sum = 0.0f64;
    for i in 0..STRATA {
        for j in 0..STRATA {
            let u1 = (i as f32 + 0.5) / STRATA as f32;
            let u2 = (j as f32 + 0.5) / STRATA as f32;
            let h = sample_vndf(wo, alpha, u1, u2);
            let cos_oh = wo.dot(h);
            let wi = 2.0 * cos_oh * h - wo;
            if wi.z <= 0.0 {
                continue;
            }
            let g2 = 1.0 / (1.0 + lambda(mu, a2) + lambda(wi.z, a2));
            sum += f64::from(g2 / g1o * fresnel(cos_oh));
        }
    }
    (sum / (STRATA * STRATA) as f64) as f32
}

fn grid(i: usize, n: usize) -> f32 {
    i as f32 / (n - 1) as f32
}

fn build() -> Luts {
    let mut e = vec![0.0; N_E * N_E];
    for r in 0..N_E {
        for m in 0..N_E {
            e[r * N_E + m] = albedo(grid(m, N_E), grid(r, N_E), |_| 1.0);
        }
    }
    let e_avg: Vec<f32> = (0..N_E)
        .map(|r| {
            let row = &e[r * N_E..(r + 1) * N_E];
            // 2 * integral of E(mu) mu dmu, trapezoid rule on the table grid.
            let h = 1.0 / (N_E - 1) as f32;
            let f = |m: usize| row[m] * grid(m, N_E);
            2.0 * h * ((1..N_E - 1).map(f).sum::<f32>() + 0.5 * (f(0) + f(N_E - 1)))
        })
        .collect();
    let f_avg: Vec<f32> = (0..N_D)
        .map(|zi| {
            let eta = 1.0 / ior_from_z(grid(zi, N_D));
            let n = 512;
            let s: f32 = (0..n)
                .map(|k| {
                    let mu = (k as f32 + 0.5) / n as f32;
                    fresnel_dielectric(mu, eta) * mu
                })
                .sum();
            2.0 * s / n as f32
        })
        .collect();
    let mut e_diel = vec![0.0; N_D * N_D * N_D];
    for (zi, &fss) in f_avg.iter().enumerate() {
        let eta = 1.0 / ior_from_z(grid(zi, N_D));
        for r in 0..N_D {
            let rough = grid(r, N_D);
            let ea = lookup_1d(&e_avg, rough);
            for m in 0..N_D {
                let mu = grid(m, N_D);
                let ss = albedo(mu, rough, |c| fresnel_dielectric(c, eta));
                let scale = energy_scale(lookup_2d(&e, N_E, rough, mu), ea, fss);
                e_diel[(zi * N_D + r) * N_D + m] = (ss * scale).min(1.0);
            }
        }
    }
    Luts {
        e,
        e_avg,
        f_avg,
        e_diel,
    }
}

/// Tables are built once per process (about 1.3 M GGX evaluations).
pub fn luts() -> &'static Luts {
    static LUTS: OnceLock<Luts> = OnceLock::new();
    LUTS.get_or_init(build)
}

fn coord(x: f32, n: usize) -> (usize, usize, f32) {
    let f = x.clamp(0.0, 1.0) * (n - 1) as f32;
    let i = (f as usize).min(n - 2);
    (i, i + 1, f - i as f32)
}

pub fn lookup_1d(t: &[f32], x: f32) -> f32 {
    let (i, j, f) = coord(x, t.len());
    t[i] + (t[j] - t[i]) * f
}

/// Bilinear lookup in a row-major `[y][x]` table of width `n` (x = mu, y = rough).
pub fn lookup_2d(t: &[f32], n: usize, y: f32, x: f32) -> f32 {
    let (y0, y1, fy) = coord(y, n);
    let row = |r: usize| lookup_1d(&t[r * n..(r + 1) * n], x);
    row(y0) + (row(y1) - row(y0)) * fy
}
