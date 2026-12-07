//! CPU mirror of the Chiang et al. 2016 hair BSDF exactly as Cycles implements it
//! (intern/cycles/kernel/closure/bsdf_principled_hair_chiang.h, blender-v5.2-release) and
//! of the Principled Hair melanin / tint parametrisation (svm/closure.h, bsdf_util.h).
//! `solis_gpu/src/shaders/hair.wgsl` is a line-by-line port of this file.
//!
//! Local frame as in Cycles: x along the fibre tangent, `sin_theta = v.x`,
//! `phi = atan2(v.z, v.y)`. `eval` returns the BSDF times the cosine (Cycles closure
//! convention) and the pdf of `sample` (solid angle).

use std::f32::consts::PI;

use glam::Vec3;

/// Rec. 709 luminance (Cycles `spectrum_to_gray` in a linear Rec. 709 scene).
pub const LUMA: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);
const SQRT_PI_8: f32 = 0.626_657_07;
const LN_2PI: f32 = 1.837_877_1;

/// Principled Hair BSDF inputs (Chiang model, Melanin parametrisation). Defaults are the
/// Blender node defaults with Random Color / Random Roughness at 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HairShading {
    pub melanin: f32,
    pub redness: f32,
    pub tint: Vec3,
    pub roughness: f32,
    pub radial_roughness: f32,
    pub coat: f32,
    /// Cuticle tilt (node input Offset), degrees.
    pub offset_deg: f32,
}

impl Default for HairShading {
    fn default() -> Self {
        Self {
            melanin: 0.8,
            redness: 1.0,
            tint: Vec3::ONE,
            roughness: 0.3,
            radial_roughness: 0.3,
            coat: 0.0,
            offset_deg: 2.0,
        }
    }
}

pub fn albedo_roughness_scale(x: f32) -> f32 {
    ((((0.245 * x + 5.574) * x - 10.73) * x + 2.532) * x - 0.215) * x + 5.969
}

/// Absorption that gives roughly `color` as the multiple-scattering albedo.
pub fn sigma_from_reflectance(color: Vec3, radial_roughness: f32) -> Vec3 {
    let s = color.max(Vec3::splat(1e-4)).min(Vec3::ONE);
    let l = Vec3::new(s.x.ln(), s.y.ln(), s.z.ln()) / albedo_roughness_scale(radial_roughness);
    l * l
}

pub fn sigma_from_concentration(eumelanin: f32, pheomelanin: f32) -> Vec3 {
    eumelanin * Vec3::new(0.506, 0.841, 1.653) + pheomelanin * Vec3::new(0.343, 0.733, 1.924)
}

/// Absorption coefficient of the Melanin parametrisation (melanin remapped by -ln(1 - m)).
pub fn hair_sigma(h: &HairShading) -> Vec3 {
    let m = -(1.0 - h.melanin).max(1e-4).ln();
    let r = h.redness.clamp(0.0, 1.0);
    sigma_from_concentration(m * (1.0 - r), m * r)
        + sigma_from_reflectance(h.tint, h.radial_roughness)
}

/// Display colour (denoiser albedo / UI swatch) of an absorption coefficient.
pub fn hair_albedo(sigma: Vec3, radial_roughness: f32) -> Vec3 {
    let k = albedo_roughness_scale(radial_roughness);
    Vec3::new(
        (-sigma.x.sqrt() * k).exp(),
        (-sigma.y.sqrt() * k).exp(),
        (-sigma.z.sqrt() * k).exp(),
    )
}

fn cos_from_sin(s: f32) -> f32 {
    (1.0 - s * s).max(0.0).sqrt()
}

fn safe_asin(s: f32) -> f32 {
    s.clamp(-1.0, 1.0).asin()
}

pub fn fresnel_dielectric_cos(cosi: f32, eta: f32) -> f32 {
    let c = cosi.abs();
    let g = eta * eta - 1.0 + c * c;
    if g > 0.0 {
        let g = g.sqrt();
        let a = (g - c) / (g + c);
        let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
        return 0.5 * a * a * (1.0 + b * b);
    }
    1.0
}

fn delta_phi(p: i32, gamma_o: f32, gamma_t: f32) -> f32 {
    2.0 * p as f32 * gamma_t - 2.0 * gamma_o + p as f32 * PI
}

fn wrap_angle(a: f32) -> f32 {
    (a + PI) - 2.0 * PI * ((a + PI) / (2.0 * PI)).floor() - PI
}

fn logistic(x: f32, s: f32) -> f32 {
    let v = (-x.abs() / s).exp();
    v / (s * (1.0 + v) * (1.0 + v))
}

fn logistic_cdf(x: f32, s: f32) -> f32 {
    let arg = -x / s;
    if arg > 88.0 {
        return 0.0;
    }
    1.0 / (1.0 + arg.exp())
}

pub fn bessel_i0(x: f32) -> f32 {
    let x = x * x;
    let mut val = 1.0 + 0.25 * x;
    let mut pow_x_2i = x * x;
    let mut i_fac_2 = 1.0f32;
    let mut pow_4_i = 16.0f32;
    for i in 2..10 {
        i_fac_2 *= (i * i) as f32;
        let newval = val + pow_x_2i / (pow_4_i * i_fac_2);
        if val == newval {
            return val;
        }
        val = newval;
        pow_x_2i *= x;
        pow_4_i *= 4.0;
    }
    val
}

fn log_bessel_i0(x: f32) -> f32 {
    if x > 12.0 {
        return x + 0.5 * (1.0 / (8.0 * x) - LN_2PI - x.ln());
    }
    bessel_i0(x).ln()
}

fn trimmed_logistic(x: f32, s: f32) -> f32 {
    let scale = 1.0 - 2.0 * logistic_cdf(-PI, s);
    if scale == 0.0 {
        return 0.0;
    }
    logistic(x, s) / scale
}

fn sample_trimmed_logistic(u: f32, s: f32) -> f32 {
    let c = logistic_cdf(-PI, s);
    let x = -s * (1.0 / (u * (1.0 - 2.0 * c) + c) - 1.0).ln();
    x.clamp(-PI, PI)
}

fn azimuthal(phi: f32, p: i32, s: f32, gamma_o: f32, gamma_t: f32) -> f32 {
    trimmed_logistic(wrap_angle(phi - delta_phi(p, gamma_o, gamma_t)), s)
}

/// Longitudinal scattering Mp (d'Eon et al. 2011 with the log form for low variance).
pub fn longitudinal(sin_i: f32, cos_i: f32, sin_o: f32, cos_o: f32, v: f32) -> f32 {
    let inv_v = 1.0 / v;
    let cos_arg = cos_i * cos_o * inv_v;
    let sin_arg = sin_i * sin_o * inv_v;
    if v <= 0.1 {
        let i0 = log_bessel_i0(cos_arg);
        return (i0 - sin_arg - inv_v + std::f32::consts::LN_2 + (0.5 * inv_v).ln()).exp();
    }
    (-sin_arg).exp() * bessel_i0(cos_arg) / (inv_v.sinh() * 2.0 * v)
}

/// Set-up Chiang closure (after Cycles `bsdf_hair_chiang_setup`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChiangHair {
    pub sigma: Vec3,
    /// Longitudinal variance, azimuthal logistic scale, R-lobe variance.
    pub v: f32,
    pub s: f32,
    pub m0: f32,
    /// Cuticle tilt in radians, already negated as in Cycles.
    pub alpha: f32,
    pub eta: f32,
    /// Azimuthal offset h in [-1, 1].
    pub h: f32,
}

struct Geo {
    sin_o: f32,
    cos_o: f32,
    phi_o: f32,
    gamma_o: f32,
    gamma_t: f32,
    ap: [Vec3; 4],
    ap_e: [f32; 4],
    angles: [f32; 6],
}

fn map_v(x: f32) -> f32 {
    let t = 0.726 * x + 0.812 * x * x + 3.7 * x.powi(20);
    t * t
}

impl ChiangHair {
    pub fn new(
        sigma: Vec3,
        roughness: f32,
        radial: f32,
        coat: f32,
        offset_rad: f32,
        ior: f32,
        h: f32,
    ) -> Self {
        let v = roughness.clamp(0.001, 1.0);
        let s = radial.clamp(0.001, 1.0);
        let m0 = ((1.0 - coat.clamp(0.0, 1.0)) * v).clamp(0.001, 1.0);
        Self {
            sigma,
            v: map_v(v),
            s: (0.265 * s + 1.194 * s * s + 5.372 * s.powi(22)) * SQRT_PI_8,
            m0: map_v(m0),
            alpha: -offset_rad,
            eta: ior,
            h,
        }
    }

    pub fn from_shading(sh: &HairShading, ior: f32, h: f32) -> Self {
        Self::new(
            hair_sigma(sh),
            sh.roughness,
            sh.radial_roughness,
            sh.coat,
            sh.offset_deg.to_radians(),
            ior,
            h,
        )
    }

    fn geo(&self, o: Vec3) -> Geo {
        let sin_o = o.x;
        let cos_o = cos_from_sin(sin_o);
        let phi_o = o.z.atan2(o.y);
        let sin_t = sin_o / self.eta;
        let cos_t = cos_from_sin(sin_t);
        let sin_go = self.h;
        let cos_go = cos_from_sin(sin_go);
        let gamma_o = safe_asin(sin_go);
        let sin_gt = sin_go * cos_o / (self.eta * self.eta - sin_o * sin_o).sqrt();
        let cos_gt = cos_from_sin(sin_gt);
        let gamma_t = safe_asin(sin_gt);
        let k = 2.0 * cos_gt / cos_t;
        let t = Vec3::new(
            (-self.sigma.x * k).exp(),
            (-self.sigma.y * k).exp(),
            (-self.sigma.z * k).exp(),
        );
        let f = fresnel_dielectric_cos(cos_o * cos_go, self.eta);
        let mut ap = [Vec3::splat(f), Vec3::ZERO, Vec3::ZERO, Vec3::ZERO];
        let mut col = (1.0 - f) * (1.0 - f) * t;
        ap[1] = col;
        col *= t * f;
        ap[2] = col;
        let tf = t * f;
        let denom = Vec3::ONE - tf;
        let ratio = Vec3::new(
            if denom.x != 0.0 { tf.x / denom.x } else { 0.0 },
            if denom.y != 0.0 { tf.y / denom.y } else { 0.0 },
            if denom.z != 0.0 { tf.z / denom.z } else { 0.0 },
        );
        ap[3] = col * ratio;
        let mut ap_e = [f, ap[1].dot(LUMA), ap[2].dot(LUMA), ap[3].dot(LUMA)];
        let tot: f32 = ap_e.iter().sum();
        let fac = if tot != 0.0 { 1.0 / tot } else { 0.0 };
        for e in &mut ap_e {
            *e *= fac;
        }
        let s1 = self.alpha.sin();
        let c1 = cos_from_sin(s1);
        let s2 = 2.0 * s1 * c1;
        let c2 = c1 * c1 - s1 * s1;
        let s4 = 2.0 * s2 * c2;
        let c4 = c2 * c2 - s2 * s2;
        let angles = [
            sin_o * c2 - cos_o * s2,
            (cos_o * c2 + sin_o * s2).abs(),
            sin_o * c1 + cos_o * s1,
            (cos_o * c1 - sin_o * s1).abs(),
            sin_o * c4 + cos_o * s4,
            (cos_o * c4 - sin_o * s4).abs(),
        ];
        Geo {
            sin_o,
            cos_o,
            phi_o,
            gamma_o,
            gamma_t,
            ap,
            ap_e,
            angles,
        }
    }

    fn lobe_v(&self, p: usize) -> f32 {
        match p {
            0 => self.m0,
            1 => 0.25 * self.v,
            _ => 4.0 * self.v,
        }
    }

    /// Sum over R, TT, TRT and the residual; `mask` switches lobes off (diagnostics).
    fn lobes(&self, g: &Geo, sin_i: f32, cos_i: f32, phi: f32, mask: [bool; 4]) -> (Vec3, f32) {
        let mut f = Vec3::ZERO;
        let mut fe = 0.0;
        for p in 0..3 {
            let mp = longitudinal(
                sin_i,
                cos_i,
                g.angles[2 * p],
                g.angles[2 * p + 1],
                self.lobe_v(p),
            );
            let np = azimuthal(phi, p as i32, self.s, g.gamma_o, g.gamma_t);
            if mask[p] {
                f += g.ap[p] * (mp * np);
            }
            fe += g.ap_e[p] * mp * np;
        }
        let mp = longitudinal(sin_i, cos_i, g.sin_o, g.cos_o, 4.0 * self.v);
        let np = 0.5 / PI;
        if mask[3] {
            f += g.ap[3] * (mp * np);
        }
        fe += g.ap_e[3] * mp * np;
        (f, fe)
    }

    /// BSDF * cos and pdf for view direction `o` and light direction `i` (local frame).
    pub fn eval(&self, o: Vec3, i: Vec3) -> (Vec3, f32) {
        self.eval_lobes(o, i, [true; 4])
    }

    pub fn eval_lobes(&self, o: Vec3, i: Vec3, mask: [bool; 4]) -> (Vec3, f32) {
        let g = self.geo(o);
        let sin_i = i.x;
        let cos_i = cos_from_sin(sin_i);
        let phi = i.z.atan2(i.y) - g.phi_o;
        self.lobes(&g, sin_i, cos_i, phi, mask)
    }

    /// Importance sample: returns (direction, BSDF * cos, pdf).
    pub fn sample(&self, o: Vec3, u: [f32; 3]) -> (Vec3, Vec3, f32) {
        let g = self.geo(o);
        let mut rz = u[2];
        let mut p = 0usize;
        while p < 3 {
            if rz < g.ap_e[p] {
                break;
            }
            rz -= g.ap_e[p];
            p += 1;
        }
        rz /= g.ap_e[p];
        // Cycles samples R with `v` but evaluates it with `m0`; using `m0` keeps the sampled
        // density equal to the returned pdf when Coat > 0 (identical when Coat = 0).
        let v = self.lobe_v(p);
        let (mut st, mut ct) = (g.sin_o, g.cos_o);
        if p < 3 {
            st = g.angles[2 * p];
            ct = g.angles[2 * p + 1];
        }
        let rz = rz.max(1e-5);
        let fac = 1.0 + v * (rz + (1.0 - rz) * (-2.0 / v).exp()).ln();
        let sin_i = -fac * st + cos_from_sin(fac) * (2.0 * PI * u[1]).cos() * ct;
        let cos_i = cos_from_sin(sin_i);
        let phi = if p < 3 {
            delta_phi(p as i32, g.gamma_o, g.gamma_t) + sample_trimmed_logistic(u[0], self.s)
        } else {
            2.0 * PI * u[0]
        };
        let (f, pdf) = self.lobes(&g, sin_i, cos_i, phi, [true; 4]);
        let phi_i = g.phi_o + phi;
        let dir = Vec3::new(sin_i, cos_i * phi_i.cos(), cos_i * phi_i.sin());
        (dir, f, pdf)
    }
}
