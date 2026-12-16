//! 3D Multi-Channel PBR Texture Painting (`PaintCanvas`): paints directly onto any UV-mapped
//! mesh in 3D space (barycentric triangle projection -> zero UV-seam cracks and zero UV
//! stretch distortion!) across `Albedo`, `Metallic`, `Roughness`, and `Height` simultaneously.
//! Supports 7 procedural alpha stamps, blend modes, X-symmetry, UV-island fill, eyedropper
//! sampling, Sobel Height-to-Normal RNM blending and seam edge dilation.

use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use solis_core::scene::{Mesh, Texture};

use crate::smart_tex::{rnm_blend, SmartPbrMaps};
use crate::uv::uv_islands;

/// Blend mode applied to the Albedo channel during 3D texture painting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PaintBlend {
    #[default]
    Normal,
    Multiply,
    Overlay,
    Add,
    Erase,
}

impl PaintBlend {
    pub const ALL: [Self; 5] = [
        Self::Normal,
        Self::Multiply,
        Self::Overlay,
        Self::Add,
        Self::Erase,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Multiply => "Multiply",
            Self::Overlay => "Overlay",
            Self::Add => "Add",
            Self::Erase => "Erase",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "normal" | "mix" => Some(Self::Normal),
            "multiply" | "mul" => Some(Self::Multiply),
            "overlay" | "ovly" => Some(Self::Overlay),
            "add" | "lighten" => Some(Self::Add),
            "erase" | "reset" => Some(Self::Erase),
            _ => None,
        }
    }
}

/// Procedural brush tip / decal stamp alpha shape.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StampKind {
    #[default]
    SoftCircle,
    HardCircle,
    Scratch,
    Bolt,
    Weld,
    Crack,
    Grunge,
}

impl StampKind {
    pub const ALL: [Self; 7] = [
        Self::SoftCircle,
        Self::HardCircle,
        Self::Scratch,
        Self::Bolt,
        Self::Weld,
        Self::Crack,
        Self::Grunge,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::SoftCircle => "Soft",
            Self::HardCircle => "Hard",
            Self::Scratch => "Scratch",
            Self::Bolt => "Bolt",
            Self::Weld => "Weld",
            Self::Crack => "Crack",
            Self::Grunge => "Grunge",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "soft" | "softcircle" | "soft_circle" | "round" => Some(Self::SoftCircle),
            "hard" | "hardcircle" | "hard_circle" => Some(Self::HardCircle),
            "scratch" | "scratches" => Some(Self::Scratch),
            "bolt" | "rivet" | "hex" => Some(Self::Bolt),
            "weld" | "seam" => Some(Self::Weld),
            "crack" | "cracks" => Some(Self::Crack),
            "grunge" | "splatter" | "dirt" => Some(Self::Grunge),
            _ => None,
        }
    }
}

/// Multi-channel 3D PBR brush settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PaintBrush {
    pub color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    /// Height value in `0..=1` (`0.5` = neutral, `<0.5` = engrave/groove, `>0.5` = emboss).
    pub height: f32,
    pub paint_color: bool,
    pub paint_metallic: bool,
    pub paint_roughness: bool,
    pub paint_height: bool,
    /// 3D brush sphere radius in mesh local metres.
    pub radius: f32,
    /// Edge hardness `0.0` (soft airbrush) .. `1.0` (crisp hard edge).
    pub hardness: f32,
    /// Stroke opacity / flow `0.0..=1.0`.
    pub strength: f32,
    pub blend: PaintBlend,
    pub stamp: StampKind,
    pub angle_rad: f32,
    pub sym_x: bool,
}

impl Default for PaintBrush {
    fn default() -> Self {
        Self {
            color: [0.82, 0.24, 0.16],
            metallic: 0.0,
            roughness: 0.35,
            height: 0.5,
            paint_color: true,
            paint_metallic: true,
            paint_roughness: true,
            paint_height: false,
            radius: 0.055,
            hardness: 0.35,
            strength: 0.85,
            blend: PaintBlend::Normal,
            stamp: StampKind::SoftCircle,
            angle_rad: 0.0,
            sym_x: false,
        }
    }
}

/// Sampled surface material values returned by the 3D eyedropper.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaintSample {
    pub color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub height: f32,
}

/// Synchronized 4-channel PBR paint canvas (`Albedo` sRGB, `Metallic`, `Roughness`, `Height`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaintCanvas {
    pub width: u32,
    pub height: u32,
    /// Base (initial) canvas snapshot used by `PaintBlend::Erase`.
    pub base_albedo: Vec<u8>,
    /// Current sRGB RGBA8 albedo texels (`width * height * 4`).
    pub albedo: Vec<u8>,
    /// Current linear metallic texels (`width * height`, 0..255).
    pub metallic: Vec<u8>,
    /// Current linear roughness texels (`width * height`, 0..255).
    pub roughness: Vec<u8>,
    /// Current height texels (`width * height`, 128 = flat).
    pub height_map: Vec<u8>,
    /// Optional ambient occlusion map preserved across repaints (`width * height`).
    pub ao: Vec<u8>,
    /// Mask of texels painted by user strokes or covered by mesh UVs (for clean dilation).
    pub touched: Vec<u8>,
}

fn srgb_to_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn u8_to_linear(b: u8) -> f32 {
    let s = f32::from(b) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn hash21(x: f32, y: f32) -> f32 {
    let h = (x * 127.1 + y * 311.7).sin() * 43_758.547;
    h - h.floor()
}

fn value_noise(x: f32, y: f32) -> f32 {
    let ix = x.floor();
    let iy = y.floor();
    let fx = x - ix;
    let fy = y - iy;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash21(ix, iy);
    let b = hash21(ix + 1.0, iy);
    let c = hash21(ix, iy + 1.0);
    let d = hash21(ix + 1.0, iy + 1.0);
    a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy
}

/// Evaluates a procedural stamp alpha (`0..=1`) and optional signed height profile (`-1..=1`)
/// at local brush coordinates `(u, v)` in `[-1, 1]^2`.
fn eval_stamp(stamp: StampKind, u: f32, v: f32, hardness: f32) -> (f32, f32) {
    let r2 = u * u + v * v;
    if r2 >= 1.0 {
        return (0.0, 0.0);
    }
    let r = r2.sqrt();
    let hard = hardness.clamp(0.0, 0.98);
    let circle_fall = if r <= hard {
        1.0
    } else {
        let t = ((1.0 - r) / (1.0 - hard)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    match stamp {
        StampKind::SoftCircle => (circle_fall, circle_fall),
        StampKind::HardCircle => {
            let edge = ((1.0 - r) / 0.08).clamp(0.0, 1.0);
            let a = edge * edge * (3.0 - 2.0 * edge);
            (a, a)
        }
        StampKind::Scratch => {
            // Multiple sharp parallel micro-scratches along U with tapered ends.
            let taper = (1.0 - u * u).max(0.0);
            let wave = ((v * 14.0 + value_noise(u * 4.0, v * 4.0) * 1.4).sin().abs()).powf(6.0);
            let env = (1.0 - (v * 1.35).abs()).clamp(0.0, 1.0);
            let a = (taper * env * wave * 1.4).clamp(0.0, 1.0);
            (a, -a)
        }
        StampKind::Bolt => {
            // Circular washer + raised hex bolt head + recessed central socket.
            let ang = v.atan2(u);
            let hex_r = (std::f32::consts::PI / 6.0).cos()
                / ((ang.rem_euclid(std::f32::consts::FRAC_PI_3) - std::f32::consts::PI / 6.0)
                    .cos()
                    .max(0.2));
            let d_hex = r / (0.62 * hex_r);
            let washer = ((0.88 - r) / 0.08).clamp(0.0, 1.0);
            let head = ((1.0 - d_hex) / 0.12).clamp(0.0, 1.0);
            let slot = if r < 0.28 && v.abs() < 0.08 { 1.0 } else { 0.0 };
            let alpha = washer.max(head);
            let h = washer * 0.25 + head * 0.75 - slot * 0.7;
            (alpha, h.clamp(-1.0, 1.0))
        }
        StampKind::Weld => {
            // Overlapping circular weld ripples along U.
            let env = ((0.42 - v.abs()) / 0.14).clamp(0.0, 1.0) * (1.0 - u * u).max(0.0);
            let bead = 0.55 + 0.45 * ((u * 18.0 - (v * 2.5).powi(2) * 3.0).sin());
            let a = (env * bead).clamp(0.0, 1.0);
            (a, a)
        }
        StampKind::Crack => {
            // Jagged branching fracture line.
            let jitter = (value_noise(u * 6.5 + 3.1, v * 6.5 + 1.7) - 0.5) * 0.45;
            let main_d = (v + jitter).abs();
            let branch_d = ((u - 0.1) * 0.6 - (v - 0.05) + jitter * 0.6).abs();
            let crack = ((0.085 - main_d) / 0.065).clamp(0.0, 1.0).max(
                ((0.06 - branch_d) / 0.05).clamp(0.0, 1.0) * (if u > 0.0 { 1.0 } else { 0.0 }),
            );
            let a = (crack * (1.0 - r * r)).clamp(0.0, 1.0);
            (a, -a)
        }
        StampKind::Grunge => {
            let n1 = value_noise(u * 7.0 + 11.3, v * 7.0 + 5.7);
            let n2 = value_noise(u * 17.0 + 2.1, v * 17.0 + 9.4);
            let speckle = ((n1 * 0.65 + n2 * 0.35 - 0.32) * 2.6).clamp(0.0, 1.0);
            let a = (circle_fall * speckle).clamp(0.0, 1.0);
            (a, a * 0.5)
        }
    }
}

fn blend_linear(dst: Vec3, src: Vec3, mode: PaintBlend) -> Vec3 {
    match mode {
        PaintBlend::Normal | PaintBlend::Erase => src,
        PaintBlend::Multiply => dst * src,
        PaintBlend::Add => (dst + src).min(Vec3::ONE),
        PaintBlend::Overlay => {
            let ch = |d: f32, s: f32| {
                if d < 0.5 {
                    2.0 * d * s
                } else {
                    1.0 - 2.0 * (1.0 - d) * (1.0 - s)
                }
            };
            Vec3::new(ch(dst.x, src.x), ch(dst.y, src.y), ch(dst.z, src.z))
        }
    }
}

fn resample_rgba_to(tex: &Texture, dst_w: u32, dst_h: u32) -> Vec<u8> {
    if tex.width == dst_w && tex.height == dst_h && tex.rgba8.len() == (dst_w * dst_h * 4) as usize
    {
        return tex.rgba8.clone();
    }
    let mut out = vec![0u8; (dst_w * dst_h * 4) as usize];
    let (sw, sh) = (tex.width.max(1) as f32, tex.height.max(1) as f32);
    let (iw, ih) = (tex.width.max(1) as usize, tex.height.max(1) as usize);
    for y in 0..dst_h {
        let sy = (((y as f32 + 0.5) / dst_h as f32 * sh).floor() as usize).min(ih - 1);
        for x in 0..dst_w {
            let sx = (((x as f32 + 0.5) / dst_w as f32 * sw).floor() as usize).min(iw - 1);
            let si = (sy * iw + sx) * 4;
            let di = ((y * dst_w + x) * 4) as usize;
            if si + 4 <= tex.rgba8.len() {
                out[di..di + 4].copy_from_slice(&tex.rgba8[si..si + 4]);
            }
        }
    }
    out
}

impl PaintCanvas {
    /// Creates a blank uniform PBR paint canvas initialized with linear `base_color`, `metallic`,
    /// `roughness` and flat height (`128`).
    pub fn new_uniform(size: u32, base_color: [f32; 3], metallic: f32, roughness: f32) -> Self {
        let s = size.clamp(64, 2048);
        let n = (s as usize) * (s as usize);
        let r = srgb_to_u8(base_color[0]);
        let g = srgb_to_u8(base_color[1]);
        let b = srgb_to_u8(base_color[2]);
        let mut albedo = Vec::with_capacity(n * 4);
        for _ in 0..n {
            albedo.extend_from_slice(&[r, g, b, 255]);
        }
        let m = (metallic.clamp(0.0, 1.0) * 255.0).round() as u8;
        let rg = (roughness.clamp(0.04, 1.0) * 255.0).round() as u8;
        Self {
            width: s,
            height: s,
            base_albedo: albedo.clone(),
            albedo,
            metallic: vec![m; n],
            roughness: vec![rg; n],
            height_map: vec![128; n],
            ao: vec![255; n],
            touched: vec![0; n],
        }
    }

    /// Initializes a paint canvas from existing GPU-baked [`SmartPbrMaps`].
    pub fn from_smart_pbr(pbr: &SmartPbrMaps, size: u32) -> Self {
        let s = size.clamp(64, 2048);
        let n = (s as usize) * (s as usize);
        let albedo = resample_rgba_to(&pbr.base_color, s, s);
        let mr = resample_rgba_to(&pbr.metallic_roughness, s, s);
        let ao_rgba = resample_rgba_to(&pbr.ao, s, s);
        let mut metallic = Vec::with_capacity(n);
        let mut roughness = Vec::with_capacity(n);
        let mut ao = Vec::with_capacity(n);
        for i in 0..n {
            roughness.push(mr[i * 4 + 1]);
            metallic.push(mr[i * 4 + 2]);
            ao.push(ao_rgba[i * 4]);
        }
        Self {
            width: s,
            height: s,
            base_albedo: albedo.clone(),
            albedo,
            metallic,
            roughness,
            height_map: vec![128; n],
            ao,
            touched: vec![1; n],
        }
    }

    /// Reads the current `(linear_rgb, metallic, roughness, height)` at UV coordinate `uv`.
    pub fn sample_uv(&self, uv: Vec2) -> PaintSample {
        let px =
            ((uv.x.clamp(0.0, 0.9999) * self.width as f32) as usize).min(self.width as usize - 1);
        let py =
            ((uv.y.clamp(0.0, 0.9999) * self.height as f32) as usize).min(self.height as usize - 1);
        let idx = py * self.width as usize + px;
        PaintSample {
            color: [
                u8_to_linear(self.albedo[idx * 4]),
                u8_to_linear(self.albedo[idx * 4 + 1]),
                u8_to_linear(self.albedo[idx * 4 + 2]),
            ],
            metallic: f32::from(self.metallic[idx]) / 255.0,
            roughness: f32::from(self.roughness[idx]) / 255.0,
            height: f32::from(self.height_map[idx]) / 255.0,
        }
    }

    fn apply_texel(&mut self, idx: usize, alpha: f32, stamp_h: f32, brush: &PaintBrush) {
        let a = (alpha * brush.strength).clamp(0.0, 1.0);
        if a <= 1e-4 {
            return;
        }
        self.touched[idx] = 1;
        if brush.paint_color {
            let base = idx * 4;
            let dst = Vec3::new(
                u8_to_linear(self.albedo[base]),
                u8_to_linear(self.albedo[base + 1]),
                u8_to_linear(self.albedo[base + 2]),
            );
            let target = if brush.blend == PaintBlend::Erase {
                Vec3::new(
                    u8_to_linear(self.base_albedo[base]),
                    u8_to_linear(self.base_albedo[base + 1]),
                    u8_to_linear(self.base_albedo[base + 2]),
                )
            } else {
                blend_linear(dst, Vec3::from(brush.color), brush.blend)
            };
            let out = dst.lerp(target, a);
            self.albedo[base] = srgb_to_u8(out.x);
            self.albedo[base + 1] = srgb_to_u8(out.y);
            self.albedo[base + 2] = srgb_to_u8(out.z);
            self.albedo[base + 3] = 255;
        }
        if brush.paint_metallic {
            let cur = f32::from(self.metallic[idx]) / 255.0;
            let tgt = if brush.blend == PaintBlend::Erase {
                0.0
            } else {
                brush.metallic.clamp(0.0, 1.0)
            };
            self.metallic[idx] = ((cur + (tgt - cur) * a).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        if brush.paint_roughness {
            let cur = f32::from(self.roughness[idx]) / 255.0;
            let tgt = if brush.blend == PaintBlend::Erase {
                0.45
            } else {
                brush.roughness.clamp(0.04, 1.0)
            };
            self.roughness[idx] = ((cur + (tgt - cur) * a).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        if brush.paint_height {
            let cur = f32::from(self.height_map[idx]) / 255.0;
            let delta_h = (brush.height - 0.5) * 2.0;
            let tgt = if brush.blend == PaintBlend::Erase {
                0.5
            } else {
                (0.5 + 0.5 * stamp_h * delta_h.signum() * delta_h.abs().max(0.35)).clamp(0.0, 1.0)
            };
            self.height_map[idx] = ((cur + (tgt - cur) * a).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }

    fn paint_3d_single(
        &mut self,
        mesh: &Mesh,
        center: Vec3,
        normal: Vec3,
        brush: &PaintBrush,
    ) -> usize {
        let Some(uvs) = &mesh.uvs else {
            return 0;
        };
        let r = brush.radius.max(1e-4);
        let r2 = r * r;
        let inv_r = 1.0 / r;
        let nrm = normal.normalize_or(Vec3::Y);
        let t1_raw = nrm.any_orthonormal_vector();
        let t2_raw = nrm.cross(t1_raw);
        let (sa, ca) = brush.angle_rad.sin_cos();
        let t1 = t1_raw * ca + t2_raw * sa;
        let t2 = -t1_raw * sa + t2_raw * ca;

        let (wf, hf) = (self.width as f32, self.height as f32);
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        // Deduplicate texels per dab so shared triangle edges are never double-blended.
        // Priority 2 = strictly inside triangle, 1 = 1-texel UV seam padding.
        let mut hits: std::collections::HashMap<usize, (u8, f32, f32)> =
            std::collections::HashMap::new();

        for tri in mesh.indices.as_chunks::<3>().0 {
            let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                mesh.positions.get(i0),
                mesh.positions.get(i1),
                mesh.positions.get(i2),
            ) else {
                continue;
            };
            let lo = p0.min(p1).min(p2);
            let hi = p0.max(p1).max(p2);
            if center.x + r < lo.x
                || center.x - r > hi.x
                || center.y + r < lo.y
                || center.y - r > hi.y
                || center.z + r < lo.z
                || center.z - r > hi.z
            {
                continue;
            }
            // Skip back-facing triangles relative to the brush surface normal.
            let fnrm = (p1 - p0).cross(p2 - p0);
            if fnrm.length_squared() < 1e-14 || fnrm.dot(nrm) < -0.25 * fnrm.length() {
                continue;
            }
            let (Some(&uv0), Some(&uv1), Some(&uv2)) = (uvs.get(i0), uvs.get(i1), uvs.get(i2))
            else {
                continue;
            };
            let e0 = uv1 - uv0;
            let e1 = uv2 - uv0;
            let denom = e0.x * e1.y - e0.y * e1.x;
            if denom.abs() < 1e-10 {
                continue;
            }
            let inv_denom = 1.0 / denom;
            let u_lo = uv0.x.min(uv1.x).min(uv2.x);
            let u_hi = uv0.x.max(uv1.x).max(uv2.x);
            let v_lo = uv0.y.min(uv1.y).min(uv2.y);
            let v_hi = uv0.y.max(uv1.y).max(uv2.y);
            // Expand by 1 texel border to cleanly cover triangle UV seam edges.
            let min_x = ((u_lo * wf).floor() as i32 - 1).clamp(0, w_i - 1);
            let max_x = ((u_hi * wf).ceil() as i32 + 1).clamp(0, w_i - 1);
            let min_y = ((v_lo * hf).floor() as i32 - 1).clamp(0, h_i - 1);
            let max_y = ((v_hi * hf).ceil() as i32 + 1).clamp(0, h_i - 1);

            for py in min_y..=max_y {
                let tv = (py as f32 + 0.5) / hf;
                for px in min_x..=max_x {
                    let tu = (px as f32 + 0.5) / wf;
                    let d = Vec2::new(tu, tv) - uv0;
                    let b1 = (d.x * e1.y - d.y * e1.x) * inv_denom;
                    let b2 = (e0.x * d.y - e0.y * d.x) * inv_denom;
                    let b0 = 1.0 - b1 - b2;
                    // Small barycentric tolerance (-0.04) fills UV island borders cleanly.
                    if b0 < -0.04 || b1 < -0.04 || b2 < -0.04 {
                        continue;
                    }
                    let p3 = p0 * b0 + p1 * b1 + p2 * b2;
                    let rel = p3 - center;
                    if rel.length_squared() >= r2 {
                        continue;
                    }
                    // Project onto tangent plane of brush for crisp directional stamps.
                    let lu = rel.dot(t1) * inv_r;
                    let lv = rel.dot(t2) * inv_r;
                    let depth = (rel.dot(nrm) * inv_r).abs();
                    if depth >= 1.0 {
                        continue;
                    }
                    let depth_fade = 1.0 - depth * depth;
                    let (sa_val, sh_val) = eval_stamp(brush.stamp, lu, lv, brush.hardness);
                    let alpha = sa_val * depth_fade;
                    if alpha > 1e-4 {
                        let idx = (py * w_i + px) as usize;
                        let prio = u8::from(b0 >= 0.0 && b1 >= 0.0 && b2 >= 0.0) + 1;
                        match hits.get_mut(&idx) {
                            Some(e) => {
                                if prio > e.0 || (prio == e.0 && alpha > e.1) {
                                    *e = (prio, alpha, sh_val);
                                }
                            }
                            None => {
                                hits.insert(idx, (prio, alpha, sh_val));
                            }
                        }
                    }
                }
            }
        }
        let painted = hits.len();
        for (idx, (_, alpha, sh_val)) in hits {
            self.apply_texel(idx, alpha, sh_val, brush);
        }
        painted
    }

    /// Stamps a 3D PBR brush dab on `mesh` at `local_center` / `local_normal` (zero UV seam
    /// artifacts!). Mirrors across X = 0 when `brush.sym_x` is enabled.
    pub fn paint_3d_dab(
        &mut self,
        mesh: &Mesh,
        local_center: Vec3,
        local_normal: Vec3,
        brush: &PaintBrush,
    ) -> usize {
        let mut count = self.paint_3d_single(mesh, local_center, local_normal, brush);
        if brush.sym_x && local_center.x.abs() > 1e-4 {
            let mc = Vec3::new(-local_center.x, local_center.y, local_center.z);
            let mn = Vec3::new(-local_normal.x, local_normal.y, local_normal.z);
            count += self.paint_3d_single(mesh, mc, mn, brush);
        }
        count
    }

    /// Fills an entire connected UV island (containing `island_idx`, or all islands when `None`)
    /// with the active brush channels.
    pub fn fill_uv_island(
        &mut self,
        mesh: &Mesh,
        island_idx: Option<usize>,
        brush: &PaintBrush,
    ) -> Result<usize, String> {
        let uvs = mesh.uvs.as_ref().ok_or("mesh has no UVs")?;
        let islands = uv_islands(mesh);
        let vert_mask: Option<Vec<bool>> = match island_idx {
            Some(ii) => {
                let vs = islands
                    .get(ii)
                    .ok_or_else(|| format!("UV island {ii} out of range ({})", islands.len()))?;
                let mut m = vec![false; mesh.positions.len()];
                for &v in vs {
                    if v < m.len() {
                        m[v] = true;
                    }
                }
                Some(m)
            }
            None => None,
        };

        let (wf, hf) = (self.width as f32, self.height as f32);
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let mut filled = 0usize;
        for tri in mesh.indices.as_chunks::<3>().0 {
            let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            if let Some(vm) = &vert_mask {
                if !vm.get(i0).copied().unwrap_or(false) {
                    continue;
                }
            }
            let (Some(&uv0), Some(&uv1), Some(&uv2)) = (uvs.get(i0), uvs.get(i1), uvs.get(i2))
            else {
                continue;
            };
            let e0 = uv1 - uv0;
            let e1 = uv2 - uv0;
            let denom = e0.x * e1.y - e0.y * e1.x;
            if denom.abs() < 1e-10 {
                continue;
            }
            let inv_denom = 1.0 / denom;
            let min_x = ((uv0.x.min(uv1.x).min(uv2.x) * wf).floor() as i32 - 1).clamp(0, w_i - 1);
            let max_x = ((uv0.x.max(uv1.x).max(uv2.x) * wf).ceil() as i32 + 1).clamp(0, w_i - 1);
            let min_y = ((uv0.y.min(uv1.y).min(uv2.y) * hf).floor() as i32 - 1).clamp(0, h_i - 1);
            let max_y = ((uv0.y.max(uv1.y).max(uv2.y) * hf).ceil() as i32 + 1).clamp(0, h_i - 1);
            for py in min_y..=max_y {
                let tv = (py as f32 + 0.5) / hf;
                for px in min_x..=max_x {
                    let tu = (px as f32 + 0.5) / wf;
                    let d = Vec2::new(tu, tv) - uv0;
                    let b1 = (d.x * e1.y - d.y * e1.x) * inv_denom;
                    let b2 = (e0.x * d.y - e0.y * d.x) * inv_denom;
                    let b0 = 1.0 - b1 - b2;
                    if b0 < -0.05 || b1 < -0.05 || b2 < -0.05 {
                        continue;
                    }
                    self.apply_texel((py * w_i + px) as usize, 1.0, 1.0, brush);
                    filled += 1;
                }
            }
        }
        Ok(filled)
    }

    /// Exports all 4 glTF 2.0 PBR textures (`[BaseColor, MetallicRoughness, Normal, AO]`),
    /// deriving tangent-space micro-normals from `height_map` via Sobel central differences
    /// blended onto `base_normal` with RNM (`rnm_blend`).
    pub fn to_textures(
        &self,
        name: &str,
        base_normal: Option<&Texture>,
        height_strength: f32,
    ) -> [Texture; 4] {
        let (w, h) = (self.width as usize, self.height as usize);
        let n = w * h;
        let mut mr_rgba = Vec::with_capacity(n * 4);
        let mut ao_rgba = Vec::with_capacity(n * 4);
        for i in 0..n {
            mr_rgba.extend_from_slice(&[0, self.roughness[i], self.metallic[i], 255]);
            let a = self.ao[i];
            ao_rgba.extend_from_slice(&[a, a, a, 255]);
        }

        let base_n_rgba = base_normal.map(|t| resample_rgba_to(t, self.width, self.height));
        let hs = height_strength.clamp(0.0, 8.0);
        let mut nrm_rgba = Vec::with_capacity(n * 4);
        let h_at = |x: i32, y: i32| -> f32 {
            let cx = x.clamp(0, w as i32 - 1) as usize;
            let cy = y.clamp(0, h as i32 - 1) as usize;
            f32::from(self.height_map[cy * w + cx]) / 255.0
        };
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let idx = (y as usize) * w + (x as usize);
                let base_n = match &base_n_rgba {
                    Some(b) => Vec3::new(
                        f32::from(b[idx * 4]) / 127.5 - 1.0,
                        f32::from(b[idx * 4 + 1]) / 127.5 - 1.0,
                        f32::from(b[idx * 4 + 2]) / 127.5 - 1.0,
                    )
                    .normalize_or(Vec3::Z),
                    None => Vec3::Z,
                };
                let gx = (h_at(x + 1, y) - h_at(x - 1, y)) * hs;
                let gy = (h_at(x, y + 1) - h_at(x, y - 1)) * hs;
                let detail = Vec3::new(-gx, gy, 1.0).normalize_or(Vec3::Z);
                let out_n = rnm_blend(base_n, detail);
                nrm_rgba.push(((out_n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
                nrm_rgba.push(((out_n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
                nrm_rgba.push(((out_n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
                nrm_rgba.push(255);
            }
        }

        [
            Texture {
                name: format!("{name}_PaintBaseColor"),
                width: self.width,
                height: self.height,
                srgb: true,
                rgba8: self.albedo.clone(),
            },
            Texture {
                name: format!("{name}_PaintMetallicRoughness"),
                width: self.width,
                height: self.height,
                srgb: false,
                rgba8: mr_rgba,
            },
            Texture {
                name: format!("{name}_PaintNormal"),
                width: self.width,
                height: self.height,
                srgb: false,
                rgba8: nrm_rgba,
            },
            Texture {
                name: format!("{name}_PaintAO"),
                width: self.width,
                height: self.height,
                srgb: false,
                rgba8: ao_rgba,
            },
        ]
    }
}
