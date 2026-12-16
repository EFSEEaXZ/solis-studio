//! Host-side mirrors of the WGSL structs (std430 / uniform layouts).
//! Every struct here has a compile-time size assert; keep `shaders/common.wgsl` in sync.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use solis_core::bvh::BvhNode;
use solis_core::scene::Camera;

/// Sample generator selected per render (`params.sampler_kind` in WGSL).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerKind {
    /// PCG white noise.
    Pcg,
    /// Owen-scrambled Sobol (default).
    Sobol,
}

impl SamplerKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "pcg" => Some(Self::Pcg),
            "sobol" => Some(Self::Sobol),
            _ => None,
        }
    }

    pub fn gpu_id(self) -> u32 {
        match self {
            Self::Pcg => 0,
            Self::Sobol => 1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Pcg => "pcg",
            Self::Sobol => "sobol",
        }
    }
}

/// Viewport shading mode (`params.view_flags & 0xff` in WGSL).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ViewMode {
    #[default]
    PathTraced,
    Clay,
    Normals,
    UvChecker,
    BaseColor,
    Roughness,
    Metallic,
    Ao,
    NormalMap,
}

impl ViewMode {
    pub const ALL: [Self; 9] = [
        Self::PathTraced,
        Self::Clay,
        Self::Normals,
        Self::UvChecker,
        Self::BaseColor,
        Self::Roughness,
        Self::Metallic,
        Self::Ao,
        Self::NormalMap,
    ];

    pub fn gpu_id(self) -> u32 {
        match self {
            Self::PathTraced => 0,
            Self::Clay => 1,
            Self::Normals => 2,
            Self::UvChecker => 3,
            Self::BaseColor => 4,
            Self::Roughness => 5,
            Self::Metallic => 6,
            Self::Ao => 7,
            Self::NormalMap => 8,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::PathTraced => "Path Traced",
            Self::Clay => "Clay",
            Self::Normals => "Normals",
            Self::UvChecker => "UV Checker",
            Self::BaseColor => "Base Color",
            Self::Roughness => "Roughness",
            Self::Metallic => "Metallic",
            Self::Ao => "AO",
            Self::NormalMap => "Normal Map",
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            Self::PathTraced => "PT",
            Self::Clay => "Clay",
            Self::Normals => "Norm",
            Self::UvChecker => "UV",
            Self::BaseColor => "Col",
            Self::Roughness => "Rgh",
            Self::Metallic => "Met",
            Self::Ao => "AO",
            Self::NormalMap => "NMap",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s
            .trim()
            .to_ascii_lowercase()
            .replace([' ', '-'], "_")
            .as_str()
        {
            "pathtraced" | "path_traced" | "pt" | "rendered" => Some(Self::PathTraced),
            "clay" | "solid" | "matcap" => Some(Self::Clay),
            "normals" | "normal" => Some(Self::Normals),
            "uv" | "uv_checker" | "uvchecker" => Some(Self::UvChecker),
            "base_color" | "basecolor" | "albedo" | "color" => Some(Self::BaseColor),
            "roughness" | "rough" => Some(Self::Roughness),
            "metallic" | "metal" => Some(Self::Metallic),
            "ao" | "occlusion" => Some(Self::Ao),
            "normal_map" | "normalmap" => Some(Self::NormalMap),
            _ => None,
        }
    }
}

/// Bit flags packed into `GpuParams::view_flags` alongside `ViewMode::gpu_id()`.
pub const VIEW_FLAG_WIREFRAME: u32 = 1 << 8;
pub const VIEW_FLAG_ORTHO: u32 = 1 << 9;

/// Bit flags packed into `GpuParams::sky_flags`.
pub const SKY_FLAG_PHYSICAL: u32 = 1 << 0;

/// Maximum analytic Point / Spot / Directional lights supported simultaneously on GPU.
pub const MAX_ANALYTIC_LIGHTS: usize = 8;

/// Procedural Rayleigh + Mie physical sky and solar disk configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SkyConfig {
    pub enabled: bool,
    /// Sun elevation above horizon in degrees (`-5..=88`).
    pub elevation_deg: f32,
    /// Sun compass azimuth in degrees (`0..=360`).
    pub azimuth_deg: f32,
    /// Solar disk angular diameter in degrees (`0.2..=12.0`, larger = softer shadows).
    pub sun_angular_deg: f32,
    /// Sky and sun luminance multiplier.
    pub intensity: f32,
    /// Atmospheric turbidity / haze (`1.5..=8.0`).
    pub turbidity: f32,
}

impl Default for SkyConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            elevation_deg: 28.0,
            azimuth_deg: 40.0,
            sun_angular_deg: 0.65,
            intensity: 1.0,
            turbidity: 2.4,
        }
    }
}

impl SkyConfig {
    /// Unit vector pointing toward the sun in Solis Y-up world coordinates.
    pub fn sun_dir(self) -> [f32; 3] {
        let el = self.elevation_deg.clamp(-10.0, 89.5).to_radians();
        let az = self.azimuth_deg.to_radians();
        let ce = el.cos();
        [ce * az.sin(), el.sin(), ce * az.cos()]
    }

    /// Cosine of the solar disk half-angle.
    pub fn sun_cos_half(self) -> f32 {
        (self.sun_angular_deg.clamp(0.15, 18.0) * 0.5)
            .to_radians()
            .cos()
    }

    /// Physical sun disk radiance scaled inversely by solid angle so total solar irradiance stays
    /// consistent as `sun_angular_deg` changes (softening shadows without blowing out exposure).
    pub fn sun_radiance(self) -> [f32; 3] {
        let sin_el = self.elevation_deg.clamp(-5.0, 89.5).to_radians().sin();
        let horizon = (1.0 - sin_el.clamp(0.0, 1.0)).powf(3.0);
        let above = ((sin_el + 0.04) / 0.14).clamp(0.0, 1.0);
        // Warm golden-amber near horizon, crisp daylight white at high elevation.
        let r = 1.0 + 0.35 * horizon;
        let g = (1.0 - 0.42 * horizon).max(0.22);
        let b = (1.0 - 0.78 * horizon).max(0.06);
        let cos_h = self.sun_cos_half();
        let solid_angle = (2.0 * std::f32::consts::PI * (1.0 - cos_h)).max(1e-6);
        // Target solar irradiance ~ 4.2 linear units at zenith (scaled by `intensity`).
        let irr =
            4.2 * above * self.intensity.max(0.0) / (1.0 + 0.12 * (self.turbidity - 2.0).max(0.0));
        let rad = irr / solid_angle;
        [r * rad, g * rad, b * rad]
    }
}

/// Kind of real-time GPU analytic light (`Point`, `Spot`, or `Directional`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AnalyticLightKind {
    #[default]
    Point,
    Spot,
    Directional,
}

impl AnalyticLightKind {
    pub const ALL: [Self; 3] = [Self::Point, Self::Spot, Self::Directional];

    pub fn gpu_id(self) -> f32 {
        match self {
            Self::Point => 0.0,
            Self::Spot => 1.0,
            Self::Directional => 2.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Point => "Point",
            Self::Spot => "Spot",
            Self::Directional => "Sun / Dir",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "point" | "bulb" | "omni" => Some(Self::Point),
            "spot" | "spotlight" | "cone" => Some(Self::Spot),
            "directional" | "dir" | "sun" => Some(Self::Directional),
            _ => None,
        }
    }
}

/// Editable scene-level analytic light evaluated via NEE with soft shadows in `trace.wgsl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnalyticLight {
    pub name: String,
    pub kind: AnalyticLightKind,
    pub enabled: bool,
    /// World position in metres (for `Point` and `Spot`).
    pub position: [f32; 3],
    /// Emission direction pointing FROM the light (for `Spot` and `Directional`).
    pub direction: [f32; 3],
    /// Linear RGB tint.
    pub color: [f32; 3],
    /// Radiant intensity (W/sr for Point/Spot; irradiance for Directional).
    pub intensity: f32,
    /// Soft-shadow radius: sphere radius in metres (Point/Spot) or angular radius in degrees (Directional).
    pub radius: f32,
    /// Outer full cone angle in degrees (Spot only).
    pub spot_deg: f32,
    /// Soft penumbra fraction `0.0..=1.0` (Spot only).
    pub spot_blend: f32,
}

impl Default for AnalyticLight {
    fn default() -> Self {
        Self {
            name: "Light".to_owned(),
            kind: AnalyticLightKind::Point,
            enabled: true,
            position: [0.6, 1.2, 0.8],
            direction: [0.0, -1.0, 0.0],
            color: [1.0, 0.94, 0.86],
            intensity: 4.0,
            radius: 0.08,
            spot_deg: 48.0,
            spot_blend: 0.3,
        }
    }
}

impl AnalyticLight {
    pub fn to_gpu(&self) -> GpuAnalyticLight {
        let d = glam::Vec3::from(self.direction).normalize_or(glam::Vec3::NEG_Y);
        let r = match self.kind {
            AnalyticLightKind::Directional => self.radius.clamp(0.0, 25.0).to_radians().tan(),
            _ => self.radius.max(0.0),
        };
        let half_outer = (self.spot_deg.clamp(1.0, 175.0) * 0.5).to_radians();
        let half_inner = half_outer * (1.0 - self.spot_blend.clamp(0.0, 0.99));
        let i = self.intensity.max(0.0);
        GpuAnalyticLight {
            pos_kind: [
                self.position[0],
                self.position[1],
                self.position[2],
                self.kind.gpu_id(),
            ],
            dir_radius: [d.x, d.y, d.z, r],
            color_intensity: [self.color[0] * i, self.color[1] * i, self.color[2] * i, i],
            cone: [half_inner.cos(), half_outer.cos(), 0.0, 0.0],
        }
    }
}

/// GPU uniform layout of one analytic light (64 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuAnalyticLight {
    pub pos_kind: [f32; 4],
    pub dir_radius: [f32; 4],
    pub color_intensity: [f32; 4],
    pub cone: [f32; 4],
}

/// GPU uniform block holding up to `MAX_ANALYTIC_LIGHTS` analytic lights (528 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuAnalyticLights {
    pub count: u32,
    pub pad: [u32; 3],
    pub lights: [GpuAnalyticLight; MAX_ANALYTIC_LIGHTS],
}

/// Uniform block. vec3 + scalar pairs fill one 16-byte slot each.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuParams {
    pub cam_pos: [f32; 3],
    pub frame: u32,
    pub cam_right: [f32; 3],
    pub width: u32,
    pub cam_up: [f32; 3],
    pub height: u32,
    pub cam_fwd: [f32; 3],
    pub max_depth: u32,
    pub env: [f32; 3],
    pub light_count: u32,
    pub tan_half_fov: f32,
    pub aspect: f32,
    pub light_total_area: f32,
    pub spp: u32,
    pub sampler_kind: u32,
    pub seed: u32,
    pub tex_count: u32,
    /// Low 8 bits = `ViewMode::gpu_id()`, bit 8 = wireframe overlay, bit 9 = orthographic camera.
    pub view_flags: u32,
    /// HDRI size in pixels (0 = constant `env` colour).
    pub env_w: u32,
    pub env_h: u32,
    pub env_strength: f32,
    /// Probability of sampling the HDRI in NEE (0 without a map, 1 without triangle lights).
    pub env_prob: f32,
    pub env_rot_cos: f32,
    pub env_rot_sin: f32,
    pub env_marg_off: u32,
    pub env_cond_off: u32,
    /// Thin-lens aperture radius in metres (`0` = pinhole camera).
    pub dof_aperture: f32,
    /// Focus plane distance along camera forward axis in metres.
    pub dof_focus_dist: f32,
    /// Indirect radiance firefly clamp (`0` = disabled / fully unbiased).
    pub firefly_clamp: f32,
    /// Sky bit flags (`SKY_FLAG_PHYSICAL`).
    pub sky_flags: u32,
    /// Unit vector pointing toward the sun (for physical sky).
    pub sun_dir: [f32; 3],
    /// Cosine of solar disk half-angle.
    pub sun_cos_half: f32,
    /// Linear radiance of the solar disk.
    pub sun_radiance: [f32; 3],
    /// Atmospheric turbidity (`1.5..=8.0`).
    pub sky_turbidity: f32,
}

impl GpuParams {
    pub fn set_camera(&mut self, cam: &Camera) {
        let (r, u, f) = cam.basis();
        self.cam_pos = cam.position.to_array();
        self.cam_right = r.to_array();
        self.cam_up = u.to_array();
        self.cam_fwd = f.to_array();
        self.tan_half_fov = (cam.vfov_deg.to_radians() * 0.5).tan();
        self.aspect = self.width as f32 / self.height.max(1) as f32;
    }
}

/// Intersection-only triangle (48 B). Material id is a real u32 lane.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuTriangle {
    pub v0: [f32; 3],
    pub material: u32,
    pub e1: [f32; 4],
    pub e2: [f32; 4],
}

/// Shading attributes, same order as `GpuTriangle` (128 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuTriAttr {
    pub n: [[f32; 4]; 3],
    pub t: [[f32; 4]; 3],
    pub uv01: [f32; 4],
    pub uv2: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuMaterial {
    pub base: [f32; 3],
    pub kind: u32,
    pub emission: [f32; 3],
    pub flags: u32,
    pub absorb: [f32; 3],
    pub ior: f32,
    pub metallic: f32,
    pub roughness: f32,
    pub transmission: f32,
    pub normal_scale: f32,
    pub base_tex: u32,
    pub mr_tex: u32,
    pub normal_tex: u32,
    pub ao_tex: u32,
}

/// Emissive triangle with inclusive area CDF for area-proportional light picking.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuLight {
    pub tri: u32,
    pub area: f32,
    pub cdf: f32,
    pub pad: u32,
}

/// One texture inside the shared texel buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuTexInfo {
    pub offset: u32,
    pub width: u32,
    pub height: u32,
    pub srgb: u32,
}

const _: () = assert!(std::mem::size_of::<GpuParams>() == 192);
const _: () = assert!(std::mem::size_of::<GpuAnalyticLight>() == 64);
const _: () = assert!(std::mem::size_of::<GpuAnalyticLights>() == 528);
const _: () = assert!(std::mem::size_of::<GpuTriangle>() == 48);
const _: () = assert!(std::mem::size_of::<GpuTriAttr>() == 128);
const _: () = assert!(std::mem::size_of::<GpuMaterial>() == 80);
const _: () = assert!(std::mem::size_of::<GpuLight>() == 16);
const _: () = assert!(std::mem::size_of::<GpuTexInfo>() == 16);
const _: () = assert!(std::mem::size_of::<BvhNode>() == 32);
