//! Host-side mirrors of the WGSL structs (std430 / uniform layouts).
//! Every struct here has a compile-time size assert; keep `shaders/common.wgsl` in sync.

use bytemuck::{Pod, Zeroable};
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

const _: () = assert!(std::mem::size_of::<GpuParams>() == 144);
const _: () = assert!(std::mem::size_of::<GpuTriangle>() == 48);
const _: () = assert!(std::mem::size_of::<GpuTriAttr>() == 128);
const _: () = assert!(std::mem::size_of::<GpuMaterial>() == 80);
const _: () = assert!(std::mem::size_of::<GpuLight>() == 16);
const _: () = assert!(std::mem::size_of::<GpuTexInfo>() == 16);
const _: () = assert!(std::mem::size_of::<BvhNode>() == 32);
