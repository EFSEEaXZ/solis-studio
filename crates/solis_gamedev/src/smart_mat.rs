//! Layered procedural Smart Material definitions and GPU buffer layouts.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

pub const MAX_SMART_LAYERS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmartPreset {
    #[default]
    WornSteel,
    MossyStone,
    PaintedArmor,
    StylizedWood,
    OrganicLeather,
}

impl SmartPreset {
    pub const ALL: [Self; 5] = [
        Self::WornSteel,
        Self::MossyStone,
        Self::PaintedArmor,
        Self::StylizedWood,
        Self::OrganicLeather,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::WornSteel => "worn_steel",
            Self::MossyStone => "mossy_stone",
            Self::PaintedArmor => "painted_armor",
            Self::StylizedWood => "stylized_wood",
            Self::OrganicLeather => "organic_leather",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::WornSteel => "Worn Steel",
            Self::MossyStone => "Mossy Stone",
            Self::PaintedArmor => "Painted Armor",
            Self::StylizedWood => "Stylized Wood",
            Self::OrganicLeather => "Organic Leather",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        let key = s.trim().to_ascii_lowercase().replace([' ', '-'], "_");
        match key.as_str() {
            "worn_steel" | "wornsteel" | "steel" => Some(Self::WornSteel),
            "mossy_stone" | "mossystone" | "stone" => Some(Self::MossyStone),
            "painted_armor" | "paintedarmor" | "armor" => Some(Self::PaintedArmor),
            "stylized_wood" | "stylizedwood" | "wood" => Some(Self::StylizedWood),
            "organic_leather" | "organicleather" | "leather" => Some(Self::OrganicLeather),
            _ => None,
        }
    }

    pub fn build_stack(self) -> MaterialStack {
        crate::smart_presets::build_preset_stack(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Add,
    Overlay,
    Screen,
}

impl BlendMode {
    pub const ALL: [Self; 5] = [
        Self::Normal,
        Self::Multiply,
        Self::Add,
        Self::Overlay,
        Self::Screen,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Multiply => "Multiply",
            Self::Add => "Add",
            Self::Overlay => "Overlay",
            Self::Screen => "Screen",
        }
    }

    pub fn gpu_id(self) -> u32 {
        match self {
            Self::Normal => 0,
            Self::Multiply => 1,
            Self::Add => 2,
            Self::Overlay => 3,
            Self::Screen => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoiseKind {
    #[default]
    Fbm,
    Perlin,
    Worley,
    Voronoi,
    Grunge,
    WoodGrain,
    Pores,
}

impl NoiseKind {
    pub const ALL: [Self; 7] = [
        Self::Fbm,
        Self::Perlin,
        Self::Worley,
        Self::Voronoi,
        Self::Grunge,
        Self::WoodGrain,
        Self::Pores,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Fbm => "FBM",
            Self::Perlin => "Perlin",
            Self::Worley => "Worley",
            Self::Voronoi => "Voronoi",
            Self::Grunge => "Grunge",
            Self::WoodGrain => "Wood Grain",
            Self::Pores => "Pores",
        }
    }

    pub fn gpu_id(self) -> u32 {
        match self {
            Self::Fbm => 0,
            Self::Perlin => 1,
            Self::Worley => 2,
            Self::Voronoi => 3,
            Self::Grunge => 4,
            Self::WoodGrain => 5,
            Self::Pores => 6,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskKind {
    #[default]
    Constant,
    CavityDirt,
    EdgeWear,
    TopDownSlope,
    HeightGrunge,
}

impl MaskKind {
    pub const ALL: [Self; 5] = [
        Self::Constant,
        Self::CavityDirt,
        Self::EdgeWear,
        Self::TopDownSlope,
        Self::HeightGrunge,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Constant => "Constant / Paint",
            Self::CavityDirt => "Cavity / Dirt",
            Self::EdgeWear => "Edge Wear",
            Self::TopDownSlope => "Top-Down Slope",
            Self::HeightGrunge => "Height Grunge",
        }
    }

    pub fn gpu_id(self) -> u32 {
        match self {
            Self::Constant => 0,
            Self::CavityDirt => 1,
            Self::EdgeWear => 2,
            Self::TopDownSlope => 3,
            Self::HeightGrunge => 4,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaskGenerator {
    pub kind: MaskKind,
    pub strength: f32,
    pub threshold: f32,
    pub contrast: f32,
    pub noise_kind: NoiseKind,
    pub noise_scale: f32,
    pub noise_amount: f32,
    pub slope_dir: [f32; 3],
    pub invert: bool,
}

impl Default for MaskGenerator {
    fn default() -> Self {
        Self {
            kind: MaskKind::Constant,
            strength: 1.0,
            threshold: 0.45,
            contrast: 2.5,
            noise_kind: NoiseKind::Fbm,
            noise_scale: 8.0,
            noise_amount: 0.30,
            slope_dir: [0.0, 1.0, 0.0],
            invert: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaterialLayer {
    pub name: String,
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub height_scale: f32,
    pub height_freq: f32,
    pub height_noise: NoiseKind,
    pub opacity: f32,
    pub blend_mode: BlendMode,
    pub color_variation: f32,
    pub roughness_variation: f32,
    pub mask: MaskGenerator,
}

impl Default for MaterialLayer {
    fn default() -> Self {
        Self {
            name: "Base".to_owned(),
            albedo: [0.5, 0.5, 0.5],
            roughness: 0.5,
            metallic: 0.0,
            height_scale: 0.0,
            height_freq: 10.0,
            height_noise: NoiseKind::Fbm,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            color_variation: 0.0,
            roughness_variation: 0.0,
            mask: MaskGenerator::default(),
        }
    }
}

impl MaterialLayer {
    pub fn to_gpu(&self) -> GpuMaterialLayer {
        let d = self.mask.slope_dir;
        let d_len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let sd = if d_len > 1e-5 {
            [d[0] / d_len, d[1] / d_len, d[2] / d_len, 0.0]
        } else {
            [0.0, 1.0, 0.0, 0.0]
        };
        GpuMaterialLayer {
            albedo_rough: [
                self.albedo[0].clamp(0.0, 1.0),
                self.albedo[1].clamp(0.0, 1.0),
                self.albedo[2].clamp(0.0, 1.0),
                self.roughness.clamp(0.0, 1.0),
            ],
            pbr: [
                self.metallic.clamp(0.0, 1.0),
                self.height_scale.clamp(-4.0, 4.0),
                self.height_freq.max(0.01),
                self.opacity.clamp(0.0, 1.0),
            ],
            var_mask: [
                self.color_variation.clamp(0.0, 1.0),
                self.roughness_variation.clamp(0.0, 1.0),
                self.mask.strength.clamp(0.0, 4.0),
                self.mask.threshold.clamp(0.0, 1.0),
            ],
            mask_noise: [
                self.mask.contrast.clamp(0.05, 16.0),
                self.mask.noise_scale.max(0.01),
                self.mask.noise_amount.clamp(0.0, 1.0),
                if self.mask.invert { 1.0 } else { 0.0 },
            ],
            ids: [
                self.blend_mode.gpu_id(),
                self.height_noise.gpu_id(),
                self.mask.kind.gpu_id(),
                self.mask.noise_kind.gpu_id(),
            ],
            slope_dir: sd,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaterialStack {
    pub name: String,
    pub seed: u32,
    pub micro_normal_strength: f32,
    pub ao_cavity_darken: f32,
    pub layers: Vec<MaterialLayer>,
}

impl Default for MaterialStack {
    fn default() -> Self {
        SmartPreset::WornSteel.build_stack()
    }
}

impl MaterialStack {
    /// Scales smart mask strength and opacity for EdgeWear / CavityDirt+Slope / HeightGrunge.
    pub fn apply_knobs(&mut self, edge_wear: f32, dirt: f32, grunge: f32) {
        let ew = edge_wear.clamp(0.0, 2.0);
        let dt = dirt.clamp(0.0, 2.0);
        let gr = grunge.clamp(0.0, 2.0);
        for layer in &mut self.layers {
            match layer.mask.kind {
                MaskKind::EdgeWear => {
                    layer.mask.strength = (layer.mask.strength * ew).clamp(0.0, 4.0);
                    layer.opacity = (layer.opacity * ew.min(1.0)).clamp(0.0, 1.0);
                }
                MaskKind::CavityDirt | MaskKind::TopDownSlope => {
                    layer.mask.strength = (layer.mask.strength * dt).clamp(0.0, 4.0);
                    layer.opacity = (layer.opacity * dt.min(1.0)).clamp(0.0, 1.0);
                }
                MaskKind::HeightGrunge => {
                    layer.mask.strength = (layer.mask.strength * gr).clamp(0.0, 4.0);
                    layer.opacity = (layer.opacity * gr.min(1.0)).clamp(0.0, 1.0);
                }
                MaskKind::Constant => {}
            }
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuSmartParams {
    pub width: u32,
    pub height: u32,
    pub layer_count: u32,
    pub seed: u32,
    pub bmin: [f32; 4],
    pub inv_extent: [f32; 4],
    pub micro_normal_strength: f32,
    pub ao_cavity_darken: f32,
    pub grad_eps: f32,
    pub has_baked: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuMaterialLayer {
    pub albedo_rough: [f32; 4],
    pub pbr: [f32; 4],
    pub var_mask: [f32; 4],
    pub mask_noise: [f32; 4],
    pub ids: [u32; 4],
    pub slope_dir: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuSmartParams>() == 64);
const _: () = assert!(std::mem::size_of::<GpuMaterialLayer>() == 96);
