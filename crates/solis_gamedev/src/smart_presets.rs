//! Built-in Smart Material presets (WornSteel, MossyStone, PaintedArmor, StylizedWood, OrganicLeather).

use crate::smart_mat::{
    BlendMode, MaskGenerator, MaskKind, MaterialLayer, MaterialStack, NoiseKind, SmartPreset,
};

pub fn build_preset_stack(preset: SmartPreset) -> MaterialStack {
    match preset {
        SmartPreset::WornSteel => worn_steel_stack(),
        SmartPreset::MossyStone => mossy_stone_stack(),
        SmartPreset::PaintedArmor => painted_armor_stack(),
        SmartPreset::StylizedWood => stylized_wood_stack(),
        SmartPreset::OrganicLeather => organic_leather_stack(),
    }
}

fn worn_steel_stack() -> MaterialStack {
    MaterialStack {
        name: "WornSteel".to_owned(),
        seed: 101,
        micro_normal_strength: 1.15,
        ao_cavity_darken: 0.30,
        layers: vec![
            MaterialLayer {
                name: "DarkSteelBase".to_owned(),
                albedo: [0.18, 0.20, 0.23],
                roughness: 0.44,
                metallic: 0.92,
                height_scale: 0.35,
                height_freq: 14.0,
                height_noise: NoiseKind::Grunge,
                color_variation: 0.14,
                roughness_variation: 0.16,
                ..Default::default()
            },
            MaterialLayer {
                name: "OilGrunge".to_owned(),
                albedo: [0.11, 0.12, 0.13],
                roughness: 0.68,
                metallic: 0.55,
                height_scale: 0.20,
                height_freq: 8.0,
                height_noise: NoiseKind::Fbm,
                opacity: 0.55,
                blend_mode: BlendMode::Normal,
                color_variation: 0.10,
                roughness_variation: 0.12,
                mask: MaskGenerator {
                    kind: MaskKind::HeightGrunge,
                    strength: 1.0,
                    threshold: 0.48,
                    contrast: 2.8,
                    noise_kind: NoiseKind::Grunge,
                    noise_scale: 6.5,
                    noise_amount: 0.45,
                    ..Default::default()
                },
            },
            MaterialLayer {
                name: "CavityRustDirt".to_owned(),
                albedo: [0.14, 0.08, 0.05],
                roughness: 0.88,
                metallic: 0.10,
                height_scale: 0.45,
                height_freq: 22.0,
                height_noise: NoiseKind::Worley,
                opacity: 0.90,
                color_variation: 0.18,
                roughness_variation: 0.10,
                mask: MaskGenerator {
                    kind: MaskKind::CavityDirt,
                    strength: 1.25,
                    threshold: 0.32,
                    contrast: 3.4,
                    noise_kind: NoiseKind::Grunge,
                    noise_scale: 10.0,
                    noise_amount: 0.35,
                    ..Default::default()
                },
                ..Default::default()
            },
            MaterialLayer {
                name: "BrightEdgeWear".to_owned(),
                albedo: [0.76, 0.79, 0.83],
                roughness: 0.18,
                metallic: 0.98,
                height_scale: -0.15,
                height_freq: 26.0,
                height_noise: NoiseKind::Fbm,
                opacity: 0.92,
                color_variation: 0.06,
                roughness_variation: 0.06,
                mask: MaskGenerator {
                    kind: MaskKind::EdgeWear,
                    strength: 1.35,
                    threshold: 0.30,
                    contrast: 4.0,
                    noise_kind: NoiseKind::Grunge,
                    noise_scale: 12.0,
                    noise_amount: 0.40,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
    }
}

fn mossy_stone_stack() -> MaterialStack {
    MaterialStack {
        name: "MossyStone".to_owned(),
        seed: 202,
        micro_normal_strength: 1.45,
        ao_cavity_darken: 0.35,
        layers: vec![
            MaterialLayer {
                name: "GraniteBase".to_owned(),
                albedo: [0.27, 0.26, 0.24],
                roughness: 0.84,
                metallic: 0.0,
                height_scale: 0.85,
                height_freq: 10.0,
                height_noise: NoiseKind::Voronoi,
                color_variation: 0.22,
                roughness_variation: 0.12,
                ..Default::default()
            },
            MaterialLayer {
                name: "StoneEdgeChalk".to_owned(),
                albedo: [0.46, 0.44, 0.40],
                roughness: 0.76,
                metallic: 0.0,
                height_scale: 0.30,
                height_freq: 18.0,
                height_noise: NoiseKind::Fbm,
                opacity: 0.65,
                mask: MaskGenerator {
                    kind: MaskKind::EdgeWear,
                    strength: 1.15,
                    threshold: 0.36,
                    contrast: 3.2,
                    noise_kind: NoiseKind::Fbm,
                    noise_scale: 11.0,
                    noise_amount: 0.35,
                    ..Default::default()
                },
                ..Default::default()
            },
            MaterialLayer {
                name: "CreviceSoil".to_owned(),
                albedo: [0.09, 0.07, 0.05],
                roughness: 0.94,
                metallic: 0.0,
                height_scale: 0.40,
                height_freq: 16.0,
                height_noise: NoiseKind::Worley,
                opacity: 0.85,
                mask: MaskGenerator {
                    kind: MaskKind::CavityDirt,
                    strength: 1.20,
                    threshold: 0.34,
                    contrast: 3.0,
                    noise_kind: NoiseKind::Grunge,
                    noise_scale: 9.0,
                    noise_amount: 0.30,
                    ..Default::default()
                },
                ..Default::default()
            },
            MaterialLayer {
                name: "TopDownMoss".to_owned(),
                albedo: [0.10, 0.24, 0.06],
                roughness: 0.90,
                metallic: 0.0,
                height_scale: 0.65,
                height_freq: 24.0,
                height_noise: NoiseKind::Fbm,
                opacity: 0.95,
                color_variation: 0.24,
                roughness_variation: 0.08,
                mask: MaskGenerator {
                    kind: MaskKind::TopDownSlope,
                    strength: 1.25,
                    threshold: 0.42,
                    contrast: 4.2,
                    noise_kind: NoiseKind::Grunge,
                    noise_scale: 7.0,
                    noise_amount: 0.45,
                    slope_dir: [0.0, 1.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
    }
}

fn painted_armor_stack() -> MaterialStack {
    MaterialStack {
        name: "PaintedArmor".to_owned(),
        seed: 303,
        micro_normal_strength: 1.05,
        ao_cavity_darken: 0.28,
        layers: vec![
            MaterialLayer {
                name: "OliveEnamelPaint".to_owned(),
                albedo: [0.15, 0.23, 0.14],
                roughness: 0.40,
                metallic: 0.06,
                height_scale: 0.25,
                height_freq: 16.0,
                height_noise: NoiseKind::Perlin,
                color_variation: 0.12,
                roughness_variation: 0.14,
                ..Default::default()
            },
            MaterialLayer {
                name: "SurfaceScuff".to_owned(),
                albedo: [0.22, 0.27, 0.18],
                roughness: 0.62,
                metallic: 0.08,
                height_scale: 0.18,
                height_freq: 12.0,
                height_noise: NoiseKind::Grunge,
                opacity: 0.50,
                mask: MaskGenerator {
                    kind: MaskKind::HeightGrunge,
                    strength: 1.0,
                    threshold: 0.52,
                    contrast: 3.0,
                    noise_kind: NoiseKind::Grunge,
                    noise_scale: 8.0,
                    noise_amount: 0.40,
                    ..Default::default()
                },
                ..Default::default()
            },
            MaterialLayer {
                name: "GrimeInSeams".to_owned(),
                albedo: [0.08, 0.06, 0.04],
                roughness: 0.90,
                metallic: 0.02,
                height_scale: 0.35,
                height_freq: 20.0,
                height_noise: NoiseKind::Worley,
                opacity: 0.85,
                mask: MaskGenerator {
                    kind: MaskKind::CavityDirt,
                    strength: 1.20,
                    threshold: 0.34,
                    contrast: 3.5,
                    noise_kind: NoiseKind::Grunge,
                    noise_scale: 10.0,
                    noise_amount: 0.30,
                    ..Default::default()
                },
                ..Default::default()
            },
            MaterialLayer {
                name: "ChippedBareMetal".to_owned(),
                albedo: [0.68, 0.71, 0.75],
                roughness: 0.22,
                metallic: 0.96,
                height_scale: -0.45,
                height_freq: 24.0,
                height_noise: NoiseKind::Grunge,
                opacity: 0.95,
                color_variation: 0.08,
                roughness_variation: 0.06,
                mask: MaskGenerator {
                    kind: MaskKind::EdgeWear,
                    strength: 1.40,
                    threshold: 0.32,
                    contrast: 5.5,
                    noise_kind: NoiseKind::Grunge,
                    noise_scale: 11.0,
                    noise_amount: 0.48,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
    }
}

fn stylized_wood_stack() -> MaterialStack {
    MaterialStack {
        name: "StylizedWood".to_owned(),
        seed: 404,
        micro_normal_strength: 1.25,
        ao_cavity_darken: 0.32,
        layers: vec![
            MaterialLayer {
                name: "WarmTimberGrain".to_owned(),
                albedo: [0.30, 0.16, 0.07],
                roughness: 0.64,
                metallic: 0.0,
                height_scale: 0.70,
                height_freq: 10.0,
                height_noise: NoiseKind::WoodGrain,
                color_variation: 0.26,
                roughness_variation: 0.16,
                ..Default::default()
            },
            MaterialLayer {
                name: "DarkWoodFibers".to_owned(),
                albedo: [0.14, 0.07, 0.03],
                roughness: 0.76,
                metallic: 0.0,
                height_scale: 0.35,
                height_freq: 16.0,
                height_noise: NoiseKind::WoodGrain,
                opacity: 0.60,
                blend_mode: BlendMode::Multiply,
                mask: MaskGenerator {
                    kind: MaskKind::HeightGrunge,
                    strength: 1.0,
                    threshold: 0.45,
                    contrast: 2.5,
                    noise_kind: NoiseKind::WoodGrain,
                    noise_scale: 8.0,
                    noise_amount: 0.35,
                    ..Default::default()
                },
                ..Default::default()
            },
            MaterialLayer {
                name: "CavityStain".to_owned(),
                albedo: [0.08, 0.04, 0.02],
                roughness: 0.88,
                metallic: 0.0,
                height_scale: 0.20,
                height_freq: 18.0,
                height_noise: NoiseKind::Fbm,
                opacity: 0.80,
                mask: MaskGenerator {
                    kind: MaskKind::CavityDirt,
                    strength: 1.15,
                    threshold: 0.35,
                    contrast: 3.2,
                    noise_kind: NoiseKind::Fbm,
                    noise_scale: 9.0,
                    noise_amount: 0.25,
                    ..Default::default()
                },
                ..Default::default()
            },
            MaterialLayer {
                name: "WornEdges".to_owned(),
                albedo: [0.48, 0.30, 0.15],
                roughness: 0.46,
                metallic: 0.0,
                height_scale: 0.15,
                height_freq: 20.0,
                height_noise: NoiseKind::Perlin,
                opacity: 0.55,
                mask: MaskGenerator {
                    kind: MaskKind::EdgeWear,
                    strength: 1.10,
                    threshold: 0.38,
                    contrast: 3.5,
                    noise_kind: NoiseKind::Fbm,
                    noise_scale: 12.0,
                    noise_amount: 0.30,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
    }
}

fn organic_leather_stack() -> MaterialStack {
    MaterialStack {
        name: "OrganicLeather".to_owned(),
        seed: 505,
        micro_normal_strength: 1.10,
        ao_cavity_darken: 0.26,
        layers: vec![
            MaterialLayer {
                name: "TannedLeatherBase".to_owned(),
                albedo: [0.24, 0.11, 0.06],
                roughness: 0.52,
                metallic: 0.0,
                height_scale: 0.65,
                height_freq: 28.0,
                height_noise: NoiseKind::Pores,
                color_variation: 0.16,
                roughness_variation: 0.18,
                ..Default::default()
            },
            MaterialLayer {
                name: "SkinOilSheen".to_owned(),
                albedo: [0.28, 0.14, 0.07],
                roughness: 0.30,
                metallic: 0.0,
                height_scale: 0.15,
                height_freq: 14.0,
                height_noise: NoiseKind::Perlin,
                opacity: 0.55,
                mask: MaskGenerator {
                    kind: MaskKind::HeightGrunge,
                    strength: 1.0,
                    threshold: 0.50,
                    contrast: 2.6,
                    noise_kind: NoiseKind::Fbm,
                    noise_scale: 5.5,
                    noise_amount: 0.35,
                    ..Default::default()
                },
                ..Default::default()
            },
            MaterialLayer {
                name: "CreaseDarkening".to_owned(),
                albedo: [0.09, 0.04, 0.02],
                roughness: 0.78,
                metallic: 0.0,
                height_scale: 0.25,
                height_freq: 22.0,
                height_noise: NoiseKind::Pores,
                opacity: 0.82,
                mask: MaskGenerator {
                    kind: MaskKind::CavityDirt,
                    strength: 1.15,
                    threshold: 0.34,
                    contrast: 3.0,
                    noise_kind: NoiseKind::Fbm,
                    noise_scale: 8.0,
                    noise_amount: 0.25,
                    ..Default::default()
                },
                ..Default::default()
            },
            MaterialLayer {
                name: "RubbedHighlights".to_owned(),
                albedo: [0.39, 0.21, 0.11],
                roughness: 0.34,
                metallic: 0.0,
                height_scale: -0.10,
                height_freq: 24.0,
                height_noise: NoiseKind::Perlin,
                opacity: 0.65,
                mask: MaskGenerator {
                    kind: MaskKind::EdgeWear,
                    strength: 1.15,
                    threshold: 0.36,
                    contrast: 3.2,
                    noise_kind: NoiseKind::Grunge,
                    noise_scale: 9.0,
                    noise_amount: 0.32,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
    }
}
