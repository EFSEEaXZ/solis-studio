//! solis_gamedev: Game-Ready Asset Pipeline for Solis Studio.
//!
//! Turns any high-poly sculpt or CSG mesh into a game-ready binary glTF (`.glb`) for
//! Bevy / Unreal / Godot:
//! - Quadric Error Metrics (QEM) decimation with boundary/crease preservation & LOD chains,
//! - Automatic UV unwrapping into [0, 1]^2 with LSCM, MaxRects packing & honest pixel padding,
//! - MikkTSpace-compatible tangent space (glTF 2.0 / OpenGL green-up),
//! - GPU WGSL baking (Tangent-Space Normal, Ambient Occlusion, Curvature) with edge dilation,
//! - Self-contained `.glb` export with embedded PNG maps.

pub mod bake;
pub mod bake_cache;
pub mod bake_raster;
pub mod decimate;
pub mod export_pack;
pub mod glb;
mod glb_anim;
pub mod glb_prefab;
pub mod glb_world;
pub mod paint;
mod quadric;
pub mod smart_mat;
mod smart_presets;
pub mod smart_tex;
pub mod tangent;
pub mod uv;
pub mod uv_charts;
mod uv_geom;

pub use bake::{bake_maps, bake_maps_with, BakeConfig, BakeStats, BakedMaps};
pub use bake_cache::GpuBakePipelines;
pub use decimate::{
    compute_smooth_normals, decimate, generate_lods, DecimateConfig, DecimateStats, LodLevel,
};
pub use export_pack::{export_engine_pack, EngineTarget};
pub use glb::{export_animated_glb, export_game_glb, export_scene_glb};
pub use glb_prefab::{export_game_prefab_glb, GamePrefabInput, PrefabAttachment};
pub use glb_world::{export_world_glb, WorldGlbInput, WorldPropGroup, WorldStaticMesh};
pub use paint::{PaintBlend, PaintBrush, PaintCanvas, PaintSample, StampKind};
pub use smart_mat::{
    BlendMode, MaskGenerator, MaskKind, MaterialLayer, MaterialStack, NoiseKind, SmartPreset,
};
pub use smart_tex::{
    bake_smart_textures, bake_smart_textures_with, rnm_blend, PaintMask, SmartPbrMaps,
    SmartTexConfig, SmartTexStats,
};
pub use tangent::compute_tangents;
pub use uv::{
    count_uv_overlaps, transform_uv_island, unwrap_uv, unwrap_uv_with_seams, uv_islands, UvConfig,
    UvStats,
};
