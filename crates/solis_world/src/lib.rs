//! solis_world: Procedural Environment & Level Kit for Solis Studio.

pub mod biome;
pub mod blockout;
pub mod erosion;
pub mod noise;
pub mod props;
pub mod scatter;
pub mod terrain;

pub use biome::{
    bake_terrain_pbr, generate_splatmap, SplatChannel, Splatmap, TerrainPbrMaps, TerrainTexConfig,
};
pub use blockout::{generate_level_blockout, BlockoutConfig, BlockoutOutput, BlockoutPreset};
pub use erosion::{erode_heightfield, ErosionConfig, ErosionStats};
pub use props::{build_starter_prop, PropAsset, PropKind};
pub use scatter::{scatter_on_terrain, PropInstance, ScatterConfig};
pub use terrain::{BiomePreset, Heightfield, TerrainConfig};
