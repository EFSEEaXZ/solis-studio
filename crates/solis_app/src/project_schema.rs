//! Serde structs of the `.solis` version 1 document.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use solis_core::glam::Vec3;
use solis_core::material::HairShading;
use solis_core::scene::{Material, MaterialKind};
use solis_model::Csg;

use super::{Environment, Render};

/// Read first, so wrong formats and versions fail with a clear message.
#[derive(Deserialize)]
pub struct Header {
    pub format: String,
    pub version: u32,
}

#[derive(Serialize, Deserialize)]
pub struct FileV1 {
    pub format: String,
    pub version: u32,
    #[serde(default)]
    pub generator: String,
    pub camera: CameraV1,
    pub environment: Environment,
    pub render: Render,
    pub materials: Vec<MaterialV1>,
    #[serde(default)]
    pub textures: Vec<TextureV1>,
    pub meshes: Vec<MeshV1>,
    pub nodes: Vec<NodeV1>,
    /// Version 6: hair grooms, rigs, Smart Material stacks, colliders, world & physics world.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v6: Option<super::v6::ExtrasV6>,
}

/// Orbit camera: target, distance and angles (yaw around +Y, pitch), vertical fov.
#[derive(Serialize, Deserialize)]
pub struct CameraV1 {
    pub target: [f32; 3],
    pub distance: f32,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub fov_deg: f32,
}

#[derive(Serialize, Deserialize)]
pub struct NodeV1 {
    pub name: String,
    pub mesh: usize,
    pub material: u32,
    pub position: [f32; 3],
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
    pub visible: bool,
    /// Version 2: rigid body settings (omitted when default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physics: Option<super::physics::PhysicsV2>,
}

#[derive(Serialize, Deserialize)]
pub struct TextureV1 {
    pub name: String,
    pub srgb: bool,
    /// Base64 PNG (RGBA8, lossless).
    pub png: String,
}

/// Local-space mesh; `csg` is present for objects modelled in Studio.
#[derive(Serialize, Deserialize)]
pub struct MeshV1 {
    pub name: String,
    pub material: u32,
    #[serde(default)]
    pub csg: Option<Csg>,
    /// Version 5: sparse sculpt volume (solis_sculpt bytes, base64), for sculpted meshes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sculpt: Option<String>,
    pub geometry: GeometryV1,
}

/// Base64 little-endian arrays: f32 xyz / uv / xyzw, u32 triangle indices.
#[derive(Serialize, Deserialize)]
pub struct GeometryV1 {
    pub vertex_count: usize,
    pub positions: String,
    #[serde(default)]
    pub normals: Option<String>,
    #[serde(default)]
    pub uvs: Option<String>,
    #[serde(default)]
    pub tangents: Option<String>,
    pub indices: String,
}

/// Every [`Material`] field (Principled BSDF subset).
#[derive(Serialize, Deserialize)]
pub struct MaterialV1 {
    pub name: String,
    /// `diffuse` | `mirror` | `glass` | `principled`.
    pub kind: String,
    pub base_color: [f32; 3],
    pub emission: [f32; 3],
    pub ior: f32,
    pub metallic: f32,
    pub roughness: f32,
    pub transmission: f32,
    pub base_tex: Option<u32>,
    pub mr_tex: Option<u32>,
    pub normal_tex: Option<u32>,
    pub normal_scale: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ao_tex: Option<u32>,
    pub absorption: [f32; 3],
    pub two_sided_emission: bool,
    /// v6: Principled Hair inputs (kind `hair`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hair: Option<HairV6>,
}

/// Principled Hair (Chiang, Melanin) inputs of a `hair` material (.solis v6).
#[derive(Serialize, Deserialize)]
pub struct HairV6 {
    pub melanin: f32,
    pub redness: f32,
    pub tint: [f32; 3],
    pub roughness: f32,
    pub radial_roughness: f32,
    pub coat: f32,
    pub offset_deg: f32,
}

fn kind_from(name: &str) -> Option<MaterialKind> {
    MaterialKind::parse(name)
}

impl From<&Material> for MaterialV1 {
    fn from(m: &Material) -> Self {
        Self {
            name: m.name.clone(),
            kind: m.kind.name().to_owned(),
            base_color: m.albedo.to_array(),
            emission: m.emission.to_array(),
            ior: m.ior,
            metallic: m.metallic,
            roughness: m.roughness,
            transmission: m.transmission,
            base_tex: m.base_tex,
            mr_tex: m.mr_tex,
            normal_tex: m.normal_tex,
            normal_scale: m.normal_scale,
            ao_tex: m.ao_tex,
            absorption: m.absorption.to_array(),
            two_sided_emission: m.two_sided_emission,
            hair: (m.kind == MaterialKind::Hair).then(|| {
                let h = &m.hair;
                HairV6 {
                    melanin: h.melanin,
                    redness: h.redness,
                    tint: h.tint.to_array(),
                    roughness: h.roughness,
                    radial_roughness: h.radial_roughness,
                    coat: h.coat,
                    offset_deg: h.offset_deg,
                }
            }),
        }
    }
}

impl MaterialV1 {
    pub fn into_material(self, textures: usize) -> Result<Material> {
        let Some(kind) = kind_from(&self.kind) else {
            bail!("material '{}': unknown kind '{}'", self.name, self.kind);
        };
        let refs = [self.base_tex, self.mr_tex, self.normal_tex, self.ao_tex];
        if refs.into_iter().flatten().any(|t| t as usize >= textures) {
            bail!("material '{}' references a missing texture", self.name);
        }
        Ok(Material {
            name: self.name,
            kind,
            albedo: Vec3::from(self.base_color),
            emission: Vec3::from(self.emission),
            ior: self.ior,
            metallic: self.metallic,
            roughness: self.roughness,
            transmission: self.transmission,
            base_tex: self.base_tex,
            mr_tex: self.mr_tex,
            normal_tex: self.normal_tex,
            normal_scale: self.normal_scale,
            ao_tex: self.ao_tex,
            absorption: Vec3::from(self.absorption),
            two_sided_emission: self.two_sided_emission,
            hair: self
                .hair
                .map_or_else(HairShading::default, |h| HairShading {
                    melanin: h.melanin,
                    redness: h.redness,
                    tint: Vec3::from(h.tint),
                    roughness: h.roughness,
                    radial_roughness: h.radial_roughness,
                    coat: h.coat,
                    offset_deg: h.offset_deg,
                }),
        })
    }
}
