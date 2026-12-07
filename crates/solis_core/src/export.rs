//! JSON scene export consumed by `tools/cycles_reference.py` (Blender Cycles oracle).
//! Coordinates stay Y-up; the Blender script converts to Z-up.

use serde::Serialize;

use crate::scene::Scene;

#[derive(Debug, Clone, Serialize)]
pub struct CameraExport {
    pub position: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub vfov_deg: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct MaterialExport {
    pub name: String,
    pub kind: &'static str,
    pub albedo: [f32; 3],
    pub emission: [f32; 3],
    pub ior: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct MeshExport {
    pub name: String,
    pub material: u32,
    pub positions: Vec<[f32; 3]>,
    pub normals: Option<Vec<[f32; 3]>>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SceneExport {
    pub format: &'static str,
    pub up_axis: &'static str,
    pub width: u32,
    pub height: u32,
    pub max_bounces: u32,
    pub camera: CameraExport,
    pub environment: [f32; 3],
    pub materials: Vec<MaterialExport>,
    pub meshes: Vec<MeshExport>,
}

pub fn export_scene(scene: &Scene, width: u32, height: u32, max_bounces: u32) -> SceneExport {
    let cam = &scene.camera;
    SceneExport {
        format: "solis-scene-v1",
        up_axis: "Y",
        width,
        height,
        max_bounces,
        camera: CameraExport {
            position: cam.position.to_array(),
            target: cam.target.to_array(),
            up: cam.up.to_array(),
            vfov_deg: cam.vfov_deg,
        },
        environment: scene.environment.to_array(),
        materials: scene
            .materials
            .iter()
            .map(|m| MaterialExport {
                name: m.name.clone(),
                kind: m.kind.name(),
                albedo: m.albedo.to_array(),
                emission: m.emission.to_array(),
                ior: m.ior,
            })
            .collect(),
        meshes: scene
            .meshes
            .iter()
            .map(|m| MeshExport {
                name: m.name.clone(),
                material: m.material,
                positions: m.positions.iter().map(|p| p.to_array()).collect(),
                normals: m
                    .normals
                    .as_ref()
                    .map(|ns| ns.iter().map(|n| n.to_array()).collect()),
                indices: m.indices.clone(),
            })
            .collect(),
    }
}

pub fn to_json(export: &SceneExport) -> Result<String, serde_json::Error> {
    serde_json::to_string(export)
}
