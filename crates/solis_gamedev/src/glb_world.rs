//! World `.glb` exporter with `EXT_mesh_gpu_instancing` (`TRANSLATION`, `ROTATION`, `SCALE`
//! accessors), fallback individual nodes and `-colonly` collision proxy nodes.

use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_core::graph::Transform;
use solis_core::scene::{Camera, Material, Mesh, Texture};
use solis_phys::CollisionProxy;

use crate::glb::GlbBuilder;
use crate::glb_prefab::trimesh_to_collider_mesh;

pub struct WorldStaticMesh<'a> {
    pub name: String,
    pub mesh: &'a Mesh,
    pub material: &'a Material,
    pub transform: Transform,
}

pub struct WorldPropGroup<'a> {
    pub name: String,
    pub mesh: &'a Mesh,
    pub material: &'a Material,
    pub instances: Vec<Transform>,
}

pub struct WorldGlbInput<'a> {
    pub static_meshes: Vec<WorldStaticMesh<'a>>,
    pub prop_groups: Vec<WorldPropGroup<'a>>,
    pub colliders: &'a [CollisionProxy],
    pub textures: &'a [Texture],
    pub camera: Option<(&'a Camera, f32)>,
    pub use_gpu_instancing: bool,
}

/// Exports terrain, modular blockout meshes, GPU-instanced props (`EXT_mesh_gpu_instancing`)
/// and `-colonly` collision proxies into a single self-contained `.glb`.
pub fn export_world_glb<'a>(input: &WorldGlbInput<'a>) -> Result<Vec<u8>, String> {
    let mut b = GlbBuilder::default();
    let mut used_ext: Vec<&'static str> = Vec::new();
    let mut materials: Vec<Value> = Vec::new();
    let mut seen_mats: Vec<&Material> = Vec::new();
    let mut meshes: Vec<Value> = Vec::new();
    let mut nodes: Vec<Value> = Vec::new();

    let mut intern_mat = |mat: &'a Material,
                          b: &mut GlbBuilder,
                          used_ext: &mut Vec<&'static str>|
     -> Result<usize, String> {
        if let Some(idx) = seen_mats.iter().position(|&m| m == mat) {
            return Ok(idx);
        }
        let idx = materials.len();
        materials.push(b.material(mat, input.textures, used_ext)?);
        seen_mats.push(mat);
        Ok(idx)
    };

    for st in &input.static_meshes {
        if st.mesh.indices.is_empty() {
            continue;
        }
        let mat_idx = intern_mat(st.material, &mut b, &mut used_ext)?;
        let mesh_idx = meshes.len();
        meshes.push(b.mesh(st.mesh, mat_idx, None)?);
        let t = &st.transform;
        nodes.push(json!({
            "name": st.name,
            "mesh": mesh_idx,
            "translation": t.position.to_array(),
            "rotation": t.rotation().normalize().to_array(),
            "scale": t.clamped_scale().to_array(),
        }));
    }

    for group in &input.prop_groups {
        if group.instances.is_empty() || group.mesh.indices.is_empty() {
            continue;
        }
        let mat_idx = intern_mat(group.material, &mut b, &mut used_ext)?;
        let mesh_idx = meshes.len();
        meshes.push(b.mesh(group.mesh, mat_idx, None)?);

        if input.use_gpu_instancing {
            if !used_ext.contains(&"EXT_mesh_gpu_instancing") {
                used_ext.push("EXT_mesh_gpu_instancing");
            }
            let n = group.instances.len();
            let mut t_data = Vec::with_capacity(n * 3);
            let mut r_data = Vec::with_capacity(n * 4);
            let mut s_data = Vec::with_capacity(n * 3);
            for tf in &group.instances {
                t_data.extend_from_slice(&tf.position.to_array());
                r_data.extend_from_slice(&tf.rotation().normalize().to_array());
                s_data.extend_from_slice(&tf.clamped_scale().to_array());
            }
            // EXT_mesh_gpu_instancing accessors must not set bufferView.target.
            let acc_t = b.floats_raw(&t_data, 3, "VEC3", false, None);
            let acc_r = b.floats_raw(&r_data, 4, "VEC4", false, None);
            let acc_s = b.floats_raw(&s_data, 3, "VEC3", false, None);
            nodes.push(json!({
                "name": format!("{}_Instances", group.name),
                "mesh": mesh_idx,
                "extensions": {
                    "EXT_mesh_gpu_instancing": {
                        "attributes": {
                            "TRANSLATION": acc_t,
                            "ROTATION": acc_r,
                            "SCALE": acc_s,
                        }
                    }
                }
            }));
        } else {
            for (k, tf) in group.instances.iter().enumerate() {
                nodes.push(json!({
                    "name": format!("{}_{k}", group.name),
                    "mesh": mesh_idx,
                    "translation": tf.position.to_array(),
                    "rotation": tf.rotation().normalize().to_array(),
                    "scale": tf.clamped_scale().to_array(),
                }));
            }
        }
    }

    if !input.colliders.is_empty() {
        let col_mat_idx = materials.len();
        let mut col_mat =
            Material::principled("WorldColliderProxy", Vec3::new(0.2, 0.85, 0.55), 0.0, 0.4);
        col_mat.transmission = 0.7;
        materials.push(b.material(&col_mat, &[], &mut used_ext)?);

        for proxy in input.colliders {
            let col_name = if proxy.name.ends_with("-colonly") {
                proxy.name.clone()
            } else {
                format!("{}-colonly", proxy.name)
            };
            let col_mesh = trimesh_to_collider_mesh(&col_name, &proxy.mesh, col_mat_idx as u32);
            let mesh_idx = meshes.len();
            meshes.push(b.mesh(&col_mesh, col_mat_idx, None)?);
            nodes.push(json!({
                "name": col_name,
                "mesh": mesh_idx,
            }));
        }
    }

    if meshes.is_empty() {
        return Err("world export has no meshes".to_owned());
    }
    let root_nodes: Vec<usize> = (0..nodes.len()).collect();
    b.finish(nodes, root_nodes, meshes, materials, input.camera, used_ext)
}
