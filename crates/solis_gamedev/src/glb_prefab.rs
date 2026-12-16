//! Full game-prefab `.glb` exporter: skinned mesh, multi-clip `animations`, empty
//! `AttachmentSocket` nodes parented to joints (without corrupting `inverseBindMatrices`),
//! attached weapon/prop meshes and `-colonly` collision proxy nodes.

use std::collections::HashMap;

use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_core::graph::Transform;
use solis_core::scene::{Camera, Material, Mesh, Texture};
use solis_phys::{CollisionProxy, TriMesh};
use solis_rig::{AnimationClip, AttachmentSocket, MorphSet, Skeleton, SkinWeights};

use crate::glb::GlbBuilder;
use crate::glb_anim::{push_animations_with_morphs, push_joint_nodes, push_skin};

pub struct PrefabAttachment<'a> {
    pub socket_name: String,
    pub mesh: &'a Mesh,
    pub material: &'a Material,
    pub local_offset: Transform,
}

pub struct GamePrefabInput<'a> {
    pub mesh: &'a Mesh,
    pub material: &'a Material,
    pub textures: &'a [Texture],
    pub skeleton: Option<&'a Skeleton>,
    pub weights: Option<&'a SkinWeights>,
    pub morphs: Option<&'a MorphSet>,
    pub clips: &'a [AnimationClip],
    pub sockets: &'a [AttachmentSocket],
    pub attachments: &'a [PrefabAttachment<'a>],
    pub colliders: &'a [CollisionProxy],
    pub transform: Transform,
    pub camera: Option<(&'a Camera, f32)>,
}

pub(crate) fn trimesh_to_collider_mesh(name: &str, tm: &TriMesh, material: u32) -> Mesh {
    let mut normals = vec![Vec3::ZERO; tm.positions.len()];
    for tri in tm.indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| i as usize);
        if let (Some(&pa), Some(&pb), Some(&pc)) = (
            tm.positions.get(a),
            tm.positions.get(b),
            tm.positions.get(c),
        ) {
            let fn_ = (pb - pa).cross(pc - pa);
            normals[a] += fn_;
            normals[b] += fn_;
            normals[c] += fn_;
        }
    }
    let unit_norms: Vec<Vec3> = normals
        .into_iter()
        .map(|n| n.try_normalize().unwrap_or(Vec3::Y))
        .collect();
    Mesh {
        name: name.to_owned(),
        positions: tm.positions.clone(),
        normals: Some(unit_norms),
        uvs: None,
        tangents: None,
        indices: tm.indices.clone(),
        material,
    }
}

fn append_child(parent: &mut Value, child_idx: usize) {
    if let Some(arr) = parent.get_mut("children").and_then(Value::as_array_mut) {
        arr.push(json!(child_idx));
    } else {
        parent["children"] = json!([child_idx]);
    }
}

/// Exports a complete game-ready prefab `.glb` combining skinned/static mesh, PBR textures,
/// multi-clip animations, joint attachment sockets, attached props and `-colonly` colliders.
pub fn export_game_prefab_glb(input: &GamePrefabInput<'_>) -> Result<Vec<u8>, String> {
    let mut b = GlbBuilder::default();
    let mut used_ext = Vec::new();
    let mut materials = Vec::new();
    let mut meshes = Vec::new();
    let mut nodes = Vec::new();

    materials.push(b.material(input.material, input.textures, &mut used_ext)?);

    let morph_count = input.morphs.map_or(0, |m| m.targets.len());
    let is_skinned = match (input.skeleton, input.weights) {
        (Some(skel), Some(w)) => {
            if w.joint_count != skel.joints.len() {
                return Err(format!(
                    "skin weights joint count ({}) differs from skeleton ({})",
                    w.joint_count,
                    skel.joints.len()
                ));
            }
            meshes.push(b.mesh_with_morphs(input.mesh, 0, Some(w), input.morphs)?);
            nodes.push(json!({
                "name": input.mesh.name,
                "mesh": 0,
                "skin": 0,
            }));
            true
        }
        _ => {
            meshes.push(b.mesh_with_morphs(input.mesh, 0, None, input.morphs)?);
            nodes.push(json!({
                "name": input.mesh.name,
                "mesh": 0,
            }));
            false
        }
    };

    let mut root_children = vec![0usize];
    let mut socket_nodes: HashMap<String, usize> = HashMap::new();

    if let Some(skel) = input.skeleton {
        let joint_base = nodes.len();
        let skel_roots = if is_skinned {
            push_skin(&mut b, skel, &mut nodes)?.1
        } else {
            push_joint_nodes(skel, &mut nodes)?.1
        };
        root_children.extend(skel_roots);
        if !input.clips.is_empty() {
            push_animations_with_morphs(
                &mut b,
                Some(skel),
                joint_base,
                0,
                morph_count,
                input.clips,
            )?;
        }

        // Add empty socket nodes strictly as children of target joint nodes.
        // Do NOT add them to `skin.joints` or `inverseBindMatrices`.
        for sock in input.sockets {
            if sock.joint >= skel.joints.len() {
                return Err(format!(
                    "socket '{}' references invalid joint {}",
                    sock.name, sock.joint
                ));
            }
            let sock_idx = nodes.len();
            let t = &sock.local_offset;
            nodes.push(json!({
                "name": sock.name,
                "translation": t.position.to_array(),
                "rotation": t.rotation().normalize().to_array(),
                "scale": t.clamped_scale().to_array(),
            }));
            append_child(&mut nodes[joint_base + sock.joint], sock_idx);
            socket_nodes.insert(sock.name.clone(), sock_idx);
        }

        for att in input.attachments {
            let Some(&sock_idx) = socket_nodes.get(&att.socket_name) else {
                return Err(format!(
                    "attachment '{}' references unknown socket '{}'",
                    att.mesh.name, att.socket_name
                ));
            };
            let mat_idx = materials.len();
            materials.push(b.material(att.material, input.textures, &mut used_ext)?);
            let mesh_idx = meshes.len();
            meshes.push(b.mesh(att.mesh, mat_idx, None)?);
            let att_node_idx = nodes.len();
            let t = &att.local_offset;
            nodes.push(json!({
                "name": att.mesh.name,
                "mesh": mesh_idx,
                "translation": t.position.to_array(),
                "rotation": t.rotation().normalize().to_array(),
                "scale": t.clamped_scale().to_array(),
            }));
            append_child(&mut nodes[sock_idx], att_node_idx);
        }
    } else if morph_count > 0 && !input.clips.is_empty() {
        push_animations_with_morphs(&mut b, None, 0, 0, morph_count, input.clips)?;
    }

    if !input.colliders.is_empty() {
        let col_mat_idx = materials.len();
        let mut col_mat =
            Material::principled("ColliderProxy", Vec3::new(0.2, 0.85, 0.55), 0.0, 0.4);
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
            let node_idx = nodes.len();
            nodes.push(json!({
                "name": col_name,
                "mesh": mesh_idx,
            }));
            root_children.push(node_idx);
        }
    }

    let need_wrapper = input.transform != Transform::default() || root_children.len() > 1;
    let root_nodes = if need_wrapper {
        let wrapper_idx = nodes.len();
        let t = &input.transform;
        nodes.push(json!({
            "name": format!("{}_Prefab", input.mesh.name),
            "children": root_children,
            "translation": t.position.to_array(),
            "rotation": t.rotation().normalize().to_array(),
            "scale": t.clamped_scale().to_array(),
        }));
        vec![wrapper_idx]
    } else {
        root_children
    };

    b.finish(nodes, root_nodes, meshes, materials, input.camera, used_ext)
}
