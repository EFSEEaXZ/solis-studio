//! glTF 2.0 `skins` and `animations` serialization and [`export_animated_glb`].

use glam::{Quat, Vec3};
use serde_json::{json, Value};
use solis_core::graph::Transform;
use solis_core::scene::{Camera, Material, Mesh, Texture};
use solis_rig::{
    AnimationClip, ChannelTarget, ChannelValues, Interpolation, Skeleton, SkinWeights,
};

use crate::glb::GlbBuilder;

fn unit_quat(q: Quat) -> Quat {
    let l = q.length();
    if l.is_finite() && l > 1e-6 {
        q / l
    } else {
        Quat::IDENTITY
    }
}

/// Appends the skeleton's joint nodes (parent-child hierarchy) and returns `(joint_nodes, root_nodes)`.
pub(crate) fn push_joint_nodes(
    skeleton: &Skeleton,
    nodes: &mut Vec<Value>,
) -> Result<(Vec<usize>, Vec<usize>), String> {
    if skeleton.joints.is_empty() {
        return Err("cannot export empty skeleton".to_owned());
    }
    let joint_base = nodes.len();
    let mut root_nodes = Vec::new();
    let mut joint_nodes = Vec::with_capacity(skeleton.joints.len());

    for (i, j) in skeleton.joints.iter().enumerate() {
        let node_idx = joint_base + i;
        joint_nodes.push(node_idx);
        if j.parent.is_none() {
            root_nodes.push(node_idx);
        }
        let children: Vec<usize> = skeleton
            .children_of(i)
            .into_iter()
            .map(|c| joint_base + c)
            .collect();
        let mut node = json!({
            "name": j.name,
            "translation": j.rest_translation.to_array(),
            "rotation": unit_quat(j.rest_rotation).to_array(),
            "scale": j.rest_scale.max(Vec3::splat(1e-4)).to_array(),
        });
        if !children.is_empty() {
            node["children"] = json!(children);
        }
        nodes.push(node);
    }
    Ok((joint_nodes, root_nodes))
}

pub(crate) fn push_skin(
    b: &mut GlbBuilder,
    skeleton: &Skeleton,
    nodes: &mut Vec<Value>,
) -> Result<(usize, Vec<usize>), String> {
    let (joint_nodes, root_nodes) = push_joint_nodes(skeleton, nodes)?;
    let mut ibm_data = Vec::with_capacity(skeleton.joints.len() * 16);
    for j in &skeleton.joints {
        // glTF 2.0 MAT4 is column-major (matches glam::Mat4::to_cols_array).
        ibm_data.extend_from_slice(&j.inverse_bind_matrix.to_cols_array());
    }

    // glTF 2.0: inverseBindMatrices bufferView must NOT set target.
    let ibm_acc = b.floats_raw(&ibm_data, 16, "MAT4", false, None);
    let mut skin = json!({
        "name": skeleton.name,
        "inverseBindMatrices": ibm_acc,
        "joints": joint_nodes,
    });
    // Per glTF 2.0 spec, `skeleton` must be a common ancestor of all joints; only set it when
    // there is a single unique root joint.
    if root_nodes.len() == 1 {
        skin["skeleton"] = json!(root_nodes[0]);
    }
    b.skins.push(skin);
    Ok((b.skins.len() - 1, root_nodes))
}

pub(crate) fn push_animations(
    b: &mut GlbBuilder,
    skeleton: &Skeleton,
    joint_base: usize,
    clips: &[AnimationClip],
) -> Result<(), String> {
    push_animations_with_morphs(b, Some(skeleton), joint_base, 0, 0, clips)
}

pub(crate) fn push_animations_with_morphs(
    b: &mut GlbBuilder,
    skeleton: Option<&Skeleton>,
    joint_base: usize,
    mesh_node_idx: usize,
    morph_count: usize,
    clips: &[AnimationClip],
) -> Result<(), String> {
    let joint_len = skeleton.map_or(0, |s| s.joints.len());
    for clip in clips {
        let mut samplers = Vec::new();
        let mut channels = Vec::new();
        for raw_ch in &clip.channels {
            let baked;
            let ch = if raw_ch.interpolation == Interpolation::Cubic && raw_ch.times.len() >= 2 {
                baked = raw_ch.bake_linear(30.0);
                &baked
            } else {
                raw_ch
            };
            let is_weights = ch.target == ChannelTarget::Weights;
            if is_weights {
                if morph_count == 0 || ch.times.is_empty() || ch.times.len() != ch.values.len() {
                    continue;
                }
            } else if ch.joint >= joint_len
                || ch.times.is_empty()
                || ch.times.len() != ch.values.len()
            {
                continue;
            }
            for (k, &t) in ch.times.iter().enumerate() {
                if !t.is_finite() || t < 0.0 {
                    return Err(format!("clip '{}' has invalid timestamp {t}", clip.name));
                }
                if k > 0 && t < ch.times[k - 1] {
                    return Err(format!(
                        "clip '{}' has non-monotonic timestamps ({} < {})",
                        clip.name,
                        t,
                        ch.times[k - 1]
                    ));
                }
            }
            // glTF 2.0: animation sampler input accessor MUST define min/max and NO target.
            let in_acc = b.floats_raw(&ch.times, 1, "SCALAR", true, None);
            let out_acc = match &ch.values {
                ChannelValues::Vec3(vs) => {
                    let flat: Vec<f32> = vs.iter().flat_map(|v| v.to_array()).collect();
                    b.floats_raw(&flat, 3, "VEC3", true, None)
                }
                ChannelValues::Quat(qs) => {
                    let flat: Vec<f32> = qs.iter().flat_map(|&q| unit_quat(q).to_array()).collect();
                    b.floats_raw(&flat, 4, "VEC4", false, None)
                }
                ChannelValues::Weights { stride, data } => {
                    let expected = ch.times.len() * morph_count;
                    if *stride != morph_count || data.len() != expected {
                        let mut adapted = Vec::with_capacity(expected);
                        for k in 0..ch.times.len() {
                            for m in 0..morph_count {
                                let v = if m < *stride {
                                    data.get(k * *stride + m).copied().unwrap_or(0.0)
                                } else {
                                    0.0
                                };
                                adapted.push(if v.is_finite() { v } else { 0.0 });
                            }
                        }
                        b.floats_raw(&adapted, 1, "SCALAR", false, None)
                    } else {
                        b.floats_raw(data, 1, "SCALAR", false, None)
                    }
                }
            };
            let target_node = if is_weights {
                mesh_node_idx
            } else {
                joint_base + ch.joint
            };
            let sampler_idx = samplers.len();
            samplers.push(json!({
                "input": in_acc,
                "output": out_acc,
                "interpolation": ch.interpolation.gltf_name(),
            }));
            channels.push(json!({
                "sampler": sampler_idx,
                "target": {
                    "node": target_node,
                    "path": ch.target.gltf_path(),
                }
            }));
        }
        if !channels.is_empty() {
            b.animations.push(json!({
                "name": clip.name,
                "channels": channels,
                "samplers": samplers,
            }));
        }
    }
    Ok(())
}

/// Exports a rigged, skinned and animated glTF 2.0 `.glb` with `JOINTS_0`, `WEIGHTS_0`,
/// `skins` (`inverseBindMatrices` column-major) and `animations` alongside UVs/textures.
#[allow(clippy::too_many_arguments)]
pub fn export_animated_glb(
    mesh: &Mesh,
    material: &Material,
    textures: &[Texture],
    skeleton: &Skeleton,
    weights: &SkinWeights,
    clips: &[AnimationClip],
    transform: Transform,
    camera: Option<(&Camera, f32)>,
) -> Result<Vec<u8>, String> {
    if weights.joint_count != skeleton.joints.len() {
        return Err(format!(
            "skin weights joint count ({}) differs from skeleton ({})",
            weights.joint_count,
            skeleton.joints.len()
        ));
    }
    let mut b = GlbBuilder::default();
    let mut used_ext = Vec::new();
    let mat_json = b.material(material, textures, &mut used_ext)?;
    let mesh_json = b.mesh(mesh, 0, Some(weights))?;

    let mut nodes = vec![json!({
        "name": mesh.name,
        "mesh": 0,
        "skin": 0,
    })];
    let joint_base = nodes.len();
    let (_skin_idx, skel_roots) = push_skin(&mut b, skeleton, &mut nodes)?;
    push_animations(&mut b, skeleton, joint_base, clips)?;

    let root_nodes = if transform == Transform::default() {
        let mut roots = vec![0];
        roots.extend(skel_roots);
        roots
    } else {
        let mut children = vec![0];
        children.extend(skel_roots);
        let wrapper_idx = nodes.len();
        nodes.push(json!({
            "name": format!("{}_Root", mesh.name),
            "children": children,
            "translation": transform.position.to_array(),
            "rotation": transform.rotation().normalize().to_array(),
            "scale": transform.clamped_scale().to_array(),
        }));
        vec![wrapper_idx]
    };

    b.finish(
        nodes,
        root_nodes,
        vec![mesh_json],
        vec![mat_json],
        camera,
        used_ext,
    )
}
