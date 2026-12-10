//! External `.glb` / `.gltf` skeleton (`skins`) and animation (`animations`) importer.

use std::collections::{HashMap, VecDeque};
use std::path::Path;

use glam::{Mat4, Quat, Vec3};
use gltf::animation::util::ReadOutputs;
use gltf::animation::{Interpolation as GltfInterp, Property};

use crate::anim::{AnimChannel, AnimationClip, ChannelTarget, ChannelValues, Interpolation};
use crate::safe_quat;
use crate::skeleton::{Joint, RigPreset, Skeleton};

#[derive(Debug, Clone)]
pub struct ImportedGlbRig {
    pub skeleton: Skeleton,
    pub clips: Vec<AnimationClip>,
    pub morph_weights: Vec<f32>,
}

fn build_skeleton_from_doc(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
) -> Result<(Skeleton, HashMap<usize, usize>), String> {
    let mut parent_of_node: HashMap<usize, usize> = HashMap::new();
    for n in doc.nodes() {
        for c in n.children() {
            parent_of_node.insert(c.index(), n.index());
        }
    }

    let nodes_vec: Vec<gltf::Node<'_>> = doc.nodes().collect();
    let (skel_name, raw_node_indices, ibms): (String, Vec<usize>, Option<Vec<Mat4>>) =
        if let Some(skin) = doc.skins().next() {
            let reader = skin.reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()));
            let ibms = reader
                .read_inverse_bind_matrices()
                .map(|it| it.map(|m| Mat4::from_cols_array_2d(&m)).collect::<Vec<_>>());
            let indices: Vec<usize> = skin.joints().map(|j| j.index()).collect();
            (
                skin.name().unwrap_or("ImportedRig").to_owned(),
                indices,
                ibms,
            )
        } else {
            let indices: Vec<usize> = nodes_vec
                .iter()
                .filter(|n| n.mesh().is_none() && n.camera().is_none())
                .map(|n| n.index())
                .collect();
            ("ImportedNodes".to_owned(), indices, None)
        };

    if raw_node_indices.is_empty() {
        return Err("glTF file contains no skin or skeleton joints".to_owned());
    }

    let mut raw_pos_map: HashMap<usize, usize> = HashMap::new();
    for (pos, &ni) in raw_node_indices.iter().enumerate() {
        raw_pos_map.insert(ni, pos);
    }

    // Topological parent-first sort so `parent < index` always holds in `Skeleton`.
    let mut children_map: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut roots = Vec::new();
    for &ni in &raw_node_indices {
        match parent_of_node.get(&ni).copied() {
            Some(pi) if raw_pos_map.contains_key(&pi) => {
                children_map.entry(pi).or_default().push(ni);
            }
            _ => roots.push(ni),
        }
    }

    let mut ordered_nodes = Vec::with_capacity(raw_node_indices.len());
    let mut queue: VecDeque<usize> = roots.into_iter().collect();
    while let Some(ni) = queue.pop_front() {
        ordered_nodes.push(ni);
        if let Some(kids) = children_map.get(&ni) {
            for &k in kids {
                queue.push_back(k);
            }
        }
    }
    for &ni in &raw_node_indices {
        if !ordered_nodes.contains(&ni) {
            ordered_nodes.push(ni);
        }
    }

    let mut node_to_skel: HashMap<usize, usize> = HashMap::new();
    for (si, &ni) in ordered_nodes.iter().enumerate() {
        node_to_skel.insert(ni, si);
    }

    let mut joints = Vec::with_capacity(ordered_nodes.len());
    for &ni in &ordered_nodes {
        let node = nodes_vec
            .get(ni)
            .ok_or_else(|| format!("missing glTF node {ni}"))?;
        let (t, r, s) = node.transform().decomposed();
        let parent = parent_of_node
            .get(&ni)
            .and_then(|pi| node_to_skel.get(pi).copied());
        let ibm = ibms
            .as_ref()
            .and_then(|v| raw_pos_map.get(&ni).and_then(|&ri| v.get(ri).copied()))
            .unwrap_or(Mat4::IDENTITY);
        joints.push(Joint {
            name: node
                .name()
                .map_or_else(|| format!("Joint_{ni}"), str::to_owned),
            parent,
            rest_translation: Vec3::from(t),
            rest_rotation: safe_quat(Quat::from_array(r)).unwrap_or(Quat::IDENTITY),
            rest_scale: Vec3::from(s).max(Vec3::splat(1e-4)),
            inverse_bind_matrix: ibm,
        });
    }

    let mut skel = Skeleton {
        name: skel_name,
        preset: RigPreset::Humanoid,
        joints,
    };
    if ibms.is_none() {
        skel.recompute_inverse_bind_matrices()?;
    }
    Ok((skel, node_to_skel))
}

fn read_clips_from_doc(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    node_to_skel: &HashMap<usize, usize>,
) -> Vec<AnimationClip> {
    let mut clips = Vec::new();
    for (ai, anim) in doc.animations().enumerate() {
        let name = anim
            .name()
            .map_or_else(|| format!("Clip_{ai}"), str::to_owned);
        let mut channels = Vec::new();
        let mut duration = 0.0f32;

        for ch in anim.channels() {
            let prop = ch.target().property();
            let node_idx = ch.target().node().index();
            let is_cubic = ch.sampler().interpolation() == GltfInterp::CubicSpline;
            let interp = match ch.sampler().interpolation() {
                GltfInterp::Step => Interpolation::Step,
                GltfInterp::Linear | GltfInterp::CubicSpline => Interpolation::Linear,
            };
            let reader = ch.reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()));
            let Some(times_it) = reader.read_inputs() else {
                continue;
            };
            let raw_times: Vec<f32> = times_it.collect();
            let valid_idx: Vec<usize> = raw_times
                .iter()
                .enumerate()
                .filter_map(|(i, t)| (t.is_finite() && *t >= 0.0).then_some(i))
                .collect();
            let times: Vec<f32> = valid_idx.iter().map(|&i| raw_times[i]).collect();
            if times.is_empty() {
                continue;
            }
            if let Some(&last_t) = times.last() {
                duration = duration.max(last_t);
            }
            let Some(outputs) = reader.read_outputs() else {
                continue;
            };

            let step_pick = if is_cubic { 3 } else { 1 };
            let step_off = if is_cubic { 1 } else { 0 };

            match (prop, outputs) {
                (Property::Translation, ReadOutputs::Translations(it)) => {
                    let Some(&joint) = node_to_skel.get(&node_idx) else {
                        continue;
                    };
                    let raw: Vec<Vec3> = it.map(Vec3::from).collect();
                    let vals: Vec<Vec3> = valid_idx
                        .iter()
                        .filter_map(|&k| raw.get(k * step_pick + step_off).copied())
                        .collect();
                    if vals.len() == times.len() {
                        channels.push(AnimChannel {
                            joint,
                            target: ChannelTarget::Translation,
                            interpolation: interp,
                            times,
                            values: ChannelValues::Vec3(vals),
                        });
                    }
                }
                (Property::Rotation, ReadOutputs::Rotations(it)) => {
                    let Some(&joint) = node_to_skel.get(&node_idx) else {
                        continue;
                    };
                    let raw: Vec<Quat> = it
                        .into_f32()
                        .map(|q| safe_quat(Quat::from_array(q)).unwrap_or(Quat::IDENTITY))
                        .collect();
                    let vals: Vec<Quat> = valid_idx
                        .iter()
                        .filter_map(|&k| raw.get(k * step_pick + step_off).copied())
                        .collect();
                    if vals.len() == times.len() {
                        channels.push(AnimChannel {
                            joint,
                            target: ChannelTarget::Rotation,
                            interpolation: interp,
                            times,
                            values: ChannelValues::Quat(vals),
                        });
                    }
                }
                (Property::Scale, ReadOutputs::Scales(it)) => {
                    let Some(&joint) = node_to_skel.get(&node_idx) else {
                        continue;
                    };
                    let raw: Vec<Vec3> = it.map(|s| Vec3::from(s).max(Vec3::splat(1e-4))).collect();
                    let vals: Vec<Vec3> = valid_idx
                        .iter()
                        .filter_map(|&k| raw.get(k * step_pick + step_off).copied())
                        .collect();
                    if vals.len() == times.len() {
                        channels.push(AnimChannel {
                            joint,
                            target: ChannelTarget::Scale,
                            interpolation: interp,
                            times,
                            values: ChannelValues::Vec3(vals),
                        });
                    }
                }
                (Property::MorphTargetWeights, ReadOutputs::MorphTargetWeights(it)) => {
                    let raw: Vec<f32> = it.into_f32().collect();
                    let raw_k = raw_times.len();
                    let total = raw.len();
                    let stride = if is_cubic {
                        total / (raw_k * 3).max(1)
                    } else {
                        total / raw_k.max(1)
                    };
                    if stride > 0 && !valid_idx.is_empty() {
                        let mut data = Vec::with_capacity(valid_idx.len() * stride);
                        for &k in &valid_idx {
                            let base = (k * step_pick + step_off) * stride;
                            if base + stride <= raw.len() {
                                data.extend_from_slice(&raw[base..base + stride]);
                            }
                        }
                        if data.len() == times.len() * stride {
                            channels.push(AnimChannel {
                                joint: 0,
                                target: ChannelTarget::Weights,
                                interpolation: interp,
                                times,
                                values: ChannelValues::Weights { stride, data },
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        if !channels.is_empty() {
            clips.push(AnimationClip {
                name,
                duration,
                looping: true,
                channels,
            });
        }
    }
    clips
}

/// Imports a skeleton and animation clips from an external `.glb` / `.gltf` file.
pub fn import_glb_animations(path: &Path) -> Result<ImportedGlbRig, String> {
    let (doc, buffers, _) =
        gltf::import(path).map_err(|e| format!("glTF import {}: {e}", path.display()))?;
    import_from_doc(&doc, &buffers)
}

/// Imports a skeleton and animation clips from in-memory `.glb` bytes.
pub fn import_glb_animations_slice(bytes: &[u8]) -> Result<ImportedGlbRig, String> {
    let (doc, buffers, _) = gltf::import_slice(bytes).map_err(|e| format!("glTF import: {e}"))?;
    import_from_doc(&doc, &buffers)
}

fn import_from_doc(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
) -> Result<ImportedGlbRig, String> {
    let (skeleton, node_to_skel) = build_skeleton_from_doc(doc, buffers)?;
    let clips = read_clips_from_doc(doc, buffers, &node_to_skel);
    let morph_weights = doc
        .meshes()
        .find_map(|m| m.weights().map(|w| w.to_vec()))
        .unwrap_or_default();
    Ok(ImportedGlbRig {
        skeleton,
        clips,
        morph_weights,
    })
}
