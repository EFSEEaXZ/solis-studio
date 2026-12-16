//! `.solis` v6 subsystem state: physics world settings, hair grooms, rigs (skeleton, skin
//! weights, morphs, clips, sockets), Smart Material stacks, GameDev colliders/lineage and
//! World terrain/scatter/blockout metadata. Omitted when empty so simple scenes stay small.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use solis_core::glam::{Mat4, Quat, Vec3};
use solis_core::graph::Transform;
use solis_gamedev::{MaterialStack, PaintCanvas};
use solis_hair::{GenParams, Groom, Guide, Mask, Preset, Root};
use solis_model::{PolyMesh, PolyModifier};
use solis_phys::xpbd::Wind;
use solis_phys::{CollisionProxy, ConvexHull, ProxyShape, TriMesh};
use solis_rig::{
    AnimChannel, AnimationClip, AttachmentSocket, ChannelTarget, ChannelValues, Interpolation,
    Joint, MorphSet, MorphTarget, RigPreset, Skeleton, SkinMode, SkinWeights,
};
use solis_world::{BiomePreset, Heightfield};

use super::codec;
use crate::editor::lights::Render2State;
use crate::editor::rig::{RigAsset, SocketAttachment};

/// In-memory v6 subsystem payload restored alongside [`super::Project`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProjectExtras {
    pub physics_world: Option<PhysicsWorldV6>,
    pub hair: BTreeMap<usize, (usize, Groom)>,
    pub rigs: BTreeMap<usize, RigAsset>,
    pub smart_stacks: HashMap<usize, MaterialStack>,
    pub gamedev_high_source: HashMap<usize, usize>,
    pub gamedev_colliders: BTreeMap<usize, Vec<CollisionProxy>>,
    pub world_heightfields: HashMap<usize, Heightfield>,
    pub world_prop_protos: HashSet<usize>,
    pub world_blockout_colliders: BTreeMap<usize, Vec<CollisionProxy>>,
    pub world_blockout_exclusions: HashMap<usize, [f32; 4]>,
    pub poly_meshes: BTreeMap<usize, PolyMesh>,
    pub poly_modifiers: BTreeMap<usize, Vec<PolyModifier>>,
    pub paint_canvases: BTreeMap<usize, PaintCanvas>,
    pub render2: Option<Render2State>,
}

impl ProjectExtras {
    pub fn is_empty(&self) -> bool {
        self.physics_world.is_none()
            && self.hair.is_empty()
            && self.rigs.is_empty()
            && self.smart_stacks.is_empty()
            && self.gamedev_high_source.is_empty()
            && self.gamedev_colliders.is_empty()
            && self.world_heightfields.is_empty()
            && self.world_prop_protos.is_empty()
            && self.world_blockout_colliders.is_empty()
            && self.world_blockout_exclusions.is_empty()
            && self.poly_meshes.is_empty()
            && self.poly_modifiers.is_empty()
            && self.paint_canvases.is_empty()
            && self.render2.as_ref().is_none_or(Render2State::is_default)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicsWorldV6 {
    pub gravity: [f32; 3],
    pub substeps: u32,
    pub cloth_substeps: u32,
    pub wind_dir: [f32; 3],
    pub wind_strength: f32,
    pub wind_turbulence: f32,
}

impl PhysicsWorldV6 {
    pub fn from_sim(gravity: Vec3, substeps: u32, cloth_substeps: u32, wind: Wind) -> Self {
        Self {
            gravity: gravity.to_array(),
            substeps,
            cloth_substeps,
            wind_dir: wind.direction.to_array(),
            wind_strength: wind.strength,
            wind_turbulence: wind.turbulence,
        }
    }

    pub fn is_default(&self) -> bool {
        let w = Wind::default();
        self.gravity == [0.0, -9.81, 0.0]
            && self.substeps == 2
            && self.cloth_substeps == 10
            && self.wind_dir == w.direction.to_array()
            && self.wind_strength == w.strength
            && self.wind_turbulence == w.turbulence
    }
}

#[derive(Serialize, Deserialize)]
pub struct ExtrasV6 {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physics_world: Option<PhysicsWorldV6>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hair: Vec<HairEntryV6>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rigs: Vec<RigEntryV6>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub smart_stacks: Vec<(usize, MaterialStack)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gamedev_high_source: Vec<(usize, usize)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gamedev_colliders: Vec<(usize, Vec<ColliderProxyV6>)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world: Option<WorldV6>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub poly_meshes: Vec<PolyMeshV6>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub poly_modifiers: Vec<(usize, Vec<PolyModifier>)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paint_canvases: Vec<PaintCanvasV6>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render2: Option<Render2State>,
}

#[derive(Serialize, Deserialize)]
pub struct PaintCanvasV6 {
    pub mesh: usize,
    /// PNG-compressed RGBA8: RGB = sRGB albedo, A = touched mask.
    pub albedo_png: String,
    /// PNG-compressed RGBA8: R = metallic, G = roughness, B = height, A = ao.
    pub mrha_png: String,
    /// Optional PNG-compressed RGBA8 initial base albedo (for Erase).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_albedo_png: Option<String>,
}

#[derive(Serialize, Deserialize)]
pub struct PolyMeshV6 {
    pub mesh: usize,
    pub vertices: String,
    pub faces: Vec<Vec<u32>>,
    pub smooth: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seams: Vec<[u32; 2]>,
}

#[derive(Serialize, Deserialize)]
pub struct HairEntryV6 {
    pub mesh: usize,
    pub emitter: usize,
    pub preset: String,
    pub guides: u32,
    pub children: u32,
    pub length: f32,
    pub segments: u32,
    pub droop: f32,
    pub curl: f32,
    pub curl_turns: f32,
    pub frizz: f32,
    pub clump: f32,
    pub clump_shape: f32,
    pub root_radius: f32,
    pub tip_radius: f32,
    pub seed: u32,
    pub mask_center: [f32; 3],
    pub mask_radius: f32,
    pub mask_up: [f32; 3],
    pub mask_min_dot: f32,
    pub mask_min_height: f32,
    pub collider_center: [f32; 3],
    pub collider_radius: f32,
    pub guide_roots: Vec<GuideRootV6>,
    pub guide_counts: Vec<u32>,
    pub guide_points: String,
}

#[derive(Serialize, Deserialize)]
pub struct GuideRootV6 {
    pub tri: u32,
    pub bary: [f32; 2],
    pub pos: [f32; 3],
    pub normal: [f32; 3],
}

#[derive(Serialize, Deserialize)]
pub struct RigEntryV6 {
    pub mesh: usize,
    pub rest_mesh: usize,
    pub skeleton_name: String,
    pub preset: RigPreset,
    pub joints: Vec<JointV6>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<SkinWeightsV6>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morphs: Option<MorphSetV6>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clips: Vec<ClipV6>,
    pub active_clip: usize,
    pub skin_mode: SkinMode,
    pub time: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sockets: Vec<SocketV6>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<(String, usize)>,
}

#[derive(Serialize, Deserialize)]
pub struct JointV6 {
    pub name: String,
    pub parent: Option<usize>,
    pub rest_translation: [f32; 3],
    pub rest_rotation: [f32; 4],
    pub rest_scale: [f32; 3],
    pub inverse_bind_matrix: [f32; 16],
}

#[derive(Serialize, Deserialize)]
pub struct SkinWeightsV6 {
    pub joint_count: usize,
    pub vertices: usize,
    pub joints: String,
    pub weights: String,
}

#[derive(Serialize, Deserialize)]
pub struct MorphSetV6 {
    pub weights: Vec<f32>,
    pub targets: Vec<MorphTargetV6>,
}

#[derive(Serialize, Deserialize)]
pub struct MorphTargetV6 {
    pub name: String,
    pub position_deltas: String,
    pub normal_deltas: String,
}

#[derive(Serialize, Deserialize)]
pub struct ClipV6 {
    pub name: String,
    pub duration: f32,
    pub looping: bool,
    pub channels: Vec<ChannelV6>,
}

#[derive(Serialize, Deserialize)]
pub struct ChannelV6 {
    pub joint: usize,
    pub target: ChannelTarget,
    pub interpolation: Interpolation,
    pub times: String,
    pub stride: usize,
    pub values: String,
}

#[derive(Serialize, Deserialize)]
pub struct SocketV6 {
    pub name: String,
    pub joint: usize,
    pub position: [f32; 3],
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
}

#[derive(Serialize, Deserialize)]
pub struct ColliderProxyV6 {
    pub name: String,
    pub shape: ProxyShapeV6,
    pub positions: String,
    pub indices: String,
    #[serde(default)]
    pub volume: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProxyShapeV6 {
    Box {
        center: [f32; 3],
        rotation: [f32; 4],
        half_extents: [f32; 3],
    },
    Capsule {
        center: [f32; 3],
        rotation: [f32; 4],
        radius: f32,
        half_height: f32,
    },
    Hull,
}

#[derive(Serialize, Deserialize)]
pub struct WorldV6 {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heightfields: Vec<HeightfieldV6>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prop_protos: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blockout_colliders: Vec<(usize, Vec<ColliderProxyV6>)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blockout_exclusions: Vec<(usize, [f32; 4])>,
}

#[derive(Serialize, Deserialize)]
pub struct HeightfieldV6 {
    pub mesh: usize,
    pub width: usize,
    pub depth: usize,
    pub size_xz: [f32; 2],
    pub preset: BiomePreset,
    pub seed: u64,
    pub heights: String,
    pub flow: String,
    pub deposit: String,
}

fn encode_proxy(p: &CollisionProxy) -> ColliderProxyV6 {
    let shape = match p.shape {
        ProxyShape::Box {
            center,
            rotation,
            half_extents,
        } => ProxyShapeV6::Box {
            center: center.to_array(),
            rotation: rotation.to_array(),
            half_extents: half_extents.to_array(),
        },
        ProxyShape::Capsule {
            center,
            rotation,
            radius,
            half_height,
        } => ProxyShapeV6::Capsule {
            center: center.to_array(),
            rotation: rotation.to_array(),
            radius,
            half_height,
        },
        ProxyShape::Hull => ProxyShapeV6::Hull,
    };
    ColliderProxyV6 {
        name: p.name.clone(),
        shape,
        positions: codec::vec3s(&p.mesh.positions),
        indices: codec::u32s(&p.mesh.indices),
        volume: p.volume,
    }
}

fn decode_proxy(p: ColliderProxyV6) -> Result<CollisionProxy> {
    let positions = codec::read_vec3s(&p.positions)?;
    let indices = codec::read_u32s(&p.indices)?;
    let hull = ConvexHull::from_points(&positions)
        .with_context(|| format!("collider '{}': invalid convex hull", p.name))?;
    let shape = match p.shape {
        ProxyShapeV6::Box {
            center,
            rotation,
            half_extents,
        } => ProxyShape::Box {
            center: Vec3::from(center),
            rotation: Quat::from_array(rotation).normalize(),
            half_extents: Vec3::from(half_extents),
        },
        ProxyShapeV6::Capsule {
            center,
            rotation,
            radius,
            half_height,
        } => ProxyShape::Capsule {
            center: Vec3::from(center),
            rotation: Quat::from_array(rotation).normalize(),
            radius,
            half_height,
        },
        ProxyShapeV6::Hull => ProxyShape::Hull,
    };
    let vertex_count = positions.len();
    let tri_count = indices.len() / 3;
    Ok(CollisionProxy {
        name: p.name,
        shape,
        hull,
        mesh: TriMesh { positions, indices },
        vertex_count,
        tri_count,
        volume: p.volume,
    })
}

fn encode_hair(mesh: usize, emitter: usize, g: &Groom) -> HairEntryV6 {
    let p = &g.params;
    let mut roots = Vec::with_capacity(g.guides.len());
    let mut counts = Vec::with_capacity(g.guides.len());
    let mut pts = Vec::new();
    for guide in &g.guides {
        roots.push(GuideRootV6 {
            tri: guide.root.tri,
            bary: guide.root.bary,
            pos: guide.root.pos.to_array(),
            normal: guide.root.normal.to_array(),
        });
        counts.push(guide.points.len() as u32);
        pts.extend_from_slice(&guide.points);
    }
    HairEntryV6 {
        mesh,
        emitter,
        preset: p.preset.id().to_owned(),
        guides: p.guides,
        children: p.children,
        length: p.length,
        segments: p.segments,
        droop: p.droop,
        curl: p.curl,
        curl_turns: p.curl_turns,
        frizz: p.frizz,
        clump: p.clump,
        clump_shape: p.clump_shape,
        root_radius: p.root_radius,
        tip_radius: p.tip_radius,
        seed: p.seed,
        mask_center: p.mask.center.to_array(),
        mask_radius: p.mask.radius,
        mask_up: p.mask.up.to_array(),
        mask_min_dot: p.mask.min_dot,
        mask_min_height: p.mask.min_height,
        collider_center: g.collider.0.to_array(),
        collider_radius: g.collider.1,
        guide_roots: roots,
        guide_counts: counts,
        guide_points: codec::vec3s(&pts),
    }
}

fn decode_hair(e: HairEntryV6, meshes: usize, nodes: usize) -> Result<(usize, usize, Groom)> {
    if e.mesh >= meshes {
        bail!("hair entry references missing mesh {}", e.mesh);
    }
    let preset = Preset::parse(&e.preset).unwrap_or(Preset::Custom);
    let pts = codec::read_vec3s(&e.guide_points)?;
    if e.guide_roots.len() != e.guide_counts.len() {
        bail!("hair guide root/count mismatch");
    }
    let mut off = 0usize;
    let mut guides = Vec::with_capacity(e.guide_roots.len());
    for (r, &cnt) in e.guide_roots.into_iter().zip(&e.guide_counts) {
        let end = off + cnt as usize;
        if end > pts.len() {
            bail!("hair guide points truncated");
        }
        guides.push(Guide {
            root: Root {
                tri: r.tri,
                bary: r.bary,
                pos: Vec3::from(r.pos),
                normal: Vec3::from(r.normal),
            },
            points: pts[off..end].to_vec(),
        });
        off = end;
    }
    let groom = Groom {
        params: GenParams {
            guides: e.guides,
            children: e.children,
            length: e.length,
            segments: e.segments,
            droop: e.droop,
            curl: e.curl,
            curl_turns: e.curl_turns,
            frizz: e.frizz,
            clump: e.clump,
            clump_shape: e.clump_shape,
            root_radius: e.root_radius,
            tip_radius: e.tip_radius,
            seed: e.seed,
            mask: Mask {
                center: Vec3::from(e.mask_center),
                radius: e.mask_radius,
                up: Vec3::from(e.mask_up),
                min_dot: e.mask_min_dot,
                min_height: e.mask_min_height,
            },
            preset,
        },
        guides,
        collider: (Vec3::from(e.collider_center), e.collider_radius),
    };
    let emitter = if e.emitter < nodes {
        e.emitter
    } else {
        usize::MAX
    };
    Ok((e.mesh, emitter, groom))
}

fn encode_rig(mesh: usize, a: &RigAsset) -> RigEntryV6 {
    let joints = a
        .skeleton
        .joints
        .iter()
        .map(|j| JointV6 {
            name: j.name.clone(),
            parent: j.parent,
            rest_translation: j.rest_translation.to_array(),
            rest_rotation: j.rest_rotation.to_array(),
            rest_scale: j.rest_scale.to_array(),
            inverse_bind_matrix: j.inverse_bind_matrix.to_cols_array(),
        })
        .collect();
    let weights = a.weights.as_ref().map(|w| SkinWeightsV6 {
        joint_count: w.joint_count,
        vertices: w.joints.len(),
        joints: codec::u16s(w.joints.iter().flatten().copied()),
        weights: codec::f32s(w.weights.iter().flatten().copied()),
    });
    let morphs = a.morphs.as_ref().map(|m| MorphSetV6 {
        weights: m.weights.clone(),
        targets: m
            .targets
            .iter()
            .map(|t| MorphTargetV6 {
                name: t.name.clone(),
                position_deltas: codec::vec3s(&t.position_deltas),
                normal_deltas: codec::vec3s(&t.normal_deltas),
            })
            .collect(),
    });
    let clips = a
        .clips
        .iter()
        .map(|c| ClipV6 {
            name: c.name.clone(),
            duration: c.duration,
            looping: c.looping,
            channels: c
                .channels
                .iter()
                .map(|ch| {
                    let (stride, values) = match &ch.values {
                        ChannelValues::Vec3(v) => (3, codec::vec3s(v)),
                        ChannelValues::Quat(v) => {
                            (4, codec::f32s(v.iter().flat_map(|q| q.to_array())))
                        }
                        ChannelValues::Weights { stride, data } => {
                            (*stride, codec::f32s(data.iter().copied()))
                        }
                    };
                    ChannelV6 {
                        joint: ch.joint,
                        target: ch.target,
                        interpolation: ch.interpolation,
                        times: codec::f32s(ch.times.iter().copied()),
                        stride,
                        values,
                    }
                })
                .collect(),
        })
        .collect();
    let sockets = a
        .sockets
        .iter()
        .map(|s| SocketV6 {
            name: s.name.clone(),
            joint: s.joint,
            position: s.local_offset.position.to_array(),
            rotation_deg: s.local_offset.rotation_deg.to_array(),
            scale: s.local_offset.scale.to_array(),
        })
        .collect();
    let attachments = a
        .attachments
        .iter()
        .map(|att| (att.socket_name.clone(), att.child_node))
        .collect();
    RigEntryV6 {
        mesh,
        rest_mesh: a.rest_mesh,
        skeleton_name: a.skeleton.name.clone(),
        preset: a.skeleton.preset,
        joints,
        weights,
        morphs,
        clips,
        active_clip: a.active_clip,
        skin_mode: a.skin_mode,
        time: a.time,
        sockets,
        attachments,
    }
}

fn decode_rig(e: RigEntryV6, meshes: usize, nodes: usize) -> Result<(usize, RigAsset)> {
    if e.mesh >= meshes || e.rest_mesh >= meshes {
        bail!("rig references missing mesh slot");
    }
    let joints: Vec<Joint> = e
        .joints
        .into_iter()
        .map(|j| Joint {
            name: j.name,
            parent: j.parent,
            rest_translation: Vec3::from(j.rest_translation),
            rest_rotation: Quat::from_array(j.rest_rotation),
            rest_scale: Vec3::from(j.rest_scale),
            inverse_bind_matrix: Mat4::from_cols_array(&j.inverse_bind_matrix),
        })
        .collect();
    let skeleton = Skeleton {
        name: e.skeleton_name,
        preset: e.preset,
        joints,
    };
    let weights = e
        .weights
        .map(|w| -> Result<SkinWeights> {
            let j_flat = codec::read_u16s(&w.joints)?;
            let w_flat = codec::read_f32s(&w.weights)?;
            if j_flat.len() != w.vertices * 4 || w_flat.len() != w.vertices * 4 {
                bail!("skin weights array size mismatch");
            }
            let joints = j_flat.as_chunks::<4>().0.to_vec();
            let weights = w_flat.as_chunks::<4>().0.to_vec();
            Ok(SkinWeights {
                joints,
                weights,
                joint_count: w.joint_count,
            })
        })
        .transpose()?;
    let morphs = e
        .morphs
        .map(|m| -> Result<MorphSet> {
            let mut targets = Vec::with_capacity(m.targets.len());
            for t in m.targets {
                targets.push(MorphTarget {
                    name: t.name,
                    position_deltas: codec::read_vec3s(&t.position_deltas)?,
                    normal_deltas: codec::read_vec3s(&t.normal_deltas)?,
                });
            }
            Ok(MorphSet {
                targets,
                weights: m.weights,
            })
        })
        .transpose()?;
    let mut clips = Vec::with_capacity(e.clips.len());
    for c in e.clips {
        let mut channels = Vec::with_capacity(c.channels.len());
        for ch in c.channels {
            let times = codec::read_f32s(&ch.times)?;
            let values = match ch.target {
                ChannelTarget::Translation | ChannelTarget::Scale => {
                    ChannelValues::Vec3(codec::read_vec3s(&ch.values)?)
                }
                ChannelTarget::Rotation => {
                    let raw = codec::read_f32s(&ch.values)?;
                    let (q, rest) = raw.as_chunks::<4>();
                    if !rest.is_empty() {
                        bail!("rotation channel length not multiple of 4");
                    }
                    ChannelValues::Quat(q.iter().copied().map(Quat::from_array).collect())
                }
                ChannelTarget::Weights => ChannelValues::Weights {
                    stride: ch.stride.max(1),
                    data: codec::read_f32s(&ch.values)?,
                },
            };
            channels.push(AnimChannel {
                joint: ch.joint,
                target: ch.target,
                interpolation: ch.interpolation,
                times,
                values,
            });
        }
        clips.push(AnimationClip {
            name: c.name,
            duration: c.duration,
            looping: c.looping,
            channels,
        });
    }
    let sockets = e
        .sockets
        .into_iter()
        .map(|s| AttachmentSocket {
            name: s.name,
            joint: s.joint,
            local_offset: Transform {
                position: Vec3::from(s.position),
                rotation_deg: Vec3::from(s.rotation_deg),
                scale: Vec3::from(s.scale),
            },
        })
        .collect();
    let attachments = e
        .attachments
        .into_iter()
        .filter(|(_, child)| *child < nodes)
        .map(|(socket_name, child_node)| SocketAttachment {
            socket_name,
            child_node,
        })
        .collect();
    Ok((
        e.mesh,
        RigAsset {
            rest_mesh: e.rest_mesh,
            skeleton,
            weights,
            morphs,
            clips,
            active_clip: e.active_clip,
            skin_mode: e.skin_mode,
            time: e.time,
            custom_pose: None,
            sockets,
            attachments,
        },
    ))
}

pub fn encode(ex: &ProjectExtras) -> Option<ExtrasV6> {
    if ex.is_empty() {
        return None;
    }
    let physics_world = ex
        .physics_world
        .as_ref()
        .filter(|p| !p.is_default())
        .cloned();
    let hair: Vec<HairEntryV6> = ex
        .hair
        .iter()
        .map(|(&mesh, (em, g))| encode_hair(mesh, *em, g))
        .collect();
    let rigs: Vec<RigEntryV6> = ex
        .rigs
        .iter()
        .map(|(&mesh, a)| encode_rig(mesh, a))
        .collect();
    let mut smart_stacks: Vec<(usize, MaterialStack)> = ex
        .smart_stacks
        .iter()
        .map(|(&n, s)| (n, s.clone()))
        .collect();
    smart_stacks.sort_by_key(|(n, _)| *n);
    let mut gamedev_high_source: Vec<(usize, usize)> = ex
        .gamedev_high_source
        .iter()
        .map(|(&k, &v)| (k, v))
        .collect();
    gamedev_high_source.sort_by_key(|(k, _)| *k);
    let gamedev_colliders: Vec<(usize, Vec<ColliderProxyV6>)> = ex
        .gamedev_colliders
        .iter()
        .map(|(&m, v)| (m, v.iter().map(encode_proxy).collect()))
        .collect();
    let has_world = !ex.world_heightfields.is_empty()
        || !ex.world_prop_protos.is_empty()
        || !ex.world_blockout_colliders.is_empty()
        || !ex.world_blockout_exclusions.is_empty();
    let world = has_world.then(|| {
        let mut heightfields: Vec<HeightfieldV6> = ex
            .world_heightfields
            .iter()
            .map(|(&mesh, hf)| HeightfieldV6 {
                mesh,
                width: hf.width,
                depth: hf.depth,
                size_xz: hf.size_xz,
                preset: hf.preset,
                seed: hf.seed,
                heights: codec::f32s(hf.heights.iter().copied()),
                flow: codec::f32s(hf.flow.iter().copied()),
                deposit: codec::f32s(hf.deposit.iter().copied()),
            })
            .collect();
        heightfields.sort_by_key(|h| h.mesh);
        let mut prop_protos: Vec<usize> = ex.world_prop_protos.iter().copied().collect();
        prop_protos.sort_unstable();
        let blockout_colliders: Vec<(usize, Vec<ColliderProxyV6>)> = ex
            .world_blockout_colliders
            .iter()
            .map(|(&m, v)| (m, v.iter().map(encode_proxy).collect()))
            .collect();
        let mut blockout_exclusions: Vec<(usize, [f32; 4])> = ex
            .world_blockout_exclusions
            .iter()
            .map(|(&m, &r)| (m, r))
            .collect();
        blockout_exclusions.sort_by_key(|(m, _)| *m);
        WorldV6 {
            heightfields,
            prop_protos,
            blockout_colliders,
            blockout_exclusions,
        }
    });
    let poly_meshes: Vec<PolyMeshV6> = ex
        .poly_meshes
        .iter()
        .map(|(&mesh, pm)| PolyMeshV6 {
            mesh,
            vertices: codec::vec3s(&pm.vertices),
            faces: pm.faces.clone(),
            smooth: pm.smooth,
            seams: pm.seams.iter().copied().collect(),
        })
        .collect();
    let poly_modifiers: Vec<(usize, Vec<PolyModifier>)> = ex
        .poly_modifiers
        .iter()
        .filter(|(_, ms)| !ms.is_empty())
        .map(|(&m, ms)| (m, ms.clone()))
        .collect();
    let mut paint_canvases = Vec::with_capacity(ex.paint_canvases.len());
    for (&mesh, c) in &ex.paint_canvases {
        let n = (c.width as usize).saturating_mul(c.height as usize);
        if c.albedo.len() != n * 4 || c.metallic.len() != n || c.roughness.len() != n {
            continue;
        }
        let mut alb_t = c.albedo.clone();
        for (i, &t) in c.touched.iter().take(n).enumerate() {
            alb_t[i * 4 + 3] = t;
        }
        let mut mrha = Vec::with_capacity(n * 4);
        for i in 0..n {
            mrha.extend_from_slice(&[
                c.metallic[i],
                c.roughness[i],
                c.height_map.get(i).copied().unwrap_or(128),
                c.ao.get(i).copied().unwrap_or(255),
            ]);
        }
        let Ok(albedo_png) = codec::png(c.width, c.height, &alb_t) else {
            continue;
        };
        let Ok(mrha_png) = codec::png(c.width, c.height, &mrha) else {
            continue;
        };
        let base_albedo_png = if c.base_albedo != c.albedo && c.base_albedo.len() == n * 4 {
            codec::png(c.width, c.height, &c.base_albedo).ok()
        } else {
            None
        };
        paint_canvases.push(PaintCanvasV6 {
            mesh,
            albedo_png,
            mrha_png,
            base_albedo_png,
        });
    }
    let render2 = ex.render2.as_ref().filter(|r| !r.is_default()).cloned();
    if physics_world.is_none()
        && hair.is_empty()
        && rigs.is_empty()
        && smart_stacks.is_empty()
        && gamedev_high_source.is_empty()
        && gamedev_colliders.is_empty()
        && world.is_none()
        && poly_meshes.is_empty()
        && poly_modifiers.is_empty()
        && paint_canvases.is_empty()
        && render2.is_none()
    {
        return None;
    }
    Some(ExtrasV6 {
        physics_world,
        hair,
        rigs,
        smart_stacks,
        gamedev_high_source,
        gamedev_colliders,
        world,
        poly_meshes,
        poly_modifiers,
        paint_canvases,
        render2,
    })
}

pub fn decode(raw: Option<ExtrasV6>, meshes: usize, nodes: usize) -> Result<ProjectExtras> {
    let Some(v6) = raw else {
        return Ok(ProjectExtras::default());
    };
    let mut out = ProjectExtras {
        physics_world: v6.physics_world,
        ..ProjectExtras::default()
    };
    for h in v6.hair {
        let (mesh, emitter, groom) = decode_hair(h, meshes, nodes)?;
        out.hair.insert(mesh, (emitter, groom));
    }
    for r in v6.rigs {
        let (mesh, asset) = decode_rig(r, meshes, nodes)?;
        out.rigs.insert(mesh, asset);
    }
    for (n, stack) in v6.smart_stacks {
        if n < nodes {
            out.smart_stacks.insert(n, stack);
        }
    }
    for (k, v) in v6.gamedev_high_source {
        if k < meshes && v < meshes {
            out.gamedev_high_source.insert(k, v);
        }
    }
    for (m, proxies) in v6.gamedev_colliders {
        if m < meshes {
            let decoded: Vec<_> = proxies
                .into_iter()
                .map(decode_proxy)
                .collect::<Result<_>>()?;
            out.gamedev_colliders.insert(m, decoded);
        }
    }
    if let Some(w) = v6.world {
        for hf in w.heightfields {
            if hf.mesh >= meshes {
                continue;
            }
            let heights = codec::read_f32s(&hf.heights)?;
            let flow = codec::read_f32s(&hf.flow)?;
            let deposit = codec::read_f32s(&hf.deposit)?;
            let expected = hf.width.saturating_mul(hf.depth);
            if heights.len() != expected || flow.len() != expected || deposit.len() != expected {
                bail!("heightfield {} grid size mismatch", hf.mesh);
            }
            out.world_heightfields.insert(
                hf.mesh,
                Heightfield {
                    width: hf.width,
                    depth: hf.depth,
                    size_xz: hf.size_xz,
                    preset: hf.preset,
                    seed: hf.seed,
                    heights,
                    flow,
                    deposit,
                },
            );
        }
        for m in w.prop_protos {
            if m < meshes {
                out.world_prop_protos.insert(m);
            }
        }
        for (m, proxies) in w.blockout_colliders {
            if m < meshes {
                let decoded: Vec<_> = proxies
                    .into_iter()
                    .map(decode_proxy)
                    .collect::<Result<_>>()?;
                out.world_blockout_colliders.insert(m, decoded);
            }
        }
        for (m, rect) in w.blockout_exclusions {
            if m < meshes {
                out.world_blockout_exclusions.insert(m, rect);
            }
        }
    }
    for p in v6.poly_meshes {
        if p.mesh >= meshes {
            continue;
        }
        let vertices = codec::read_vec3s(&p.vertices)?;
        let nv = vertices.len() as u32;
        if p.faces.iter().any(|f| f.iter().any(|&v| v >= nv)) {
            bail!("poly mesh {} has out-of-range face vertex index", p.mesh);
        }
        let mut pm = PolyMesh::new(vertices, p.faces, p.smooth);
        pm.mark_seams(&p.seams, true);
        out.poly_meshes.insert(p.mesh, pm);
    }
    for (m, ms) in v6.poly_modifiers {
        if m < meshes && !ms.is_empty() {
            out.poly_modifiers.insert(m, ms);
        }
    }
    for pc in v6.paint_canvases {
        if pc.mesh >= meshes {
            continue;
        }
        let (w, h, mut alb_t) = codec::read_png(&pc.albedo_png)?;
        let (mw, mh, mrha) = codec::read_png(&pc.mrha_png)?;
        if w != mw || h != mh {
            bail!("paint canvas {} dimension mismatch", pc.mesh);
        }
        let n = (w as usize).saturating_mul(h as usize);
        let mut touched = vec![0u8; n];
        for i in 0..n {
            touched[i] = alb_t[i * 4 + 3];
            alb_t[i * 4 + 3] = 255;
        }
        let mut metallic = vec![0u8; n];
        let mut roughness = vec![128u8; n];
        let mut height_map = vec![128u8; n];
        let mut ao = vec![255u8; n];
        for i in 0..n {
            metallic[i] = mrha[i * 4];
            roughness[i] = mrha[i * 4 + 1];
            height_map[i] = mrha[i * 4 + 2];
            ao[i] = mrha[i * 4 + 3];
        }
        let base_albedo = match pc.base_albedo_png {
            Some(ref b64) => {
                let (bw, bh, data) = codec::read_png(b64)?;
                if bw == w && bh == h {
                    data
                } else {
                    alb_t.clone()
                }
            }
            None => alb_t.clone(),
        };
        out.paint_canvases.insert(
            pc.mesh,
            PaintCanvas {
                width: w,
                height: h,
                base_albedo,
                albedo: alb_t,
                metallic,
                roughness,
                height_map,
                ao,
                touched,
            },
        );
    }
    out.render2 = v6.render2;
    Ok(out)
}
