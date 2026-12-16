//! Rigging, auto-skinning and keyframe animation state & undoable operations on [`Editor`].
//!
//! Each `RigAsset` is keyed by its node's append-only mesh slot in `SceneGraph::meshes`, so
//! `Ctrl+Z` / `Ctrl+Y` naturally reverts and restores `auto_rig`, `skin_mesh`, `create_anim_clip`,
//! `set_keyframe` and `set_anim_time` without parallel history drift. Live GPU BVH refit
//! playback and viewport skeleton overlay live in `editor_rig_sync.rs`.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use solis_core::bvh::Bvh;
use solis_core::glam::{Quat, Vec3};
use solis_core::graph::Transform;
use solis_gamedev::export_animated_glb;
use solis_gpu::{DeformRefit, DeformVertex};
use solis_rig::{
    auto_skin, clamp_pose_to_ground, default_sockets_for, generate_clip, generate_starter_clips,
    skin_mesh_with_morphs, AnimationClip, AttachmentSocket, ChannelTarget, FootLockConfig,
    Interpolation, MorphSet, Pose, RigPreset, Skeleton, SkinConfig, SkinMode, SkinStats,
    SkinWeights, StarterClip, WeightBrushMode,
};

use super::Editor;
use crate::gizmo::Drag;

/// Interactive rigging viewport mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum RigMode {
    #[default]
    Object,
    Pose,
    RestEdit,
    WeightPaint,
}

impl RigMode {
    pub const ALL: [Self; 4] = [Self::Object, Self::Pose, Self::RestEdit, Self::WeightPaint];

    pub fn label(self) -> &'static str {
        match self {
            Self::Object => "Obj",
            Self::Pose => "Pose",
            Self::RestEdit => "Rest",
            Self::WeightPaint => "Weight",
        }
    }
}

/// Active viewport gizmo drag on a joint (FK/IK Pose Mode or Rest Edit Mode).
#[derive(Debug, Clone)]
pub(crate) struct RigGizmoDrag {
    pub node: usize,
    pub slot: usize,
    pub joint: usize,
    pub mode: RigMode,
    pub gizmo: Drag,
    pub start_asset: RigAsset,
    pub start_pose: Pose,
    pub parent_world_q: Quat,
    pub parent_world_inv: solis_core::glam::Mat4,
    pub ik_chain: Option<(usize, usize, usize)>,
    pub before: solis_core::history::EditState,
}

/// Active 3D weight paint stroke on a skinned mesh.
#[derive(Debug, Clone)]
pub(crate) struct WeightStroke {
    pub node: usize,
    pub slot: usize,
    pub joint: usize,
    pub mode: WeightBrushMode,
    pub before: solis_core::history::EditState,
}

/// Value payload for [`Editor::set_rig_keyframe`].
#[derive(Debug, Clone, Copy)]
pub enum KeyValue {
    Vec3(Vec3),
    Quat(Quat),
}

/// Scene node bound to a named [`AttachmentSocket`] on a [`RigAsset`].
#[derive(Debug, Clone, PartialEq)]
pub struct SocketAttachment {
    pub socket_name: String,
    pub child_node: usize,
}

/// Rig, skin weights, sockets and animation clips bound to a mesh slot in `SceneGraph::meshes`.
#[derive(Debug, Clone, PartialEq)]
pub struct RigAsset {
    /// Append-only index of the undeformed rest-pose mesh in `SceneGraph::meshes`.
    pub rest_mesh: usize,
    pub skeleton: Skeleton,
    pub weights: Option<SkinWeights>,
    pub morphs: Option<MorphSet>,
    pub clips: Vec<AnimationClip>,
    pub active_clip: usize,
    pub skin_mode: SkinMode,
    pub time: f32,
    pub custom_pose: Option<Pose>,
    pub sockets: Vec<AttachmentSocket>,
    pub attachments: Vec<SocketAttachment>,
}

impl RigAsset {
    /// Evaluates the active pose (custom IK pose if set, else active clip at `self.time`).
    pub fn current_pose(&self) -> Pose {
        if let Some(p) = &self.custom_pose {
            return p.clone();
        }
        self.clips.get(self.active_clip).map_or_else(
            || self.skeleton.rest_pose(),
            |c| c.sample(&self.skeleton, self.time),
        )
    }

    /// Evaluates `current_pose()` with optional live Foot-Lock ground clamping.
    pub fn effective_pose(&self, foot_lock: bool, ground_y: f32) -> Pose {
        let mut pose = self.current_pose();
        let active_name = self
            .clips
            .get(self.active_clip)
            .map_or("", |c| c.name.as_str());
        if foot_lock && self.custom_pose.is_none() && active_name != "Death" {
            let _ = clamp_pose_to_ground(
                &self.skeleton,
                &mut pose,
                &FootLockConfig {
                    ground_y,
                    ..Default::default()
                },
            );
        }
        pose
    }

    /// Evaluates active morph weights (from active clip's `Weights` track if present, else
    /// manual `MorphSet::weights`).
    pub fn effective_morph_weights(&self) -> Option<Vec<f32>> {
        let ms = self.morphs.as_ref()?;
        if ms.targets.is_empty() {
            return None;
        }
        let n = ms.targets.len();
        if self.custom_pose.is_none() {
            if let Some(w) = self
                .clips
                .get(self.active_clip)
                .and_then(|c| c.sample_morph_weights(self.time))
            {
                let mut out = vec![0.0; n];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = w.get(i).copied().unwrap_or(0.0);
                }
                return Some(out);
            }
        }
        let mut out = vec![0.0; n];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = ms.weights.get(i).copied().unwrap_or(0.0);
        }
        Some(out)
    }

    pub fn active_duration(&self) -> f32 {
        self.clips
            .get(self.active_clip)
            .map_or(1.0, |c| c.duration.max(0.001))
    }
}

/// Studio state for rigging, skinning and live animation playback.
pub struct RigState {
    pub preset: RigPreset,
    pub skin_mode: SkinMode,
    pub mode: RigMode,
    pub ik_drag: bool,
    pub auto_key: bool,
    pub interp: Interpolation,
    pub speed: f32,
    pub move_children: bool,
    pub sym_x: bool,
    pub weight_mode: WeightBrushMode,
    pub weight_radius: f32,
    pub weight_strength: f32,
    pub weight_cursor: Option<(Vec3, Vec3)>,
    pub copied_pose: Option<Pose>,
    pub blend_clip: usize,
    pub blend_alpha: f32,
    pub blend_duration: f32,
    pub new_bone_name: String,
    pub timeline_open: bool,
    pub selected_joint: usize,
    pub selected_socket: usize,
    pub attach_target: usize,
    pub show_skeleton: bool,
    pub show_sockets: bool,
    pub foot_lock: bool,
    pub ground_y: f32,
    pub export_path: String,
    pub status: Option<String>,
    pub last_skin: Option<SkinStats>,
    pub last_refit_ms: f64,
    pub assets: BTreeMap<usize, RigAsset>,
    pub imported_rig: Option<(Skeleton, Vec<AnimationClip>)>,
    pub import_glb_path: String,
    pub selected_imported_clip: usize,
    pub morph_status: Option<String>,
    pub(crate) gizmo_drag: Option<RigGizmoDrag>,
    pub(crate) weight_stroke: Option<WeightStroke>,
    // Live GPU playback state (used by `editor_rig_sync.rs`).
    pub playing: bool,
    pub play_node: Option<usize>,
    pub(super) play_slot: Option<usize>,
    pub(super) last_tick: Option<Instant>,
    pub(super) deform_dirty: bool,
    pub(super) deform_verts: Vec<DeformVertex>,
    pub(super) bvh: Option<Bvh>,
    pub(super) gpu: Option<DeformRefit>,
    pub(super) gpu_frames: u32,
    pub(super) sah_build: f32,
}

impl Default for RigState {
    fn default() -> Self {
        Self {
            preset: RigPreset::Humanoid,
            skin_mode: SkinMode::DualQuaternion,
            mode: RigMode::Object,
            ik_drag: true,
            auto_key: false,
            interp: Interpolation::Cubic,
            speed: 1.0,
            move_children: false,
            sym_x: true,
            weight_mode: WeightBrushMode::Add,
            weight_radius: 0.12,
            weight_strength: 0.45,
            weight_cursor: None,
            copied_pose: None,
            blend_clip: 0,
            blend_alpha: 0.0,
            blend_duration: 0.35,
            new_bone_name: "Bone.L".to_owned(),
            timeline_open: false,
            selected_joint: 0,
            selected_socket: 0,
            attach_target: 0,
            show_skeleton: true,
            show_sockets: true,
            foot_lock: true,
            ground_y: 0.0,
            export_path: "animated_asset.glb".to_owned(),
            status: None,
            last_skin: None,
            last_refit_ms: 0.0,
            assets: BTreeMap::new(),
            imported_rig: None,
            import_glb_path: "external_anim.glb".to_owned(),
            selected_imported_clip: 0,
            morph_status: None,
            gizmo_drag: None,
            weight_stroke: None,
            playing: false,
            play_node: None,
            play_slot: None,
            last_tick: None,
            deform_dirty: false,
            deform_verts: Vec::new(),
            bvh: None,
            gpu: None,
            gpu_frames: 0,
            sah_build: 0.0,
        }
    }
}

impl RigState {
    /// Drops cached GPU refit resources (called after undo/redo or full geometry edits).
    pub fn invalidate_gpu(&mut self) {
        self.gpu = None;
        self.bvh = None;
        self.gpu_frames = 0;
        self.deform_dirty = false;
    }

    /// Stops live playback and clears GPU refit caches.
    pub fn stop(&mut self) {
        self.playing = false;
        self.play_node = None;
        self.play_slot = None;
        self.last_tick = None;
        self.gizmo_drag = None;
        self.weight_stroke = None;
        self.invalidate_gpu();
    }
}

impl Editor {
    /// Active [`RigAsset`] attached to `node`, if any.
    pub fn rig_asset(&self, node: usize) -> Option<&RigAsset> {
        let slot = self.graph.nodes.get(node)?.mesh;
        self.rig.assets.get(&slot)
    }

    pub(crate) fn commit_rig_update(
        &mut self,
        node: usize,
        mesh: solis_core::scene::Mesh,
        asset: RigAsset,
    ) -> usize {
        self.rig.stop();
        let before = self.graph.edit_state();
        let old_slot = self.graph.nodes[node].mesh;
        self.graph.meshes.push(mesh);
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        let new_slot = self.graph.meshes.len() - 1;
        self.rig.assets.insert(new_slot, asset.clone());
        if let Some(cols) = self.gamedev.colliders.get(&old_slot).cloned() {
            self.gamedev.colliders.insert(new_slot, cols);
        }
        self.graph.nodes[node].mesh = new_slot;
        let pose = asset.effective_pose(
            self.rig.foot_lock,
            self.local_ground_y(node, self.rig.ground_y),
        );
        self.apply_socket_transforms_for(node, &asset, &pose);
        self.commit_step(before);
        new_slot
    }

    pub(crate) fn commit_rig_update_with_before(
        &mut self,
        node: usize,
        before: solis_core::history::EditState,
        mesh: solis_core::scene::Mesh,
        asset: RigAsset,
    ) -> usize {
        self.rig.stop();
        let old_slot = self.graph.nodes[node].mesh;
        self.graph.meshes.push(mesh);
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        let new_slot = self.graph.meshes.len() - 1;
        self.rig.assets.insert(new_slot, asset.clone());
        if let Some(cols) = self.gamedev.colliders.get(&old_slot).cloned() {
            self.gamedev.colliders.insert(new_slot, cols);
        }
        self.graph.nodes[node].mesh = new_slot;
        let pose = asset.effective_pose(
            self.rig.foot_lock,
            self.local_ground_y(node, self.rig.ground_y),
        );
        self.apply_socket_transforms_for(node, &asset, &pose);
        self.commit_step(before);
        new_slot
    }

    /// Fits a skeleton preset to `node`'s mesh and generates 3 starter clips (`Idle`, `Walk`,
    /// `Wave`) plus default attachment sockets. One undo step.
    pub fn auto_rig_node(&mut self, node: usize, preset: RigPreset) -> Result<usize, String> {
        let cur_slot = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?
            .mesh;
        let rest_idx = self
            .rig
            .assets
            .get(&cur_slot)
            .map_or(cur_slot, |a| a.rest_mesh);
        let rest_mesh = self
            .graph
            .meshes
            .get(rest_idx)
            .ok_or_else(|| "node uses a missing mesh".to_owned())?
            .clone();
        let skeleton = Skeleton::auto_fit(&rest_mesh, preset)?;
        let joint_count = skeleton.joints.len();
        let clips = generate_starter_clips(&skeleton);
        let sockets = default_sockets_for(&skeleton);
        let active_clip = clips.iter().position(|c| c.name == "Walk").unwrap_or(0);
        let asset = RigAsset {
            rest_mesh: rest_idx,
            skeleton,
            weights: None,
            morphs: None,
            clips,
            active_clip,
            skin_mode: self.rig.skin_mode,
            time: 0.0,
            custom_pose: None,
            sockets,
            attachments: Vec::new(),
        };
        self.commit_rig_update(node, rest_mesh, asset);
        Ok(joint_count)
    }

    /// Moves a joint in rest space and clears outdated weights. One undo step.
    pub fn move_rig_joint(
        &mut self,
        node: usize,
        joint: usize,
        world_pos: Vec3,
        move_children: bool,
    ) -> Result<(), String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        asset.skeleton.move_joint(joint, world_pos, move_children)?;
        asset.weights = None;
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        self.commit_rig_update(node, rest, asset);
        Ok(())
    }

    /// Computes bone-heat skinning weights for a rigged `node`. One undo step.
    pub fn skin_rig_node(&mut self, node: usize, cfg: &SkinConfig) -> Result<SkinStats, String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "run auto_rig before skin_mesh".to_owned())?
            .clone();
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let (weights, stats) = auto_skin(&rest, &asset.skeleton, cfg)?;
        asset.weights = Some(weights);
        self.rig.last_skin = Some(stats);
        let posed = if let Some(w) = &asset.weights {
            let pose = asset.effective_pose(
                self.rig.foot_lock,
                self.local_ground_y(node, self.rig.ground_y),
            );
            let mw = asset.effective_morph_weights();
            skin_mesh_with_morphs(
                &rest,
                asset.morphs.as_ref(),
                mw.as_deref(),
                &asset.skeleton,
                w,
                &pose,
                asset.skin_mode,
            )?
        } else if let Some(ms) = &asset.morphs {
            let mw = asset.effective_morph_weights();
            ms.apply_to_mesh(&rest, mw.as_deref())?
        } else {
            rest
        };
        self.commit_rig_update(node, posed, asset);
        Ok(stats)
    }

    /// Creates a new empty or starter animation clip on `node` and selects it. One undo step.
    pub fn create_rig_clip(
        &mut self,
        node: usize,
        name: &str,
        starter: Option<StarterClip>,
        duration: f32,
        looping: bool,
    ) -> Result<usize, String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let mut clip = match starter {
            Some(kind) => generate_clip(&asset.skeleton, kind),
            None => AnimationClip::new(name, duration, looping),
        };
        if !name.trim().is_empty() {
            clip.name = name.trim().to_owned();
        }
        if starter.is_none() {
            clip.duration = duration.max(0.0);
            clip.looping = looping;
        }
        let idx = if let Some(existing) = asset.clips.iter().position(|c| c.name == clip.name) {
            asset.clips[existing] = clip;
            existing
        } else {
            asset.clips.push(clip);
            asset.clips.len() - 1
        };
        asset.active_clip = idx;
        let cur_mesh = self
            .graph
            .meshes
            .get(self.graph.nodes[node].mesh)
            .ok_or_else(|| "node mesh missing".to_owned())?
            .clone();
        self.commit_rig_update(node, cur_mesh, asset);
        Ok(idx)
    }

    /// Adds or replaces a keyframe on `clip` of `node`. One undo step.
    #[allow(clippy::too_many_arguments)]
    pub fn set_rig_keyframe(
        &mut self,
        node: usize,
        clip_idx: usize,
        joint: usize,
        target: ChannelTarget,
        time: f32,
        value: KeyValue,
        interp: Interpolation,
    ) -> Result<(), String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        if joint >= asset.skeleton.joints.len() {
            return Err(format!("joint {joint} out of range"));
        }
        let clip = asset
            .clips
            .get_mut(clip_idx)
            .ok_or_else(|| format!("clip {clip_idx} out of range"))?;
        match (target, value) {
            (ChannelTarget::Translation, KeyValue::Vec3(v)) => {
                clip.set_translation_key(joint, time, v, interp)?;
            }
            (ChannelTarget::Scale, KeyValue::Vec3(v)) => {
                clip.set_scale_key(joint, time, v, interp)?;
            }
            (ChannelTarget::Rotation, KeyValue::Quat(q)) => {
                clip.set_rotation_key(joint, time, q, interp)?;
            }
            _ => return Err("keyframe value type does not match channel target".to_owned()),
        }
        asset.custom_pose = None;
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let mesh = if let Some(w) = &asset.weights {
            let pose = asset.effective_pose(
                self.rig.foot_lock,
                self.local_ground_y(node, self.rig.ground_y),
            );
            let mw = asset.effective_morph_weights();
            skin_mesh_with_morphs(
                &rest,
                asset.morphs.as_ref(),
                mw.as_deref(),
                &asset.skeleton,
                w,
                &pose,
                asset.skin_mode,
            )?
        } else if let Some(ms) = &asset.morphs {
            let mw = asset.effective_morph_weights();
            ms.apply_to_mesh(&rest, mw.as_deref())?
        } else {
            rest
        };
        self.commit_rig_update(node, mesh, asset);
        Ok(())
    }

    /// Sets active clip / playback time / skinning mode and optionally arms live playback.
    /// Always records a single atomic undo step.
    pub fn set_rig_time(
        &mut self,
        node: usize,
        clip_idx: Option<usize>,
        time: f32,
        mode: Option<SkinMode>,
        playing: Option<bool>,
    ) -> Result<f32, String> {
        if !time.is_finite() {
            return Err("animation time must be finite".to_owned());
        }
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        if let Some(ci) = clip_idx {
            if ci >= asset.clips.len() {
                return Err(format!("clip {ci} out of range"));
            }
            asset.active_clip = ci;
        }
        if let Some(m) = mode {
            asset.skin_mode = m;
            self.rig.skin_mode = m;
        }
        if playing == Some(true) && asset.weights.is_none() {
            return Err("run skin_mesh before starting playback".to_owned());
        }
        asset.custom_pose = None;
        asset.time = time.max(0.0);
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let mesh = if let Some(w) = &asset.weights {
            let pose = asset.effective_pose(
                self.rig.foot_lock,
                self.local_ground_y(node, self.rig.ground_y),
            );
            let mw = asset.effective_morph_weights();
            skin_mesh_with_morphs(
                &rest,
                asset.morphs.as_ref(),
                mw.as_deref(),
                &asset.skeleton,
                w,
                &pose,
                asset.skin_mode,
            )?
        } else if let Some(ms) = &asset.morphs {
            let mw = asset.effective_morph_weights();
            ms.apply_to_mesh(&rest, mw.as_deref())?
        } else {
            rest
        };
        let applied = asset.time;
        let new_slot = self.commit_rig_update(node, mesh, asset);
        if playing == Some(true) {
            self.rig.play_node = Some(node);
            self.rig.play_slot = Some(new_slot);
            self.rig.playing = true;
            self.rig.last_tick = Some(Instant::now());
            self.rig.deform_dirty = true;
        }
        Ok(applied)
    }

    /// Exports the rigged, skinned & animated node as a glTF 2.0 `.glb`.
    pub fn export_animated_node_glb(
        &self,
        node: usize,
        path: &Path,
        aspect: f32,
    ) -> Result<usize, String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?;
        let asset = self
            .rig
            .assets
            .get(&n.mesh)
            .ok_or_else(|| "node has no rig".to_owned())?;
        let weights = asset
            .weights
            .as_ref()
            .ok_or_else(|| "node has no skin weights (run skin_mesh first)".to_owned())?;
        let rest_mesh = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?;
        let mat = self
            .graph
            .materials
            .get(n.material as usize)
            .ok_or_else(|| "node has no material".to_owned())?;

        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        let bytes = export_animated_glb(
            rest_mesh,
            mat,
            &self.graph.textures,
            &asset.skeleton,
            weights,
            &asset.clips,
            Transform::default(),
            Some((&self.graph.camera, aspect)),
        )?;
        std::fs::write(path, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(bytes.len())
    }
}
