//! Interactive Rig & Animation 2.0 operations on [`Editor`]: viewport bone picking, live
//! FK & 2-Bone IK gizmo dragging, Rest-Pose bone editing (`add / remove / symmetrize`),
//! keyframe & clip editing (`key / delete / move / mirror / blend`), and 3D Weight Painting.

use solis_core::geometry::ray_triangle;
use solis_core::glam::{Mat4, Quat, Vec2, Vec3};
use solis_core::graph::Transform;
use solis_core::scene::Mesh;
use solis_rig::{
    blend_clips, find_mirror_joint, mirror_clip, mirror_pose, paint_weights_sphere,
    skin_mesh_with_morphs, solve_two_bone_ik, Interpolation, Pose, TwoBoneIkParams,
    WeightBrushMode,
};

use super::rig::{RigAsset, RigGizmoDrag, RigMode, WeightStroke};
use super::Editor;
use crate::gizmo::{self, Drag, Mode, View};

fn seg_dist_sq_2d(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let l2 = ab.length_squared();
    if l2 <= 1e-8 {
        return p.distance_squared(a);
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    p.distance_squared(a + ab * t)
}

fn default_bend_for_joint(name: &str) -> Vec3 {
    let lo = name.to_ascii_lowercase();
    if lo.contains("foot") || lo.contains("ankle") || lo.contains("toe") || lo.contains("paw") {
        Vec3::Z
    } else if lo.contains("hand") || lo.contains("wrist") {
        Vec3::NEG_Z
    } else {
        Vec3::Z
    }
}

fn evaluate_skinned(rest: &Mesh, asset: &RigAsset, pose: &Pose) -> Result<Mesh, String> {
    if let Some(w) = &asset.weights {
        let mw = asset.effective_morph_weights();
        skin_mesh_with_morphs(
            rest,
            asset.morphs.as_ref(),
            mw.as_deref(),
            &asset.skeleton,
            w,
            pose,
            asset.skin_mode,
        )
    } else if let Some(ms) = &asset.morphs {
        let mw = asset.effective_morph_weights();
        ms.apply_to_mesh(rest, mw.as_deref())
    } else {
        Ok(rest.clone())
    }
}

impl Editor {
    /// True when the selected node has a rig and an interactive rig viewport mode is active.
    pub fn rig_mode_active(&self) -> bool {
        self.rig.mode != RigMode::Object && self.selected.and_then(|n| self.rig_asset(n)).is_some()
    }

    /// Switches interactive rigging mode (`Object / Pose / RestEdit / WeightPaint`).
    pub fn set_rig_mode(&mut self, mode: RigMode) {
        if mode != RigMode::Object {
            self.poly.active = false;
            self.sculpt.active = false;
            self.rig.show_skeleton = true;
            if mode == RigMode::RestEdit || mode == RigMode::WeightPaint {
                self.rig.playing = false;
            }
        }
        self.rig.gizmo_drag = None;
        self.rig.weight_stroke = None;
        self.rig.weight_cursor = None;
        self.rig.mode = mode;
    }

    /// Appends a custom bone under `parent` at local `pos` (clears outdated weights). One undo step.
    pub fn rig_add_bone(
        &mut self,
        node: usize,
        parent: Option<usize>,
        name: &str,
        local_pos: Vec3,
    ) -> Result<usize, String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let idx = asset.skeleton.add_bone(parent, name, local_pos)?;
        asset.weights = None;
        asset.custom_pose = None;
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        self.commit_rig_update(node, rest, asset);
        self.rig.selected_joint = idx;
        Ok(idx)
    }

    /// Removes `joint`, reparenting its children and remapping clips/sockets. One undo step.
    pub fn rig_remove_bone(&mut self, node: usize, joint: usize) -> Result<(), String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let map = asset.skeleton.remove_bone(joint)?;
        for clip in &mut asset.clips {
            clip.remap_joints(&map);
        }
        asset.sockets.retain_mut(|s| {
            if let Some(nj) = map.get(s.joint).copied().flatten() {
                s.joint = nj;
                true
            } else {
                false
            }
        });
        asset.weights = None;
        asset.custom_pose = None;
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let new_len = asset.skeleton.joints.len();
        self.commit_rig_update(node, rest, asset);
        self.rig.selected_joint = self.rig.selected_joint.min(new_len.saturating_sub(1));
        Ok(())
    }

    /// Mirrors all unmatched `.L` / `Left` bones across X = 0 into `.R` bones. One undo step.
    pub fn rig_symmetrize_bones(&mut self, node: usize) -> Result<usize, String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let added = asset.skeleton.symmetrize_bones()?;
        if added == 0 {
            return Ok(0);
        }
        asset.weights = None;
        asset.custom_pose = None;
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        self.commit_rig_update(node, rest, asset);
        Ok(added)
    }

    /// Poses one joint in local space (or via 2-Bone IK when `use_ik` is true). One undo step.
    pub fn rig_pose_joint(
        &mut self,
        node: usize,
        joint: usize,
        delta_pos: Vec3,
        delta_rot: Quat,
        scale: Vec3,
        use_ik: bool,
    ) -> Result<(), String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        if joint >= asset.skeleton.joints.len() {
            return Err(format!("joint {joint} out of range"));
        }
        let mut pose = asset.effective_pose(
            self.rig.foot_lock,
            self.local_ground_y(node, self.rig.ground_y),
        );
        let ik_chain = if use_ik && delta_pos.length_squared() > 1e-10 {
            asset.skeleton.joints[joint].parent.and_then(|mid| {
                asset.skeleton.joints[mid]
                    .parent
                    .map(|upper| (upper, mid, joint))
            })
        } else {
            None
        };
        if let Some((upper, mid, end)) = ik_chain {
            let cur_pos = asset.skeleton.world_pose_positions(&pose)[end];
            let bend = default_bend_for_joint(&asset.skeleton.joints[end].name);
            let _ = solve_two_bone_ik(
                &asset.skeleton,
                &mut pose,
                &TwoBoneIkParams {
                    upper,
                    mid,
                    end,
                    target: cur_pos + delta_pos,
                    pole_target: None,
                    default_bend_dir: bend,
                    weight: 1.0,
                },
            )?;
        } else {
            pose.translations[joint] += delta_pos;
            pose.rotations[joint] = (delta_rot * pose.rotations[joint]).normalize();
            pose.scales[joint] = (pose.scales[joint] * scale).max(Vec3::splat(1e-3));
        }
        asset.custom_pose = Some(pose.clone());
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let mesh = evaluate_skinned(&rest, &asset, &pose)?;
        self.commit_rig_update(node, mesh, asset);
        Ok(())
    }

    /// Inserts keyframes from the current pose into the active clip at `asset.time`. One undo step.
    pub fn rig_key_pose(
        &mut self,
        node: usize,
        joints: Option<&[usize]>,
        interp: Option<Interpolation>,
    ) -> Result<usize, String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        if asset.clips.is_empty() {
            asset
                .clips
                .push(solis_rig::AnimationClip::new("Clip", 1.0, true));
            asset.active_clip = 0;
        }
        let pose = asset.effective_pose(
            self.rig.foot_lock,
            self.local_ground_y(node, self.rig.ground_y),
        );
        let t = asset.time;
        let mode = interp.unwrap_or(self.rig.interp);
        let ci = asset.active_clip.min(asset.clips.len() - 1);
        let skel = asset.skeleton.clone();
        let keyed = asset.clips[ci].set_pose_keyframe(&skel, t, &pose, joints, mode)?;
        asset.custom_pose = None;
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let eval = asset.effective_pose(
            self.rig.foot_lock,
            self.local_ground_y(node, self.rig.ground_y),
        );
        let mesh = evaluate_skinned(&rest, &asset, &eval)?;
        self.commit_rig_update(node, mesh, asset);
        Ok(keyed)
    }

    /// Removes keyframes at `time` (within `tol`) on `joint` (or all joints). One undo step.
    pub fn rig_delete_keyframe(
        &mut self,
        node: usize,
        joint: Option<usize>,
        time: f32,
        tol: f32,
    ) -> Result<usize, String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let ci = asset.active_clip;
        let clip = asset
            .clips
            .get_mut(ci)
            .ok_or_else(|| "no active clip".to_owned())?;
        let removed = clip.remove_keyframe(joint, None, time, tol);
        if removed == 0 {
            return Ok(0);
        }
        asset.custom_pose = None;
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let pose = asset.effective_pose(
            self.rig.foot_lock,
            self.local_ground_y(node, self.rig.ground_y),
        );
        let mesh = evaluate_skinned(&rest, &asset, &pose)?;
        self.commit_rig_update(node, mesh, asset);
        Ok(removed)
    }

    /// Moves keyframes at `old_t` to `new_t` on `joint` (or all joints). One undo step.
    pub fn rig_move_keyframe(
        &mut self,
        node: usize,
        joint: Option<usize>,
        old_t: f32,
        new_t: f32,
        tol: f32,
    ) -> Result<usize, String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let ci = asset.active_clip;
        let clip = asset
            .clips
            .get_mut(ci)
            .ok_or_else(|| "no active clip".to_owned())?;
        let moved = clip.move_keyframe(joint, old_t, new_t, tol);
        if moved == 0 {
            return Ok(0);
        }
        asset.custom_pose = None;
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let pose = asset.effective_pose(
            self.rig.foot_lock,
            self.local_ground_y(node, self.rig.ground_y),
        );
        let mesh = evaluate_skinned(&rest, &asset, &pose)?;
        self.commit_rig_update(node, mesh, asset);
        Ok(moved)
    }

    /// Mirrors the current pose across X = 0 (`L <-> R`). One undo step.
    pub fn rig_mirror_pose(&mut self, node: usize) -> Result<(), String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let cur = asset.current_pose();
        let mirrored = mirror_pose(&asset.skeleton, &cur);
        asset.custom_pose = Some(mirrored.clone());
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let mesh = evaluate_skinned(&rest, &asset, &mirrored)?;
        self.commit_rig_update(node, mesh, asset);
        Ok(())
    }

    /// Resets `node` to its rest pose (clears any custom pose override). One undo step.
    pub fn rig_reset_pose(&mut self, node: usize) -> Result<(), String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let rest_pose = asset.skeleton.rest_pose();
        asset.custom_pose = Some(rest_pose.clone());
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let mesh = evaluate_skinned(&rest, &asset, &rest_pose)?;
        self.commit_rig_update(node, mesh, asset);
        Ok(())
    }

    pub fn rig_copy_pose(&mut self, node: usize) -> bool {
        let Some(asset) = self.rig_asset(node) else {
            return false;
        };
        self.rig.copied_pose = Some(asset.current_pose());
        true
    }

    pub fn rig_paste_pose(&mut self, node: usize, mirrored: bool) -> Result<(), String> {
        let copied = self
            .rig
            .copied_pose
            .clone()
            .ok_or_else(|| "no copied pose".to_owned())?;
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        if copied.rotations.len() != asset.skeleton.joints.len() {
            return Err("copied pose joint count does not match skeleton".to_owned());
        }
        let pose = if mirrored {
            mirror_pose(&asset.skeleton, &copied)
        } else {
            copied
        };
        asset.custom_pose = Some(pose.clone());
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let mesh = evaluate_skinned(&rest, &asset, &pose)?;
        self.commit_rig_update(node, mesh, asset);
        Ok(())
    }

    /// Duplicates `clip_idx` and selects the copy. One undo step.
    pub fn rig_duplicate_clip(&mut self, node: usize, clip_idx: usize) -> Result<usize, String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let mut copy = asset
            .clips
            .get(clip_idx)
            .ok_or_else(|| format!("clip {clip_idx} out of range"))?
            .clone();
        copy.name = format!("{}_Copy", copy.name);
        asset.clips.push(copy);
        let idx = asset.clips.len() - 1;
        asset.active_clip = idx;
        let cur = self
            .graph
            .meshes
            .get(self.graph.nodes[node].mesh)
            .ok_or_else(|| "node mesh missing".to_owned())?
            .clone();
        self.commit_rig_update(node, cur, asset);
        Ok(idx)
    }

    /// Deletes `clip_idx` from `node`'s clip list. One undo step.
    pub fn rig_delete_clip(&mut self, node: usize, clip_idx: usize) -> Result<(), String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        if asset.clips.len() <= 1 {
            return Err("keep at least one clip".to_owned());
        }
        if clip_idx >= asset.clips.len() {
            return Err(format!("clip {clip_idx} out of range"));
        }
        asset.clips.remove(clip_idx);
        asset.active_clip = asset.active_clip.min(asset.clips.len() - 1);
        let cur = self
            .graph
            .meshes
            .get(self.graph.nodes[node].mesh)
            .ok_or_else(|| "node mesh missing".to_owned())?
            .clone();
        self.commit_rig_update(node, cur, asset);
        Ok(())
    }

    /// Creates a mirrored (`L <-> R`) copy of `clip_idx` and selects it. One undo step.
    pub fn rig_mirror_clip(&mut self, node: usize, clip_idx: usize) -> Result<usize, String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let src = asset
            .clips
            .get(clip_idx)
            .ok_or_else(|| format!("clip {clip_idx} out of range"))?;
        let mirrored = mirror_clip(&asset.skeleton, src);
        asset.clips.push(mirrored);
        let idx = asset.clips.len() - 1;
        asset.active_clip = idx;
        asset.custom_pose = None;
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let pose = asset.effective_pose(
            self.rig.foot_lock,
            self.local_ground_y(node, self.rig.ground_y),
        );
        let mesh = evaluate_skinned(&rest, &asset, &pose)?;
        self.commit_rig_update(node, mesh, asset);
        Ok(idx)
    }

    /// Bakes a smooth crossfade transition clip between `from_idx` and `to_idx`. One undo step.
    pub fn rig_blend_clips(
        &mut self,
        node: usize,
        from_idx: usize,
        to_idx: usize,
        name: Option<&str>,
        duration: f32,
    ) -> Result<usize, String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let from = asset
            .clips
            .get(from_idx)
            .ok_or_else(|| format!("clip {from_idx} out of range"))?;
        let to = asset
            .clips
            .get(to_idx)
            .ok_or_else(|| format!("clip {to_idx} out of range"))?;
        let clip_name = name
            .map(str::to_owned)
            .unwrap_or_else(|| format!("{}_to_{}", from.name, to.name));
        let blended = blend_clips(&asset.skeleton, from, to, clip_name, duration, 30.0);
        asset.clips.push(blended);
        let idx = asset.clips.len() - 1;
        asset.active_clip = idx;
        asset.time = 0.0;
        asset.custom_pose = None;
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let pose = asset.effective_pose(
            self.rig.foot_lock,
            self.local_ground_y(node, self.rig.ground_y),
        );
        let mesh = evaluate_skinned(&rest, &asset, &pose)?;
        self.commit_rig_update(node, mesh, asset);
        Ok(idx)
    }

    /// Updates clip duration, looping and channel interpolation mode. One undo step.
    pub fn rig_set_clip_props(
        &mut self,
        node: usize,
        clip_idx: usize,
        duration: Option<f32>,
        looping: Option<bool>,
        interp: Option<Interpolation>,
    ) -> Result<(), String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let clip = asset
            .clips
            .get_mut(clip_idx)
            .ok_or_else(|| format!("clip {clip_idx} out of range"))?;
        if let Some(d) = duration {
            clip.duration = d.max(0.05);
        }
        if let Some(l) = looping {
            clip.looping = l;
        }
        if let Some(ip) = interp {
            clip.set_interpolation(ip);
        }
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let pose = asset.effective_pose(
            self.rig.foot_lock,
            self.local_ground_y(node, self.rig.ground_y),
        );
        let mesh = evaluate_skinned(&rest, &asset, &pose)?;
        self.commit_rig_update(node, mesh, asset);
        Ok(())
    }

    /// Applies a single 3D sphere skin weight paint dab on `node`. One undo step.
    #[allow(clippy::too_many_arguments)]
    pub fn rig_paint_weights(
        &mut self,
        node: usize,
        joint: usize,
        local_center: Vec3,
        radius: f32,
        strength: f32,
        mode: WeightBrushMode,
        sym_x: bool,
    ) -> Result<usize, String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let weights = asset
            .weights
            .as_mut()
            .ok_or_else(|| "run Auto-Skin before painting weights".to_owned())?;
        let n = paint_weights_sphere(
            &rest,
            &asset.skeleton,
            weights,
            joint,
            local_center,
            radius,
            strength,
            mode,
            sym_x,
        )?;
        let pose = asset.effective_pose(
            self.rig.foot_lock,
            self.local_ground_y(node, self.rig.ground_y),
        );
        let mesh = evaluate_skinned(&rest, &asset, &pose)?;
        self.commit_rig_update(node, mesh, asset);
        Ok(n)
    }

    // -------------------------------------------------------------------------
    // Viewport Pose / RestEdit / WeightPaint Interaction
    // -------------------------------------------------------------------------

    /// World-space gizmo pivot at the currently selected joint in `Pose` or `RestEdit` mode.
    pub fn rig_joint_transform(&self, node: usize) -> Option<Transform> {
        if !matches!(self.rig.mode, RigMode::Pose | RigMode::RestEdit) {
            return None;
        }
        let n = self.graph.nodes.get(node).filter(|n| n.visible)?;
        let asset = self.rig_asset(node)?;
        if asset.skeleton.joints.is_empty() {
            return None;
        }
        let j = self.rig.selected_joint.min(asset.skeleton.joints.len() - 1);
        let world_m = n.transform.matrix();
        let j_local = if self.rig.mode == RigMode::RestEdit {
            asset.skeleton.world_rest_transforms()[j]
        } else {
            let pose = asset.effective_pose(
                self.rig.foot_lock,
                self.local_ground_y(node, self.rig.ground_y),
            );
            asset.skeleton.world_pose_transforms(&pose)[j]
        };
        let jm = world_m * j_local;
        let (_, rot, pos) = jm.to_scale_rotation_translation();
        let mut t = Transform::at(pos);
        t.set_rotation(rot);
        Some(t)
    }

    pub fn rig_gizmo_hover(&mut self, view: &View, cursor: Vec2) {
        if let Some(d) = &self.rig.gizmo_drag {
            self.hot_axis = Some(d.gizmo.axis);
            return;
        }
        let mode = if self.rig.mode == RigMode::RestEdit {
            Mode::Move
        } else {
            self.mode
        };
        self.hot_axis = self
            .selected
            .and_then(|n| self.rig_joint_transform(n))
            .and_then(|t| gizmo::hit(view, mode, &t, cursor));
    }

    /// Viewport click in `Pose / RestEdit / WeightPaint`: picks the closest joint or bone.
    pub fn rig_click_bone(&mut self, view: &View, cursor: Vec2) -> bool {
        let Some(node) = self.selected.filter(|&i| i < self.graph.nodes.len()) else {
            return false;
        };
        let Some(asset) = self.rig_asset(node) else {
            return false;
        };
        let world_m = self.graph.nodes[node].transform.matrix();
        let positions = if self.rig.mode == RigMode::RestEdit {
            asset.skeleton.world_rest_positions()
        } else {
            let pose = asset.effective_pose(
                self.rig.foot_lock,
                self.local_ground_y(node, self.rig.ground_y),
            );
            asset.skeleton.world_pose_positions(&pose)
        };
        let proj: Vec<Option<Vec2>> = positions
            .iter()
            .map(|&p| view.project(world_m.transform_point3(p)))
            .collect();

        // Check joint dots first (16 px radius), then bone segments (12 px).
        let mut best: Option<(f32, usize)> = None;
        for (i, p) in proj.iter().enumerate() {
            if let Some(pt) = *p {
                let d2 = pt.distance_squared(cursor);
                if d2 <= 16.0 * 16.0 && best.is_none_or(|(bd, _)| d2 < bd) {
                    best = Some((d2, i));
                }
            }
        }
        if best.is_none() {
            for (i, j) in asset.skeleton.joints.iter().enumerate() {
                if let Some(p_idx) = j.parent {
                    if let (Some(a), Some(b)) = (proj[p_idx], proj[i]) {
                        let d2 = seg_dist_sq_2d(cursor, a, b);
                        if d2 <= 12.0 * 12.0 && best.is_none_or(|(bd, _)| d2 < bd) {
                            best = Some((d2, p_idx));
                        }
                    }
                }
            }
        }
        if let Some((_, j)) = best {
            let jname = asset.skeleton.joints[j].name.clone();
            self.rig.selected_joint = j;
            self.rig.status = Some(format!("selected bone: {jname}"));
            return true;
        }
        false
    }

    /// Starts dragging the selected joint's gizmo in `Pose` or `RestEdit` mode.
    pub fn rig_gizmo_press(&mut self, view: &View, cursor: Vec2) -> bool {
        if !matches!(self.rig.mode, RigMode::Pose | RigMode::RestEdit) {
            return false;
        }
        let Some(node) = self.selected.filter(|&i| i < self.graph.nodes.len()) else {
            return false;
        };
        let Some(t) = self.rig_joint_transform(node) else {
            return false;
        };
        let gizmo_mode = if self.rig.mode == RigMode::RestEdit {
            Mode::Move
        } else {
            self.mode
        };
        let Some(axis) = gizmo::hit(view, gizmo_mode, &t, cursor) else {
            return false;
        };
        let Some(asset) = self.rig_asset(node).cloned() else {
            return false;
        };
        let joint = self
            .rig
            .selected_joint
            .min(asset.skeleton.joints.len().saturating_sub(1));
        let start_pose = asset.effective_pose(
            self.rig.foot_lock,
            self.local_ground_y(node, self.rig.ground_y),
        );
        let world_m = self.graph.nodes[node].transform.matrix();
        let parent_local = match asset.skeleton.joints[joint].parent {
            Some(p) => asset.skeleton.world_pose_transforms(&start_pose)[p],
            None => Mat4::IDENTITY,
        };
        let parent_world = world_m * parent_local;
        let (_, parent_world_q, _) = parent_world.to_scale_rotation_translation();
        let ik_chain =
            if self.rig.mode == RigMode::Pose && gizmo_mode == Mode::Move && self.rig.ik_drag {
                asset.skeleton.joints[joint].parent.and_then(|mid| {
                    asset.skeleton.joints[mid]
                        .parent
                        .map(|upper| (upper, mid, joint))
                })
            } else {
                None
            };

        self.rig.playing = false;
        let before = self.graph.edit_state();
        let cur_slot = self.graph.nodes[node].mesh;
        let Some(cur_mesh) = self.graph.meshes.get(cur_slot).cloned() else {
            return false;
        };
        let slot = self.push_mesh_slot(cur_mesh);
        self.rig.assets.insert(slot, asset.clone());
        if let Some(cols) = self.gamedev.colliders.get(&cur_slot).cloned() {
            self.gamedev.colliders.insert(slot, cols);
        }
        self.graph.nodes[node].mesh = slot;

        self.rig.gizmo_drag = Some(RigGizmoDrag {
            node,
            slot,
            joint,
            mode: self.rig.mode,
            gizmo: Drag {
                mode: gizmo_mode,
                axis,
                start: t,
                start_cursor: cursor,
            },
            start_asset: asset,
            start_pose,
            parent_world_q,
            parent_world_inv: parent_world.inverse(),
            ik_chain,
            before,
        });
        self.hot_axis = Some(axis);
        true
    }

    /// Updates FK / live 2-Bone IK / Rest joint position smoothly during a viewport gizmo drag.
    pub fn rig_gizmo_drag(&mut self, view: &View, cursor: Vec2) -> bool {
        let Some(d) = self.rig.gizmo_drag.clone() else {
            return false;
        };
        let Some(n) = self.graph.nodes.get(d.node) else {
            return false;
        };
        let mut cur = gizmo::apply(view, &d.gizmo, cursor);
        if self.snap {
            cur = crate::editor_ops::snap_transform(&d.gizmo, cur);
        }
        let node_inv = n.transform.matrix().inverse();

        let mut asset = d.start_asset.clone();
        if d.mode == RigMode::RestEdit {
            let local_pos = node_inv.transform_point3(cur.position);
            let _ = asset
                .skeleton
                .move_joint(d.joint, local_pos, self.rig.move_children);
            if self.rig.sym_x {
                if let Some(mj) = find_mirror_joint(&asset.skeleton, d.joint) {
                    if mj != d.joint {
                        let mpos = Vec3::new(-local_pos.x, local_pos.y, local_pos.z);
                        let _ = asset.skeleton.move_joint(mj, mpos, self.rig.move_children);
                    }
                }
            }
            asset.weights = None;
            asset.custom_pose = None;
            if let Some(rest) = self.graph.meshes.get(asset.rest_mesh).cloned() {
                if let Some(slot_m) = self.graph.meshes.get_mut(d.slot) {
                    *slot_m = rest;
                }
            }
            self.rig.assets.insert(d.slot, asset);
            self.mark_geometry_dirty();
            return true;
        }

        // Pose Mode: live 2-Bone IK (Move on limb end) or live FK (Rotate / Move / Scale).
        let mut pose = d.start_pose.clone();
        if let Some((upper, mid, end)) = d.ik_chain {
            let local_target = node_inv.transform_point3(cur.position);
            let bend = default_bend_for_joint(&asset.skeleton.joints[end].name);
            let _ = solve_two_bone_ik(
                &asset.skeleton,
                &mut pose,
                &TwoBoneIkParams {
                    upper,
                    mid,
                    end,
                    target: local_target,
                    pole_target: None,
                    default_bend_dir: bend,
                    weight: 1.0,
                },
            );
        } else {
            match d.gizmo.mode {
                Mode::Rotate => {
                    let world_rot = cur.rotation() * d.gizmo.start.rotation().inverse();
                    let local_delta =
                        (d.parent_world_q.inverse() * world_rot * d.parent_world_q).normalize();
                    pose.rotations[d.joint] =
                        (local_delta * d.start_pose.rotations[d.joint]).normalize();
                }
                Mode::Move => {
                    let delta_local = d
                        .parent_world_inv
                        .transform_vector3(cur.position - d.gizmo.start.position);
                    pose.translations[d.joint] = d.start_pose.translations[d.joint] + delta_local;
                }
                Mode::Scale => {
                    pose.scales[d.joint] =
                        (d.start_pose.scales[d.joint] * cur.scale).max(Vec3::splat(0.05));
                }
            }
        }
        asset.custom_pose = Some(pose.clone());
        if let Some(rest) = self.graph.meshes.get(asset.rest_mesh).cloned() {
            if let Ok(deformed) = evaluate_skinned(&rest, &asset, &pose) {
                if let Some(slot_m) = self.graph.meshes.get_mut(d.slot) {
                    *slot_m = deformed;
                }
            }
        }
        self.apply_socket_transforms_for(d.node, &asset, &pose);
        self.rig.assets.insert(d.slot, asset);
        self.mark_geometry_dirty();
        true
    }

    /// Commits a joint gizmo drag (and auto-keys modified bone(s) when `auto_key` is on).
    pub fn rig_gizmo_release(&mut self) -> bool {
        let Some(d) = self.rig.gizmo_drag.take() else {
            return false;
        };
        if d.mode == RigMode::Pose && self.rig.auto_key {
            if let Some(asset) = self.rig.assets.get_mut(&d.slot) {
                if let Some(pose) = asset.custom_pose.clone() {
                    if asset.clips.is_empty() {
                        asset
                            .clips
                            .push(solis_rig::AnimationClip::new("Clip", 1.0, true));
                        asset.active_clip = 0;
                    }
                    let ci = asset.active_clip.min(asset.clips.len() - 1);
                    let t = asset.time;
                    let skel = asset.skeleton.clone();
                    let joints: Vec<usize> = match d.ik_chain {
                        Some((u, m, e)) => vec![u, m, e],
                        None => vec![d.joint],
                    };
                    let _ = asset.clips[ci].set_pose_keyframe(
                        &skel,
                        t,
                        &pose,
                        Some(&joints),
                        self.rig.interp,
                    );
                    asset.custom_pose = None;
                }
            }
        }
        self.commit_step(d.before);
        true
    }

    /// Cancels any active rig gizmo drag or weight paint stroke without recording undo.
    pub fn rig_cancel_tool(&mut self) -> bool {
        if let Some(d) = self.rig.gizmo_drag.take() {
            let current = self.graph.restore(d.before);
            self.mark_changed(&current);
            return true;
        }
        if let Some(s) = self.rig.weight_stroke.take() {
            let current = self.graph.restore(s.before);
            self.mark_changed(&current);
            return true;
        }
        false
    }

    /// Raycasts `cursor` against the selected rigged mesh (returns `(world_hit, world_normal, local_rest_hit)`).
    pub fn rig_weight_raycast(&self, view: &View, cursor: Vec2) -> Option<(Vec3, Vec3, Vec3)> {
        let node = self.selected.filter(|&i| i < self.graph.nodes.len())?;
        let asset = self.rig_asset(node)?;
        let cur_mesh = self.graph.meshes.get(self.graph.nodes[node].mesh)?;
        let rest_mesh = self.graph.meshes.get(asset.rest_mesh)?;
        let m = self.graph.nodes[node].transform.matrix();
        let inv = m.inverse();
        let (ro, rd) = view.ray(cursor.x, cursor.y);
        let lo = inv.transform_point3(ro);
        let ld = inv.transform_vector3(rd);

        let mut best: Option<(f32, f32, f32, usize, usize, usize, Vec3)> = None;
        for tri in cur_mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                cur_mesh.positions.get(a),
                cur_mesh.positions.get(b),
                cur_mesh.positions.get(c),
            ) else {
                continue;
            };
            let tmax = best.map_or(f32::MAX, |x| x.0);
            if let Some((t, u, v)) = ray_triangle(lo, ld, p0, p1 - p0, p2 - p0, tmax) {
                let n = (p1 - p0).cross(p2 - p0).normalize_or(Vec3::Y);
                best = Some((t, u, v, a, b, c, n));
            }
        }
        let (t, u, v, a, b, c, ln) = best?;
        let w = 1.0 - u - v;
        let world_hit = m.transform_point3(lo + ld * t);
        let world_n = m
            .transpose()
            .inverse()
            .transform_vector3(ln)
            .normalize_or(Vec3::Y);
        let local_rest = if a < rest_mesh.positions.len()
            && b < rest_mesh.positions.len()
            && c < rest_mesh.positions.len()
        {
            rest_mesh.positions[a] * w + rest_mesh.positions[b] * u + rest_mesh.positions[c] * v
        } else {
            lo + ld * t
        };
        Some((world_hit, world_n, local_rest))
    }

    /// Starts a live 3D weight paint stroke on the selected rigged mesh.
    pub fn rig_weight_begin(&mut self, view: &View, cursor: Vec2, ctrl: bool, shift: bool) -> bool {
        if self.rig.mode != RigMode::WeightPaint {
            return false;
        }
        let Some(node) = self.selected.filter(|&i| i < self.graph.nodes.len()) else {
            return false;
        };
        let Some(asset) = self.rig_asset(node).cloned() else {
            return false;
        };
        if asset.weights.is_none() {
            self.rig.status = Some("run Auto-Skin before Weight Paint".to_owned());
            return false;
        }
        let Some((wh, wn, local_rest)) = self.rig_weight_raycast(view, cursor) else {
            return false;
        };
        self.rig.weight_cursor = Some((wh, wn));
        let joint = self
            .rig
            .selected_joint
            .min(asset.skeleton.joints.len().saturating_sub(1));
        let brush_mode = if shift {
            WeightBrushMode::Smooth
        } else if ctrl {
            WeightBrushMode::Subtract
        } else {
            self.rig.weight_mode
        };

        let before = self.graph.edit_state();
        let cur_slot = self.graph.nodes[node].mesh;
        let Some(cur_mesh) = self.graph.meshes.get(cur_slot).cloned() else {
            return false;
        };
        let slot = self.push_mesh_slot(cur_mesh);
        self.rig.assets.insert(slot, asset);
        if let Some(cols) = self.gamedev.colliders.get(&cur_slot).cloned() {
            self.gamedev.colliders.insert(slot, cols);
        }
        self.graph.nodes[node].mesh = slot;
        self.rig.weight_stroke = Some(WeightStroke {
            node,
            slot,
            joint,
            mode: brush_mode,
            before,
        });
        self.apply_weight_dab(slot, node, joint, brush_mode, local_rest);
        true
    }

    fn apply_weight_dab(
        &mut self,
        slot: usize,
        node: usize,
        joint: usize,
        mode: WeightBrushMode,
        local_rest: Vec3,
    ) {
        let Some(mut asset) = self.rig.assets.get(&slot).cloned() else {
            return;
        };
        let Some(rest) = self.graph.meshes.get(asset.rest_mesh).cloned() else {
            return;
        };
        let Some(weights) = asset.weights.as_mut() else {
            return;
        };
        let _ = paint_weights_sphere(
            &rest,
            &asset.skeleton,
            weights,
            joint,
            local_rest,
            self.rig.weight_radius,
            self.rig.weight_strength,
            mode,
            self.rig.sym_x,
        );
        let pose = asset.effective_pose(
            self.rig.foot_lock,
            self.local_ground_y(node, self.rig.ground_y),
        );
        if let Ok(deformed) = evaluate_skinned(&rest, &asset, &pose) {
            if let Some(slot_m) = self.graph.meshes.get_mut(slot) {
                *slot_m = deformed;
            }
        }
        self.rig.assets.insert(slot, asset);
        self.mark_geometry_dirty();
    }

    /// Updates weight paint brush cursor and paints while dragging.
    pub fn rig_weight_move(&mut self, view: &View, cursor: Vec2) -> bool {
        if self.rig.mode != RigMode::WeightPaint {
            self.rig.weight_cursor = None;
            return false;
        }
        let hit = self.rig_weight_raycast(view, cursor);
        self.rig.weight_cursor = hit.map(|(p, n, _)| (p, n));
        let Some(s) = self.rig.weight_stroke.clone() else {
            return false;
        };
        if let Some((_, _, local_rest)) = hit {
            self.apply_weight_dab(s.slot, s.node, s.joint, s.mode, local_rest);
        }
        true
    }

    /// Finishes a weight paint stroke as 1 undo step.
    pub fn rig_weight_end(&mut self) -> bool {
        let Some(s) = self.rig.weight_stroke.take() else {
            return false;
        };
        self.commit_step(s.before);
        true
    }
}
