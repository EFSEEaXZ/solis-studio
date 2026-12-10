//! Live GPU BVH refit animation playback and viewport skeleton overlay on [`Editor`].

use std::time::Instant;

use anyhow::Result;
use solis_core::glam::Vec3;
use solis_core::graph::SceneGraph;
use solis_gpu::{DeformRefit, GpuContext, PathTracer};
use solis_rig::{skin_mesh_with_morphs, skin_to_deform_verts_with_morphs, SkinMode};

use super::deform::{MAX_SAH_GROWTH, QUALITY_INTERVAL};
use super::Editor;
use crate::gizmo::View;

fn rig_gpu_layout(g: &SceneGraph, target_node: usize) -> (Vec<[u32; 4]>, usize) {
    let mut maps = Vec::new();
    let mut flat = 0u32;
    let vert_count = g
        .nodes
        .get(target_node)
        .and_then(|n| g.meshes.get(n.mesh))
        .map_or(0, |m| m.positions.len());

    for i in 0..g.nodes.len() {
        if !g.nodes[i].visible {
            continue;
        }
        let Some(m) = g.world_mesh(i) else {
            continue;
        };
        for t in m.indices.as_chunks::<3>().0 {
            let get = |k: u32| m.positions.get(k as usize).copied();
            let (Some(a), Some(b), Some(c)) = (get(t[0]), get(t[1]), get(t[2])) else {
                continue;
            };
            if (b - a).cross(c - a).try_normalize().is_none() {
                continue;
            }
            if i == target_node {
                maps.push([flat, t[0], t[1], t[2]]);
            }
            flat += 1;
        }
    }
    (maps, vert_count)
}

impl Editor {
    /// Ensures a live playback slot is allocated (one undo step on entry) so scrubbing and
    /// real-time playback deform in place without flooding undo history.
    fn ensure_live_play_slot(&mut self, node: usize) -> Result<usize, String> {
        let cur_slot = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?
            .mesh;
        if self.rig.play_node == Some(node) && self.rig.play_slot == Some(cur_slot) {
            return Ok(cur_slot);
        }
        let asset = self
            .rig
            .assets
            .get(&cur_slot)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        if asset.weights.is_none() {
            return Err("run Auto-Skin before playing animation".to_owned());
        }
        let cur_mesh = self
            .graph
            .meshes
            .get(cur_slot)
            .ok_or_else(|| "node mesh missing".to_owned())?
            .clone();
        let before = self.graph.edit_state();
        self.graph.meshes.push(cur_mesh);
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        let live_slot = self.graph.meshes.len() - 1;
        self.rig.assets.insert(live_slot, asset);
        if let Some(cols) = self.gamedev.colliders.get(&cur_slot).cloned() {
            self.gamedev.colliders.insert(live_slot, cols);
        }
        self.graph.nodes[node].mesh = live_slot;
        self.commit_step(before);
        self.rig.play_node = Some(node);
        self.rig.play_slot = Some(live_slot);
        self.rig.invalidate_gpu();
        Ok(live_slot)
    }

    /// Starts or pauses live viewport playback on `node`.
    pub fn rig_set_playing(&mut self, node: usize, play: bool) -> Result<bool, String> {
        if !play {
            self.rig.playing = false;
            self.rig.last_tick = None;
            return Ok(false);
        }
        self.ensure_live_play_slot(node)?;
        self.rig.playing = true;
        self.rig.last_tick = Some(Instant::now());
        self.rig.deform_dirty = true;
        Ok(true)
    }

    /// Interactive UI scrubber / clip / mode switch: skins in place via GPU BVH refit
    /// and keeps socket-attached child nodes synchronized.
    pub fn rig_scrub_live(
        &mut self,
        node: usize,
        clip_idx: Option<usize>,
        time: f32,
        mode: Option<SkinMode>,
    ) -> Result<(), String> {
        let slot = self.ensure_live_play_slot(node)?;
        let snapshot = if let Some(asset) = self.rig.assets.get_mut(&slot) {
            if let Some(ci) = clip_idx {
                if ci < asset.clips.len() {
                    asset.active_clip = ci;
                }
            }
            if let Some(m) = mode {
                asset.skin_mode = m;
                self.rig.skin_mode = m;
            }
            asset.custom_pose = None;
            asset.time = time.max(0.0);
            Some(asset.clone())
        } else {
            None
        };
        if let Some(asset) = snapshot {
            let local_gy = self.local_ground_y(node, self.rig.ground_y);
            let pose = asset.effective_pose(self.rig.foot_lock, local_gy);
            if self.apply_socket_transforms_for(node, &asset, &pose) {
                self.geometry_dirty = true;
                self.pick = None;
            }
        }
        self.rig.deform_dirty = true;
        Ok(())
    }

    /// Live animation tick + GPU BVH refit fast path (called from `Editor::sync` after
    /// textures/sculpt/bake flushes so no edits are skipped).
    pub(super) fn sync_rig(&mut self, ctx: &GpuContext, tracer: &mut PathTracer) -> Result<bool> {
        let (Some(node), Some(slot)) = (self.rig.play_node, self.rig.play_slot) else {
            return Ok(false);
        };
        let Some(n) = self.graph.nodes.get(node) else {
            self.rig.stop();
            return Ok(false);
        };
        if n.mesh != slot || !n.visible {
            self.rig.stop();
            return Ok(false);
        }

        if self.rig.playing {
            let now = Instant::now();
            let dt = self.rig.last_tick.map_or(1.0 / 60.0, |prev| {
                (now - prev).as_secs_f32().clamp(0.0, 0.05)
            });
            self.rig.last_tick = Some(now);
            if let Some(asset) = self.rig.assets.get_mut(&slot) {
                let dur = asset.active_duration();
                let looping = asset
                    .clips
                    .get(asset.active_clip)
                    .is_some_and(|c| c.looping);
                let next = asset.time + dt;
                asset.time = if looping {
                    next.rem_euclid(dur)
                } else {
                    next.min(dur)
                };
            }
            self.rig.deform_dirty = true;
        }
        if !self.rig.deform_dirty {
            return Ok(false);
        }

        let Some(asset) = self.rig.assets.get(&slot).cloned() else {
            self.rig.stop();
            return Ok(false);
        };
        let Some(weights) = asset.weights.as_ref() else {
            self.rig.deform_dirty = false;
            return Ok(false);
        };
        let Some(rest_mesh) = self.graph.meshes.get(asset.rest_mesh).cloned() else {
            self.rig.stop();
            return Ok(false);
        };
        let local_gy = self.local_ground_y(node, self.rig.ground_y);
        let pose = asset.effective_pose(self.rig.foot_lock, local_gy);
        let mw = asset.effective_morph_weights();
        let t0 = Instant::now();
        let attachments_moved = self.apply_socket_transforms_for(node, &asset, &pose);

        if let Ok(deformed) = skin_mesh_with_morphs(
            &rest_mesh,
            asset.morphs.as_ref(),
            mw.as_deref(),
            &asset.skeleton,
            weights,
            &pose,
            asset.skin_mode,
        ) {
            if let Some(m) = self.graph.meshes.get_mut(slot) {
                m.positions = deformed.positions;
                m.normals = deformed.normals;
                m.tangents = deformed.tangents;
            }
        }

        let world_xform = self.graph.nodes[node].transform.matrix();
        let can_refit = !attachments_moved
            && !self.geometry_dirty
            && !self.materials_dirty
            && self.rig.gpu.is_some();
        if can_refit {
            if let Some(gpu) = self.rig.gpu.as_ref() {
                if skin_to_deform_verts_with_morphs(
                    &rest_mesh,
                    asset.morphs.as_ref(),
                    mw.as_deref(),
                    &asset.skeleton,
                    weights,
                    &pose,
                    asset.skin_mode,
                    world_xform,
                    &mut self.rig.deform_verts,
                )
                .is_ok()
                {
                    let timing = gpu.update(ctx, tracer, &self.rig.deform_verts)?;
                    self.rig.last_refit_ms = timing.upload_ms + timing.dispatch_ms;
                    self.bvh_ms = timing.dispatch_ms;
                    self.update_ms = t0.elapsed().as_secs_f64() * 1e3;
                    self.rig.deform_dirty = false;
                    self.check_rig_refit_quality();
                    return Ok(true);
                }
            }
        }

        let scene = self.graph.bake_geometry();
        let (ms, bvh) = tracer.update_geometry_bvh(ctx, &scene)?;
        self.rig.sah_build = bvh.sah_cost();
        self.rig.gpu_frames = 0;
        let (maps, verts) = rig_gpu_layout(&self.graph, node);
        self.rig.gpu = if !maps.is_empty() && verts > 0 {
            DeformRefit::new(ctx, tracer, &bvh, &maps, verts).ok()
        } else {
            None
        };
        self.rig.bvh = Some(bvh);
        if self.materials_dirty {
            tracer.update_materials(ctx, &self.graph.materials)?;
        }
        self.bvh_ms = ms;
        self.update_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.geometry_dirty = false;
        self.materials_dirty = false;
        self.rig.deform_dirty = false;
        Ok(true)
    }

    fn check_rig_refit_quality(&mut self) {
        self.rig.gpu_frames += 1;
        if !self.rig.gpu_frames.is_multiple_of(QUALITY_INTERVAL) {
            return;
        }
        let Some(mut bvh) = self.rig.bvh.clone() else {
            return;
        };
        let Ok((tris, _)) = self.graph.bake_geometry().flatten_geometry() else {
            return;
        };
        if !bvh.refit(&tris) || bvh.sah_cost() > self.rig.sah_build * MAX_SAH_GROWTH {
            self.geometry_dirty = true;
            self.rig.gpu = None;
        }
    }

    /// Draws posed skeleton bones, attachment socket axes and collider hull wireframes.
    pub(super) fn draw_rig_overlay(&self, painter: &egui::Painter, view: &View, ppp: f32) {
        let Some(sel) = self.selected else {
            return;
        };
        let Some(node) = self.graph.nodes.get(sel) else {
            return;
        };
        let world_xform = node.transform.matrix();
        let proj = |local_p: Vec3| -> Option<egui::Pos2> {
            let wp = world_xform.transform_point3(local_p);
            let p = view.project(wp)?;
            Some(egui::pos2(p.x / ppp, p.y / ppp))
        };

        if self.gamedev.show_colliders {
            if let Some(cols) = self.node_colliders(sel) {
                let col_stroke = egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(75, 235, 145));
                for proxy in cols {
                    for edge in &proxy.hull.edges {
                        if let (Some(va), Some(vb)) = (
                            proxy.hull.vertices.get(edge.a as usize),
                            proxy.hull.vertices.get(edge.b as usize),
                        ) {
                            if let (Some(a), Some(b)) = (proj(*va), proj(*vb)) {
                                painter.line_segment([a, b], col_stroke);
                            }
                        }
                    }
                }
            }
        }

        let Some(asset) = self.rig_asset(sel) else {
            return;
        };
        let pose = asset.effective_pose(
            self.rig.foot_lock,
            self.local_ground_y(sel, self.rig.ground_y),
        );
        if self.rig.show_skeleton {
            let joint_pos = asset.skeleton.world_pose_positions(&pose);
            let bone_stroke = egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(240, 195, 70));
            for (i, j) in asset.skeleton.joints.iter().enumerate() {
                if let Some(p_idx) = j.parent {
                    if let (Some(a), Some(b)) = (proj(joint_pos[p_idx]), proj(joint_pos[i])) {
                        painter.line_segment([a, b], bone_stroke);
                    }
                }
            }
            for &jp in &joint_pos {
                if let Some(pt) = proj(jp) {
                    painter.circle_filled(pt, 3.5, egui::Color32::from_rgb(255, 110, 60));
                }
            }
        }

        if self.rig.show_sockets && !asset.sockets.is_empty() {
            let world_joints = asset.skeleton.world_pose_transforms(&pose);
            let axis_len = 0.06f32;
            for sock in &asset.sockets {
                let Some(jm) = world_joints.get(sock.joint).copied() else {
                    continue;
                };
                let sm = jm * sock.local_offset.matrix();
                let o = sm.transform_point3(Vec3::ZERO);
                if let Some(op) = proj(o) {
                    painter.circle_stroke(
                        op,
                        4.5,
                        egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(80, 210, 255)),
                    );
                    for (dir, color) in [
                        (Vec3::X, egui::Color32::from_rgb(235, 80, 80)),
                        (Vec3::Y, egui::Color32::from_rgb(90, 225, 110)),
                        (Vec3::Z, egui::Color32::from_rgb(90, 160, 255)),
                    ] {
                        let tip = sm.transform_point3(dir * axis_len);
                        if let Some(tp) = proj(tip) {
                            painter.line_segment([op, tp], egui::Stroke::new(1.5_f32, color));
                        }
                    }
                }
            }
        }
    }
}
