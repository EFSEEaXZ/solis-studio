//! Editor state on top of the scene graph: selection, gizmo drags, undo history and the
//! sync of edits to the GPU tracer (geometry rebuild or material-only upload).

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use solis_core::glam::{Vec2, Vec3};
use solis_core::graph::{SceneGraph, Transform};
use solis_core::history::{EditState, History};
use solis_core::pick::PickIndex;
use solis_core::scene::{Material, Scene};
use solis_gpu::{GpuContext, PathTracer};
use solis_model::Csg;

use crate::gizmo::{self, Drag, Mode, View};

#[path = "editor_deform.rs"]
mod deform;
#[path = "editor_gamedev.rs"]
pub mod gamedev;
#[path = "editor_hair.rs"]
pub mod hair;
#[path = "editor_lights.rs"]
pub mod lights;
#[path = "editor_model.rs"]
pub mod model;
#[path = "editor_morph.rs"]
mod morph;
#[path = "editor_paint.rs"]
pub mod paint;
#[path = "editor_physics.rs"]
mod physics;
#[path = "editor_poly.rs"]
pub mod poly;
#[path = "editor_poly_interact.rs"]
mod poly_interact;
#[path = "editor_prefab.rs"]
pub mod prefab;
#[path = "editor_project.rs"]
mod project;
#[path = "editor_rig.rs"]
pub mod rig;
#[path = "editor_rig_interact.rs"]
mod rig_interact;
#[path = "editor_rig_sync.rs"]
mod rig_sync;
#[path = "editor_sculpt.rs"]
pub mod sculpt;
#[path = "editor_smart_tex.rs"]
pub mod smart_tex;
#[path = "editor_world.rs"]
pub mod world;

pub struct Editor {
    pub graph: SceneGraph,
    pub selected: Option<usize>,
    /// Multi-selection set (`Shift+Click` in viewport or outliner); always synced with `selected`.
    pub multi_selected: BTreeSet<usize>,
    pub mode: Mode,
    pub history: History,
    /// Hovered or dragged gizmo axis.
    pub hot_axis: Option<usize>,
    /// Ctrl held during a gizmo drag: snap to the increments in `editor_ops`.
    pub snap: bool,
    /// Snap moved object onto scene surfaces under cursor during Move drags.
    pub snap_to_surface: bool,
    /// Draw XZ ground grid and world axes in the viewport overlay.
    pub show_grid: bool,
    /// Last GPU update: BVH build and total (pack + upload) time in ms.
    pub bvh_ms: f64,
    pub update_ms: f64,
    /// Rigid body simulation (Play / Pause / Reset).
    pub phys: crate::physics_sim::PhysicsSim,
    /// Sculpt mode, brush settings and sculpt sessions.
    pub sculpt: sculpt::SculptState,
    /// Hair grooms, generator and brush settings.
    pub hair: hair::HairState,
    /// Game-ready asset pipeline (decimate, UV, GPU bake, .glb export).
    pub gamedev: gamedev::GameDevState,
    /// Skeleton rigging, bone-heat auto-skinning and live animation playback.
    pub rig: rig::RigState,
    /// Procedural Smart Materials and GPU PBR texturing.
    pub smart_tex: smart_tex::SmartTexState,
    /// Interactive 3D multi-channel PBR texture painting (`Albedo / Metallic / Roughness / Height`).
    pub tex_paint: paint::TexPaintState,
    /// Procedural world terrain, scatter and modular blockout state.
    pub world: world::WorldState,
    /// Polygonal Edit Mode state (Vertex / Edge / Face selection and quad operations).
    pub poly: poly::PolyEditState,
    /// Render, Light, Camera & Post 2.0 state (Physical Sky, Analytic Lights, DoF, Post).
    pub render2: lights::Render2State,
    /// Lazily compiled GPU compute pipelines for baking, dilation and Smart PBR.
    pub(crate) bake_pipes: Option<Arc<solis_gamedev::GpuBakePipelines>>,
    /// CSG of each mesh made in Studio (aligned with `graph.meshes`).
    mesh_csg: Vec<Option<Csg>>,
    drag: Option<(Drag, EditState)>,
    pick: Option<PickIndex>,
    geometry_dirty: bool,
    materials_dirty: bool,
    textures_dirty: bool,
    uploaded_textures: usize,
    gesture: u64,
}

fn emissive_mask(m: &[Material]) -> Vec<bool> {
    m.iter().map(Material::is_emissive).collect()
}

impl Editor {
    pub fn new(scene: Scene) -> Self {
        let graph = SceneGraph::from_scene(scene);
        let uploaded_textures = graph.textures.len();
        Self {
            mesh_csg: vec![None; graph.meshes.len()],
            graph,
            selected: None,
            multi_selected: BTreeSet::new(),
            mode: Mode::Move,
            history: History::default(),
            hot_axis: None,
            snap: false,
            snap_to_surface: false,
            show_grid: true,
            bvh_ms: 0.0,
            update_ms: 0.0,
            phys: Default::default(),
            sculpt: Default::default(),
            hair: Default::default(),
            gamedev: Default::default(),
            rig: Default::default(),
            smart_tex: Default::default(),
            tex_paint: Default::default(),
            world: Default::default(),
            poly: Default::default(),
            render2: Default::default(),
            bake_pipes: None,
            pick: None,
            drag: None,
            geometry_dirty: false,
            materials_dirty: false,
            textures_dirty: false,
            uploaded_textures,
            gesture: 0,
        }
    }

    /// Like [`Editor::new`], with the world-space CSG of each scene mesh (booleans then work
    /// on them; the CSG is moved into the re-centred local space of its node).
    pub fn with_csg(scene: Scene, csg: &[Option<Csg>]) -> Self {
        let mut ed = Self::new(scene);
        for (i, n) in ed.graph.nodes.iter().enumerate() {
            let c = csg.get(i).cloned().flatten();
            let back = solis_model::Xform::at((-n.transform.position).to_array());
            if let Some(slot) = ed.mesh_csg.get_mut(n.mesh) {
                *slot = c.map(|c| c.transformed(back));
            }
        }
        ed
    }

    pub fn selected_transform(&self) -> Option<Transform> {
        self.graph
            .nodes
            .get(self.selected?)
            .filter(|n| n.visible)
            .map(|n| n.transform)
    }

    pub fn is_dragging(&self) -> bool {
        self.drag.is_some() || self.poly.gizmo_drag.is_some() || self.rig.gizmo_drag.is_some()
    }

    pub(crate) fn mark_geometry_dirty(&mut self) {
        self.geometry_dirty = true;
        self.pick = None;
    }

    /// Marks what changed between `before` and the current graph.
    fn mark_changed(&mut self, before: &EditState) {
        if before.nodes != self.graph.nodes || before.environment != self.graph.environment {
            self.geometry_dirty = true;
            self.pick = None;
        }
        if before.materials != self.graph.materials {
            if emissive_mask(&before.materials) != emissive_mask(&self.graph.materials) {
                self.geometry_dirty = true;
            } else {
                self.materials_dirty = true;
            }
        }
    }

    /// Records an undo step (coalesced per gesture) if the graph differs from `before`.
    pub fn commit(&mut self, before: EditState) {
        if before.nodes == self.graph.nodes
            && before.materials == self.graph.materials
            && before.environment == self.graph.environment
        {
            return;
        }
        self.mark_changed(&before);
        self.history.record(before, self.gesture);
    }

    /// Records `before` as its own undo step (scripted and live edits). The gesture id stays
    /// open until the next gesture starts, so the per-frame UI commit of the same change
    /// coalesces into this step instead of recording a duplicate.
    pub fn commit_step(&mut self, before: EditState) {
        self.gesture += 1;
        self.commit(before);
    }

    /// Ends the current gesture (call when no mouse button is held).
    pub fn end_gesture(&mut self) {
        if self.drag.is_none() {
            self.gesture += 1;
        }
    }

    pub fn undo(&mut self) -> bool {
        if self.sculpt.active {
            if let Some(ok) = self.sculpt_history(false) {
                return ok;
            }
        }
        if let Some(ok) = self.hair_history(false) {
            return ok;
        }
        let before = self.graph.edit_state();
        let ok = self.history.undo(&mut self.graph);
        self.after_history(ok, &before)
    }

    pub fn redo(&mut self) -> bool {
        if self.sculpt.active {
            if let Some(ok) = self.sculpt_history(true) {
                return ok;
            }
        }
        if let Some(ok) = self.hair_history(true) {
            return ok;
        }
        let before = self.graph.edit_state();
        let ok = self.history.redo(&mut self.graph);
        self.after_history(ok, &before)
    }

    /// Updates every node-index reference across subsystems after `graph.nodes` is compacted
    /// or has elements removed. `map[old]` is `Some(new)` for surviving nodes, `None` if removed.
    pub(crate) fn remap_nodes(&mut self, map: &[Option<usize>]) {
        let remap = |i: usize| map.get(i).copied().flatten();
        self.selected = self.selected.and_then(remap);
        self.multi_selected = std::mem::take(&mut self.multi_selected)
            .into_iter()
            .filter_map(remap)
            .collect();
        if self.selected.is_none() {
            self.poly.active = false;
        }
        self.poly.clear_selection();
        self.poly.clear_tools();
        self.gamedev.pending_bake = self.gamedev.pending_bake.and_then(remap);
        self.gamedev.high_node = self.gamedev.high_node.and_then(remap);
        self.gamedev.pending_pipeline = self
            .gamedev
            .pending_pipeline
            .and_then(|(n, p, a)| remap(n).map(|nn| (nn, p, a)));
        self.gamedev.baked = std::mem::take(&mut self.gamedev.baked)
            .into_iter()
            .filter_map(|((n, slot), v)| remap(n).map(|nn| ((nn, slot), v)))
            .collect();
        self.smart_tex.pending_bake = self
            .smart_tex
            .pending_bake
            .and_then(|(n, apply)| remap(n).map(|nn| (nn, apply)));
        self.smart_tex.stacks = std::mem::take(&mut self.smart_tex.stacks)
            .into_iter()
            .filter_map(|(n, v)| remap(n).map(|nn| (nn, v)))
            .collect();
        self.smart_tex.baked_pbr = std::mem::take(&mut self.smart_tex.baked_pbr)
            .into_iter()
            .filter_map(|((n, slot), v)| remap(n).map(|nn| ((nn, slot), v)))
            .collect();
        self.smart_tex.latest_pbr = std::mem::take(&mut self.smart_tex.latest_pbr)
            .into_iter()
            .filter_map(|(n, v)| remap(n).map(|nn| (nn, v)))
            .collect();
        self.hair.remap_emitters(map);
        self.sculpt.remap_stroke_node(map);
        self.tex_paint.stroke = None;
        self.tex_paint.cursor = None;
        for asset in self.rig.assets.values_mut() {
            asset.attachments.retain_mut(|att| {
                if let Some(nn) = remap(att.child_node) {
                    att.child_node = nn;
                    true
                } else {
                    false
                }
            });
        }
    }

    fn after_history(&mut self, ok: bool, before: &EditState) -> bool {
        if ok {
            self.phys.discard();
            self.rig.stop();
            self.smart_tex.latest_pbr.clear();
            self.smart_tex.pending_bake = None;
            self.drag = None;
            self.tex_paint.stroke = None;
            self.tex_paint.cursor = None;
            self.poly.clear_selection();
            self.poly.clear_tools();
            self.mark_changed(before);
            self.gesture += 1;
            if self.selected.is_some_and(|s| s >= self.graph.nodes.len()) {
                self.selected = None;
            }
            let n = self.graph.nodes.len();
            self.multi_selected.retain(|&i| i < n);
        }
        ok
    }

    /// Sorted list of all currently selected node indices (`selected` union `multi_selected`).
    pub fn selected_nodes(&self) -> Vec<usize> {
        let mut out: BTreeSet<usize> = self
            .multi_selected
            .iter()
            .copied()
            .filter(|&i| i < self.graph.nodes.len())
            .collect();
        if let Some(s) = self.selected.filter(|&i| i < self.graph.nodes.len()) {
            out.insert(s);
        }
        out.into_iter().collect()
    }

    /// Selects `idx`, or toggles it in `multi_selected` when `multi` (`Shift`) is true.
    pub fn select_node(&mut self, idx: usize, multi: bool) {
        if idx >= self.graph.nodes.len() {
            return;
        }
        if multi {
            if let Some(s) = self.selected {
                self.multi_selected.insert(s);
            }
            if !self.multi_selected.insert(idx) && self.multi_selected.len() > 1 {
                self.multi_selected.remove(&idx);
                if self.selected == Some(idx) {
                    self.selected = self.multi_selected.iter().next_back().copied();
                }
            } else {
                self.selected = Some(idx);
            }
        } else {
            self.multi_selected.clear();
            self.multi_selected.insert(idx);
            self.selected = Some(idx);
        }
    }

    pub fn hover(&mut self, view: &View, cursor: Vec2) {
        if self.poly.active {
            self.poly_gizmo_hover(view, cursor);
            return;
        }
        if self.rig_mode_active() {
            self.rig_gizmo_hover(view, cursor);
            return;
        }
        if let Some((d, _)) = &self.drag {
            self.hot_axis = Some(d.axis);
            return;
        }
        self.hot_axis = self
            .selected_transform()
            .and_then(|t| gizmo::hit(view, self.mode, &t, cursor));
    }

    /// Starts a gizmo drag if a handle is under the cursor.
    pub fn press(&mut self, view: &View, cursor: Vec2) -> bool {
        let Some(t) = self.selected_transform() else {
            return false;
        };
        let Some(axis) = gizmo::hit(view, self.mode, &t, cursor) else {
            return false;
        };
        let d = Drag {
            mode: self.mode,
            axis,
            start: t,
            start_cursor: cursor,
        };
        self.gesture += 1;
        self.drag = Some((d, self.graph.edit_state()));
        self.hot_axis = Some(axis);
        true
    }

    /// Updates the dragged object; false when no drag is active.
    pub fn drag_to(&mut self, view: &View, cursor: Vec2) -> bool {
        let (Some((d, _)), Some(sel)) = (&self.drag, self.selected) else {
            return false;
        };
        let mut t = gizmo::apply(view, d, cursor);
        if d.mode == Mode::Move && self.snap_to_surface {
            let (ro, rd) = view.ray(cursor.x, cursor.y);
            if let Some(hit) = self.surface_hit_excluding(sel, ro, rd) {
                t.position = hit;
            }
        } else if self.snap {
            t = crate::editor_ops::snap_transform(d, t);
        }
        if let Some(node) = self.graph.nodes.get_mut(sel) {
            if t.is_finite() && node.transform != t {
                node.transform = t;
                self.geometry_dirty = true;
                self.pick = None;
            }
        }
        true
    }

    pub(crate) fn push_mesh_slot(&mut self, mesh: solis_core::scene::Mesh) -> usize {
        self.graph.meshes.push(mesh);
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        self.graph.meshes.len() - 1
    }

    fn surface_hit_excluding(&self, skip: usize, ro: Vec3, rd: Vec3) -> Option<Vec3> {
        let mut best_t = f32::INFINITY;
        for (i, n) in self.graph.nodes.iter().enumerate() {
            if i == skip || !n.visible {
                continue;
            }
            for tri in self.graph.world_triangles(i) {
                let e1 = tri.v[1] - tri.v[0];
                let e2 = tri.v[2] - tri.v[0];
                if let Some((t, _, _)) =
                    solis_core::geometry::ray_triangle(ro, rd, tri.v[0], e1, e2, best_t)
                {
                    best_t = t;
                }
            }
        }
        best_t.is_finite().then(|| ro + rd * best_t)
    }

    /// Finishes a drag (one undo step); false when none was active.
    pub fn release(&mut self) -> bool {
        let Some((_, before)) = self.drag.take() else {
            return false;
        };
        self.commit(before);
        self.gesture += 1;
        true
    }

    /// Esc during a drag: back to the start transform, no undo step.
    pub fn cancel_drag(&mut self) -> bool {
        if self.poly.active && self.poly_cancel_tool() {
            return true;
        }
        if self.rig_cancel_tool() {
            return true;
        }
        if self.paint_pbr_cancel() {
            return true;
        }
        let Some((_, before)) = self.drag.take() else {
            return false;
        };
        let current = self.graph.restore(before);
        self.mark_changed(&current);
        true
    }

    /// Selects the closest visible object under the cursor (or clears the selection).
    pub fn click(&mut self, view: &View, cursor: Vec2) -> Option<usize> {
        self.click_ex(view, cursor, false)
    }

    /// Ray-picks under `cursor`; when `multi` (`Shift+Click`) is true, toggles multi-selection.
    pub fn click_ex(&mut self, view: &View, cursor: Vec2, multi: bool) -> Option<usize> {
        let (ro, rd) = view.ray(cursor.x, cursor.y);
        let (hit, tris) = {
            let index = self
                .pick
                .get_or_insert_with(|| PickIndex::build(&self.graph));
            (index.pick(ro, rd).map(|h| h.node), index.triangles())
        };
        match hit {
            Some(i) => self.select_node(i, multi),
            None if !multi => {
                self.selected = None;
                self.multi_selected.clear();
            }
            None => {}
        }
        let name = self.selected.and_then(|i| self.graph.nodes.get(i));
        eprintln!(
            "select: {} ({tris} pick triangles)",
            name.map_or("none", |n| n.name.as_str()),
        );
        self.selected
    }

    pub fn toggle_visible(&mut self) {
        let Some(sel) = self.selected else {
            return;
        };
        let before = self.graph.edit_state();
        if let Some(n) = self.graph.nodes.get_mut(sel) {
            n.visible = !n.visible;
        }
        self.gesture += 1;
        self.commit(before);
    }

    /// Ground grid, selection boxes, gizmo, poly edit and rig overlays over the viewport.
    pub fn draw_overlay(&self, ctx: &egui::Context, view: &View) {
        let ppp = ctx.pixels_per_point();
        let clip = egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(view.width / ppp, view.height / ppp),
        );
        let layer = egui::LayerId::new(egui::Order::Background, egui::Id::new("viewport_overlay"));
        let painter = ctx.layer_painter(layer).with_clip_rect(clip);
        if self.show_grid {
            draw_ground_grid(&painter, view, ppp);
        }
        self.draw_lights_overlay(&painter, view, ppp);
        if self.sculpt.active {
            crate::sculpt_panel::draw_cursor(ctx, view, self);
            return;
        }
        for &idx in &self.multi_selected {
            if Some(idx) == self.selected {
                continue;
            }
            if let Some(corners) = self.graph.box_corners(idx) {
                gizmo::draw_box_colored(
                    &painter,
                    view,
                    &corners,
                    ppp,
                    egui::Color32::from_rgb(112, 162, 224),
                    1.2_f32,
                );
            }
        }
        let Some(sel) = self.selected else {
            return;
        };
        if let Some(corners) = self.graph.box_corners(sel) {
            gizmo::draw_box(&painter, view, &corners, ppp);
        }
        if self.gamedev.show_cage {
            self.draw_cage_overlay(&painter, view, sel, ppp);
        }
        if self.poly.active {
            self.draw_poly_overlay(&painter, view, ppp);
        } else if self.tex_paint_active() {
            self.draw_tex_paint_overlay(&painter, view, ppp);
        } else if !self.rig_mode_active() {
            if let Some(t) = self.selected_transform() {
                gizmo::draw(&painter, view, self.mode, &t, self.hot_axis, ppp);
            }
        }
        self.draw_rig_overlay(&painter, view, ppp);
    }

    /// Pushes pending edits to the tracer (restarts accumulation when anything changed).
    pub fn sync(&mut self, ctx: &GpuContext, tracer: &mut PathTracer) -> Result<()> {
        if self.sync_physics(ctx, tracer)? {
            return Ok(());
        }
        if self.geometry_dirty {
            self.sync_all_socket_attachments();
        }
        self.sculpt_flush();
        self.flush_pending_pipeline(ctx);
        self.flush_pending_bake(ctx);
        self.flush_pending_smart_tex(ctx);
        if self.textures_dirty || self.uploaded_textures != self.graph.textures.len() {
            tracer.update_textures(ctx, &self.graph.textures)?;
            self.uploaded_textures = self.graph.textures.len();
            self.textures_dirty = false;
            self.materials_dirty = true;
        }
        if self.sync_rig(ctx, tracer)? {
            return Ok(());
        }
        if self.geometry_dirty {
            self.phys.bvh = None;
            self.rig.invalidate_gpu();
            let t0 = Instant::now();
            self.bvh_ms = tracer.update_geometry(ctx, &self.graph.bake_geometry())?;
            self.update_ms = t0.elapsed().as_secs_f64() * 1e3;
        } else if self.materials_dirty {
            tracer.update_materials(ctx, &self.graph.materials)?;
        }
        self.geometry_dirty = false;
        self.materials_dirty = false;
        tracer.set_physical_sky(self.render2.sky);
        tracer.set_analytic_lights(&self.render2.analytic_lights);
        tracer.set_firefly_clamp(self.render2.firefly_clamp);
        let focal_mm = crate::orbit::vfov_to_focal_mm(self.graph.camera.vfov_deg);
        tracer.set_dof(
            self.render2.aperture_radius(focal_mm),
            self.render2.dof_focus_dist,
        );
        Ok(())
    }

    pub(crate) fn ensure_bake_pipes(
        &mut self,
        ctx: &GpuContext,
    ) -> Result<Arc<solis_gamedev::GpuBakePipelines>, String> {
        if let Some(p) = &self.bake_pipes {
            return Ok(Arc::clone(p));
        }
        let pipes =
            Arc::new(solis_gamedev::GpuBakePipelines::new(ctx).map_err(|e| format!("{e:#}"))?);
        self.bake_pipes = Some(Arc::clone(&pipes));
        Ok(pipes)
    }
}

/// Clips a 3D line segment against the camera near plane (perspective) and draws it.
fn draw_world_seg(
    painter: &egui::Painter,
    view: &View,
    mut a: Vec3,
    mut b: Vec3,
    ppp: f32,
    stroke: egui::Stroke,
) {
    if view.ortho_half_h <= 0.0 {
        let (_, _, f) = view.cam.basis();
        let near = 0.05;
        let za = (a - view.cam.position).dot(f);
        let zb = (b - view.cam.position).dot(f);
        if za < near && zb < near {
            return;
        }
        if za < near {
            let t = (near - za) / (zb - za).max(1e-6);
            a = a.lerp(b, t);
        } else if zb < near {
            let t = (near - zb) / (za - zb).max(1e-6);
            b = b.lerp(a, t);
        }
    }
    if let (Some(pa), Some(pb)) = (view.project(a), view.project(b)) {
        painter.line_segment(
            [
                egui::Pos2::new(pa.x / ppp, pa.y / ppp),
                egui::Pos2::new(pb.x / ppp, pb.y / ppp),
            ],
            stroke,
        );
    }
}

/// Draws a subtle XZ metre ground grid and RGB world axes at Y = 0.
fn draw_ground_grid(painter: &egui::Painter, view: &View, ppp: f32) {
    let minor = egui::Stroke::new(
        1.0_f32,
        egui::Color32::from_rgba_unmultiplied(150, 158, 170, 34),
    );
    let major = egui::Stroke::new(
        1.0_f32,
        egui::Color32::from_rgba_unmultiplied(175, 182, 195, 58),
    );
    let half = 5i32;
    let ext = half as f32;
    for i in -half..=half {
        if i == 0 {
            continue;
        }
        let f = i as f32;
        let s = if i % 5 == 0 { major } else { minor };
        draw_world_seg(
            painter,
            view,
            Vec3::new(f, 0.0, -ext),
            Vec3::new(f, 0.0, ext),
            ppp,
            s,
        );
        draw_world_seg(
            painter,
            view,
            Vec3::new(-ext, 0.0, f),
            Vec3::new(ext, 0.0, f),
            ppp,
            s,
        );
    }
    let x_col = egui::Stroke::new(
        1.4_f32,
        egui::Color32::from_rgba_unmultiplied(210, 78, 78, 130),
    );
    let z_col = egui::Stroke::new(
        1.4_f32,
        egui::Color32::from_rgba_unmultiplied(78, 128, 212, 130),
    );
    let y_col = egui::Stroke::new(
        1.4_f32,
        egui::Color32::from_rgba_unmultiplied(112, 186, 78, 110),
    );
    draw_world_seg(
        painter,
        view,
        Vec3::new(-ext, 0.0, 0.0),
        Vec3::new(ext, 0.0, 0.0),
        ppp,
        x_col,
    );
    draw_world_seg(
        painter,
        view,
        Vec3::new(0.0, 0.0, -ext),
        Vec3::new(0.0, 0.0, ext),
        ppp,
        z_col,
    );
    draw_world_seg(
        painter,
        view,
        Vec3::ZERO,
        Vec3::new(0.0, 1.0, 0.0),
        ppp,
        y_col,
    );
}

#[cfg(test)]
#[path = "editor_tests.rs"]
mod tests;
