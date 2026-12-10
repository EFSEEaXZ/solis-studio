//! Editor state on top of the scene graph: selection, gizmo drags, undo history and the
//! sync of edits to the GPU tracer (geometry rebuild or material-only upload).

use std::time::Instant;

use anyhow::Result;
use solis_core::glam::Vec2;
use solis_core::graph::{SceneGraph, Transform};
use solis_core::history::{EditState, History};
use solis_core::pick::{camera_ray, PickIndex};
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
#[path = "editor_physics.rs"]
mod physics;
#[path = "editor_prefab.rs"]
pub mod prefab;
#[path = "editor_project.rs"]
mod project;
#[path = "editor_rig.rs"]
pub mod rig;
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
    pub mode: Mode,
    pub history: History,
    /// Hovered or dragged gizmo axis.
    pub hot_axis: Option<usize>,
    /// Ctrl held during a gizmo drag: snap to the increments in `editor_ops`.
    pub snap: bool,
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
    /// Procedural world terrain, scatter and modular blockout state.
    pub world: world::WorldState,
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
            mode: Mode::Move,
            history: History::default(),
            hot_axis: None,
            snap: false,
            bvh_ms: 0.0,
            update_ms: 0.0,
            phys: Default::default(),
            sculpt: Default::default(),
            hair: Default::default(),
            gamedev: Default::default(),
            rig: Default::default(),
            smart_tex: Default::default(),
            world: Default::default(),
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
        self.drag.is_some()
    }

    /// Marks what changed between `before` and the current graph.
    fn mark_changed(&mut self, before: &EditState) {
        if before.nodes != self.graph.nodes {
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
        if before.nodes == self.graph.nodes && before.materials == self.graph.materials {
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
        let before = self.graph.edit_state();
        let ok = self.history.redo(&mut self.graph);
        self.after_history(ok, &before)
    }

    fn after_history(&mut self, ok: bool, before: &EditState) -> bool {
        if ok {
            self.phys.discard();
            self.rig.stop();
            self.smart_tex.latest_pbr.clear();
            self.smart_tex.pending_bake = None;
            self.drag = None;
            self.mark_changed(before);
            self.gesture += 1;
            if self.selected.is_some_and(|s| s >= self.graph.nodes.len()) {
                self.selected = None;
            }
        }
        ok
    }

    pub fn hover(&mut self, view: &View, cursor: Vec2) {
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
        if self.snap {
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
        let Some((_, before)) = self.drag.take() else {
            return false;
        };
        let current = self.graph.restore(before);
        self.mark_changed(&current);
        true
    }

    /// Selects the closest visible object under the cursor (or clears the selection).
    pub fn click(&mut self, view: &View, cursor: Vec2) -> Option<usize> {
        let index = self
            .pick
            .get_or_insert_with(|| PickIndex::build(&self.graph));
        let (ro, rd) = camera_ray(&view.cam, view.width, view.height, cursor.x, cursor.y);
        self.selected = index.pick(ro, rd).map(|h| h.node);
        let name = self.selected.and_then(|i| self.graph.nodes.get(i));
        eprintln!(
            "select: {} ({} pick triangles)",
            name.map_or("none", |n| n.name.as_str()),
            index.triangles()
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

    /// Selection box and gizmo over the viewport (egui background layer, viewport clip).
    pub fn draw_overlay(&self, ctx: &egui::Context, view: &View) {
        if self.sculpt.active {
            crate::sculpt_panel::draw_cursor(ctx, view, self);
            return;
        }
        let Some(sel) = self.selected else {
            return;
        };
        let ppp = ctx.pixels_per_point();
        let clip = egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(view.width / ppp, view.height / ppp),
        );
        let layer = egui::LayerId::new(egui::Order::Background, egui::Id::new("viewport_overlay"));
        let painter = ctx.layer_painter(layer).with_clip_rect(clip);
        if let Some(corners) = self.graph.box_corners(sel) {
            gizmo::draw_box(&painter, view, &corners, ppp);
        }
        if let Some(t) = self.selected_transform() {
            gizmo::draw(&painter, view, self.mode, &t, self.hot_axis, ppp);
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
        if self.geometry_dirty {
            self.sync_all_socket_attachments();
        }
        self.sculpt_flush();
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
        Ok(())
    }
}

#[cfg(test)]
#[path = "editor_tests.rs"]
mod tests;
