//! Interactive Edit Mode 2.0 viewport tools on [`Editor`]: live sub-element Move / Rotate /
//! Scale gizmo (with Proportional Editing falloff and optional X-symmetry), `Alt+Click` Edge
//! Loop and `Ctrl+Alt+Click` Edge Ring picking, Box / Marquee selection, screen-space Knife
//! bisection, and viewport overlays (red UV seams, gizmo, proportional ring, marquee, knife).

use std::collections::BTreeSet;
use std::f32::consts::PI;

use egui::{Color32, Pos2, Rect, Stroke};
use solis_core::geometry::ray_triangle;
use solis_core::glam::{Quat, Vec2, Vec3};
use solis_core::graph::Transform;
use solis_model::PolyMesh;

use super::poly::{PolyGizmoDrag, PolySelectMode};
use super::Editor;
use crate::gizmo::{self, Drag, View};

fn seg_dist_sq_2d(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let l2 = ab.length_squared();
    if l2 <= 1e-8 {
        return p.distance_squared(a);
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    p.distance_squared(a + ab * t)
}

#[derive(Clone, Copy)]
struct LocalXform {
    delta: Vec3,
    rot: Quat,
    scale: Vec3,
}

fn apply_weighted_xform(
    pm: &mut PolyMesh,
    start: &PolyMesh,
    verts: &[usize],
    xf: LocalXform,
    prop_radius: Option<f32>,
    touched: &mut [bool],
) {
    let valid: Vec<usize> = verts
        .iter()
        .copied()
        .filter(|&v| v < start.vertices.len())
        .collect();
    if valid.is_empty() {
        return;
    }
    let pivot = valid.iter().map(|&v| start.vertices[v]).sum::<Vec3>() / valid.len() as f32;
    let sel_set: BTreeSet<usize> = valid.iter().copied().collect();
    let r = prop_radius.filter(|&r| r > 1e-5);
    let r2 = r.map_or(0.0, |v| v * v);
    for (i, &p) in start.vertices.iter().enumerate() {
        if touched[i] {
            continue;
        }
        let w = if sel_set.contains(&i) {
            1.0
        } else if let Some(rad) = r {
            let mut best = r2;
            for &sv in &valid {
                let d2 = p.distance_squared(start.vertices[sv]);
                if d2 < best {
                    best = d2;
                }
            }
            if best < r2 {
                0.5 * (1.0 + (PI * best.sqrt() / rad).cos())
            } else {
                0.0
            }
        } else {
            0.0
        };
        if w <= 0.0 {
            continue;
        }
        let q = Quat::IDENTITY.slerp(xf.rot, w);
        let sc = Vec3::ONE.lerp(xf.scale, w);
        pm.vertices[i] = pivot + q * ((p - pivot) * sc) + xf.delta * w;
        touched[i] = true;
    }
}

fn mirror_x_partners(start: &PolyMesh, verts: &[usize], touched: &[bool]) -> Vec<usize> {
    let tol2 = 2e-3 * 2e-3;
    let mut out = Vec::new();
    for &v in verts {
        let Some(&p) = start.vertices.get(v) else {
            continue;
        };
        if p.x.abs() <= 1e-4 {
            continue;
        }
        let target = Vec3::new(-p.x, p.y, p.z);
        let mut best: Option<(f32, usize)> = None;
        for (i, &q) in start.vertices.iter().enumerate() {
            if touched[i] {
                continue;
            }
            let d2 = q.distance_squared(target);
            if d2 <= tol2 && best.is_none_or(|(bd, _)| d2 < bd) {
                best = Some((d2, i));
            }
        }
        if let Some((_, m)) = best {
            out.push(m);
        }
    }
    out
}

impl Editor {
    /// World-space pivot transform at the centroid of the current Edit Mode selection.
    pub fn poly_selection_transform(&self, node: usize) -> Option<Transform> {
        let n = self.graph.nodes.get(node).filter(|n| n.visible)?;
        let pm = self.poly_mesh(node)?;
        let vs = self.poly_selected_verts(pm);
        if vs.is_empty() {
            return None;
        }
        let local_c = vs.iter().map(|&v| pm.vertices[v]).sum::<Vec3>() / vs.len() as f32;
        Some(Transform {
            position: n.transform.matrix().transform_point3(local_c),
            rotation_deg: n.transform.rotation_deg,
            scale: Vec3::ONE,
        })
    }

    pub fn poly_gizmo_hover(&mut self, view: &View, cursor: Vec2) {
        if let Some(d) = &self.poly.gizmo_drag {
            self.hot_axis = Some(d.gizmo.axis);
            return;
        }
        self.hot_axis = self
            .selected
            .and_then(|n| self.poly_selection_transform(n))
            .and_then(|t| gizmo::hit(view, self.mode, &t, cursor));
    }

    /// Starts dragging the Edit Mode sub-element gizmo if a handle is under `cursor`.
    pub fn poly_gizmo_press(&mut self, view: &View, cursor: Vec2) -> bool {
        let Some(node) = self.selected.filter(|&i| i < self.graph.nodes.len()) else {
            return false;
        };
        let Some(t) = self.poly_selection_transform(node) else {
            return false;
        };
        let Some(axis) = gizmo::hit(view, self.mode, &t, cursor) else {
            return false;
        };
        let Ok(pm) = self.ensure_poly_mesh(node) else {
            return false;
        };
        let sel_verts = self.poly_selected_verts(&pm);
        if sel_verts.is_empty() {
            return false;
        }
        let mods = self.poly_modifiers(node).to_vec();
        let before = self.graph.edit_state();
        let name = self.graph.nodes[node].name.clone();
        let mat = self.graph.nodes[node].material;
        let eval = (!mods.is_empty()).then(|| pm.apply_modifiers(&mods));
        let mesh = eval.as_ref().unwrap_or(&pm).to_mesh(&name, mat);
        let slot = self.push_mesh_slot(mesh);
        self.poly.meshes.insert(slot, pm.clone());
        if !mods.is_empty() {
            self.poly.modifiers.insert(slot, mods);
        }
        self.graph.nodes[node].mesh = slot;
        self.poly.gizmo_drag = Some(PolyGizmoDrag {
            node,
            slot,
            gizmo: Drag {
                mode: self.mode,
                axis,
                start: t,
                start_cursor: cursor,
            },
            start_pm: pm,
            sel_verts,
            before,
        });
        self.hot_axis = Some(axis);
        true
    }

    /// Updates vertex positions live during an Edit Mode gizmo drag (re-evaluating modifiers).
    pub fn poly_gizmo_drag(&mut self, view: &View, cursor: Vec2) -> bool {
        let Some(d) = self.poly.gizmo_drag.clone() else {
            return false;
        };
        let Some(n) = self.graph.nodes.get(d.node) else {
            return false;
        };
        let mut cur = gizmo::apply(view, &d.gizmo, cursor);
        if self.snap {
            cur = crate::editor_ops::snap_transform(&d.gizmo, cur);
        }
        let inv_m = n.transform.matrix().inverse();
        let local_delta = inv_m.transform_vector3(cur.position - d.gizmo.start.position);
        let world_rot = cur.rotation() * d.gizmo.start.rotation().inverse();
        let node_q = n.transform.rotation();
        let local_rot = (node_q.inverse() * world_rot * node_q).normalize();
        let local_scale = cur.scale;

        let mut pm = d.start_pm.clone();
        let prop = self.poly.proportional.then_some(self.poly.prop_radius);
        let mut touched = vec![false; pm.vertices.len()];
        apply_weighted_xform(
            &mut pm,
            &d.start_pm,
            &d.sel_verts,
            LocalXform {
                delta: local_delta,
                rot: local_rot,
                scale: local_scale,
            },
            prop,
            &mut touched,
        );
        if self.poly.symmetry_x {
            for &v in &d.sel_verts {
                if let (Some(orig), Some(cur_v)) =
                    (d.start_pm.vertices.get(v), pm.vertices.get_mut(v))
                {
                    if orig.x.abs() <= 1e-4 {
                        cur_v.x = 0.0;
                    }
                }
            }
            let partners = mirror_x_partners(&d.start_pm, &d.sel_verts, &touched);
            if !partners.is_empty() {
                let delta_m = Vec3::new(-local_delta.x, local_delta.y, local_delta.z);
                let rot_m = Quat::from_xyzw(local_rot.x, -local_rot.y, -local_rot.z, local_rot.w);
                apply_weighted_xform(
                    &mut pm,
                    &d.start_pm,
                    &partners,
                    LocalXform {
                        delta: delta_m,
                        rot: rot_m,
                        scale: local_scale,
                    },
                    prop,
                    &mut touched,
                );
            }
        }

        let name = n.name.clone();
        let mat = n.material;
        let mods = self
            .poly
            .modifiers
            .get(&d.slot)
            .cloned()
            .unwrap_or_default();
        let eval = (!mods.is_empty()).then(|| pm.apply_modifiers(&mods));
        let mesh = eval.as_ref().unwrap_or(&pm).to_mesh(&name, mat);
        if let Some(slot_mesh) = self.graph.meshes.get_mut(d.slot) {
            *slot_mesh = mesh;
        }
        self.poly.meshes.insert(d.slot, pm);
        self.geometry_dirty = true;
        self.pick = None;
        true
    }

    /// Commits an active Edit Mode gizmo drag as one undo step.
    pub fn poly_gizmo_release(&mut self) -> bool {
        let Some(d) = self.poly.gizmo_drag.take() else {
            return false;
        };
        self.commit_step(d.before);
        true
    }

    /// Cancels any active Edit Mode drag, knife or box selection without recording undo.
    pub fn poly_cancel_tool(&mut self) -> bool {
        if let Some(d) = self.poly.gizmo_drag.take() {
            let current = self.graph.restore(d.before);
            self.mark_changed(&current);
            return true;
        }
        let cancelled_knife =
            self.poly.knife_line.take().is_some() || std::mem::take(&mut self.poly.knife_active);
        let cancelled_box = self.poly.box_select.take().is_some();
        cancelled_knife || cancelled_box
    }

    /// Viewport LMB click in Edit Mode supporting `Alt+Click` (Edge Loop) and `Ctrl+Alt+Click` (Edge Ring).
    pub fn poly_click_ex(
        &mut self,
        view: &View,
        cursor: Vec2,
        additive: bool,
        loop_mod: bool,
        ring_mod: bool,
    ) -> bool {
        let Some(node) = self.selected.filter(|&i| i < self.graph.nodes.len()) else {
            return false;
        };
        let Ok(pm) = self.ensure_poly_mesh(node) else {
            return false;
        };
        let m = self.graph.nodes[node].transform.matrix();
        if loop_mod || ring_mod {
            let mut best: Option<(f32, [u32; 2])> = None;
            for e in pm.edges() {
                let (Some(a), Some(b)) = (
                    view.project(m.transform_point3(pm.vertices[e[0] as usize])),
                    view.project(m.transform_point3(pm.vertices[e[1] as usize])),
                ) else {
                    continue;
                };
                let d2 = seg_dist_sq_2d(cursor, a, b);
                if d2 <= 14.0 * 14.0 && best.is_none_or(|(bd, _)| d2 < bd) {
                    best = Some((d2, e));
                }
            }
            if !additive {
                self.poly.edges.clear();
            }
            if let Some((_, seed)) = best {
                let chain = if ring_mod {
                    pm.edge_ring(seed)
                } else {
                    pm.edge_loop(seed)
                };
                self.poly.select_mode = PolySelectMode::Edge;
                for e in chain {
                    self.poly.edges.insert(e);
                }
                self.poly.status = Some(format!(
                    "{} ({} edges)",
                    if ring_mod { "edge ring" } else { "edge loop" },
                    self.poly.edges.len()
                ));
                return true;
            }
            return false;
        }

        match self.poly.select_mode {
            PolySelectMode::Vertex => {
                let mut best: Option<(f32, usize)> = None;
                for (i, &v) in pm.vertices.iter().enumerate() {
                    if let Some(p) = view.project(m.transform_point3(v)) {
                        let d2 = p.distance_squared(cursor);
                        if d2 <= 14.0 * 14.0 && best.is_none_or(|(bd, _)| d2 < bd) {
                            best = Some((d2, i));
                        }
                    }
                }
                if !additive {
                    self.poly.verts.clear();
                }
                if let Some((_, i)) = best {
                    if additive && !self.poly.verts.insert(i) {
                        self.poly.verts.remove(&i);
                    } else {
                        self.poly.verts.insert(i);
                    }
                }
                best.is_some()
            }
            PolySelectMode::Edge => {
                let mut best: Option<(f32, [u32; 2])> = None;
                for e in pm.edges() {
                    let (Some(a), Some(b)) = (
                        view.project(m.transform_point3(pm.vertices[e[0] as usize])),
                        view.project(m.transform_point3(pm.vertices[e[1] as usize])),
                    ) else {
                        continue;
                    };
                    let d2 = seg_dist_sq_2d(cursor, a, b);
                    if d2 <= 12.0 * 12.0 && best.is_none_or(|(bd, _)| d2 < bd) {
                        best = Some((d2, e));
                    }
                }
                if !additive {
                    self.poly.edges.clear();
                }
                if let Some((_, e)) = best {
                    if additive && !self.poly.edges.insert(e) {
                        self.poly.edges.remove(&e);
                    } else {
                        self.poly.edges.insert(e);
                    }
                }
                best.is_some()
            }
            PolySelectMode::Face => {
                let (ro, rd) = view.ray(cursor.x, cursor.y);
                let inv = m.inverse();
                let lo = inv.transform_point3(ro);
                let ld = inv.transform_vector3(rd);
                let mut best: Option<(f32, usize)> = None;
                for (fi, f) in pm.faces.iter().enumerate() {
                    if f.len() < 3 {
                        continue;
                    }
                    let v0 = pm.vertices[f[0] as usize];
                    for k in 1..f.len() - 1 {
                        let e1 = pm.vertices[f[k] as usize] - v0;
                        let e2 = pm.vertices[f[k + 1] as usize] - v0;
                        let tmax = best.map_or(f32::MAX, |(t, _)| t);
                        if let Some((t, _, _)) = ray_triangle(lo, ld, v0, e1, e2, tmax) {
                            best = Some((t, fi));
                        }
                    }
                }
                if !additive {
                    self.poly.faces.clear();
                }
                if let Some((_, fi)) = best {
                    if additive && !self.poly.faces.insert(fi) {
                        self.poly.faces.remove(&fi);
                    } else {
                        self.poly.faces.insert(fi);
                    }
                }
                best.is_some()
            }
        }
    }

    /// Commits a marquee / box selection across physical viewport rect `[a, b]`.
    pub fn poly_box_select_commit(
        &mut self,
        view: &View,
        a: Vec2,
        b: Vec2,
        additive: bool,
    ) -> usize {
        let Some(node) = self.selected.filter(|&i| i < self.graph.nodes.len()) else {
            return 0;
        };
        let Ok(pm) = self.ensure_poly_mesh(node) else {
            return 0;
        };
        let lo = a.min(b);
        let hi = a.max(b);
        let inside = |p: Vec2| p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y;
        let m = self.graph.nodes[node].transform.matrix();
        match self.poly.select_mode {
            PolySelectMode::Vertex => {
                if !additive {
                    self.poly.verts.clear();
                }
                for (i, &v) in pm.vertices.iter().enumerate() {
                    if view.project(m.transform_point3(v)).is_some_and(inside) {
                        self.poly.verts.insert(i);
                    }
                }
                self.poly.verts.len()
            }
            PolySelectMode::Edge => {
                if !additive {
                    self.poly.edges.clear();
                }
                for e in pm.edges() {
                    let mid = (pm.vertices[e[0] as usize] + pm.vertices[e[1] as usize]) * 0.5;
                    if view.project(m.transform_point3(mid)).is_some_and(inside) {
                        self.poly.edges.insert(e);
                    }
                }
                self.poly.edges.len()
            }
            PolySelectMode::Face => {
                if !additive {
                    self.poly.faces.clear();
                }
                for (fi, f) in pm.faces.iter().enumerate() {
                    if f.is_empty() {
                        continue;
                    }
                    let c =
                        f.iter().map(|&v| pm.vertices[v as usize]).sum::<Vec3>() / f.len() as f32;
                    if view.project(m.transform_point3(c)).is_some_and(inside) {
                        self.poly.faces.insert(fi);
                    }
                }
                self.poly.faces.len()
            }
        }
    }

    /// Bisects the edited mesh along the plane defined by the 2D screen cut line `a -> b`.
    pub fn poly_knife_screen(&mut self, view: &View, a: Vec2, b: Vec2) -> Result<usize, String> {
        if a.distance(b) < 4.0 {
            return Ok(0);
        }
        let node = self
            .selected
            .filter(|&i| i < self.graph.nodes.len())
            .ok_or_else(|| "no selected node".to_owned())?;
        let (ro_a, rd_a) = view.ray(a.x, a.y);
        let (ro_b, rd_b) = view.ray(b.x, b.y);
        let world_n = if view.ortho_half_h > 0.0 {
            (ro_b - ro_a).cross(rd_a).normalize_or_zero()
        } else {
            rd_a.cross(rd_b).normalize_or_zero()
        };
        if world_n.length_squared() < 1e-8 {
            return Ok(0);
        }
        let m = self.graph.nodes[node].transform.matrix();
        let local_pt = m.inverse().transform_point3(ro_a);
        let local_n = m.transpose().transform_vector3(world_n).normalize_or_zero();
        let only: Option<Vec<usize>> = (self.poly.select_mode == PolySelectMode::Face
            && !self.poly.faces.is_empty())
        .then(|| self.poly.faces.iter().copied().collect());
        let cuts = self.poly_knife_plane(node, local_pt, local_n, only.as_deref())?;
        self.poly.status = Some(if cuts > 0 {
            format!("knife split {cuts} faces")
        } else {
            "knife line missed mesh".to_owned()
        });
        Ok(cuts)
    }

    /// Draws Edit Mode control cage, red UV seams, sub-element selection, gizmo, marquee and knife.
    pub(super) fn draw_poly_overlay(&self, painter: &egui::Painter, view: &View, ppp: f32) {
        let Some(node) = self.selected else { return };
        let Some(pm) = self.poly_mesh(node) else {
            return;
        };
        let m = self.graph.nodes[node].transform.matrix();
        let proj: Vec<Option<Pos2>> = pm
            .vertices
            .iter()
            .map(|&v| {
                view.project(m.transform_point3(v))
                    .map(|p| Pos2::new(p.x / ppp, p.y / ppp))
            })
            .collect();

        // Highlighted selected faces first (translucent amber).
        let face_fill = Color32::from_rgba_unmultiplied(245, 162, 60, 72);
        let face_stroke = Stroke::new(1.5_f32, Color32::from_rgb(255, 178, 72));
        for &fi in &self.poly.faces {
            let Some(f) = pm.faces.get(fi) else { continue };
            let pts: Option<Vec<Pos2>> = f.iter().map(|&v| proj[v as usize]).collect();
            if let Some(pts) = pts {
                if pts.len() >= 3 {
                    painter.add(egui::Shape::convex_polygon(pts, face_fill, face_stroke));
                }
            }
        }

        // Base control-cage edges, red UV seams and selected amber edges.
        let wire_stroke = Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(210, 222, 238, 125));
        let seam_stroke = Stroke::new(2.2_f32, Color32::from_rgb(235, 64, 64));
        let sel_edge_stroke = Stroke::new(2.5_f32, Color32::from_rgb(255, 165, 50));
        let edges = pm.edges();
        if edges.len() <= 24_000 {
            for e in &edges {
                if let (Some(a), Some(b)) = (proj[e[0] as usize], proj[e[1] as usize]) {
                    let s = if self.poly.edges.contains(e) {
                        sel_edge_stroke
                    } else if pm.seams.contains(e) {
                        seam_stroke
                    } else {
                        wire_stroke
                    };
                    painter.line_segment([a, b], s);
                }
            }
        } else {
            for e in &pm.seams {
                if let (Some(a), Some(b)) = (proj[e[0] as usize], proj[e[1] as usize]) {
                    painter.line_segment([a, b], seam_stroke);
                }
            }
            for e in &self.poly.edges {
                if let (Some(a), Some(b)) = (proj[e[0] as usize], proj[e[1] as usize]) {
                    painter.line_segment([a, b], sel_edge_stroke);
                }
            }
        }

        // Vertices in Vertex mode.
        if self.poly.select_mode == PolySelectMode::Vertex && proj.len() <= 16_000 {
            for (i, p) in proj.iter().enumerate() {
                if let Some(pt) = *p {
                    let sel = self.poly.verts.contains(&i);
                    let r = if sel { 4.2 } else { 2.2 };
                    let col = if sel {
                        Color32::from_rgb(255, 160, 48)
                    } else {
                        Color32::from_rgb(130, 185, 245)
                    };
                    painter.circle_filled(pt, r, col);
                }
            }
        }

        // Sub-element Move / Rotate / Scale gizmo + optional Proportional radius circle.
        if let Some(t) = self.poly_selection_transform(node) {
            if self.poly.proportional {
                let (right, _, _) = view.cam.basis();
                let world_r = self.poly.prop_radius
                    * self.graph.nodes[node]
                        .transform
                        .clamped_scale()
                        .max_element();
                if let (Some(c), Some(edge)) = (
                    view.project(t.position),
                    view.project(t.position + right * world_r),
                ) {
                    let rad_pt = c.distance(edge) / ppp;
                    if rad_pt > 3.0 && rad_pt < 2000.0 {
                        painter.circle_stroke(
                            Pos2::new(c.x / ppp, c.y / ppp),
                            rad_pt,
                            Stroke::new(
                                1.2_f32,
                                Color32::from_rgba_unmultiplied(120, 210, 245, 160),
                            ),
                        );
                    }
                }
            }
            gizmo::draw(painter, view, self.mode, &t, self.hot_axis, ppp);
        }

        // Box / Marquee select overlay.
        if let Some((a, b)) = self.poly.box_select {
            let r = Rect::from_two_pos(
                Pos2::new(a.x / ppp, a.y / ppp),
                Pos2::new(b.x / ppp, b.y / ppp),
            );
            painter.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(90, 170, 255, 42));
            painter.rect_stroke(
                r,
                0.0,
                Stroke::new(1.2_f32, Color32::from_rgb(130, 198, 255)),
                egui::StrokeKind::Inside,
            );
        }

        // Knife cut line overlay.
        if let Some((a, b)) = self.poly.knife_line {
            let pa = Pos2::new(a.x / ppp, a.y / ppp);
            let pb = Pos2::new(b.x / ppp, b.y / ppp);
            painter.line_segment(
                [pa, pb],
                Stroke::new(2.0_f32, Color32::from_rgb(255, 86, 62)),
            );
            painter.circle_filled(pa, 3.5, Color32::from_rgb(255, 216, 72));
            painter.circle_filled(pb, 3.5, Color32::from_rgb(255, 216, 72));
        }
    }
}
