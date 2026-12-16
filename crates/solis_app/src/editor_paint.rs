//! Interactive 3D Multi-Channel PBR Texture Painting on [`Editor`]: paints `Albedo`,
//! `Metallic`, `Roughness`, and `Height` directly onto UV-unwrapped meshes in 3D space
//! with live viewport texture updates, procedural stamps, X-symmetry, UV-island fill,
//! `Alt+Click` material eyedropper, and single-step stroke undo.

use std::collections::BTreeMap;

use solis_core::geometry::ray_triangle;
use solis_core::glam::{Vec2, Vec3};
use solis_core::history::EditState;
use solis_core::scene::MaterialKind;
use solis_gamedev::{uv_islands, PaintBlend, PaintBrush, PaintCanvas, PaintSample};

use super::Editor;
use crate::gizmo::View;

#[derive(Debug, Clone)]
pub(crate) struct TexPaintStroke {
    pub node: usize,
    pub mesh_slot: usize,
    pub tex_slots: [u32; 4],
    pub erase: bool,
    pub before: EditState,
    pub before_canvas: PaintCanvas,
}

#[derive(Debug, Clone)]
pub struct TexPaintState {
    pub active: bool,
    pub brush: PaintBrush,
    pub resolution: u32,
    pub height_strength: f32,
    pub fill_island_mode: bool,
    pub cursor: Option<(Vec3, Vec3)>,
    pub status: Option<String>,
    /// Paint canvases keyed by append-only mesh slot.
    pub canvases: BTreeMap<usize, PaintCanvas>,
    pub(crate) stroke: Option<TexPaintStroke>,
}

impl Default for TexPaintState {
    fn default() -> Self {
        Self {
            active: false,
            brush: PaintBrush::default(),
            resolution: 1024,
            height_strength: 3.0,
            fill_island_mode: false,
            cursor: None,
            status: None,
            canvases: BTreeMap::new(),
            stroke: None,
        }
    }
}

impl Editor {
    /// True when 3D PBR Texture Paint mode is active on a valid UV-mapped selected mesh.
    pub fn tex_paint_active(&self) -> bool {
        self.tex_paint.active
            && self.selected.is_some_and(|i| {
                self.graph
                    .nodes
                    .get(i)
                    .and_then(|n| self.graph.meshes.get(n.mesh))
                    .is_some_and(|m| m.uvs.is_some())
            })
    }

    pub fn set_tex_paint_active(&mut self, active: bool) {
        if active {
            self.sculpt.active = false;
            self.poly.active = false;
            self.smart_tex.paint_active = false;
            self.rig.mode = super::rig::RigMode::Object;
        } else {
            self.tex_paint.cursor = None;
            self.tex_paint.stroke = None;
        }
        self.tex_paint.active = active;
    }

    /// Ensures `node`'s current mesh slot has an initialized [`PaintCanvas`].
    pub fn ensure_paint_canvas(&mut self, node: usize) -> Result<usize, String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?;
        let slot = n.mesh;
        let has_uv = self.graph.meshes.get(slot).is_some_and(|m| m.uvs.is_some());
        if !has_uv {
            return Err("mesh needs UVs before 3D Texture Painting (run Auto-UV)".to_owned());
        }
        if !self.tex_paint.canvases.contains_key(&slot) {
            let res = self.tex_paint.resolution.clamp(256, 2048);
            let canvas = if let Some(pbr) = self.smart_tex.latest_pbr.get(&node) {
                PaintCanvas::from_smart_pbr(pbr, res)
            } else {
                let (col, met, rgh) = self
                    .graph
                    .materials
                    .get(n.material as usize)
                    .map_or(([0.72, 0.72, 0.72], 0.0, 0.45), |m| {
                        (m.albedo.to_array(), m.metallic, m.roughness)
                    });
                PaintCanvas::new_uniform(res, col, met, rgh)
            };
            self.tex_paint.canvases.insert(slot, canvas);
        }
        Ok(slot)
    }

    /// Allocates 4 fresh texture slots bound to an unshared Principled material on `node`.
    fn alloc_paint_slots(&mut self, node: usize, mesh_slot: usize) -> Result<[u32; 4], String> {
        let name = self.graph.nodes[node].name.clone();
        let base_nrm = self
            .gamedev
            .baked_by_mesh
            .get(&mesh_slot)
            .map(|b| b.normal.clone());
        let hs = self.tex_paint.height_strength;
        let textures = self
            .tex_paint
            .canvases
            .get(&mesh_slot)
            .ok_or_else(|| "paint canvas missing".to_owned())?
            .to_textures(&name, base_nrm.as_ref(), hs);
        let base_slot = self.graph.textures.len() as u32;
        self.graph.textures.extend(textures);
        let slots = [base_slot, base_slot + 1, base_slot + 2, base_slot + 3];

        let cur_mat = self.graph.nodes[node].material;
        let mat_idx = if self.graph.material_users(cur_mat) > 1 {
            let mut m = self
                .graph
                .materials
                .get(cur_mat as usize)
                .cloned()
                .ok_or_else(|| "node has no material".to_owned())?;
            m.name = self.unique_material_name(&format!("{name}_Painted"));
            let id = self.graph.materials.len() as u32;
            self.graph.materials.push(m);
            self.graph.nodes[node].material = id;
            id as usize
        } else {
            cur_mat as usize
        };
        if let Some(m) = self.graph.materials.get_mut(mat_idx) {
            m.kind = MaterialKind::Principled;
            m.albedo = Vec3::ONE;
            m.metallic = 1.0;
            m.roughness = 1.0;
            m.normal_scale = 1.0;
            m.base_tex = Some(slots[0]);
            m.mr_tex = Some(slots[1]);
            m.normal_tex = Some(slots[2]);
            m.ao_tex = Some(slots[3]);
        }
        self.textures_dirty = true;
        self.smart_tex.tex_gen = self.smart_tex.tex_gen.wrapping_add(1);
        Ok(slots)
    }

    fn sync_paint_slots(&mut self, node: usize, mesh_slot: usize, slots: [u32; 4]) {
        let name = self.graph.nodes[node].name.clone();
        let base_nrm = self
            .gamedev
            .baked_by_mesh
            .get(&mesh_slot)
            .map(|b| b.normal.clone());
        let hs = self.tex_paint.height_strength;
        let Some(canvas) = self.tex_paint.canvases.get(&mesh_slot) else {
            return;
        };
        let textures = canvas.to_textures(&name, base_nrm.as_ref(), hs);
        for (slot, tex) in slots.into_iter().zip(textures) {
            if let Some(dst) = self.graph.textures.get_mut(slot as usize) {
                *dst = tex;
            }
        }
        self.textures_dirty = true;
        self.smart_tex.tex_gen = self.smart_tex.tex_gen.wrapping_add(1);
    }

    /// Raycasts `cursor` onto the selected UV mesh; returns `(world_p, world_n, local_p, local_n, uv, vert_idx)`.
    pub fn paint_pbr_raycast(
        &self,
        view: &View,
        cursor: Vec2,
    ) -> Option<(Vec3, Vec3, Vec3, Vec3, Vec2, usize)> {
        let node = self.selected.filter(|&i| i < self.graph.nodes.len())?;
        let n = &self.graph.nodes[node];
        let mesh = self.graph.meshes.get(n.mesh)?;
        let uvs = mesh.uvs.as_ref()?;
        let m = n.transform.matrix();
        let inv = m.inverse();
        let (ro, rd) = view.ray(cursor.x, cursor.y);
        let lo = inv.transform_point3(ro);
        let ld = inv.transform_vector3(rd);

        let mut best: Option<(f32, f32, f32, usize, usize, usize, Vec3)> = None;
        for tri in mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                mesh.positions.get(a),
                mesh.positions.get(b),
                mesh.positions.get(c),
            ) else {
                continue;
            };
            let tmax = best.map_or(f32::MAX, |x| x.0);
            if let Some((t, u, v)) = ray_triangle(lo, ld, p0, p1 - p0, p2 - p0, tmax) {
                let ln = (p1 - p0).cross(p2 - p0).normalize_or(Vec3::Y);
                best = Some((t, u, v, a, b, c, ln));
            }
        }
        let (t, u, v, a, b, c, ln) = best?;
        let w = 1.0 - u - v;
        let local_p = lo + ld * t;
        let world_p = m.transform_point3(local_p);
        let world_n = m
            .transpose()
            .inverse()
            .transform_vector3(ln)
            .normalize_or(Vec3::Y);
        let uv = uvs.get(a).copied().unwrap_or(Vec2::ZERO) * w
            + uvs.get(b).copied().unwrap_or(Vec2::ZERO) * u
            + uvs.get(c).copied().unwrap_or(Vec2::ZERO) * v;
        Some((world_p, world_n, local_p, ln, uv, a))
    }

    /// Starts a live 3D PBR paint stroke, island fill, or `Alt+Click` eyedropper sample.
    pub fn paint_pbr_begin(&mut self, view: &View, cursor: Vec2, alt: bool, ctrl: bool) -> bool {
        if !self.tex_paint_active() {
            return false;
        }
        let Some(node) = self.selected else {
            return false;
        };
        let Some((wp, wn, lp, ln, uv, vert_idx)) = self.paint_pbr_raycast(view, cursor) else {
            return false;
        };
        self.tex_paint.cursor = Some((wp, wn));
        let Ok(mesh_slot) = self.ensure_paint_canvas(node) else {
            return false;
        };

        // Alt+Click = Material Eyedropper
        if alt {
            if let Some(s) = self
                .tex_paint
                .canvases
                .get(&mesh_slot)
                .map(|c| c.sample_uv(uv))
            {
                self.tex_paint.brush.color = s.color;
                self.tex_paint.brush.metallic = s.metallic;
                self.tex_paint.brush.roughness = s.roughness;
                self.tex_paint.brush.height = s.height;
                self.tex_paint.status = Some(format!(
                    "sampled: met={:.2} rgh={:.2}",
                    s.metallic, s.roughness
                ));
            }
            return true;
        }

        // Fill UV Island click
        if self.tex_paint.fill_island_mode {
            let isl = self
                .graph
                .meshes
                .get(mesh_slot)
                .and_then(|m| uv_islands(m).iter().position(|vs| vs.contains(&vert_idx)));
            let brush = self.tex_paint.brush;
            self.tex_paint.status = Some(match self.paint_pbr_fill_island(node, isl, brush) {
                Ok(n) => format!("filled UV island ({n} texels)"),
                Err(e) => format!("error: {e}"),
            });
            return true;
        }

        let before = self.graph.edit_state();
        let before_canvas = self
            .tex_paint
            .canvases
            .get(&mesh_slot)
            .cloned()
            .unwrap_or_else(|| PaintCanvas::new_uniform(256, [0.72, 0.72, 0.72], 0.0, 0.45));
        let mut brush = self.tex_paint.brush;
        if ctrl {
            brush.blend = PaintBlend::Erase;
        }
        if let Some(mesh) = self.graph.meshes.get(mesh_slot).cloned() {
            if let Some(canvas) = self.tex_paint.canvases.get_mut(&mesh_slot) {
                canvas.paint_3d_dab(&mesh, lp, ln, &brush);
            }
        }
        let Ok(tex_slots) = self.alloc_paint_slots(node, mesh_slot) else {
            return false;
        };
        self.tex_paint.stroke = Some(TexPaintStroke {
            node,
            mesh_slot,
            tex_slots,
            erase: ctrl,
            before,
            before_canvas,
        });
        true
    }

    /// Updates 3D brush cursor ring and continues an active PBR paint stroke.
    pub fn paint_pbr_move(&mut self, view: &View, cursor: Vec2) -> bool {
        if !self.tex_paint_active() {
            self.tex_paint.cursor = None;
            return false;
        }
        let hit = self.paint_pbr_raycast(view, cursor);
        self.tex_paint.cursor = hit.map(|(wp, wn, _, _, _, _)| (wp, wn));
        let Some(stroke) = self.tex_paint.stroke.clone() else {
            return false;
        };
        if let Some((_, _, lp, ln, _, _)) = hit {
            let mut brush = self.tex_paint.brush;
            if stroke.erase {
                brush.blend = PaintBlend::Erase;
            }
            if let Some(mesh) = self.graph.meshes.get(stroke.mesh_slot).cloned() {
                if let Some(canvas) = self.tex_paint.canvases.get_mut(&stroke.mesh_slot) {
                    if canvas.paint_3d_dab(&mesh, lp, ln, &brush) > 0 {
                        self.sync_paint_slots(stroke.node, stroke.mesh_slot, stroke.tex_slots);
                    }
                }
            }
        }
        true
    }

    /// Commits an active 3D PBR paint stroke as one undo step.
    pub fn paint_pbr_end(&mut self) -> bool {
        let Some(stroke) = self.tex_paint.stroke.take() else {
            return false;
        };
        self.commit_step(stroke.before);
        true
    }

    /// Cancels an active 3D PBR paint stroke (Esc), restoring the canvas and graph.
    pub fn paint_pbr_cancel(&mut self) -> bool {
        let Some(stroke) = self.tex_paint.stroke.take() else {
            return false;
        };
        self.tex_paint
            .canvases
            .insert(stroke.mesh_slot, stroke.before_canvas);
        let current = self.graph.restore(stroke.before);
        self.mark_changed(&current);
        self.textures_dirty = true;
        true
    }

    /// Applies one scripted / MCP 3D PBR brush dab on `node` in local mesh space. One undo step.
    pub fn paint_pbr_dab_local(
        &mut self,
        node: usize,
        local_center: Vec3,
        local_normal: Vec3,
        brush: PaintBrush,
    ) -> Result<usize, String> {
        let mesh_slot = self.ensure_paint_canvas(node)?;
        let mesh = self
            .graph
            .meshes
            .get(mesh_slot)
            .ok_or_else(|| "mesh missing".to_owned())?
            .clone();
        let before = self.graph.edit_state();
        let painted = self
            .tex_paint
            .canvases
            .get_mut(&mesh_slot)
            .ok_or_else(|| "canvas missing".to_owned())?
            .paint_3d_dab(&mesh, local_center, local_normal, &brush);
        let _ = self.alloc_paint_slots(node, mesh_slot)?;
        self.commit_step(before);
        Ok(painted)
    }

    /// Fills one UV island (or all islands when `island == None`) with `brush`. One undo step.
    pub fn paint_pbr_fill_island(
        &mut self,
        node: usize,
        island: Option<usize>,
        brush: PaintBrush,
    ) -> Result<usize, String> {
        let mesh_slot = self.ensure_paint_canvas(node)?;
        let mesh = self
            .graph
            .meshes
            .get(mesh_slot)
            .ok_or_else(|| "mesh missing".to_owned())?
            .clone();
        let before = self.graph.edit_state();
        let filled = self
            .tex_paint
            .canvases
            .get_mut(&mesh_slot)
            .ok_or_else(|| "canvas missing".to_owned())?
            .fill_uv_island(&mesh, island, &brush)?;
        let _ = self.alloc_paint_slots(node, mesh_slot)?;
        self.commit_step(before);
        Ok(filled)
    }

    /// Samples painted PBR channels at UV coordinate `uv` on `node`.
    pub fn paint_pbr_sample_uv(&mut self, node: usize, uv: Vec2) -> Result<PaintSample, String> {
        let slot = self.ensure_paint_canvas(node)?;
        self.tex_paint
            .canvases
            .get(&slot)
            .map(|c| c.sample_uv(uv))
            .ok_or_else(|| "canvas missing".to_owned())
    }

    /// Resets `node`'s paint canvas back to clean material / Smart PBR base. One undo step.
    pub fn paint_pbr_clear(&mut self, node: usize) -> Result<(), String> {
        let slot = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?
            .mesh;
        self.tex_paint.canvases.remove(&slot);
        let slot = self.ensure_paint_canvas(node)?;
        let before = self.graph.edit_state();
        let _ = self.alloc_paint_slots(node, slot)?;
        self.commit_step(before);
        Ok(())
    }

    /// Draws the 3D surface brush ring under cursor when 3D PBR Texture Paint is active.
    pub(super) fn draw_tex_paint_overlay(&self, painter: &egui::Painter, view: &View, ppp: f32) {
        if !self.tex_paint_active() {
            return;
        }
        let (Some(sel), Some((wh, wn))) = (self.selected, self.tex_paint.cursor) else {
            return;
        };
        let Some(node) = self.graph.nodes.get(sel) else {
            return;
        };
        let world_r = self.tex_paint.brush.radius * node.transform.clamped_scale().max_element();
        let t1 = wn.any_orthonormal_vector();
        let t2 = wn.cross(t1);
        let mut ring = Vec::with_capacity(33);
        for k in 0..=32 {
            let a = k as f32 / 32.0 * std::f32::consts::TAU;
            let p = wh + (t1 * a.cos() + t2 * a.sin()) * world_r;
            if let Some(sp) = view.project(p) {
                ring.push(egui::pos2(sp.x / ppp, sp.y / ppp));
            }
        }
        if ring.len() >= 3 {
            let col = if self.tex_paint.brush.blend == PaintBlend::Erase {
                egui::Color32::from_rgb(240, 86, 86)
            } else {
                let c = self.tex_paint.brush.color;
                egui::Color32::from_rgb(
                    (c[0].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8,
                    (c[1].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8,
                    (c[2].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8,
                )
            };
            painter.add(egui::Shape::line(ring, egui::Stroke::new(2.0_f32, col)));
        }
    }
}
