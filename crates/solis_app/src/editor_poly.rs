//! Polygonal Edit Mode state, viewport picking, overlay rendering and undoable mesh
//! operations on [`Editor`]. `PolyMesh` snapshots are keyed by append-only mesh slot so
//! every Extrude / Inset / Bevel / Loop Cut / Subdivide / Delete / Transform reverts cleanly
//! with `Ctrl+Z` / `Ctrl+Y`.

use std::collections::{BTreeMap, BTreeSet};

use solis_core::glam::{Quat, Vec2, Vec3};
use solis_core::graph::Transform;
use solis_core::history::EditState;
use solis_core::scene::Material;
use solis_model::{curve_preset, edge_key, extrude_preset, lathe_preset, PolyMesh, PolyModifier};

use super::Editor;
use crate::gizmo::Drag;

pub const POLY_PRIMS: [&str; 4] = ["PolyCube", "PolyPlane", "PolyCylinder", "PolySphere"];

/// Active viewport gizmo drag over selected vertices/edges/faces in Edit Mode.
#[derive(Debug, Clone)]
pub(crate) struct PolyGizmoDrag {
    pub node: usize,
    pub slot: usize,
    pub gizmo: Drag,
    pub start_pm: PolyMesh,
    pub sel_verts: Vec<usize>,
    pub before: EditState,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum PolySelectMode {
    Vertex,
    Edge,
    #[default]
    Face,
}

impl PolySelectMode {
    pub const ALL: [Self; 3] = [Self::Vertex, Self::Edge, Self::Face];

    pub fn label(self) -> &'static str {
        match self {
            Self::Vertex => "Vert",
            Self::Edge => "Edge",
            Self::Face => "Face",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PolyEditState {
    pub active: bool,
    pub select_mode: PolySelectMode,
    pub verts: BTreeSet<usize>,
    pub edges: BTreeSet<[u32; 2]>,
    pub faces: BTreeSet<usize>,
    pub prim_kind: usize,
    pub prim_size: f32,
    pub extrude_dist: f32,
    pub inset_amount: f32,
    pub inset_depth: f32,
    pub bevel_width: f32,
    pub bevel_segments: u32,
    pub loop_cuts: u32,
    pub loop_slide: f32,
    pub subdiv_levels: u32,
    pub merge_dist: f32,
    pub move_delta: [f32; 3],
    pub scale_factor: f32,
    pub proportional: bool,
    pub prop_radius: f32,
    pub symmetry_x: bool,
    pub knife_active: bool,
    pub knife_line: Option<(Vec2, Vec2)>,
    pub box_select: Option<(Vec2, Vec2)>,
    pub quad_lathe_idx: usize,
    pub quad_extrude_idx: usize,
    pub curve_idx: usize,
    pub quad_segs: u32,
    pub quad_smooth: u32,
    pub extrude_depth: f32,
    pub extrude_bevel: f32,
    pub status: Option<String>,
    pub(crate) meshes: BTreeMap<usize, PolyMesh>,
    pub(crate) modifiers: BTreeMap<usize, Vec<PolyModifier>>,
    pub(crate) gizmo_drag: Option<PolyGizmoDrag>,
}

impl Default for PolyEditState {
    fn default() -> Self {
        Self {
            active: false,
            select_mode: PolySelectMode::Face,
            verts: BTreeSet::new(),
            edges: BTreeSet::new(),
            faces: BTreeSet::new(),
            prim_kind: 0,
            prim_size: 0.25,
            extrude_dist: 0.08,
            inset_amount: 0.25,
            inset_depth: 0.0,
            bevel_width: 0.025,
            bevel_segments: 2,
            loop_cuts: 1,
            loop_slide: 0.0,
            subdiv_levels: 1,
            merge_dist: 0.005,
            move_delta: [0.0; 3],
            scale_factor: 1.1,
            proportional: false,
            prop_radius: 0.15,
            symmetry_x: false,
            knife_active: false,
            knife_line: None,
            box_select: None,
            quad_lathe_idx: 0,
            quad_extrude_idx: 0,
            curve_idx: 0,
            quad_segs: 24,
            quad_smooth: 1,
            extrude_depth: 0.08,
            extrude_bevel: 0.008,
            status: None,
            meshes: BTreeMap::new(),
            modifiers: BTreeMap::new(),
            gizmo_drag: None,
        }
    }
}

impl PolyEditState {
    pub fn clear_selection(&mut self) {
        self.verts.clear();
        self.edges.clear();
        self.faces.clear();
    }

    pub fn clear_tools(&mut self) {
        self.knife_active = false;
        self.knife_line = None;
        self.box_select = None;
        self.gizmo_drag = None;
    }
}

impl Editor {
    /// Returns the `PolyMesh` associated with `node`'s current mesh slot, if already converted.
    pub fn poly_mesh(&self, node: usize) -> Option<&PolyMesh> {
        let slot = self.graph.nodes.get(node)?.mesh;
        self.poly.meshes.get(&slot)
    }

    /// Ensures `node`'s mesh slot has a cached `PolyMesh` (welding & re-quadrangulating on demand).
    pub fn ensure_poly_mesh(&mut self, node: usize) -> Result<PolyMesh, String> {
        let slot = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?
            .mesh;
        if let Some(pm) = self.poly.meshes.get(&slot) {
            return Ok(pm.clone());
        }
        let mesh = self
            .graph
            .meshes
            .get(slot)
            .ok_or_else(|| "node mesh missing".to_owned())?;
        let pm = PolyMesh::from_mesh(mesh);
        self.poly.meshes.insert(slot, pm.clone());
        Ok(pm)
    }

    /// Non-destructive modifier stack attached to `node`'s current mesh slot.
    pub fn poly_modifiers(&self, node: usize) -> &[PolyModifier] {
        self.graph
            .nodes
            .get(node)
            .and_then(|n| self.poly.modifiers.get(&n.mesh))
            .map_or(&[], Vec::as_slice)
    }

    /// 3D local-space UV seam edge endpoints for `node` (evaluated through active modifiers).
    pub fn poly_seam_segments(&self, node: usize) -> Vec<[Vec3; 2]> {
        let Some(pm) = self.poly_mesh(node) else {
            return Vec::new();
        };
        let mods = self.poly_modifiers(node);
        if mods.is_empty() {
            pm.seam_segments()
        } else {
            pm.apply_modifiers(mods).seam_segments()
        }
    }

    fn add_poly_mesh_node(&mut self, base_name: &str, pm: PolyMesh, at: Vec3) -> usize {
        let name = self.unique_name(base_name);
        let before = self.graph.edit_state();
        let material = self.graph.materials.len() as u32;
        let mesh = pm.to_mesh(&name, material);
        self.graph.meshes.push(mesh);
        let slot = self.graph.meshes.len() - 1;
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        self.poly.meshes.insert(slot, pm);
        let mat_name = self.unique_material_name("Material");
        self.graph.materials.push(Material::principled(
            &mat_name,
            Vec3::splat(0.75),
            0.0,
            0.45,
        ));
        self.graph.nodes.push(solis_core::graph::Node {
            name,
            mesh: slot,
            material,
            transform: Transform::at(at),
            visible: true,
            physics: Default::default(),
        });
        let node = self.graph.nodes.len() - 1;
        self.selected = Some(node);
        self.commit_step(before);
        node
    }

    /// Adds a clean quad-based polygonal primitive at `at`; one undo step.
    pub fn add_poly_primitive(&mut self, kind: &str, size: f32, at: Vec3) -> Result<usize, String> {
        let s = size.max(1e-3);
        let pm = match kind.trim().to_ascii_lowercase().as_str() {
            "polycube" | "cube" | "box" => PolyMesh::cube(Vec3::splat(s)),
            "polyplane" | "plane" | "grid" => PolyMesh::plane([s, s], [4, 4]),
            "polycylinder" | "cylinder" => PolyMesh::cylinder(s * 0.5, s, 16),
            "polysphere" | "sphere" => PolyMesh::uv_sphere(s * 0.5, 16, 10),
            other => return Err(format!("unknown poly primitive '{other}'")),
        };
        Ok(self.add_poly_mesh_node(kind, pm, at))
    }

    /// Adds a direct clean-quad revolved Lathe mesh from a named profile preset. One undo step.
    pub fn add_poly_lathe(
        &mut self,
        preset: &str,
        size: f32,
        segments: u32,
        smooth_subdiv: u32,
        at: Vec3,
    ) -> Result<usize, String> {
        let prof =
            lathe_preset(preset, size).ok_or_else(|| format!("unknown lathe preset '{preset}'"))?;
        let pm = PolyMesh::lathe(&prof, segments, smooth_subdiv)?;
        Ok(self.add_poly_mesh_node(preset, pm, at))
    }

    /// Adds a direct clean-quad beveled 2D profile extrusion. One undo step.
    pub fn add_poly_extrude_profile(
        &mut self,
        preset: &str,
        size: f32,
        depth: f32,
        bevel: f32,
        bevel_segs: u32,
        at: Vec3,
    ) -> Result<usize, String> {
        let prof = extrude_preset(preset, size)
            .ok_or_else(|| format!("unknown extrude preset '{preset}'"))?;
        let pm = PolyMesh::extrude_2d(&prof, depth, bevel, bevel_segs)?;
        Ok(self.add_poly_mesh_node(preset, pm, at))
    }

    /// Adds a direct twist-free 3D Catmull-Rom curve sweep from a named preset. One undo step.
    pub fn add_poly_curve_sweep(
        &mut self,
        preset: &str,
        size: f32,
        radial_segs: u32,
        curve_steps: u32,
        at: Vec3,
    ) -> Result<usize, String> {
        let (pts, radius, closed) =
            curve_preset(preset, size).ok_or_else(|| format!("unknown curve preset '{preset}'"))?;
        let pm = PolyMesh::sweep_curve(&pts, radius, radial_segs, curve_steps, closed, !closed)?;
        Ok(self.add_poly_mesh_node(preset, pm, at))
    }

    /// Adds a direct twist-free 3D Catmull-Rom curve sweep along custom control points.
    #[allow(clippy::too_many_arguments)]
    pub fn add_poly_custom_curve(
        &mut self,
        name: &str,
        pts: &[Vec3],
        radius: f32,
        radial_segs: u32,
        curve_steps: u32,
        closed: bool,
        at: Vec3,
    ) -> Result<usize, String> {
        let pm = PolyMesh::sweep_curve(pts, radius, radial_segs, curve_steps, closed, !closed)?;
        Ok(self.add_poly_mesh_node(name, pm, at))
    }

    /// Toggles Edit Mode on the selected node.
    pub fn toggle_poly_edit(&mut self) -> bool {
        if self.poly.active {
            self.poly.active = false;
            self.poly.clear_selection();
            self.poly.clear_tools();
            return false;
        }
        let Some(sel) = self.selected.filter(|&i| i < self.graph.nodes.len()) else {
            self.poly.status = Some("select a mesh to enter Edit Mode".to_owned());
            return false;
        };
        if self.ensure_poly_mesh(sel).is_ok() {
            self.sculpt.active = false;
            self.poly.active = true;
            self.poly.clear_selection();
            self.poly.clear_tools();
            self.poly.status = None;
        }
        self.poly.active
    }

    /// Commits a mutated `PolyMesh` onto a fresh append-only mesh slot, preserving its
    /// non-destructive modifier stack (1 undo step).
    pub(crate) fn commit_poly_mesh(&mut self, node: usize, pm: PolyMesh) -> Result<(), String> {
        let mods = self.poly_modifiers(node).to_vec();
        self.commit_poly_mesh_with_mods(node, pm, mods)
    }

    /// Commits `pm` together with an explicit non-destructive `PolyModifier` stack (1 undo step).
    pub(crate) fn commit_poly_mesh_with_mods(
        &mut self,
        node: usize,
        pm: PolyMesh,
        mods: Vec<PolyModifier>,
    ) -> Result<(), String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?;
        let name = n.name.clone();
        let mat = n.material;
        let eval = (!mods.is_empty()).then(|| pm.apply_modifiers(&mods));
        let mesh = eval.as_ref().unwrap_or(&pm).to_mesh(&name, mat);
        let before = self.graph.edit_state();
        self.graph.meshes.push(mesh);
        let slot = self.graph.meshes.len() - 1;
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        self.poly.meshes.insert(slot, pm);
        if !mods.is_empty() {
            self.poly.modifiers.insert(slot, mods);
        }
        self.graph.nodes[node].mesh = slot;
        self.selected = Some(node);
        self.commit_step(before);
        Ok(())
    }

    /// Appends a non-destructive `PolyModifier` onto `node` (1 undo step).
    pub fn poly_add_modifier(&mut self, node: usize, m: PolyModifier) -> Result<usize, String> {
        let pm = self.ensure_poly_mesh(node)?;
        let mut mods = self.poly_modifiers(node).to_vec();
        mods.push(m);
        let len = mods.len();
        self.commit_poly_mesh_with_mods(node, pm, mods)?;
        Ok(len)
    }

    /// Removes modifier `idx` from `node`'s stack (1 undo step).
    pub fn poly_remove_modifier(&mut self, node: usize, idx: usize) -> Result<usize, String> {
        let pm = self.ensure_poly_mesh(node)?;
        let mut mods = self.poly_modifiers(node).to_vec();
        if idx >= mods.len() {
            return Err(format!("modifier index {idx} out of range"));
        }
        mods.remove(idx);
        let len = mods.len();
        self.commit_poly_mesh_with_mods(node, pm, mods)?;
        Ok(len)
    }

    /// Moves modifier `idx` up or down in `node`'s stack (1 undo step).
    pub fn poly_move_modifier(&mut self, node: usize, idx: usize, up: bool) -> Result<(), String> {
        let pm = self.ensure_poly_mesh(node)?;
        let mut mods = self.poly_modifiers(node).to_vec();
        if up && idx > 0 && idx < mods.len() {
            mods.swap(idx, idx - 1);
        } else if !up && idx + 1 < mods.len() {
            mods.swap(idx, idx + 1);
        } else {
            return Ok(());
        }
        self.commit_poly_mesh_with_mods(node, pm, mods)
    }

    /// Replaces `node`'s modifier stack (used by live UI edits; coalesces within a gesture).
    pub fn poly_set_modifiers(
        &mut self,
        node: usize,
        mods: Vec<PolyModifier>,
    ) -> Result<usize, String> {
        let pm = self.ensure_poly_mesh(node)?;
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?;
        let name = n.name.clone();
        let mat = n.material;
        let eval = (!mods.is_empty()).then(|| pm.apply_modifiers(&mods));
        let mesh = eval.as_ref().unwrap_or(&pm).to_mesh(&name, mat);
        let before = self.graph.edit_state();
        self.graph.meshes.push(mesh);
        let slot = self.graph.meshes.len() - 1;
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        self.poly.meshes.insert(slot, pm);
        let len = mods.len();
        if !mods.is_empty() {
            self.poly.modifiers.insert(slot, mods);
        }
        self.graph.nodes[node].mesh = slot;
        self.commit(before);
        Ok(len)
    }

    /// Bakes `node`'s non-destructive modifier stack permanently into its base `PolyMesh` (1 undo step).
    pub fn poly_apply_modifiers(&mut self, node: usize) -> Result<usize, String> {
        let pm = self.ensure_poly_mesh(node)?;
        let mods = self.poly_modifiers(node).to_vec();
        if mods.is_empty() {
            return Ok(pm.faces.len());
        }
        let baked = pm.apply_modifiers(&mods);
        let nf = baked.faces.len();
        self.commit_poly_mesh_with_mods(node, baked, Vec::new())?;
        self.poly.clear_selection();
        Ok(nf)
    }

    /// Resolves selected vertex indices from whichever sub-element mode is active.
    pub fn poly_selected_verts(&self, pm: &PolyMesh) -> Vec<usize> {
        let mut set = BTreeSet::new();
        match self.poly.select_mode {
            PolySelectMode::Vertex => {
                for &v in &self.poly.verts {
                    if v < pm.vertices.len() {
                        set.insert(v);
                    }
                }
            }
            PolySelectMode::Edge => {
                for &[a, b] in &self.poly.edges {
                    if (a as usize) < pm.vertices.len() {
                        set.insert(a as usize);
                    }
                    if (b as usize) < pm.vertices.len() {
                        set.insert(b as usize);
                    }
                }
            }
            PolySelectMode::Face => {
                for &fi in &self.poly.faces {
                    if let Some(f) = pm.faces.get(fi) {
                        for &v in f {
                            set.insert(v as usize);
                        }
                    }
                }
            }
        }
        set.into_iter().collect()
    }

    /// Resolves selected face indices (or faces touched by selected edges/verts).
    fn poly_target_faces(&self, pm: &PolyMesh) -> Vec<usize> {
        if !self.poly.faces.is_empty() {
            return self
                .poly
                .faces
                .iter()
                .copied()
                .filter(|&f| f < pm.faces.len())
                .collect();
        }
        let vs: BTreeSet<u32> = self
            .poly_selected_verts(pm)
            .into_iter()
            .map(|v| v as u32)
            .collect();
        if vs.is_empty() {
            return Vec::new();
        }
        pm.faces
            .iter()
            .enumerate()
            .filter(|(_, f)| f.iter().all(|v| vs.contains(v)))
            .map(|(fi, _)| fi)
            .collect()
    }

    /// Resolves selected edges (or boundary/all edges of selected faces).
    fn poly_target_edges(&self, pm: &PolyMesh) -> Vec<[u32; 2]> {
        if !self.poly.edges.is_empty() {
            return self.poly.edges.iter().copied().collect();
        }
        if !self.poly.faces.is_empty() {
            let mut set = BTreeSet::new();
            for &fi in &self.poly.faces {
                if let Some(f) = pm.faces.get(fi) {
                    for i in 0..f.len() {
                        set.insert(edge_key(f[i], f[(i + 1) % f.len()]));
                    }
                }
            }
            return set.into_iter().collect();
        }
        if !self.poly.verts.is_empty() {
            let mut out = Vec::new();
            for e in pm.edges() {
                if self.poly.verts.contains(&(e[0] as usize))
                    && self.poly.verts.contains(&(e[1] as usize))
                {
                    out.push(e);
                }
            }
            return out;
        }
        pm.edges()
    }

    pub fn poly_extrude(
        &mut self,
        node: usize,
        faces: Option<&[usize]>,
        dist: f32,
    ) -> Result<usize, String> {
        let mut pm = self.ensure_poly_mesh(node)?;
        let target: Vec<usize> = match faces {
            Some(fs) if !fs.is_empty() => fs.to_vec(),
            _ => {
                let s = self.poly_target_faces(&pm);
                if s.is_empty() {
                    return Err("select at least one face to extrude".to_owned());
                }
                s
            }
        };
        let extruded = pm.extrude_faces(&target, dist);
        let nf = pm.faces.len();
        self.commit_poly_mesh(node, pm)?;
        self.poly.faces = extruded.into_iter().collect();
        Ok(nf)
    }

    pub fn poly_inset(
        &mut self,
        node: usize,
        faces: Option<&[usize]>,
        amount: f32,
        depth: f32,
    ) -> Result<usize, String> {
        let mut pm = self.ensure_poly_mesh(node)?;
        let target: Vec<usize> = match faces {
            Some(fs) if !fs.is_empty() => fs.to_vec(),
            _ => {
                let s = self.poly_target_faces(&pm);
                if s.is_empty() {
                    return Err("select at least one face to inset".to_owned());
                }
                s
            }
        };
        let inner = pm.inset_faces(&target, amount, depth);
        let nf = pm.faces.len();
        self.commit_poly_mesh(node, pm)?;
        self.poly.faces = inner.into_iter().collect();
        Ok(nf)
    }

    pub fn poly_bevel(
        &mut self,
        node: usize,
        edges: Option<&[[u32; 2]]>,
        width: f32,
        segments: u32,
    ) -> Result<usize, String> {
        let mut pm = self.ensure_poly_mesh(node)?;
        let target: Vec<[u32; 2]> = match edges {
            Some(es) if !es.is_empty() => es.to_vec(),
            _ => self.poly_target_edges(&pm),
        };
        if target.is_empty() {
            return Err("no edges to bevel".to_owned());
        }
        pm.bevel_edges(&target, width, segments);
        let nf = pm.faces.len();
        self.commit_poly_mesh(node, pm)?;
        self.poly.clear_selection();
        Ok(nf)
    }

    pub fn poly_loop_cut(
        &mut self,
        node: usize,
        edge: Option<[u32; 2]>,
        cuts: u32,
        slide: f32,
    ) -> Result<usize, String> {
        let mut pm = self.ensure_poly_mesh(node)?;
        let seed = edge
            .or_else(|| self.poly.edges.iter().next().copied())
            .or_else(|| pm.edges().first().copied())
            .ok_or_else(|| "mesh has no edges".to_owned())?;
        let new_edges = pm.loop_cut(seed, cuts, slide);
        if new_edges.is_empty() {
            return Err("selected edge is not part of a quad loop".to_owned());
        }
        let nf = pm.faces.len();
        self.commit_poly_mesh(node, pm)?;
        self.poly.edges = new_edges.into_iter().collect();
        self.poly.select_mode = PolySelectMode::Edge;
        Ok(nf)
    }

    pub fn poly_subdivide(&mut self, node: usize, levels: u32) -> Result<usize, String> {
        let mut pm = self.ensure_poly_mesh(node)?;
        pm.subdivide_catmull_clark(levels);
        pm.smooth = true;
        let nf = pm.faces.len();
        self.commit_poly_mesh(node, pm)?;
        self.poly.clear_selection();
        Ok(nf)
    }

    pub fn poly_merge(&mut self, node: usize, threshold: f32) -> Result<usize, String> {
        let mut pm = self.ensure_poly_mesh(node)?;
        let merged = pm.merge_by_distance(threshold);
        self.commit_poly_mesh(node, pm)?;
        self.poly.clear_selection();
        Ok(merged)
    }

    pub fn poly_delete_selected(&mut self, node: usize) -> Result<usize, String> {
        let mut pm = self.ensure_poly_mesh(node)?;
        match self.poly.select_mode {
            PolySelectMode::Face => {
                let fs: Vec<usize> = self.poly.faces.iter().copied().collect();
                if fs.is_empty() {
                    return Err("no faces selected".to_owned());
                }
                pm.delete_faces(&fs);
            }
            PolySelectMode::Vertex | PolySelectMode::Edge => {
                let vs = self.poly_selected_verts(&pm);
                if vs.is_empty() {
                    return Err("no vertices selected".to_owned());
                }
                pm.delete_vertices(&vs);
            }
        }
        let nf = pm.faces.len();
        self.commit_poly_mesh(node, pm)?;
        self.poly.clear_selection();
        Ok(nf)
    }

    pub fn poly_flip_normals(&mut self, node: usize) -> Result<(), String> {
        let mut pm = self.ensure_poly_mesh(node)?;
        let fs: Vec<usize> = self.poly.faces.iter().copied().collect();
        pm.flip_normals(&fs);
        self.commit_poly_mesh(node, pm)
    }

    pub fn poly_toggle_smooth(&mut self, node: usize) -> Result<bool, String> {
        let mut pm = self.ensure_poly_mesh(node)?;
        pm.smooth = !pm.smooth;
        let smooth = pm.smooth;
        self.commit_poly_mesh(node, pm)?;
        Ok(smooth)
    }

    pub fn poly_bridge_selected(&mut self, node: usize) -> Result<usize, String> {
        let mut pm = self.ensure_poly_mesh(node)?;
        let edges: Vec<[u32; 2]> = self.poly.edges.iter().copied().collect();
        if edges.len() != 2 {
            return Err("select exactly 2 edges to bridge".to_owned());
        }
        let fi = pm.bridge_edges(edges[0], edges[1])?;
        self.commit_poly_mesh(node, pm)?;
        self.poly.faces.clear();
        self.poly.faces.insert(fi);
        Ok(fi)
    }

    pub fn poly_transform_selection(
        &mut self,
        node: usize,
        verts: Option<&[usize]>,
        delta: Vec3,
        rot: Quat,
        scale: Vec3,
    ) -> Result<usize, String> {
        let mut pm = self.ensure_poly_mesh(node)?;
        let target = match verts {
            Some(v) if !v.is_empty() => v.to_vec(),
            _ => self.poly_selected_verts(&pm),
        };
        if target.is_empty() {
            return Err("no vertices selected".to_owned());
        }
        let pivot = target
            .iter()
            .filter_map(|&i| pm.vertices.get(i).copied())
            .sum::<Vec3>()
            / target.len() as f32;
        pm.transform_vertices(&target, delta, rot, scale, pivot);
        let count = target.len();
        self.commit_poly_mesh(node, pm)?;
        Ok(count)
    }

    pub fn poly_mark_seams(
        &mut self,
        node: usize,
        edges: Option<&[[u32; 2]]>,
        marked: bool,
    ) -> Result<usize, String> {
        let mut pm = self.ensure_poly_mesh(node)?;
        let target: Vec<[u32; 2]> = match edges {
            Some(es) if !es.is_empty() => es.to_vec(),
            _ => {
                if !self.poly.edges.is_empty() {
                    self.poly.edges.iter().copied().collect()
                } else {
                    self.poly_target_edges(&pm)
                }
            }
        };
        if target.is_empty() {
            return Err("select at least one edge to mark/clear seam".to_owned());
        }
        pm.mark_seams(&target, marked);
        let total = pm.seams.len();
        self.commit_poly_mesh(node, pm)?;
        Ok(total)
    }

    pub fn poly_select_loop(
        &mut self,
        node: usize,
        seed: Option<[u32; 2]>,
        ring: bool,
    ) -> Result<usize, String> {
        let pm = self.ensure_poly_mesh(node)?;
        let edge = seed
            .or_else(|| self.poly.edges.iter().next().copied())
            .ok_or_else(|| "select a seed edge first".to_owned())?;
        let list = if ring {
            pm.edge_ring(edge)
        } else {
            pm.edge_loop(edge)
        };
        let n = list.len();
        self.poly.edges = list.into_iter().collect();
        self.poly.select_mode = PolySelectMode::Edge;
        Ok(n)
    }

    pub fn poly_knife_plane(
        &mut self,
        node: usize,
        plane_pt: Vec3,
        plane_n: Vec3,
        only_faces: Option<&[usize]>,
    ) -> Result<usize, String> {
        let mut pm = self.ensure_poly_mesh(node)?;
        let cuts = pm.knife_plane(plane_pt, plane_n, only_faces);
        if cuts > 0 {
            self.commit_poly_mesh(node, pm)?;
            self.poly.clear_selection();
        }
        Ok(cuts)
    }

    pub fn poly_select_all(&mut self, node: usize) {
        let Ok(pm) = self.ensure_poly_mesh(node) else {
            return;
        };
        match self.poly.select_mode {
            PolySelectMode::Vertex => self.poly.verts = (0..pm.vertices.len()).collect(),
            PolySelectMode::Edge => self.poly.edges = pm.edges().into_iter().collect(),
            PolySelectMode::Face => self.poly.faces = (0..pm.faces.len()).collect(),
        }
    }

    pub fn poly_select_invert(&mut self, node: usize) {
        let Ok(pm) = self.ensure_poly_mesh(node) else {
            return;
        };
        match self.poly.select_mode {
            PolySelectMode::Vertex => {
                let old = std::mem::take(&mut self.poly.verts);
                self.poly.verts = (0..pm.vertices.len())
                    .filter(|v| !old.contains(v))
                    .collect();
            }
            PolySelectMode::Edge => {
                let old = std::mem::take(&mut self.poly.edges);
                self.poly.edges = pm
                    .edges()
                    .into_iter()
                    .filter(|e| !old.contains(e))
                    .collect();
            }
            PolySelectMode::Face => {
                let old = std::mem::take(&mut self.poly.faces);
                self.poly.faces = (0..pm.faces.len()).filter(|f| !old.contains(f)).collect();
            }
        }
    }
}
