//! Sculpt mode of the editor: sculpt sessions (solis_sculpt) attached to mesh slots, the
//! brush settings of the panel, strokes in world space mapped into the node's local frame,
//! and the mesh-slot refresh before each GPU sync. Converting an object appends a new mesh
//! slot (one undo step, like a boolean); strokes edit that slot in place and keep their own
//! per-stroke undo history inside the session.

use std::collections::BTreeMap;

use solis_core::glam::{Mat4, Vec3};
use solis_core::graph::Transform;
use solis_sculpt::{Brush, BrushKind, Sculpt, Volume};

use super::Editor;

/// Voxels across the largest extent when no voxel size is given.
const AUTO_VOXELS: f32 = 128.0;

/// Timings of the last sculpt update (ms) shown in the panel and returned by MCP tools.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SculptTimes {
    pub dabs: u64,
    pub brush_ms: f64,
    pub last_dab_ms: f64,
    pub remesh_ms: f64,
    pub chunks: usize,
    pub assemble_ms: f64,
    pub triangles: usize,
}

pub struct SculptState {
    /// Sculpt mode (Tab) on the selected sculptable node.
    pub active: bool,
    /// Brush settings; `radius` is in world units.
    pub brush: Brush,
    /// Voxel size (local units) for Convert / Remesh.
    pub voxel: f32,
    /// Brush cursor on the surface: world position and normal.
    pub cursor: Option<(Vec3, Vec3)>,
    pub times: SculptTimes,
    pub error: Option<String>,
    /// `--sculpt`: enter sculpt mode on the first scripted pick.
    pub start_active: bool,
    sessions: BTreeMap<usize, Sculpt>,
    stroke_node: Option<usize>,
}

impl Default for SculptState {
    fn default() -> Self {
        Self {
            active: false,
            brush: Brush {
                radius: 0.02,
                ..Brush::default()
            },
            voxel: 0.002,
            cursor: None,
            times: SculptTimes::default(),
            error: None,
            start_active: false,
            sessions: BTreeMap::new(),
            stroke_node: None,
        }
    }
}

impl SculptState {
    pub(super) fn remap_stroke_node(&mut self, map: &[Option<usize>]) {
        self.stroke_node = self.stroke_node.and_then(|i| map.get(i).copied().flatten());
    }
}

fn uniform_scale(t: &Transform) -> f32 {
    let s = t.clamped_scale();
    (s.x + s.y + s.z) / 3.0
}

impl Editor {
    pub fn sculpt_session(&self, node: usize) -> Option<&Sculpt> {
        let slot = self.graph.nodes.get(node)?.mesh;
        self.sculpt.sessions.get(&slot)
    }

    pub fn is_sculptable(&self, node: usize) -> bool {
        self.sculpt_session(node).is_some()
    }

    /// Selected node when it can be sculpted now.
    pub fn sculpt_target(&self) -> Option<usize> {
        self.selected.filter(|&n| self.is_sculptable(n))
    }

    /// Clones a sculpt session into a fresh mesh slot (used by `duplicate_selected` so
    /// sculpting a copy never edits the original volume).
    pub(crate) fn clone_sculpt_slot(
        &mut self,
        src_slot: usize,
        name: &str,
        material: u32,
    ) -> Option<usize> {
        let vol = self.sculpt.sessions.get(&src_slot)?.vol.clone();
        let mut s = Sculpt::new(vol);
        let mesh = s.mesh(name, material);
        self.graph.meshes.push(mesh);
        let slot = self.graph.meshes.len() - 1;
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        self.sculpt.sessions.insert(slot, s);
        Some(slot)
    }

    /// Volume of every mesh slot that is a sculpt (aligned with `graph.meshes`).
    pub fn sculpt_volumes(&self) -> Vec<Option<Volume>> {
        (0..self.graph.meshes.len())
            .map(|i| self.sculpt.sessions.get(&i).map(|s| s.vol.clone()))
            .collect()
    }

    /// Re-attaches loaded volumes (project open); the saved meshes stay as they are.
    pub fn set_sculpt_volumes(&mut self, vols: Vec<Option<Volume>>) {
        self.sculpt.sessions.clear();
        for (i, v) in vols.into_iter().enumerate() {
            if let Some(v) = v.filter(|_| i < self.graph.meshes.len()) {
                let mut s = Sculpt::new(v);
                s.remesh();
                self.sculpt.sessions.insert(i, s);
            }
        }
    }

    /// Puts a session on a new mesh slot of `node`, placing the node at `origin` (the
    /// session's local origin, also the symmetry centre). No undo step (scene setup).
    pub fn attach_sculpt(&mut self, node: usize, mut s: Sculpt, origin: Vec3) -> Option<()> {
        let n = self.graph.nodes.get(node)?;
        let mesh = s.mesh(&n.name, n.material);
        self.graph.meshes.push(mesh);
        let slot = self.graph.meshes.len() - 1;
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        self.sculpt.sessions.insert(slot, s);
        let n = self.graph.nodes.get_mut(node)?;
        n.mesh = slot;
        n.transform.position = origin;
        self.geometry_dirty = true;
        self.pick = None;
        Some(())
    }

    /// Converts a primitive / boolean (exact CSG) or any closed mesh into a sculpt volume
    /// on a new mesh slot; one undo step.
    pub fn convert_to_sculpt(&mut self, node: usize, voxel: Option<f32>) -> Result<(), String> {
        let n = self.graph.nodes.get(node).ok_or("no such node")?;
        let (name, material, slot) = (n.name.clone(), n.material, n.mesh);
        let mesh = self.graph.meshes.get(slot).ok_or("node has no mesh")?;
        let ext = mesh
            .positions
            .iter()
            .fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
        let size = (ext.1 - ext.0).max_element();
        if !size.is_finite() || size <= 0.0 {
            return Err(format!("{name}: empty mesh"));
        }
        let voxel = voxel
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(size / AUTO_VOXELS)
            .max(size / 1200.0);
        let vol = match self.node_csg(node) {
            Some(csg) => Volume::from_csg(csg, voxel)?,
            None => Volume::from_mesh(&mesh.positions, &mesh.indices, voxel)?,
        };
        let mut s = Sculpt::new(vol);
        let mesh = s.mesh(&name, material);
        if mesh.indices.is_empty() {
            return Err(format!("{name}: no surface at voxel size {voxel}"));
        }
        let before = self.graph.edit_state();
        self.graph.meshes.push(mesh);
        let slot = self.graph.meshes.len() - 1;
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        self.sculpt.sessions.insert(slot, s);
        if let Some(n) = self.graph.nodes.get_mut(node) {
            n.mesh = slot;
        }
        self.selected = Some(node);
        self.sculpt.voxel = voxel;
        self.commit_step(before);
        Ok(())
    }

    fn node_frame(&self, node: usize) -> Option<(Mat4, Mat4, f32)> {
        let t = self.graph.nodes.get(node)?.transform;
        let m = t.matrix();
        Some((m, m.inverse(), uniform_scale(&t)))
    }

    /// Surface hit of a world ray on a sculpt node: world position and normal.
    pub fn sculpt_raycast(&self, node: usize, ro: Vec3, rd: Vec3) -> Option<(Vec3, Vec3)> {
        let s = self.sculpt_session(node)?;
        let (m, inv, _) = self.node_frame(node)?;
        let lo = inv.transform_point3(ro);
        let ld = inv.transform_vector3(rd).try_normalize()?;
        let (t, n) = s.raycast(lo, ld, 1e4)?;
        let hit = m.transform_point3(lo + ld * t);
        let nw = inv.transpose().transform_vector3(n).try_normalize()?;
        Some((hit, nw))
    }

    /// Brush in the node's local units with the modifier overrides applied.
    fn local_brush(&self, node: usize, invert: bool, smooth: bool) -> Option<Brush> {
        let (_, _, s) = self.node_frame(node)?;
        let mut b = self.sculpt.brush;
        b.radius = (b.radius / s).max(1e-5);
        b.invert ^= invert;
        if smooth {
            b.kind = BrushKind::Smooth;
        }
        Some(b)
    }

    /// Starts a stroke on `node` (Ctrl inverts, Shift smooths, as in Blender).
    pub fn sculpt_begin(&mut self, node: usize, invert: bool, smooth: bool) -> bool {
        let Some(b) = self.local_brush(node, invert, smooth) else {
            return false;
        };
        let Some(slot) = self.graph.nodes.get(node).map(|n| n.mesh) else {
            return false;
        };
        let Some(s) = self.sculpt.sessions.get_mut(&slot) else {
            return false;
        };
        s.begin_stroke(b);
        self.sculpt.stroke_node = Some(node);
        true
    }

    /// Moves the active stroke to a world-space surface point.
    pub fn sculpt_to(&mut self, p: Vec3, n: Vec3) -> u32 {
        let Some(node) = self.sculpt.stroke_node else {
            return 0;
        };
        let Some((_, inv, _)) = self.node_frame(node) else {
            return 0;
        };
        let (lp, ln) = (inv.transform_point3(p), inv.transform_vector3(n));
        let slot = self.graph.nodes.get(node).map_or(usize::MAX, |n| n.mesh);
        self.sculpt
            .sessions
            .get_mut(&slot)
            .map_or(0, |s| s.stroke_to(lp, Some(ln)))
    }

    /// Ends the stroke (one sculpt undo step).
    pub fn sculpt_end(&mut self) -> bool {
        let Some(node) = self.sculpt.stroke_node.take() else {
            return false;
        };
        let slot = self.graph.nodes.get(node).map_or(usize::MAX, |n| n.mesh);
        self.sculpt
            .sessions
            .get_mut(&slot)
            .is_some_and(Sculpt::end_stroke)
    }

    pub fn is_sculpting(&self) -> bool {
        self.sculpt.stroke_node.is_some()
    }

    /// Scripted stroke through world points with `brush` (radius in world units).
    pub fn sculpt_stroke(
        &mut self,
        node: usize,
        brush: Brush,
        pts: &[Vec3],
    ) -> Result<u32, String> {
        let (_, inv, s) = self.node_frame(node).ok_or("no such node")?;
        let slot = self.graph.nodes.get(node).map_or(usize::MAX, |n| n.mesh);
        let sess = self
            .sculpt
            .sessions
            .get_mut(&slot)
            .ok_or("node is not a sculpt (use sculpt_convert first)")?;
        let b = Brush {
            radius: (brush.radius / s).max(1e-5),
            ..brush
        };
        let local: Vec<Vec3> = pts.iter().map(|p| inv.transform_point3(*p)).collect();
        Ok(sess.stroke(b, &local))
    }

    /// Resamples a sculpt at a new voxel size (clears its stroke history).
    pub fn sculpt_remesh(&mut self, node: usize, voxel: f32) -> Result<(), String> {
        let slot = self.graph.nodes.get(node).map_or(usize::MAX, |n| n.mesh);
        let s = self
            .sculpt
            .sessions
            .get_mut(&slot)
            .ok_or("node is not a sculpt")?;
        s.resample(voxel)?;
        self.sculpt.voxel = voxel;
        self.sculpt_flush();
        Ok(())
    }

    /// Sculpt undo / redo for the selected node; `None` when it has nothing to undo.
    pub fn sculpt_history(&mut self, redo: bool) -> Option<bool> {
        let slot = self.graph.nodes.get(self.selected?)?.mesh;
        let s = self.sculpt.sessions.get_mut(&slot)?;
        let ok = if redo { s.redo() } else { s.undo() };
        ok.then(|| {
            self.sculpt_flush();
            true
        })
    }

    /// Re-meshes edited sculpts into their mesh slots (call before the GPU sync).
    pub fn sculpt_flush(&mut self) -> bool {
        let mut any = false;
        for (&slot, s) in &mut self.sculpt.sessions {
            if !s.needs_remesh() {
                continue;
            }
            let Some(old) = self.graph.meshes.get_mut(slot) else {
                continue;
            };
            let t = &mut self.sculpt.times;
            t.brush_ms = s.stats.brush_ms;
            t.last_dab_ms = s.stats.last_dab_ms;
            t.dabs = s.stats.dabs;
            *old = s.mesh(&old.name, old.material);
            t.remesh_ms = s.stats.remesh_ms;
            t.chunks = s.stats.chunks_remeshed;
            t.assemble_ms = s.stats.assemble_ms;
            t.triangles = s.stats.triangles;
            any = true;
        }
        if any {
            self.geometry_dirty = true;
            self.pick = None;
        }
        any
    }

    /// Tab: toggles sculpt mode on the selected node (needs a sculpt, see Convert).
    pub fn toggle_sculpt_mode(&mut self) -> bool {
        if self.sculpt.active {
            self.sculpt_end();
            self.sculpt.active = false;
            self.sculpt.cursor = None;
            return true;
        }
        if self.sculpt_target().is_some() {
            self.sculpt.active = true;
            self.sculpt.error = None;
        } else {
            self.sculpt.error = Some("select a sculpt object or use Convert to sculpt".into());
        }
        self.sculpt.active
    }
}
