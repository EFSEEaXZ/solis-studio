//! Hair in the editor: a groom (solis_hair) grown on an emitter node's mesh and shown as a
//! tube mesh on its own node, which shares the emitter's transform so groom space is the
//! emitter's local space. Growing appends a mesh slot (one undo step, like a boolean);
//! styling edits the groom of that slot in place and keeps a per-groom stroke history.

use std::collections::BTreeMap;
use std::time::Instant;

use solis_core::glam::Vec3;
use solis_core::graph::{Node, Transform};
use solis_core::material::HairShading;
use solis_core::scene::{Material, MaterialKind, Mesh};
use solis_hair::{BrushOp, GenParams, Groom, Preset, StyleKind, Surface, TubeOpts};

use super::Editor;
use crate::hair_build::{groom_mesh, resolve_params};

/// Styling steps kept per groom.
const HISTORY: usize = 32;

/// A groom and the node whose mesh it is rooted on.
pub struct HairSystem {
    pub emitter: usize,
    pub groom: Groom,
    undo: Vec<Groom>,
    redo: Vec<Groom>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HairStats {
    pub guides: usize,
    pub strands: usize,
    pub triangles: usize,
    pub grow_ms: f64,
    pub tessellate_ms: f64,
}

pub struct HairState {
    /// Generator settings of the panel (lengths in the emitter's local units).
    pub params: GenParams,
    /// Derive the scalp mask from the emitter's shape instead of `params.mask`.
    pub auto_mask: bool,
    pub shading: HairShading,
    pub tube: TubeOpts,
    /// Panel brush: kind, radius (world units), strength, X symmetry.
    pub brush: BrushOp,
    /// World height for Trim below.
    pub trim_y: f32,
    pub stats: HairStats,
    pub error: Option<String>,
    systems: BTreeMap<usize, HairSystem>,
}

impl Default for HairState {
    fn default() -> Self {
        Self {
            params: GenParams {
                guides: 600,
                children: 16,
                root_radius: 3.5e-4,
                tip_radius: 8e-5,
                preset: Preset::Bangs,
                ..GenParams::default()
            },
            auto_mask: true,
            shading: HairShading::default(),
            tube: TubeOpts::default(),
            brush: BrushOp {
                kind: StyleKind::Comb,
                center: Vec3::ZERO,
                radius: 0.04,
                strength: 0.5,
                drag: Vec3::ZERO,
                symmetry_x: true,
            },
            trim_y: 0.8,
            stats: HairStats::default(),
            error: None,
            systems: BTreeMap::new(),
        }
    }
}

impl HairState {
    pub(super) fn remap_emitters(&mut self, map: &[Option<usize>]) {
        for sys in self.systems.values_mut() {
            sys.emitter = map
                .get(sys.emitter)
                .copied()
                .flatten()
                .unwrap_or(usize::MAX);
        }
    }

    pub(crate) fn export_grooms(&self) -> BTreeMap<usize, (usize, Groom)> {
        self.systems
            .iter()
            .map(|(&slot, sys)| (slot, (sys.emitter, sys.groom.clone())))
            .collect()
    }

    pub(crate) fn import_grooms(&mut self, grooms: BTreeMap<usize, (usize, Groom)>) {
        self.systems.clear();
        for (slot, (emitter, groom)) in grooms {
            self.systems.insert(
                slot,
                HairSystem {
                    emitter,
                    groom,
                    undo: Vec::new(),
                    redo: Vec::new(),
                },
            );
        }
    }
}

fn uniform_scale(t: &Transform) -> f32 {
    let s = t.clamped_scale();
    (s.x + s.y + s.z) / 3.0
}

impl Editor {
    /// Groom shown by `node`, if it is a hair node.
    pub fn hair_system(&self, node: usize) -> Option<&HairSystem> {
        let slot = self.graph.nodes.get(node)?.mesh;
        self.hair.systems.get(&slot)
    }

    /// Visible hair node grown on `emitter`.
    pub fn hair_node_for(&self, emitter: usize) -> Option<usize> {
        (0..self.graph.nodes.len()).find(|&i| {
            let n = &self.graph.nodes[i];
            n.visible
                && i != emitter
                && self
                    .hair
                    .systems
                    .get(&n.mesh)
                    .is_some_and(|s| s.emitter == emitter)
        })
    }

    /// `node` itself when it is a hair node, else the hair grown on it.
    pub fn resolve_hair(&self, node: usize) -> Option<usize> {
        if self.hair_system(node).is_some() {
            Some(node)
        } else {
            self.hair_node_for(node)
        }
    }

    fn emitter_mesh(&self, emitter: usize) -> Result<&Mesh, String> {
        let n = self.graph.nodes.get(emitter).ok_or("no such node")?;
        let mesh = self.graph.meshes.get(n.mesh).ok_or("node has no mesh")?;
        if mesh.indices.len() < 3 {
            return Err(format!("{}: empty mesh", n.name));
        }
        Ok(mesh)
    }

    /// Grows a groom on `emitter` with `params` (mask taken as given) and shows it on the
    /// emitter's hair node, creating the node and a hair material the first time. One undo
    /// step; returns the hair node.
    pub fn hair_generate(&mut self, emitter: usize, params: &GenParams) -> Result<usize, String> {
        if self.hair_system(emitter).is_some() {
            return Err("hair cannot grow on a hair node; select its emitter".into());
        }
        let t0 = Instant::now();
        let mesh = self.emitter_mesh(emitter)?;
        let surf = Surface::new(&mesh.positions, mesh.normals.as_deref(), &mesh.indices);
        let params = resolve_params(&surf, params);
        let groom = solis_hair::generate(&surf, &params);
        if groom.guides.is_empty() {
            return Err("no roots inside the scalp mask".into());
        }
        let grow_ms = t0.elapsed().as_secs_f64() * 1e3;
        let existing = self.hair_node_for(emitter);
        let material = match existing {
            Some(h) => self.graph.nodes[h].material,
            None => self.graph.materials.len() as u32,
        };
        let name = match existing {
            Some(h) => self.graph.nodes[h].name.clone(),
            None => self.unique_name("Hair"),
        };
        let t1 = Instant::now();
        let (tube, strands) = groom_mesh(&surf, &groom, self.hair.tube, &name, material);
        let stats = HairStats {
            guides: groom.guides.len(),
            strands,
            triangles: tube.indices.len() / 3,
            grow_ms,
            tessellate_ms: t1.elapsed().as_secs_f64() * 1e3,
        };
        let transform = self.graph.nodes[emitter].transform;
        let before = self.graph.edit_state();
        self.graph.meshes.push(tube);
        let slot = self.graph.meshes.len() - 1;
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        let node = match existing {
            Some(h) => {
                let n = &mut self.graph.nodes[h];
                n.mesh = slot;
                n.transform = transform;
                h
            }
            None => {
                let mat_name = self.unique_material_name("Hair");
                let mut m = Material::hair(&mat_name, self.hair.shading);
                m.refresh_hair_albedo();
                self.graph.materials.push(m);
                self.graph.nodes.push(Node {
                    name,
                    mesh: slot,
                    material,
                    transform,
                    visible: true,
                    physics: Default::default(),
                });
                self.graph.nodes.len() - 1
            }
        };
        self.hair.systems.insert(
            slot,
            HairSystem {
                emitter,
                groom,
                undo: Vec::new(),
                redo: Vec::new(),
            },
        );
        self.hair.stats = stats;
        self.hair.error = None;
        self.selected = Some(node);
        self.commit_step(before);
        Ok(node)
    }

    /// Puts an existing groom on `hair` (scene setup, no undo step): the node gets a new
    /// mesh slot tessellated in `emitter`'s local space and the emitter's transform.
    pub fn attach_groom(
        &mut self,
        hair: usize,
        emitter: usize,
        groom: Groom,
    ) -> Result<(), String> {
        let n = self.graph.nodes.get(hair).ok_or("no such node")?;
        let (name, material) = (n.name.clone(), n.material);
        let mesh = self.emitter_mesh(emitter)?;
        let surf = Surface::new(&mesh.positions, mesh.normals.as_deref(), &mesh.indices);
        let (tube, strands) = groom_mesh(&surf, &groom, self.hair.tube, &name, material);
        self.hair.stats = HairStats {
            guides: groom.guides.len(),
            strands,
            triangles: tube.indices.len() / 3,
            ..HairStats::default()
        };
        self.hair.params = groom.params;
        self.hair.auto_mask = false;
        if let Some(m) = self.graph.materials.get(material as usize) {
            self.hair.shading = m.hair;
        }
        let transform = self.graph.nodes[emitter].transform;
        self.graph.meshes.push(tube);
        let slot = self.graph.meshes.len() - 1;
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        let n = &mut self.graph.nodes[hair];
        n.mesh = slot;
        n.transform = transform;
        self.hair.systems.insert(
            slot,
            HairSystem {
                emitter,
                groom,
                undo: Vec::new(),
                redo: Vec::new(),
            },
        );
        self.geometry_dirty = true;
        self.pick = None;
        Ok(())
    }

    /// Re-tessellates the groom of `hair` into its mesh slot.
    fn hair_rebuild(&mut self, hair: usize) -> Result<(), String> {
        let t0 = Instant::now();
        let slot = self.graph.nodes.get(hair).ok_or("no such node")?.mesh;
        let sys = self.hair.systems.get(&slot).ok_or("not a hair node")?;
        let mesh = self.emitter_mesh(sys.emitter)?;
        let surf = Surface::new(&mesh.positions, mesh.normals.as_deref(), &mesh.indices);
        let old = &self.graph.meshes[slot];
        let (tube, strands) =
            groom_mesh(&surf, &sys.groom, self.hair.tube, &old.name, old.material);
        self.hair.stats = HairStats {
            guides: sys.groom.guides.len(),
            strands,
            triangles: tube.indices.len() / 3,
            grow_ms: 0.0,
            tessellate_ms: t0.elapsed().as_secs_f64() * 1e3,
        };
        self.graph.meshes[slot] = tube;
        self.geometry_dirty = true;
        self.pick = None;
        Ok(())
    }

    /// Runs `edit` on the groom of `hair` (groom space); keeps the previous groom for
    /// [`Editor::hair_undo`] when anything changed. Returns the edit's change count.
    fn hair_edit(
        &mut self,
        hair: usize,
        edit: impl FnOnce(&mut Groom) -> usize,
    ) -> Result<usize, String> {
        let slot = self.graph.nodes.get(hair).ok_or("no such node")?.mesh;
        let sys = self.hair.systems.get_mut(&slot).ok_or("not a hair node")?;
        let mut groom = sys.groom.clone();
        let changed = edit(&mut groom);
        if changed == 0 {
            return Ok(0);
        }
        let old = std::mem::replace(&mut sys.groom, groom);
        sys.undo.push(old);
        sys.redo.clear();
        if sys.undo.len() > HISTORY {
            sys.undo.remove(0);
        }
        self.hair_rebuild(hair)?;
        Ok(changed)
    }

    /// One brush stroke through world-space `pts` (radius and drag in world units).
    pub fn hair_stroke(&mut self, hair: usize, op: BrushOp, pts: &[Vec3]) -> Result<usize, String> {
        let t = self.graph.nodes.get(hair).ok_or("no such node")?.transform;
        let inv = t.matrix().inverse();
        let s = uniform_scale(&t).max(1e-6);
        let local: Vec<Vec3> = pts.iter().map(|p| inv.transform_point3(*p)).collect();
        let op = BrushOp {
            center: local.first().copied().unwrap_or(Vec3::ZERO),
            radius: op.radius / s,
            drag: inv.transform_vector3(op.drag),
            ..op
        };
        self.hair_edit(hair, |g| solis_hair::style::stroke(g, &op, &local))
    }

    /// Whole-groom brush centred on the head proxy (panel buttons); `drag` is in head radii.
    pub fn hair_brush_all(
        &mut self,
        hair: usize,
        kind: StyleKind,
        strength: f32,
        drag: Vec3,
    ) -> Result<usize, String> {
        let (c, r) = self
            .hair_system(hair)
            .ok_or("not a hair node")?
            .groom
            .collider;
        let r = r.max(1e-4);
        let op = BrushOp {
            kind,
            center: c,
            radius: 6.0 * r,
            strength,
            drag: drag * r,
            symmetry_x: false,
        };
        self.hair_edit(hair, |g| solis_hair::style::apply(g, &op))
    }

    /// Scales every strand length by `factor`.
    pub fn hair_scale_length(&mut self, hair: usize, factor: f32) -> Result<usize, String> {
        self.hair_edit(hair, |g| {
            solis_hair::style::scale_length(g, factor);
            g.guides.len()
        })
    }

    /// Trims every strand below the world-space height `y`.
    pub fn hair_cut_below(&mut self, hair: usize, y: f32) -> Result<usize, String> {
        let t = self.graph.nodes.get(hair).ok_or("no such node")?.transform;
        let inv = t.matrix().inverse();
        let p = inv.transform_point3(Vec3::new(t.position.x, y, t.position.z));
        let n = inv.transform_vector3(Vec3::NEG_Y).normalize_or(Vec3::NEG_Y);
        self.hair_edit(hair, |g| solis_hair::style::cut_plane(g, p, n))
    }

    /// Reverts the last styling step of `hair`.
    pub fn hair_undo(&mut self, hair: usize) -> Result<bool, String> {
        let slot = self.graph.nodes.get(hair).ok_or("no such node")?.mesh;
        let sys = self.hair.systems.get_mut(&slot).ok_or("not a hair node")?;
        let Some(prev) = sys.undo.pop() else {
            return Ok(false);
        };
        let cur = std::mem::replace(&mut sys.groom, prev);
        sys.redo.push(cur);
        self.hair_rebuild(hair)?;
        Ok(true)
    }

    /// Re-applies the last undone styling step of `hair`.
    pub fn hair_redo(&mut self, hair: usize) -> Result<bool, String> {
        let slot = self.graph.nodes.get(hair).ok_or("no such node")?.mesh;
        let sys = self.hair.systems.get_mut(&slot).ok_or("not a hair node")?;
        let Some(next) = sys.redo.pop() else {
            return Ok(false);
        };
        let cur = std::mem::replace(&mut sys.groom, next);
        sys.undo.push(cur);
        self.hair_rebuild(hair)?;
        Ok(true)
    }

    /// Groom undo / redo for the selected hair node; `None` when it has no groom history.
    pub fn hair_history(&mut self, redo: bool) -> Option<bool> {
        let sel = self.selected?;
        let slot = self.graph.nodes.get(sel)?.mesh;
        let sys = self.hair.systems.get(&slot)?;
        let has = if redo {
            !sys.redo.is_empty()
        } else {
            !sys.undo.is_empty()
        };
        if !has {
            return None;
        }
        let ok = if redo {
            self.hair_redo(sel)
        } else {
            self.hair_undo(sel)
        };
        Some(ok.unwrap_or(false))
    }

    pub fn hair_undo_len(&self, hair: usize) -> usize {
        self.hair_system(hair).map_or(0, |s| s.undo.len())
    }

    /// Applies `sh` to `hair`'s material without recording a separate undo step.
    pub(crate) fn hair_apply_shading(
        &mut self,
        hair: usize,
        sh: HairShading,
    ) -> Result<(), String> {
        let mi = self.graph.nodes.get(hair).ok_or("no such node")?.material as usize;
        if mi >= self.graph.materials.len() {
            return Err("node has no material".into());
        }
        let m = &mut self.graph.materials[mi];
        m.kind = MaterialKind::Hair;
        m.hair = sh;
        m.roughness = sh.roughness;
        m.refresh_hair_albedo();
        self.hair.shading = sh;
        self.materials_dirty = true;
        Ok(())
    }

    /// Sets the fibre shading of `hair`'s material (turning it into a hair material). One
    /// undo step.
    pub fn hair_set_shading(&mut self, hair: usize, sh: HairShading) -> Result<(), String> {
        let before = self.graph.edit_state();
        self.hair_apply_shading(hair, sh)?;
        self.commit_step(before);
        Ok(())
    }
}
