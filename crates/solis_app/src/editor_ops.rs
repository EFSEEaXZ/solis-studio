//! Blender-style object operations on the editor (Shift+D duplicate, X / Delete delete) and
//! Ctrl-drag gizmo snapping. Snap steps: Move 0.1 world units (absolute grid on the dragged
//! axis), Rotate 15 degrees (relative to the drag start), Scale 0.1 (absolute, min 0.1).

use std::collections::HashMap;

use solis_core::glam::{Quat, Vec2, Vec3};
use solis_core::graph::{Node, Transform};
use solis_core::scene::Mesh;

use crate::editor::Editor;
use crate::gizmo::{Drag, Mode};

/// Target pivot placement for [`Editor::set_origin`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OriginMode {
    GeometryCenter,
    BottomCenter,
    WorldOrigin,
}

impl OriginMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s
            .trim()
            .to_ascii_lowercase()
            .replace([' ', '-'], "_")
            .as_str()
        {
            "geometry" | "center" | "geometry_center" => Some(Self::GeometryCenter),
            "bottom" | "bottom_center" | "base" => Some(Self::BottomCenter),
            "world" | "world_origin" | "origin" => Some(Self::WorldOrigin),
            _ => None,
        }
    }
}

pub const MOVE_STEP: f32 = 0.1;
pub const ROTATE_STEP_DEG: f32 = 15.0;
pub const SCALE_STEP: f32 = 0.1;

/// Rounds `v` to the nearest multiple of `step` (`v` itself for a non-positive step).
pub fn snap_value(v: f32, step: f32) -> f32 {
    if step > 0.0 {
        (v / step).round() * step
    } else {
        v
    }
}

/// `Name.003` -> `Name`, `Name` -> `Name` (so duplicates count up like Blender).
pub fn base_name(name: &str) -> &str {
    match name.rsplit_once('.') {
        Some((base, n))
            if !base.is_empty() && n.len() == 3 && n.bytes().all(|b| b.is_ascii_digit()) =>
        {
            base
        }
        _ => name,
    }
}

/// Snaps the result `t` of the drag `d` to the Ctrl increments.
pub fn snap_transform(d: &Drag, t: Transform) -> Transform {
    let i = d.axis % 3;
    let mut out = t;
    match d.mode {
        Mode::Move => out.position[i] = snap_value(t.position[i], MOVE_STEP),
        Mode::Scale => out.scale[i] = snap_value(t.scale[i], SCALE_STEP).max(SCALE_STEP),
        Mode::Rotate => {
            let delta = t.rotation() * d.start.rotation().inverse();
            let (axis, angle) = delta.to_axis_angle();
            let world = [Vec3::X, Vec3::Y, Vec3::Z][i];
            let signed = if axis.dot(world) < 0.0 { -angle } else { angle };
            let step = ROTATE_STEP_DEG.to_radians();
            let snapped = snap_value(signed, step);
            out = d.start;
            out.set_rotation(Quat::from_axis_angle(world, snapped) * d.start.rotation());
        }
    }
    out
}

impl Editor {
    /// Shift+D: copies the selected node (same mesh, material and transform, Blender keeps
    /// the duplicate in place and starts a grab), selects it; one undo step.
    /// Sculpted nodes get a cloned sparse volume on a fresh mesh slot so sculpting one
    /// never mutates the other.
    pub fn duplicate_selected(&mut self) -> Option<usize> {
        let sel = self.selected?;
        let src = self.graph.nodes.get(sel)?.clone();
        let before = self.graph.edit_state();
        let mut node = src;
        node.name = self.unique_name(base_name(&node.name));
        node.visible = true;
        if let Some(new_slot) = self.clone_sculpt_slot(node.mesh, &node.name, node.material) {
            node.mesh = new_slot;
        }
        self.graph.nodes.push(node);
        let index = self.graph.nodes.len() - 1;
        if let Some(stack) = self.smart_tex.stacks.get(&sel).cloned() {
            self.smart_tex.stacks.insert(index, stack);
        }
        self.commit_step(before);
        self.selected = Some(index);
        Some(index)
    }

    /// X / Delete: removes the selected node and clears the selection; one undo step.
    pub fn delete_selected(&mut self) -> bool {
        let Some(sel) = self.selected.filter(|&s| s < self.graph.nodes.len()) else {
            return false;
        };
        if self.is_dragging() {
            return false;
        }
        let before = self.graph.edit_state();
        let old_len = self.graph.nodes.len();
        self.graph.nodes.remove(sel);
        let map: Vec<Option<usize>> = (0..old_len)
            .map(|i| match i.cmp(&sel) {
                std::cmp::Ordering::Less => Some(i),
                std::cmp::Ordering::Equal => None,
                std::cmp::Ordering::Greater => Some(i - 1),
            })
            .collect();
        self.remap_nodes(&map);
        self.selected = None;
        self.hot_axis = None;
        self.commit_step(before);
        true
    }

    /// Moves `node`'s local origin without shifting its world-space geometry. One undo step.
    pub fn set_origin(&mut self, node: usize, mode: OriginMode) -> Result<Vec3, String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?
            .clone();
        let src = self
            .graph
            .meshes
            .get(n.mesh)
            .ok_or_else(|| "node mesh missing".to_owned())?;
        if src.positions.is_empty() {
            return Err("mesh has no vertices".to_owned());
        }
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for &p in &src.positions {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let mid = (lo + hi) * 0.5;
        let local_shift = match mode {
            OriginMode::GeometryCenter => mid,
            OriginMode::BottomCenter => Vec3::new(mid.x, lo.y, mid.z),
            OriginMode::WorldOrigin => n.transform.matrix().inverse().transform_point3(Vec3::ZERO),
        };
        if local_shift.length_squared() < 1e-12 {
            return Ok(n.transform.position);
        }
        let mut shifted = src.clone();
        for p in &mut shifted.positions {
            *p -= local_shift;
        }
        let world_shift = n.transform.matrix().transform_vector3(local_shift);
        let before = self.graph.edit_state();
        let new_slot = self.push_mesh_slot(shifted);
        if let Some(pm) = self.poly.meshes.get(&n.mesh).cloned() {
            let mut moved = pm;
            for v in &mut moved.vertices {
                *v -= local_shift;
            }
            self.poly.meshes.insert(new_slot, moved);
        }
        self.graph.nodes[node].mesh = new_slot;
        self.graph.nodes[node].transform.position += world_shift;
        self.commit_step(before);
        Ok(self.graph.nodes[node].transform.position)
    }

    /// Merges all selected nodes (`selected` + `multi_selected`) into the active node's
    /// local space and removes the absorbed sibling nodes. One undo step.
    pub fn join_selected(&mut self) -> Result<usize, String> {
        let active = self.selected.ok_or("no active selection to join into")?;
        let targets = self.selected_nodes();
        if targets.len() < 2 {
            return Err("Shift-select at least 2 objects to join".to_owned());
        }
        let active_node = self
            .graph
            .nodes
            .get(active)
            .ok_or("active node missing")?
            .clone();
        let inv_active = active_node.transform.matrix().inverse();

        let any_uv = targets.iter().any(|&i| {
            self.graph
                .meshes
                .get(self.graph.nodes[i].mesh)
                .is_some_and(|m| m.uvs.is_some())
        });
        let any_norm = targets.iter().any(|&i| {
            self.graph
                .meshes
                .get(self.graph.nodes[i].mesh)
                .is_some_and(|m| m.normals.is_some())
        });

        let mut positions = Vec::new();
        let mut normals = any_norm.then(Vec::new);
        let mut uvs = any_uv.then(Vec::new);
        let mut indices = Vec::new();

        for &idx in &targets {
            let n = &self.graph.nodes[idx];
            let Some(m) = self.graph.meshes.get(n.mesh) else {
                continue;
            };
            let xf = if idx == active {
                solis_core::glam::Mat4::IDENTITY
            } else {
                inv_active * n.transform.matrix()
            };
            let nmat = solis_core::glam::Mat3::from_mat4(xf).inverse().transpose();
            let base = positions.len() as u32;
            for &p in &m.positions {
                positions.push(xf.transform_point3(p));
            }
            if let Some(ns) = &mut normals {
                if let Some(src_n) = &m.normals {
                    for &vn in src_n {
                        ns.push((nmat * vn).normalize_or(Vec3::Y));
                    }
                } else {
                    ns.extend(std::iter::repeat_n(Vec3::Y, m.positions.len()));
                }
            }
            if let Some(us) = &mut uvs {
                if let Some(src_u) = &m.uvs {
                    us.extend_from_slice(src_u);
                } else {
                    us.extend(std::iter::repeat_n(Vec2::ZERO, m.positions.len()));
                }
            }
            for &ix in &m.indices {
                indices.push(base + ix);
            }
        }

        let merged = Mesh {
            name: active_node.name.clone(),
            positions,
            normals,
            uvs,
            tangents: None,
            indices,
            material: active_node.material,
        };
        let before = self.graph.edit_state();
        let new_slot = self.push_mesh_slot(merged);
        self.graph.nodes[active].mesh = new_slot;

        // Compact out all joined sibling nodes except `active`.
        let old_len = self.graph.nodes.len();
        let mut map = vec![None; old_len];
        let mut kept = Vec::with_capacity(old_len);
        for (i, node) in std::mem::take(&mut self.graph.nodes)
            .into_iter()
            .enumerate()
        {
            if i == active || !targets.contains(&i) {
                map[i] = Some(kept.len());
                kept.push(node);
            }
        }
        self.graph.nodes = kept;
        self.remap_nodes(&map);
        let new_active = map[active].unwrap_or(0);
        self.selected = Some(new_active);
        self.multi_selected.clear();
        self.multi_selected.insert(new_active);
        self.commit_step(before);
        Ok(new_active)
    }

    /// Splits `node`'s mesh into connected islands (welded by position) as separate sibling nodes.
    /// Returns the list of newly created node indices. One undo step.
    pub fn separate_loose_parts(&mut self, node: usize) -> Result<Vec<usize>, String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?
            .clone();
        let mesh = self
            .graph
            .meshes
            .get(n.mesh)
            .ok_or("node mesh missing")?
            .clone();
        let n_tris = mesh.indices.len() / 3;
        if n_tris < 2 {
            return Err("mesh has fewer than 2 triangles".to_owned());
        }

        // Union-find over triangles sharing welded vertex positions.
        let mut parent: Vec<usize> = (0..n_tris).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        let mut pos_owner: HashMap<(i64, i64, i64), usize> = HashMap::new();
        for (ti, tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            for &vi in tri {
                let p = mesh.positions[vi as usize];
                let key = (
                    (p.x * 1e5).round() as i64,
                    (p.y * 1e5).round() as i64,
                    (p.z * 1e5).round() as i64,
                );
                if let Some(&prev) = pos_owner.get(&key) {
                    let ra = find(&mut parent, prev);
                    let rb = find(&mut parent, ti);
                    if ra != rb {
                        parent[rb] = ra;
                    }
                } else {
                    pos_owner.insert(key, ti);
                }
            }
        }

        let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut order = Vec::new();
        for ti in 0..n_tris {
            let r = find(&mut parent, ti);
            let g = groups.entry(r).or_insert_with(|| {
                order.push(r);
                Vec::new()
            });
            g.push(ti);
        }
        if order.len() <= 1 {
            return Err("mesh is a single connected part".to_owned());
        }

        let extract_part = |name: String, tris: &[usize]| -> Mesh {
            let mut remap: HashMap<u32, u32> = HashMap::new();
            let mut positions = Vec::new();
            let mut normals = mesh.normals.as_ref().map(|_| Vec::new());
            let mut uvs = mesh.uvs.as_ref().map(|_| Vec::new());
            let mut tangents = mesh.tangents.as_ref().map(|_| Vec::new());
            let mut indices = Vec::with_capacity(tris.len() * 3);
            for &ti in tris {
                for k in 0..3 {
                    let old_v = mesh.indices[ti * 3 + k];
                    let new_v = *remap.entry(old_v).or_insert_with(|| {
                        let id = positions.len() as u32;
                        positions.push(mesh.positions[old_v as usize]);
                        if let (Some(dst), Some(src)) = (&mut normals, &mesh.normals) {
                            dst.push(src[old_v as usize]);
                        }
                        if let (Some(dst), Some(src)) = (&mut uvs, &mesh.uvs) {
                            dst.push(src[old_v as usize]);
                        }
                        if let (Some(dst), Some(src)) = (&mut tangents, &mesh.tangents) {
                            dst.push(src[old_v as usize]);
                        }
                        id
                    });
                    indices.push(new_v);
                }
            }
            Mesh {
                name,
                positions,
                normals,
                uvs,
                tangents,
                indices,
                material: mesh.material,
            }
        };

        let before = self.graph.edit_state();
        let base = base_name(&n.name).to_owned();
        let mut created = Vec::with_capacity(order.len() - 1);
        for (k, root) in order.into_iter().enumerate() {
            let tris = &groups[&root];
            if k == 0 {
                let m = extract_part(n.name.clone(), tris);
                let slot = self.push_mesh_slot(m);
                self.graph.nodes[node].mesh = slot;
            } else {
                let name = self.unique_name(&base);
                let m = extract_part(name.clone(), tris);
                let slot = self.push_mesh_slot(m);
                let idx = self.graph.nodes.len();
                self.graph.nodes.push(Node {
                    name,
                    mesh: slot,
                    material: n.material,
                    transform: n.transform,
                    visible: true,
                    physics: Default::default(),
                });
                created.push(idx);
            }
        }
        self.commit_step(before);
        Ok(created)
    }
}

#[cfg(test)]
#[path = "editor_ops_tests.rs"]
mod tests;
