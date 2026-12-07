//! Cloth and soft bodies in the live simulation (XPBD, `solis_phys::xpbd`).
//!
//! At Play every visible node with body type Cloth / Soft gets a world-space copy of its
//! mesh (appended once per node and reused on replays, since meshes are append-only); the
//! node points at that copy with an identity transform until Reset restores it. Vertices
//! are welded into particles; every frame the particles are written back into the copy
//! with recomputed smooth normals. Static rigid bodies become fixed colliders (convex
//! "auto" bodies collide with their exact triangle mesh); dynamic rigid bodies are
//! re-read from the rigid world every step (one-way coupling).

use std::collections::BTreeMap;
use std::sync::Arc;

use solis_core::glam::Vec3;
use solis_core::graph::{SceneGraph, Transform};
use solis_core::physics_props::{BodyKind, ColliderKind, PhysicsProps, PinPreset};
use solis_gpu::DeformVertex;
use solis_phys::xpbd::{weld, Collider, DeformParams, Deformable, StaticMesh, Wind, XpbdWorld};
use solis_phys::{Body, BodyHandle, Collider as RigidCollider, World};

/// Cloth / soft body mass per m^2 of surface when the node mass is 0.
pub const AREA_DENSITY: f32 = 0.3;

struct DeformBinding {
    node: usize,
    name: String,
    /// Deforming mesh copy in `SceneGraph::meshes`.
    mesh: usize,
    /// Mesh vertex -> particle.
    map: Vec<u32>,
    body: usize,
}

/// A rigid body of the 3A world that deformables collide with.
pub struct RigidRef {
    pub handle: BodyHandle,
    pub node: usize,
    pub dynamic: bool,
}

#[derive(Default)]
pub struct DeformSim {
    pub world: XpbdWorld,
    bindings: Vec<DeformBinding>,
    fixed: Vec<(Collider, f32)>,
    moving: Vec<BodyHandle>,
    /// (node name, source mesh) -> deforming copy, so replays append no meshes.
    cache: BTreeMap<(String, usize), usize>,
}

fn rigid_collider(b: &Body) -> Option<Collider> {
    Some(match &b.collider {
        RigidCollider::Sphere { radius } => Collider::Sphere {
            centre: b.pos,
            radius: *radius,
        },
        RigidCollider::Box { half_extents } => Collider::Box {
            centre: b.pos,
            rot: b.rot,
            half: *half_extents,
        },
        RigidCollider::Plane { normal, offset } => {
            let n = (b.rot * *normal).normalize_or(Vec3::Y);
            Collider::Plane {
                normal: n,
                offset: offset + n.dot(b.pos),
            }
        }
        RigidCollider::Convex(h) => Collider::Convex {
            pos: b.pos,
            rot: b.rot,
            hull: Arc::clone(h),
        },
    })
}

/// Pinned mesh vertices for a preset, from the local mesh bounds.
pub fn pinned_vertices(local: &[Vec3], preset: PinPreset) -> Vec<bool> {
    if preset == PinPreset::None || local.is_empty() {
        return vec![false; local.len()];
    }
    let (lo, hi) = local
        .iter()
        .fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
    let ext = hi - lo;
    let eps = 1e-4 + 1e-3 * ext.max_element();
    let vertical = ext.y > ext.z;
    local
        .iter()
        .map(|p| {
            let top = if vertical {
                p.y >= hi.y - eps
            } else {
                p.z <= lo.z + eps
            };
            let bottom = if vertical {
                p.y <= lo.y + eps
            } else {
                p.z >= hi.z - eps
            };
            let side = p.x <= lo.x + eps || p.x >= hi.x - eps;
            match preset {
                PinPreset::None => false,
                PinPreset::Corners => side && (top || bottom),
                PinPreset::TopCorners => side && top,
                PinPreset::TopEdge => top,
            }
        })
        .collect()
}

fn params(p: &PhysicsProps, area: f32) -> DeformParams {
    let d = &p.deform;
    DeformParams {
        mass: if p.mass > 0.0 {
            p.mass
        } else {
            (area * AREA_DENSITY).max(1e-3)
        },
        stretch_compliance: d.stretch_compliance.max(0.0),
        compression_compliance: d.compression_compliance.max(0.0),
        bend_compliance: d.bend_compliance.max(0.0),
        damping: d.damping.max(0.0),
        thickness: d.thickness.max(1e-4),
        friction: p.friction.max(0.0),
        pressure: d.pressure.max(0.0),
        volume_compliance: d.volume_compliance.max(0.0),
        ..DeformParams::default()
    }
}

impl DeformSim {
    pub fn is_empty(&self) -> bool {
        self.bindings.is_empty()
    }

    pub fn particles(&self) -> usize {
        self.world.particle_count()
    }

    /// Forgets the running simulation (keeps the mesh cache).
    pub fn clear(&mut self) {
        self.world = XpbdWorld::default();
        self.bindings.clear();
        self.fixed.clear();
        self.moving.clear();
    }

    /// Node names of the deforming nodes (stale check).
    pub fn nodes(&self) -> impl Iterator<Item = (usize, &str)> {
        self.bindings.iter().map(|b| (b.node, b.name.as_str()))
    }

    pub fn start(
        &mut self,
        g: &mut SceneGraph,
        rigid: &World,
        refs: &[RigidRef],
        (gravity, wind, substeps): (Vec3, Wind, u32),
    ) {
        self.clear();
        self.world.gravity = gravity;
        self.world.wind = wind;
        self.world.substeps = substeps.clamp(1, 64);
        for i in 0..g.nodes.len() {
            if g.nodes[i].visible && g.nodes[i].physics.body.is_deformable() {
                self.add_node(g, i);
            }
        }
        if self.bindings.is_empty() {
            return;
        }
        let margin = self
            .world
            .bodies
            .iter()
            .map(|b| b.thickness)
            .fold(0.0, f32::max)
            * 1.5;
        for r in refs {
            let Some(body) = rigid.body(r.handle) else {
                continue;
            };
            if r.dynamic {
                self.moving.push(r.handle);
                continue;
            }
            let auto = g
                .nodes
                .get(r.node)
                .is_some_and(|n| n.physics.collider == ColliderKind::Auto);
            if auto {
                let tris = g.world_triangles(r.node);
                let pos: Vec<Vec3> = tris.iter().flat_map(|t| t.v).collect();
                let idx: Vec<u32> = (0..pos.len() as u32).collect();
                let mesh = StaticMesh::new(pos, &idx, margin, body.friction);
                self.world.meshes.push(mesh);
            } else if let Some(c) = rigid_collider(body) {
                self.fixed.push((c, body.friction));
            }
        }
    }

    fn add_node(&mut self, g: &mut SceneGraph, i: usize) {
        let Some(mut m) = g.world_mesh(i) else {
            return;
        };
        let node = &g.nodes[i];
        let (src, props) = (node.mesh, node.physics.clone());
        let local = g.meshes.get(src).map(|m| m.positions.clone());
        let (x, tris, map) = weld(&m.positions, &m.indices);
        if tris.is_empty() {
            return;
        }
        let area: f32 = tris
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|k| x[k as usize]);
                0.5 * (b - a).cross(c - a).length()
            })
            .sum();
        let p = params(&props, area);
        let body = if props.body == BodyKind::Soft {
            Deformable::soft(x, tris, &p)
        } else {
            let mut pins = vec![false; x.len()];
            let pv = pinned_vertices(&local.unwrap_or_default(), props.deform.pin);
            for (k, &pinned) in pv.iter().enumerate() {
                if let (true, Some(&pi)) = (pinned, map.get(k)) {
                    pins[pi as usize] = true;
                }
            }
            Deformable::cloth(x, tris, &pins, &p)
        };
        m.tangents = None;
        let key = (g.nodes[i].name.clone(), src);
        let mesh = match self.cache.get(&key) {
            Some(&k) if k < g.meshes.len() => {
                g.meshes[k] = m;
                k
            }
            _ => {
                g.meshes.push(m);
                g.meshes.len() - 1
            }
        };
        self.cache.insert(key.clone(), mesh);
        g.nodes[i].mesh = mesh;
        g.nodes[i].transform = Transform::default();
        let body = self.world.add(body);
        self.bindings.push(DeformBinding {
            node: i,
            name: key.0,
            mesh,
            map,
            body,
        });
    }

    /// One fixed step: refresh the colliders of moving rigid bodies, then substep.
    pub fn step(&mut self, rigid: &World, dt: f32) {
        if self.bindings.is_empty() {
            return;
        }
        self.world.colliders.clone_from(&self.fixed);
        for &h in &self.moving {
            if let Some(b) = rigid.body(h) {
                if let Some(c) = rigid_collider(b) {
                    self.world.colliders.push((c, b.friction));
                }
            }
        }
        self.world.step(dt);
    }

    /// Particles -> mesh positions, smooth normals recomputed.
    pub fn write_back(&self, g: &mut SceneGraph) {
        for b in &self.bindings {
            let (Some(body), Some(mesh)) =
                (self.world.bodies.get(b.body), g.meshes.get_mut(b.mesh))
            else {
                continue;
            };
            let normals = body.normals();
            let mut mn = mesh.normals.take().unwrap_or_default();
            mn.resize(mesh.positions.len(), Vec3::Y);
            for (k, &pi) in b.map.iter().enumerate() {
                let pi = pi as usize;
                if let (Some(p), Some(x)) = (mesh.positions.get_mut(k), body.x.get(pi)) {
                    *p = *x;
                }
                if let (Some(n), Some(s)) = (mn.get_mut(k), normals.get(pi)) {
                    *n = *s;
                }
            }
            mesh.normals = Some(mn);
        }
    }

    /// Deforming vertices (position + normal) in binding order, for the GPU refit.
    pub fn vertices(&self, g: &SceneGraph) -> Vec<DeformVertex> {
        let mut out = Vec::new();
        for b in &self.bindings {
            let Some(m) = g.meshes.get(b.mesh) else {
                continue;
            };
            for (k, p) in m.positions.iter().enumerate() {
                let n = m
                    .normals
                    .as_ref()
                    .and_then(|ns| ns.get(k))
                    .copied()
                    .unwrap_or(Vec3::Y);
                out.push([p.x, p.y, p.z, 0.0, n.x, n.y, n.z, 0.0]);
            }
        }
        out
    }

    /// `[flat triangle, a, b, c]` of every deforming triangle (flat index as in
    /// `Scene::flatten_geometry` of `g.bake_geometry()`) and the vertex count.
    pub fn gpu_layout(&self, g: &SceneGraph) -> (Vec<[u32; 4]>, usize) {
        let mut base = BTreeMap::new();
        let mut total = 0usize;
        for b in &self.bindings {
            base.insert(b.node, total as u32);
            total += g.meshes.get(b.mesh).map_or(0, |m| m.positions.len());
        }
        let mut maps = Vec::new();
        let mut flat = 0u32;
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
                if let Some(&vb) = base.get(&i) {
                    maps.push([flat, vb + t[0], vb + t[1], vb + t[2]]);
                }
                flat += 1;
            }
        }
        (maps, total)
    }
}

#[cfg(test)]
#[path = "deform_tests.rs"]
mod tests;
