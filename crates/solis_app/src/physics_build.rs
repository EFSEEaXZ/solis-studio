//! Scene graph <-> `solis_phys` glue: colliders from node meshes and Voronoi shard meshes.
//!
//! Bodies live in the node frame without scale (position + rotation); colliders and shard
//! meshes are built from the node mesh with its scale applied. A shard becomes two nodes:
//! `name.shard.NNN` (outer faces, original material, carries the body) and
//! `name.shard.NNN.cut` (cut faces, interior material) which follows it.

use solis_core::glam::{Quat, Vec3};
use solis_core::graph::{Node, SceneGraph, Transform};
use solis_core::physics_props::{BodyKind, ColliderKind, PhysicsProps};
use solis_core::scene::Mesh;
use solis_phys::{BodyDesc, ConvexHull, TriMesh};

/// A precomputed fracture piece; meshes are already appended to the graph.
#[derive(Debug, Clone)]
pub struct PreShard {
    /// Centre of mass in the scaled node frame.
    pub centroid: Vec3,
    pub volume: f32,
    /// Collision hull around the centroid.
    pub hull: ConvexHull,
    pub outer: Option<usize>,
    pub cut: Option<usize>,
}

/// Node mesh with the node scale applied (no rotation / translation).
pub fn scaled_mesh(g: &SceneGraph, node: usize) -> Option<TriMesh> {
    let n = g.nodes.get(node)?;
    let m = g.meshes.get(n.mesh)?;
    let s = n.transform.clamped_scale();
    let positions = m.positions.iter().map(|p| *p * s).collect();
    Some(TriMesh::new(positions, m.indices.clone()))
}

/// Hull points: the node's mesh plus the meshes of nodes that follow it (shard halves).
fn collider_points(g: &SceneGraph, node: usize) -> Vec<Vec3> {
    let mut pts = scaled_mesh(g, node)
        .map(|m| m.positions)
        .unwrap_or_default();
    let Some(name) = g.nodes.get(node).map(|n| n.name.as_str()) else {
        return pts;
    };
    for (i, n) in g.nodes.iter().enumerate() {
        if n.visible && n.physics.follow.as_deref() == Some(name) {
            pts.extend(scaled_mesh(g, i).map(|m| m.positions).unwrap_or_default());
        }
    }
    pts
}

fn with_props(desc: BodyDesc, p: &PhysicsProps) -> BodyDesc {
    let d = desc
        .friction(p.friction)
        .restitution(p.restitution)
        .damping(0.01, 0.05);
    let d = if p.body == BodyKind::Static {
        d.fixed(true)
    } else {
        d
    };
    if p.mass > 0.0 {
        d.mass(p.mass)
    } else {
        d.density(p.density.max(1e-3))
    }
}

/// Rigid body description for a node (`None` for body type None or an empty mesh).
pub fn body_desc(g: &SceneGraph, node: usize) -> Option<BodyDesc> {
    let n = g.nodes.get(node)?;
    let p = &n.physics;
    if p.body == BodyKind::None || p.body == BodyKind::Fluid || p.body.is_deformable() {
        return None;
    }
    let pts = collider_points(g, node);
    let first = *pts.first()?;
    let (lo, hi) = pts
        .iter()
        .fold((first, first), |(lo, hi), q| (lo.min(*q), hi.max(*q)));
    let c = (lo + hi) * 0.5;
    let half = ((hi - lo) * 0.5).max(Vec3::splat(5e-4));
    let rot = n.transform.rotation();
    let pos = n.transform.position;
    let desc = match p.collider {
        ColliderKind::Plane => {
            let normal = (rot * Vec3::Y).normalize_or(Vec3::Y);
            let top = pos + rot * (c + Vec3::Y * half.y);
            BodyDesc::plane(normal, normal.dot(top))
        }
        ColliderKind::Sphere => BodyDesc::sphere(half.max_element())
            .position(pos + rot * c)
            .rotation(rot),
        ColliderKind::Box => BodyDesc::cuboid(half).position(pos + rot * c).rotation(rot),
        ColliderKind::Auto => match ConvexHull::from_points(&pts) {
            Some(h) => BodyDesc::convex(h).position(pos).rotation(rot),
            None => BodyDesc::cuboid(half).position(pos + rot * c).rotation(rot),
        },
    };
    Some(with_props(desc, p))
}

/// Smooth normal of the closest source vertex (outer shard faces keep the surface shading).
fn nearest_normal(src: &[Vec3], normals: &[Vec3], p: Vec3) -> Option<Vec3> {
    let mut best = None;
    let mut d_best = f32::INFINITY;
    for (q, n) in src.iter().zip(normals) {
        let d = q.distance_squared(p);
        if d < d_best {
            d_best = d;
            best = Some(*n);
        }
    }
    best
}

/// Triangles of `m` whose interior flag equals `want`, re-indexed into a compact mesh.
fn sub_mesh(m: &TriMesh, interior: &[bool], want: bool) -> (Vec<Vec3>, Vec<u32>) {
    let mut remap = vec![u32::MAX; m.positions.len()];
    let (mut pos, mut idx) = (Vec::new(), Vec::new());
    for (t, tri) in m.indices.as_chunks::<3>().0.iter().enumerate() {
        if interior.get(t).copied() != Some(want) {
            continue;
        }
        for &v in tri {
            let Some(slot) = remap.get_mut(v as usize) else {
                continue;
            };
            if *slot == u32::MAX {
                *slot = pos.len() as u32;
                pos.push(m.positions.get(v as usize).copied().unwrap_or(Vec3::ZERO));
            }
            idx.push(*slot);
        }
    }
    (pos, idx)
}

/// Fractures the node mesh (`count` cells, PCG `seed`) and appends the outer / cut meshes
/// of every shard to the graph. Shard meshes are centred on their centroid.
pub fn prepare_shards(g: &mut SceneGraph, node: usize, count: u32, seed: u64) -> Vec<PreShard> {
    let Some(tm) = scaled_mesh(g, node) else {
        return Vec::new();
    };
    let Some(n) = g.nodes.get(node) else {
        return Vec::new();
    };
    let (name, material) = (n.name.clone(), n.material);
    let s = n.transform.clamped_scale();
    let src_normals: Option<Vec<Vec3>> = g
        .meshes
        .get(n.mesh)
        .and_then(|m| m.normals.as_ref())
        .map(|ns| ns.iter().map(|v| (*v / s).normalize_or(*v)).collect());
    let shards = solis_phys::fracture_random(&tm, count.clamp(2, 256) as usize, seed);
    let mut out = Vec::with_capacity(shards.len());
    for (i, sh) in shards.iter().enumerate() {
        let Some(hull) = sh.hull.clone() else {
            continue;
        };
        let local = sh.local_mesh();
        let mut add = |interior: bool| -> Option<usize> {
            let (pos, idx) = sub_mesh(&local, &sh.interior, interior);
            if idx.is_empty() {
                return None;
            }
            let normals = match (&src_normals, interior) {
                (Some(ns), false) => Some(
                    pos.iter()
                        .map(|p| nearest_normal(&tm.positions, ns, *p + sh.centroid))
                        .map(|n| n.unwrap_or(Vec3::Y))
                        .collect(),
                ),
                _ => None,
            };
            let tag = if interior { ".cut" } else { "" };
            let mesh_name = format!("{name}.shard.{i:03}{tag}");
            g.meshes
                .push(Mesh::new(&mesh_name, pos, normals, idx, material));
            Some(g.meshes.len() - 1)
        };
        let outer = add(false);
        let cut = add(true);
        out.push(PreShard {
            centroid: sh.centroid,
            volume: sh.volume,
            hull,
            outer,
            cut,
        });
    }
    out
}

/// Appends the node(s) of shard `i` of `src` at `pos` / `rot`: the outer node carries a
/// dynamic Auto body with `mass`, the cut node follows it. Returns (outer, cut) indices.
pub fn add_shard_nodes(
    g: &mut SceneGraph,
    src: &Node,
    sh: &PreShard,
    i: usize,
    pos: Vec3,
    rot: Quat,
    mass: f32,
) -> (Option<usize>, Option<usize>) {
    let mut t = Transform::at(pos);
    t.set_rotation(rot);
    let name = format!("{}.shard.{i:03}", src.name);
    let mut body = src.physics.clone();
    body.body = BodyKind::Dynamic;
    body.collider = ColliderKind::Auto;
    body.mass = mass;
    body.fracture.on_impact = false;
    body.follow = None;
    let interior = src.physics.fracture.interior_material;
    let cut_mat = interior
        .filter(|m| (*m as usize) < g.materials.len())
        .unwrap_or(src.material);
    let mut push = |mesh: Option<usize>, name: String, material: u32, physics: PhysicsProps| {
        let mesh = mesh?;
        g.nodes.push(Node {
            name,
            mesh,
            material,
            transform: t,
            visible: true,
            physics,
        });
        Some(g.nodes.len() - 1)
    };
    let outer = push(sh.outer, name.clone(), src.material, body);
    let follow = PhysicsProps {
        follow: Some(name.clone()),
        ..PhysicsProps::default()
    };
    let cut = push(sh.cut, format!("{name}.cut"), cut_mat, follow);
    (outer, cut)
}
