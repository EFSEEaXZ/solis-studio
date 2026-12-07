//! Voronoi fracture of convex meshes.
//!
//! Each cell is the input's convex hull clipped by the bisector half-spaces
//! of its seed against every other seed. Non-convex input is fractured as its
//! convex hull (see README).

mod polyhedron;
mod rng;

use glam::Vec3;

pub use rng::Pcg32;

use crate::body::BodyDesc;
use crate::hull::ConvexHull;
use crate::mass;
use crate::mesh::TriMesh;
use polyhedron::Polyhedron;

/// One fracture piece.
#[derive(Clone, Debug, PartialEq)]
pub struct Shard {
    /// Closed, welded, outward CCW mesh in the input mesh's coordinates.
    pub mesh: TriMesh,
    /// Per triangle: true for cut (interior) faces, false for original surface.
    pub interior: Vec<bool>,
    /// Per triangle flat normal (from the owning polygon, so never zero).
    pub face_normals: Vec<Vec3>,
    /// Centre of mass in input coordinates.
    pub centroid: Vec3,
    pub volume: f32,
    /// Collision hull in centroid-local coordinates.
    pub hull: Option<ConvexHull>,
    pub seed: Vec3,
}

impl Shard {
    /// Mesh translated so the centroid is at the origin (body-local).
    pub fn local_mesh(&self) -> TriMesh {
        self.mesh.translated(-self.centroid)
    }

    /// Dynamic body description placed where the shard sits in the input.
    pub fn body_desc(&self) -> Option<BodyDesc> {
        self.hull
            .clone()
            .map(|h| BodyDesc::convex(h).position(self.centroid))
    }
}

fn newell(pts: &[Vec3]) -> Vec3 {
    let mut n = Vec3::ZERO;
    for (i, c) in pts.iter().enumerate() {
        let x = pts.get((i + 1) % pts.len()).copied().unwrap_or(*c);
        n += Vec3::new(
            (c.y - x.y) * (c.z + x.z),
            (c.z - x.z) * (c.x + x.x),
            (c.x - x.x) * (c.y + x.y),
        );
    }
    n.normalize_or_zero()
}

fn make_shard(cell: &Polyhedron, seed: Vec3) -> Option<Shard> {
    let w = cell.weld();
    let mp = mass::polyhedron(w.mesh.triangles());
    if mp.volume <= 0.0 {
        return None;
    }
    let loop_normals: Vec<Vec3> = w
        .loops
        .iter()
        .map(|l| {
            let pts: Vec<Vec3> = l
                .iter()
                .filter_map(|&i| w.mesh.positions.get(i as usize).copied())
                .collect();
            newell(&pts)
        })
        .collect();
    let face_normals = w
        .tri_face
        .iter()
        .map(|&f| loop_normals.get(f).copied().unwrap_or(Vec3::ZERO))
        .collect();
    let local: Vec<Vec3> = w.mesh.positions.iter().map(|p| *p - mp.centroid).collect();
    let hull = ConvexHull::from_polygons(local, w.loops.clone());
    Some(Shard {
        mesh: w.mesh,
        interior: w.interior,
        face_normals,
        centroid: mp.centroid,
        volume: mp.volume,
        hull,
        seed,
    })
}

/// Voronoi fracture of `mesh` (as its convex hull) around `seeds`.
/// Duplicate and non-finite seeds are ignored; output order follows seeds.
pub fn fracture(mesh: &TriMesh, seeds: &[Vec3]) -> Vec<Shard> {
    let Some(hull) = ConvexHull::from_points(&mesh.positions) else {
        return Vec::new();
    };
    let Some((lo, hi)) = mesh.aabb() else {
        return Vec::new();
    };
    let eps = (hi - lo).max_element() * 1e-6;
    let mut uniq: Vec<Vec3> = Vec::with_capacity(seeds.len());
    for s in seeds {
        if s.is_finite() && !uniq.iter().any(|u| u.distance_squared(*s) <= eps * eps) {
            uniq.push(*s);
        }
    }
    let base = Polyhedron::from_hull(&hull);
    let mut out = Vec::with_capacity(uniq.len());
    for (i, si) in uniq.iter().enumerate() {
        let mut cell = Some(base.clone());
        for (j, sj) in uniq.iter().enumerate() {
            if i == j {
                continue;
            }
            let Some(c) = cell.take() else {
                break;
            };
            let n = (*sj - *si).normalize();
            cell = c.clip(n, n.dot((*si + *sj) * 0.5), eps);
        }
        if let Some(shard) = cell.as_ref().and_then(|c| make_shard(c, *si)) {
            out.push(shard);
        }
    }
    out
}

/// `count` deterministic seeds inside `mesh` (AABB sampling + parity test).
pub fn random_seeds(mesh: &TriMesh, count: usize, seed: u64) -> Vec<Vec3> {
    let Some((lo, hi)) = mesh.aabb() else {
        return Vec::new();
    };
    let mut rng = Pcg32::new(seed);
    let mut out = Vec::with_capacity(count);
    let max_attempts = count.saturating_mul(200).max(64);
    for _ in 0..max_attempts {
        if out.len() >= count {
            break;
        }
        let r = Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32());
        let p = lo + (hi - lo) * r;
        if mesh.contains_point(p) {
            out.push(p);
        }
    }
    out
}

/// Fracture with `count` PCG-seeded random sites; same `seed` = same shards.
pub fn fracture_random(mesh: &TriMesh, count: usize, seed: u64) -> Vec<Shard> {
    fracture(mesh, &random_seeds(mesh, count, seed))
}
