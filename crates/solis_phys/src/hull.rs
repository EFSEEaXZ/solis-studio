//! Convex polytope with polygonal faces and a face-adjacency edge list.

use std::collections::BTreeMap;

use glam::Vec3;

use crate::mass::{self, MassProps};
use crate::mesh::TriMesh;
use crate::quickhull;
use crate::shapes::{corner, CUBOID_QUADS};

/// Convex polygon face: CCW vertex loop seen from outside, plane n.x = offset.
#[derive(Clone, Debug, PartialEq)]
pub struct HullFace {
    pub verts: Vec<u32>,
    pub normal: Vec3,
    pub offset: f32,
}

/// Undirected edge with its two adjacent faces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HullEdge {
    pub a: u32,
    pub b: u32,
    pub faces: [u32; 2],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConvexHull {
    pub vertices: Vec<Vec3>,
    pub faces: Vec<HullFace>,
    pub edges: Vec<HullEdge>,
}

fn newell(pts: &[Vec3]) -> Vec3 {
    let mut n = Vec3::ZERO;
    for (i, c) in pts.iter().enumerate() {
        let x = pts.get((i + 1) % pts.len()).copied().unwrap_or(*c);
        n.x += (c.y - x.y) * (c.z + x.z);
        n.y += (c.z - x.z) * (c.x + x.x);
        n.z += (c.x - x.x) * (c.y + x.y);
    }
    n
}

/// Orders coplanar vertex ids CCW around `n` (2D monotone chain, drops
/// collinear and duplicate points).
fn order_polygon(points: &[Vec3], ids: &[u32], n: Vec3, eps: f32) -> Vec<u32> {
    let t1 = n.any_orthonormal_vector();
    let t2 = n.cross(t1);
    let mut pts: Vec<(f32, f32, u32)> = ids
        .iter()
        .filter_map(|&i| points.get(i as usize).map(|p| (p.dot(t1), p.dot(t2), i)))
        .collect();
    pts.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then(a.1.total_cmp(&b.1))
            .then(a.2.cmp(&b.2))
    });
    let eps_sq = (eps * 0.1).max(1e-7).powi(2);
    pts.dedup_by(|a, b| (a.0 - b.0).powi(2) + (a.1 - b.1).powi(2) <= eps_sq);
    if pts.len() < 3 {
        return pts.iter().map(|p| p.2).collect();
    }
    let cross = |o: (f32, f32, u32), a: (f32, f32, u32), b: (f32, f32, u32)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let mut chain: Vec<(f32, f32, u32)> = Vec::with_capacity(pts.len() * 2);
    for pass in 0..2 {
        let start = chain.len();
        let iter: Box<dyn Iterator<Item = &(f32, f32, u32)>> = if pass == 0 {
            Box::new(pts.iter())
        } else {
            Box::new(pts.iter().rev())
        };
        for &p in iter {
            while chain.len() >= start + 2 {
                let l = chain.len();
                match (chain.get(l - 2), chain.get(l - 1)) {
                    (Some(&o), Some(&a)) if cross(o, a, p) <= 0.0 => {
                        chain.pop();
                    }
                    _ => break,
                }
            }
            chain.push(p);
        }
        chain.pop();
    }
    chain.iter().map(|p| p.2).collect()
}

impl ConvexHull {
    /// Convex hull of a point cloud (coplanar triangles merged into polygons).
    pub fn from_points(points: &[Vec3]) -> Option<Self> {
        let tris = quickhull::hull_triangles(points)?;
        let first = *points.first()?;
        let (lo, hi) = points
            .iter()
            .fold((first, first), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
        let eps = (hi - lo).max_element() * 1e-4;
        let p = |i: u32| points.get(i as usize).copied().unwrap_or(Vec3::ZERO);
        let plane = |t: &[u32; 3]| {
            let n = (p(t[1]) - p(t[0]))
                .cross(p(t[2]) - p(t[0]))
                .normalize_or_zero();
            (n, n.dot(p(t[0])))
        };
        let mut assigned = vec![false; tris.len()];
        let mut faces = Vec::new();
        for (i, ti) in tris.iter().enumerate() {
            if assigned.get(i).copied().unwrap_or(true) {
                continue;
            }
            let (n, d) = plane(ti);
            if n.length_squared() < 0.5 {
                continue;
            }
            let mut ids: Vec<u32> = ti.to_vec();
            for (j, tj) in tris.iter().enumerate().skip(i + 1) {
                if assigned.get(j).copied().unwrap_or(true) {
                    continue;
                }
                let (nj, _) = plane(tj);
                if n.dot(nj) > 1.0 - 1e-4 && tj.iter().all(|&v| (n.dot(p(v)) - d).abs() < eps) {
                    if let Some(a) = assigned.get_mut(j) {
                        *a = true;
                    }
                    ids.extend_from_slice(tj);
                }
            }
            ids.sort_unstable();
            ids.dedup();
            let poly = order_polygon(points, &ids, n, eps);
            if poly.len() >= 3 {
                faces.push(poly);
            }
        }
        Self::from_polygons(points.to_vec(), faces)
    }

    /// Builds a hull from convex polygon loops. Unreferenced vertices are
    /// dropped, faces are re-oriented outward (relative to the vertex mean).
    pub fn from_polygons(vertices: Vec<Vec3>, faces: Vec<Vec<u32>>) -> Option<Self> {
        let mut remap = vec![u32::MAX; vertices.len()];
        let mut verts: Vec<Vec3> = Vec::new();
        let mut loops: Vec<Vec<u32>> = Vec::new();
        for f in faces {
            if f.len() < 3 {
                continue;
            }
            let mut l = Vec::with_capacity(f.len());
            for i in f {
                let slot = remap.get_mut(i as usize)?;
                if *slot == u32::MAX {
                    *slot = verts.len() as u32;
                    verts.push(*vertices.get(i as usize)?);
                }
                l.push(*slot);
            }
            loops.push(l);
        }
        if verts.is_empty() {
            return None;
        }
        let interior = verts.iter().copied().sum::<Vec3>() / verts.len() as f32;
        let mut out_faces = Vec::with_capacity(loops.len());
        for mut l in loops {
            let pts: Vec<Vec3> = l
                .iter()
                .filter_map(|&i| verts.get(i as usize).copied())
                .collect();
            let mut n = newell(&pts);
            let len = n.length();
            if len < 1e-12 {
                continue;
            }
            n /= len;
            let c = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
            if n.dot(c - interior) < 0.0 {
                n = -n;
                l.reverse();
            }
            out_faces.push(HullFace {
                verts: l,
                normal: n,
                offset: n.dot(c),
            });
        }
        if out_faces.len() < 4 {
            return None;
        }
        let mut directed: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for (fi, f) in out_faces.iter().enumerate() {
            for (k, &a) in f.verts.iter().enumerate() {
                let b = f.verts.get((k + 1) % f.verts.len()).copied().unwrap_or(a);
                directed.insert((a, b), fi as u32);
            }
        }
        let edges = directed
            .iter()
            .filter(|((a, b), _)| a < b)
            .filter_map(|(&(a, b), &f)| {
                directed.get(&(b, a)).map(|&g| HullEdge {
                    a,
                    b,
                    faces: [f, g],
                })
            })
            .collect();
        Some(Self {
            vertices: verts,
            faces: out_faces,
            edges,
        })
    }

    /// Axis-aligned box hull centred on the origin.
    pub fn cuboid(half: Vec3) -> Self {
        let verts: Vec<Vec3> = (0..8).map(|i| corner(half, i)).collect();
        let faces = CUBOID_QUADS.iter().map(|q| q.to_vec()).collect();
        Self::from_polygons(verts, faces).unwrap_or_default()
    }

    /// Farthest vertex along `dir`.
    pub fn support(&self, dir: Vec3) -> Vec3 {
        let mut best = (f32::MIN, Vec3::ZERO);
        for v in &self.vertices {
            let d = v.dot(dir);
            if d > best.0 {
                best = (d, *v);
            }
        }
        best.1
    }

    /// Fan triangulation of all faces (outward CCW).
    pub fn triangles(&self) -> impl Iterator<Item = [Vec3; 3]> + '_ {
        let v = |i: u32| self.vertices.get(i as usize).copied().unwrap_or(Vec3::ZERO);
        self.faces.iter().flat_map(move |f| {
            let first = f.verts.first().copied().unwrap_or(0);
            f.verts
                .windows(2)
                .skip(1)
                .map(move |w| [v(first), v(w[0]), v(w[1])])
        })
    }

    pub fn mass_props(&self) -> MassProps {
        mass::polyhedron(self.triangles())
    }

    pub fn volume(&self) -> f32 {
        self.mass_props().volume
    }

    pub fn translated(&self, offset: Vec3) -> Self {
        let mut h = self.clone();
        for v in &mut h.vertices {
            *v += offset;
        }
        for f in &mut h.faces {
            f.offset += f.normal.dot(offset);
        }
        h
    }

    pub fn to_trimesh(&self) -> TriMesh {
        let mut indices = Vec::new();
        for f in &self.faces {
            let first = f.verts.first().copied().unwrap_or(0);
            for w in f.verts.windows(2).skip(1) {
                indices.extend([first, w[0], w[1]]);
            }
        }
        TriMesh {
            positions: self.vertices.clone(),
            indices,
        }
    }
}
