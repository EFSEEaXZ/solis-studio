//! Plain indexed triangle mesh used for fracture input/output.

use std::collections::BTreeMap;

use glam::Vec3;

use crate::mass;

/// Indexed triangle soup (CCW front faces, outward normals for closed meshes).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriMesh {
    pub positions: Vec<Vec3>,
    pub indices: Vec<u32>,
}

/// Fixed, slightly skewed ray direction for parity tests (avoids hitting
/// axis-aligned edges and vertices of typical meshes).
const RAY_DIR: Vec3 = Vec3::new(0.482_962_9, 0.601_457_3, 0.636_910_8);

impl TriMesh {
    pub fn new(positions: Vec<Vec3>, indices: Vec<u32>) -> Self {
        Self { positions, indices }
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Corner positions of triangle `i` (None if out of range or bad index).
    pub fn triangle(&self, i: usize) -> Option<[Vec3; 3]> {
        let base = i.checked_mul(3)?;
        let mut out = [Vec3::ZERO; 3];
        for (k, slot) in out.iter_mut().enumerate() {
            let idx = *self.indices.get(base + k)? as usize;
            *slot = *self.positions.get(idx)?;
        }
        Some(out)
    }

    pub fn triangles(&self) -> impl Iterator<Item = [Vec3; 3]> + '_ {
        (0..self.triangle_count()).filter_map(|i| self.triangle(i))
    }

    /// Unit normal of triangle `i` (zero for degenerate triangles).
    pub fn face_normal(&self, i: usize) -> Option<Vec3> {
        let [a, b, c] = self.triangle(i)?;
        Some((b - a).cross(c - a).normalize_or_zero())
    }

    /// Signed enclosed volume (positive for closed, outward-facing meshes).
    pub fn signed_volume(&self) -> f32 {
        mass::polyhedron(self.triangles()).volume
    }

    pub fn aabb(&self) -> Option<(Vec3, Vec3)> {
        let first = *self.positions.first()?;
        Some(
            self.positions
                .iter()
                .fold((first, first), |(lo, hi), p| (lo.min(*p), hi.max(*p))),
        )
    }

    /// True when every undirected edge is shared by exactly two triangles.
    pub fn is_watertight(&self) -> bool {
        if self.indices.is_empty() {
            return false;
        }
        let mut counts: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let (tris, rest) = self.indices.as_chunks::<3>();
        if !rest.is_empty() {
            return false;
        }
        for t in tris {
            for k in 0..3 {
                let a = t[k];
                let b = t[(k + 1) % 3];
                *counts.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        counts.values().all(|&c| c == 2)
    }

    /// Point-in-mesh test by ray parity (mesh should be closed).
    pub fn contains_point(&self, p: Vec3) -> bool {
        let hits = self
            .triangles()
            .filter(|t| ray_hits_triangle(p, RAY_DIR, t))
            .count();
        hits % 2 == 1
    }

    pub fn translated(&self, offset: Vec3) -> TriMesh {
        TriMesh {
            positions: self.positions.iter().map(|p| *p + offset).collect(),
            indices: self.indices.clone(),
        }
    }
}

/// Moller-Trumbore ray/triangle test, hits with t > 0 only.
fn ray_hits_triangle(o: Vec3, d: Vec3, [a, b, c]: &[Vec3; 3]) -> bool {
    let e1 = *b - *a;
    let e2 = *c - *a;
    let pv = d.cross(e2);
    let det = e1.dot(pv);
    if det.abs() < 1e-14 {
        return false;
    }
    let inv = 1.0 / det;
    let tv = o - *a;
    let u = tv.dot(pv) * inv;
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let qv = tv.cross(e1);
    let v = d.dot(qv) * inv;
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    e2.dot(qv) * inv > 0.0
}
