//! Emitter surface (an indexed triangle mesh in groom local space): area-weighted root
//! sampling restricted to the scalp mask, and point-to-triangle distance for tests.

use glam::Vec3;

use crate::groom::{Mask, Root};
use crate::rng::Pcg;

#[derive(Debug, Clone, Copy)]
pub struct Surface<'a> {
    pub positions: &'a [Vec3],
    /// Smooth vertex normals; face normals are used when absent.
    pub normals: Option<&'a [Vec3]>,
    pub indices: &'a [u32],
}

impl<'a> Surface<'a> {
    pub fn new(positions: &'a [Vec3], normals: Option<&'a [Vec3]>, indices: &'a [u32]) -> Self {
        Self {
            positions,
            normals,
            indices,
        }
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn corners(&self, tri: usize) -> Option<[Vec3; 3]> {
        let i = self.indices.get(3 * tri..3 * tri + 3)?;
        Some([
            *self.positions.get(i[0] as usize)?,
            *self.positions.get(i[1] as usize)?,
            *self.positions.get(i[2] as usize)?,
        ])
    }

    /// Interpolated (or face) normal at barycentrics `b` (weights of v1, v2).
    pub fn normal_at(&self, tri: usize, b: [f32; 2]) -> Option<Vec3> {
        let c = self.corners(tri)?;
        let face = (c[1] - c[0]).cross(c[2] - c[0]).try_normalize()?;
        let Some(ns) = self.normals else {
            return Some(face);
        };
        let i = self.indices.get(3 * tri..3 * tri + 3)?;
        let n = |k: usize| ns.get(i[k] as usize).copied().unwrap_or(face);
        let w = 1.0 - b[0] - b[1];
        Some(
            (n(0) * w + n(1) * b[0] + n(2) * b[1])
                .try_normalize()
                .unwrap_or(face),
        )
    }

    pub fn point_at(&self, tri: usize, b: [f32; 2]) -> Option<Vec3> {
        let c = self.corners(tri)?;
        Some(c[0] + (c[1] - c[0]) * b[0] + (c[2] - c[0]) * b[1])
    }

    /// `n` roots, area-weighted over triangles whose centroid and normal pass `mask`.
    pub fn sample_roots(&self, mask: &Mask, n: usize, rng: &mut Pcg) -> Vec<Root> {
        let mut tris = Vec::new();
        let mut cdf = Vec::new();
        let mut total = 0.0f32;
        for t in 0..self.triangle_count() {
            let (Some(c), Some(nrm)) = (self.corners(t), self.normal_at(t, [1.0 / 3.0; 2])) else {
                continue;
            };
            let area = 0.5 * (c[1] - c[0]).cross(c[2] - c[0]).length();
            if area <= 0.0 || !mask.contains((c[0] + c[1] + c[2]) / 3.0, nrm) {
                continue;
            }
            total += area;
            tris.push(t);
            cdf.push(total);
        }
        if tris.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let x = rng.f32() * total;
            let k = cdf.partition_point(|&c| c < x).min(tris.len() - 1);
            let t = tris[k];
            let su = rng.f32().sqrt();
            let v = rng.f32();
            let b = [su * (1.0 - v), su * v];
            if let (Some(pos), Some(normal)) = (self.point_at(t, b), self.normal_at(t, b)) {
                out.push(Root {
                    tri: t as u32,
                    bary: b,
                    pos,
                    normal,
                });
            }
        }
        out
    }
}

/// Distance from `p` to triangle `c` (Ericson, Real-Time Collision Detection 5.1.5).
pub fn point_triangle_distance(p: Vec3, c: [Vec3; 3]) -> f32 {
    let [a, b, cc] = c;
    let (ab, ac, ap) = (b - a, cc - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length();
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return (p - (a + ab * (d1 / (d1 - d3)))).length();
    }
    let cp = p - cc;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return (p - (a + ac * (d2 / (d2 - d6)))).length();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (cc - b) * w)).length();
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    (p - (a + ab * v + ac * w)).length()
}
