//! Quadric error math, spatial vertex welding and angle-weighted smooth normals for QEM.

use std::cmp::Ordering;
use std::collections::HashMap;

use glam::{DVec3, Vec3};
use solis_core::scene::Mesh;

/// Symmetric 4x4 quadric stored as 10 upper-triangular doubles.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Quadric(pub [f64; 10]);

impl Quadric {
    pub(crate) fn from_plane(n: DVec3, d: f64, weight: f64) -> Self {
        let (a, b, c) = (n.x, n.y, n.z);
        Self([
            a * a * weight,
            a * b * weight,
            a * c * weight,
            a * d * weight,
            b * b * weight,
            b * c * weight,
            b * d * weight,
            c * c * weight,
            c * d * weight,
            d * d * weight,
        ])
    }

    pub(crate) fn add(self, o: Self) -> Self {
        let mut r = [0.0; 10];
        for i in 0..10 {
            r[i] = self.0[i] + o.0[i];
        }
        Self(r)
    }

    pub(crate) fn eval(self, p: DVec3) -> f64 {
        let q = self.0;
        let (x, y, z) = (p.x, p.y, p.z);
        let e = q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9];
        e.max(0.0)
    }

    /// Solves the 3x3 linear system for the minimum-error vertex placement when well-conditioned.
    pub(crate) fn optimal_point(self) -> Option<DVec3> {
        let q = self.0;
        let (a00, a01, a02) = (q[0], q[1], q[2]);
        let (a11, a12, a22) = (q[4], q[5], q[7]);
        let c00 = a11 * a22 - a12 * a12;
        let c01 = -(a01 * a22 - a12 * a02);
        let c02 = a01 * a12 - a11 * a02;
        let det = a00 * c00 + a01 * c01 + a02 * c02;
        if !det.is_finite() || det.abs() < 1e-12 {
            return None;
        }
        let c11 = a00 * a22 - a02 * a02;
        let c12 = -(a00 * a12 - a01 * a02);
        let c22 = a00 * a11 - a01 * a01;
        let (b0, b1, b2) = (-q[3], -q[6], -q[8]);
        let inv = 1.0 / det;
        let p = DVec3::new(
            (c00 * b0 + c01 * b1 + c02 * b2) * inv,
            (c01 * b0 + c11 * b1 + c12 * b2) * inv,
            (c02 * b0 + c12 * b1 + c22 * b2) * inv,
        );
        p.is_finite().then_some(p)
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Candidate {
    pub cost: f64,
    pub u: usize,
    pub v: usize,
    pub rev_u: u32,
    pub rev_v: u32,
    pub pos: DVec3,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.u == other.u && self.v == other.v
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
    }
}

pub(crate) struct WeldedMesh {
    pub positions: Vec<DVec3>,
    pub tris: Vec<[usize; 3]>,
    pub diag: f64,
}

/// Welds coincident vertices (e.g. split UV/normal seams) so decimation stays watertight.
pub(crate) fn weld_mesh(mesh: &Mesh) -> Result<WeldedMesh, String> {
    if mesh.positions.is_empty() || mesh.indices.len() < 3 {
        return Err("mesh has no triangles to decimate".to_owned());
    }
    if !mesh.indices.len().is_multiple_of(3) {
        return Err("mesh index count is not a multiple of 3".to_owned());
    }
    let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
    for &p in &mesh.positions {
        if !p.is_finite() {
            return Err("mesh contains non-finite vertex positions".to_owned());
        }
        let dp = p.as_dvec3();
        lo = lo.min(dp);
        hi = hi.max(dp);
    }
    let diag = (hi - lo).length().max(1e-6);
    let cell = (diag * 1e-6).max(1e-8);
    let inv = 1.0 / cell;

    let mut buckets: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    let mut positions: Vec<DVec3> = Vec::with_capacity(mesh.positions.len());
    let mut remap = vec![0usize; mesh.positions.len()];

    for (vi, &p) in mesh.positions.iter().enumerate() {
        let dp = p.as_dvec3();
        let gx = ((dp.x - lo.x) * inv).floor() as i64;
        let gy = ((dp.y - lo.y) * inv).floor() as i64;
        let gz = ((dp.z - lo.z) * inv).floor() as i64;
        let mut found = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = buckets.get(&(gx + dx, gy + dy, gz + dz)) {
                        for &cand in list {
                            if (positions[cand] - dp).length_squared() <= cell * cell {
                                found = Some(cand);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let id = match found {
            Some(id) => id,
            None => {
                let id = positions.len();
                positions.push(dp);
                buckets.entry((gx, gy, gz)).or_default().push(id);
                id
            }
        };
        remap[vi] = id;
    }

    let min_area2 = (diag * diag) * 1e-14;
    let mut tris = Vec::with_capacity(mesh.indices.len() / 3);
    for tri in mesh.indices.as_chunks::<3>().0 {
        let Some(&a) = remap.get(tri[0] as usize) else {
            return Err(format!("vertex index {} out of range", tri[0]));
        };
        let Some(&b) = remap.get(tri[1] as usize) else {
            return Err(format!("vertex index {} out of range", tri[1]));
        };
        let Some(&c) = remap.get(tri[2] as usize) else {
            return Err(format!("vertex index {} out of range", tri[2]));
        };
        if a == b || b == c || c == a {
            continue;
        }
        let cross = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
        if cross.length_squared() <= min_area2 {
            continue;
        }
        tris.push([a, b, c]);
    }
    if tris.is_empty() {
        return Err("mesh has no non-degenerate triangles".to_owned());
    }
    Ok(WeldedMesh {
        positions,
        tris,
        diag,
    })
}

/// Computes angle-weighted smooth unit normals for an indexed triangle mesh.
pub fn compute_smooth_normals(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut acc = vec![DVec3::ZERO; positions.len()];
    for tri in indices.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (Some(pa), Some(pb), Some(pc)) = (
            positions.get(a).map(|p| p.as_dvec3()),
            positions.get(b).map(|p| p.as_dvec3()),
            positions.get(c).map(|p| p.as_dvec3()),
        ) else {
            continue;
        };
        let cr = (pb - pa).cross(pc - pa);
        let len = cr.length();
        if len <= 1e-18 {
            continue;
        }
        let n = cr / len;
        let angle = |u: DVec3, v: DVec3| {
            let d = (u.length() * v.length()).max(1e-18);
            (u.dot(v) / d).clamp(-1.0, 1.0).acos()
        };
        acc[a] += n * angle(pb - pa, pc - pa);
        acc[b] += n * angle(pc - pb, pa - pb);
        acc[c] += n * angle(pa - pc, pb - pc);
    }
    acc.into_iter()
        .map(|n| n.as_vec3().try_normalize().unwrap_or(Vec3::Y))
        .collect()
}
