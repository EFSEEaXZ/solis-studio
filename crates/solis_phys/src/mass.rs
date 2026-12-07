//! Mass properties (unit density) for primitive and polyhedral shapes.

use glam::{DMat3, DVec3, Mat3, Vec3};

/// Volume, centroid and inertia tensor about the centroid, all for density 1
/// (so mass == volume). Scale `inertia` by `mass / volume` for other masses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassProps {
    pub volume: f32,
    pub centroid: Vec3,
    pub inertia: Mat3,
}

impl MassProps {
    pub const ZERO: MassProps = MassProps {
        volume: 0.0,
        centroid: Vec3::ZERO,
        inertia: Mat3::ZERO,
    };
}

pub fn sphere(radius: f32) -> MassProps {
    let v = 4.0 / 3.0 * std::f32::consts::PI * radius * radius * radius;
    MassProps {
        volume: v,
        centroid: Vec3::ZERO,
        inertia: Mat3::from_diagonal(Vec3::splat(0.4 * v * radius * radius)),
    }
}

pub fn cuboid(h: Vec3) -> MassProps {
    let v = 8.0 * h.x * h.y * h.z;
    let s = h * h;
    MassProps {
        volume: v,
        centroid: Vec3::ZERO,
        inertia: Mat3::from_diagonal(Vec3::new(s.y + s.z, s.x + s.z, s.x + s.y) * (v / 3.0)),
    }
}

/// Exact mass properties of a closed, outward-oriented triangle mesh by
/// tetrahedral decomposition from the origin (computed in f64).
pub fn polyhedron<I: IntoIterator<Item = [Vec3; 3]>>(tris: I) -> MassProps {
    let canon = DMat3::from_cols(
        DVec3::new(2.0, 1.0, 1.0),
        DVec3::new(1.0, 2.0, 1.0),
        DVec3::new(1.0, 1.0, 2.0),
    ) * (1.0 / 120.0);
    let mut vol = 0.0f64;
    let mut first = DVec3::ZERO;
    let mut cov = DMat3::ZERO;
    for [a, b, c] in tris {
        let (a, b, c) = (a.as_dvec3(), b.as_dvec3(), c.as_dvec3());
        let det = a.dot(b.cross(c));
        vol += det / 6.0;
        first += (a + b + c) * (det / 24.0);
        let m = DMat3::from_cols(a, b, c);
        cov += m * canon * m.transpose() * det;
    }
    if vol.abs() < 1e-15 {
        return MassProps::ZERO;
    }
    let cen = first / vol;
    let outer = DMat3::from_cols(cen * cen.x, cen * cen.y, cen * cen.z);
    let cc = cov - outer * vol;
    let tr = cc.x_axis.x + cc.y_axis.y + cc.z_axis.z;
    let inertia = DMat3::IDENTITY * tr - cc;
    MassProps {
        volume: vol as f32,
        centroid: cen.as_vec3(),
        inertia: inertia.as_mat3(),
    }
}
