//! Collision shapes.

use std::sync::Arc;

use glam::{Mat3, Quat, Vec3};

use crate::hull::ConvexHull;
use crate::mass::{self, MassProps};

/// Collision shape in body-local space. Planes are infinite and always static.
#[derive(Clone, Debug)]
pub enum Collider {
    Sphere {
        radius: f32,
    },
    Box {
        half_extents: Vec3,
    },
    /// Half-space `normal . x <= offset` is solid (local frame).
    Plane {
        normal: Vec3,
        offset: f32,
    },
    Convex(Arc<ConvexHull>),
}

impl Collider {
    /// Unit-density mass properties (zero for planes).
    pub fn mass_props(&self) -> MassProps {
        match self {
            Collider::Sphere { radius } => mass::sphere(*radius),
            Collider::Box { half_extents } => mass::cuboid(*half_extents),
            Collider::Plane { .. } => MassProps::ZERO,
            Collider::Convex(h) => h.mass_props(),
        }
    }

    /// Polytope used by SAT for boxes and hulls.
    pub(crate) fn polytope(&self) -> Option<Arc<ConvexHull>> {
        match self {
            Collider::Box { half_extents } => Some(Arc::new(ConvexHull::cuboid(*half_extents))),
            Collider::Convex(h) => Some(Arc::clone(h)),
            _ => None,
        }
    }

    /// World AABB (None for infinite planes).
    pub(crate) fn aabb(&self, pos: Vec3, rot: Quat) -> Option<(Vec3, Vec3)> {
        match self {
            Collider::Sphere { radius } => {
                let r = Vec3::splat(*radius);
                Some((pos - r, pos + r))
            }
            Collider::Box { half_extents } => {
                let m = Mat3::from_quat(rot);
                let a = Mat3::from_cols(m.x_axis.abs(), m.y_axis.abs(), m.z_axis.abs());
                let e = a * *half_extents;
                Some((pos - e, pos + e))
            }
            Collider::Plane { .. } => None,
            Collider::Convex(h) => {
                let mut it = h.vertices.iter().map(|v| pos + rot * *v);
                let first = it.next()?;
                Some(it.fold((first, first), |(lo, hi), p| (lo.min(p), hi.max(p))))
            }
        }
    }
}
