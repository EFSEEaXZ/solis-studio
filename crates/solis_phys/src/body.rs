//! Rigid bodies and their builder.

use std::sync::Arc;

use glam::{Mat3, Mat4, Quat, Vec3};

use crate::hull::ConvexHull;
use crate::shape::Collider;

/// Index of a body inside `World::bodies`.
pub type BodyHandle = usize;

/// Rigid body state. `pos` is the centre of mass; `inv_mass == 0` = static.
#[derive(Clone, Debug)]
pub struct Body {
    pub pos: Vec3,
    pub rot: Quat,
    pub lin_vel: Vec3,
    pub ang_vel: Vec3,
    pub inv_mass: f32,
    pub inv_inertia_local: Mat3,
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub sleeping: bool,
    pub sleep_timer: f32,
    pub collider: Collider,
    pub(crate) poly: Option<Arc<ConvexHull>>,
}

impl Body {
    pub fn is_static(&self) -> bool {
        self.inv_mass <= 0.0
    }

    /// Dynamic and not sleeping.
    pub fn is_awake(&self) -> bool {
        !self.is_static() && !self.sleeping
    }

    /// Local-to-world transform (rotation + centre of mass translation).
    pub fn transform(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.rot, self.pos)
    }

    pub fn inv_inertia_world(&self) -> Mat3 {
        let r = Mat3::from_quat(self.rot);
        r * self.inv_inertia_local * r.transpose()
    }

    pub fn wake(&mut self) {
        if !self.is_static() {
            self.sleeping = false;
            self.sleep_timer = 0.0;
        }
    }
}

/// Builder for `Body`. Defaults: density 1000 kg/m^3, friction 0.5,
/// restitution 0, no damping, dynamic (planes are always static).
#[derive(Clone, Debug)]
pub struct BodyDesc {
    pub collider: Collider,
    pub pos: Vec3,
    pub rot: Quat,
    pub lin_vel: Vec3,
    pub ang_vel: Vec3,
    pub density: f32,
    pub mass: Option<f32>,
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub fixed: bool,
}

impl BodyDesc {
    pub fn new(collider: Collider) -> Self {
        Self {
            collider,
            pos: Vec3::ZERO,
            rot: Quat::IDENTITY,
            lin_vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            density: 1000.0,
            mass: None,
            friction: 0.5,
            restitution: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            fixed: false,
        }
    }

    pub fn sphere(radius: f32) -> Self {
        Self::new(Collider::Sphere { radius })
    }

    pub fn cuboid(half_extents: Vec3) -> Self {
        Self::new(Collider::Box { half_extents })
    }

    /// Static infinite plane `normal . x = offset` (solid below).
    pub fn plane(normal: Vec3, offset: f32) -> Self {
        let normal = normal.normalize_or(Vec3::Y);
        let mut d = Self::new(Collider::Plane { normal, offset });
        d.fixed = true;
        d
    }

    /// Convex hull body; the hull is recentred on its centroid and `pos`
    /// is shifted so the shape keeps its placement.
    pub fn convex(hull: ConvexHull) -> Self {
        Self::new(Collider::Convex(Arc::new(hull)))
    }

    pub fn position(mut self, pos: Vec3) -> Self {
        self.pos = pos;
        self
    }

    pub fn rotation(mut self, rot: Quat) -> Self {
        self.rot = rot.normalize();
        self
    }

    pub fn velocity(mut self, v: Vec3) -> Self {
        self.lin_vel = v;
        self
    }

    pub fn angular_velocity(mut self, w: Vec3) -> Self {
        self.ang_vel = w;
        self
    }

    pub fn density(mut self, density: f32) -> Self {
        self.density = density;
        self
    }

    pub fn mass(mut self, mass: f32) -> Self {
        self.mass = Some(mass);
        self
    }

    pub fn friction(mut self, friction: f32) -> Self {
        self.friction = friction.max(0.0);
        self
    }

    pub fn restitution(mut self, restitution: f32) -> Self {
        self.restitution = restitution.clamp(0.0, 1.0);
        self
    }

    pub fn damping(mut self, linear: f32, angular: f32) -> Self {
        self.linear_damping = linear.max(0.0);
        self.angular_damping = angular.max(0.0);
        self
    }

    pub fn fixed(mut self, fixed: bool) -> Self {
        self.fixed = fixed;
        self
    }

    pub fn build(self) -> Body {
        let mut pos = self.pos;
        let mut collider = self.collider;
        let mp = collider.mass_props();
        let recentred = match &collider {
            Collider::Convex(h) if mp.volume > 0.0 && mp.centroid != Vec3::ZERO => {
                Some(h.translated(-mp.centroid))
            }
            _ => None,
        };
        if let Some(h) = recentred {
            pos += self.rot * mp.centroid;
            collider = Collider::Convex(Arc::new(h));
        }
        let is_plane = matches!(collider, Collider::Plane { .. });
        let dynamic = !self.fixed && !is_plane && mp.volume > 0.0;
        let (inv_mass, inv_inertia_local) = if dynamic {
            let m = self.mass.unwrap_or(self.density * mp.volume).max(1e-9);
            let inertia = mp.inertia * (m / mp.volume);
            let inv = if inertia.determinant().abs() > 1e-30 {
                inertia.inverse()
            } else {
                Mat3::ZERO
            };
            (1.0 / m, inv)
        } else {
            (0.0, Mat3::ZERO)
        };
        let poly = collider.polytope();
        Body {
            pos,
            rot: self.rot,
            lin_vel: if dynamic { self.lin_vel } else { Vec3::ZERO },
            ang_vel: if dynamic { self.ang_vel } else { Vec3::ZERO },
            inv_mass,
            inv_inertia_local,
            friction: self.friction,
            restitution: self.restitution,
            linear_damping: self.linear_damping,
            angular_damping: self.angular_damping,
            sleeping: false,
            sleep_timer: 0.0,
            collider,
            poly,
        }
    }
}
