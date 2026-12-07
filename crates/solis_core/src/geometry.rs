//! CPU-side ray/primitive intersection shared by the BVH builder and tests.
//! The WGSL versions in `solis_gpu/src/shaders/bvh.wgsl` mirror these exactly.

use glam::Vec3;

/// Minimum accepted hit distance (matches `T_MIN` in WGSL).
pub const T_MIN: f32 = 1e-4;

/// Axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    /// Inverted box that any `grow` / `union` replaces.
    pub const EMPTY: Aabb = Aabb {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    pub fn grow(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    pub fn union(&mut self, other: &Aabb) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    pub fn is_valid(&self) -> bool {
        self.min.cmple(self.max).all()
    }

    pub fn extent(&self) -> Vec3 {
        if self.is_valid() {
            self.max - self.min
        } else {
            Vec3::ZERO
        }
    }

    /// Surface area (0 for empty boxes); used by the SAH cost.
    pub fn area(&self) -> f32 {
        let e = self.extent();
        2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
    }

    pub fn contains(&self, other: &Aabb) -> bool {
        self.min.cmple(other.min).all() && self.max.cmpge(other.max).all()
    }

    /// Slab test. Returns the entry distance when the ray overlaps `[0, tmax)`.
    pub fn hit(&self, ro: Vec3, inv_rd: Vec3, tmax: f32) -> Option<f32> {
        let t0 = (self.min - ro) * inv_rd;
        let t1 = (self.max - ro) * inv_rd;
        let tn = t0.min(t1).max_element();
        let tf = t0.max(t1).min_element();
        if tf >= tn.max(0.0) && tn < tmax {
            Some(tn)
        } else {
            None
        }
    }
}

/// Reciprocal direction without infinities (tiny components become +-1e8).
pub fn safe_inverse(d: Vec3) -> Vec3 {
    let inv = |x: f32| {
        if x.abs() < 1e-8 {
            if x < 0.0 {
                -1e8
            } else {
                1e8
            }
        } else {
            1.0 / x
        }
    };
    Vec3::new(inv(d.x), inv(d.y), inv(d.z))
}

/// Moller-Trumbore. Returns `(t, u, v)` for hits with `T_MIN < t < tmax`;
/// `u` weights `v0 + e1`, `v` weights `v0 + e2`.
pub fn ray_triangle(
    ro: Vec3,
    rd: Vec3,
    v0: Vec3,
    e1: Vec3,
    e2: Vec3,
    tmax: f32,
) -> Option<(f32, f32, f32)> {
    let p = rd.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let s = ro - v0;
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = rd.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    if t > T_MIN && t < tmax {
        Some((t, u, v))
    } else {
        None
    }
}
