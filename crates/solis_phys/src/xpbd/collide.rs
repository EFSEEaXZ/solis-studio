//! Particle collisions: analytic shapes (plane, sphere, capsule, oriented box, convex hull)
//! and static triangle meshes in a uniform grid. Particles are spheres of radius
//! `thickness`; contacts are resolved positionally with static / kinetic friction on the
//! substep displacement (Macklin et al. 2014 "Unified particle physics").

use std::sync::Arc;

use glam::{Quat, Vec3};

use crate::hull::ConvexHull;

/// A collision shape for deformable particles, in world space.
#[derive(Debug, Clone)]
pub enum Collider {
    /// Solid half-space `normal . x <= offset`.
    Plane {
        normal: Vec3,
        offset: f32,
    },
    Sphere {
        centre: Vec3,
        radius: f32,
    },
    Capsule {
        a: Vec3,
        b: Vec3,
        radius: f32,
    },
    Box {
        centre: Vec3,
        rot: Quat,
        half: Vec3,
    },
    Convex {
        pos: Vec3,
        rot: Quat,
        hull: Arc<ConvexHull>,
    },
}

/// Contact of a particle with a shape: outward normal and penetration depth (> 0).
#[derive(Debug, Clone, Copy)]
pub struct Contact {
    pub normal: Vec3,
    pub depth: f32,
}

fn sphere_contact(p: Vec3, c: Vec3, r: f32) -> Option<Contact> {
    let d = p - c;
    let len = d.length();
    if len >= r {
        return None;
    }
    let normal = if len > 1e-9 { d / len } else { Vec3::Y };
    Some(Contact {
        normal,
        depth: r - len,
    })
}

impl Collider {
    /// Contact for a particle at `p` with radius `r`.
    pub fn contact(&self, p: Vec3, r: f32) -> Option<Contact> {
        match self {
            Collider::Plane { normal, offset } => {
                let d = normal.dot(p) - offset;
                (d < r).then_some(Contact {
                    normal: *normal,
                    depth: r - d,
                })
            }
            Collider::Sphere { centre, radius } => sphere_contact(p, *centre, radius + r),
            Collider::Capsule { a, b, radius } => {
                let ab = *b - *a;
                let t = ((p - *a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
                sphere_contact(p, *a + ab * t, radius + r)
            }
            Collider::Box { centre, rot, half } => box_contact(p, *centre, *rot, *half, r),
            Collider::Convex { pos, rot, hull } => convex_contact(p, *pos, *rot, hull, r),
        }
    }
}

fn box_contact(p: Vec3, centre: Vec3, rot: Quat, half: Vec3, r: f32) -> Option<Contact> {
    let inv = rot.inverse();
    let q = inv * (p - centre);
    let d = q.abs() - half;
    let outside = d.max(Vec3::ZERO);
    let out_len = outside.length();
    if out_len > 0.0 {
        if out_len >= r {
            return None;
        }
        let local = outside * q.signum() / out_len;
        return Some(Contact {
            normal: rot * local,
            depth: r - out_len,
        });
    }
    // Inside: leave through the nearest face.
    let axis = if d.x >= d.y && d.x >= d.z {
        0
    } else if d.y >= d.z {
        1
    } else {
        2
    };
    let mut local = Vec3::ZERO;
    local[axis] = if q[axis] >= 0.0 { 1.0 } else { -1.0 };
    Some(Contact {
        normal: rot * local,
        depth: r - d[axis],
    })
}

fn convex_contact(p: Vec3, pos: Vec3, rot: Quat, hull: &ConvexHull, r: f32) -> Option<Contact> {
    let q = rot.inverse() * (p - pos);
    let mut best: Option<(f32, Vec3)> = None;
    for f in &hull.faces {
        let s = f.normal.dot(q) - f.offset;
        if s >= r {
            return None;
        }
        if best.is_none_or(|(b, _)| s > b) {
            best = Some((s, f.normal));
        }
    }
    let (s, n) = best?;
    Some(Contact {
        normal: rot * n,
        depth: r - s,
    })
}

/// Closest point on triangle `abc` to `p` (Ericson, Real-Time Collision Detection 5.1.5).
pub fn closest_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

/// Static triangle mesh (world space, CCW outward) in a uniform grid. Triangles are
/// binned with their bounds inflated by `margin`, so a particle of radius <= margin only
/// has to look at its own cell.
#[derive(Debug, Clone, Default)]
pub struct StaticMesh {
    pub positions: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
    normals: Vec<Vec3>,
    lo: Vec3,
    cell: f32,
    dims: [usize; 3],
    start: Vec<u32>,
    items: Vec<u32>,
    pub friction: f32,
}

const MAX_CELLS_PER_AXIS: usize = 64;

impl StaticMesh {
    pub fn new(positions: Vec<Vec3>, indices: &[u32], margin: f32, friction: f32) -> Self {
        let n = positions.len() as u32;
        let tris: Vec<[u32; 3]> = indices
            .as_chunks::<3>()
            .0
            .iter()
            .copied()
            .filter(|t| t.iter().all(|&i| i < n))
            .collect();
        let normals = tris
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| positions[i as usize]);
                (b - a).cross(c - a).normalize_or_zero()
            })
            .collect();
        let mut m = Self {
            positions,
            tris,
            normals,
            friction,
            ..Self::default()
        };
        m.bin(margin.max(1e-4));
        m
    }

    fn tri_bounds(&self, t: usize, margin: f32) -> (Vec3, Vec3) {
        let [a, b, c] = self.tris[t].map(|i| self.positions[i as usize]);
        (a.min(b).min(c) - margin, a.max(b).max(c) + margin)
    }

    fn bin(&mut self, margin: f32) {
        if self.tris.is_empty() {
            return;
        }
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        let mut avg = 0.0;
        for t in 0..self.tris.len() {
            let (a, b) = self.tri_bounds(t, margin);
            lo = lo.min(a);
            hi = hi.max(b);
            avg += (b - a).max_element();
        }
        avg /= self.tris.len() as f32;
        let ext = (hi - lo).max(Vec3::splat(1e-4));
        let cell = avg
            .max(ext.max_element() / MAX_CELLS_PER_AXIS as f32)
            .max(1e-4);
        let dims = (ext / cell).ceil().as_uvec3().max(glam::UVec3::ONE);
        self.dims = [dims.x as usize, dims.y as usize, dims.z as usize];
        self.lo = lo;
        self.cell = cell;
        let total = self.dims[0] * self.dims[1] * self.dims[2];
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); total];
        for t in 0..self.tris.len() {
            let (a, b) = self.tri_bounds(t, margin);
            let (ca, cb) = (self.cell_of(a), self.cell_of(b));
            for z in ca[2]..=cb[2] {
                for y in ca[1]..=cb[1] {
                    for x in ca[0]..=cb[0] {
                        lists[self.flat([x, y, z])].push(t as u32);
                    }
                }
            }
        }
        self.start = Vec::with_capacity(total + 1);
        self.items.clear();
        for l in &lists {
            self.start.push(self.items.len() as u32);
            self.items.extend_from_slice(l);
        }
        self.start.push(self.items.len() as u32);
    }

    fn cell_of(&self, p: Vec3) -> [usize; 3] {
        let c = ((p - self.lo) / self.cell).floor();
        let clamp = |v: f32, n: usize| (v.max(0.0) as usize).min(n.saturating_sub(1));
        [
            clamp(c.x, self.dims[0]),
            clamp(c.y, self.dims[1]),
            clamp(c.z, self.dims[2]),
        ]
    }

    fn flat(&self, c: [usize; 3]) -> usize {
        (c[2] * self.dims[1] + c[1]) * self.dims[0] + c[0]
    }

    /// Deepest contact of a particle of radius `r` (<= the build margin) at `p`.
    pub fn contact(&self, p: Vec3, r: f32) -> Option<Contact> {
        if self.start.is_empty() {
            return None;
        }
        let rel = (p - self.lo) / self.cell;
        let d = self.dims;
        if rel.min_element() < 0.0
            || rel.x >= d[0] as f32
            || rel.y >= d[1] as f32
            || rel.z >= d[2] as f32
        {
            return None;
        }
        let c = self.flat(self.cell_of(p));
        let (s, e) = (self.start[c] as usize, self.start[c + 1] as usize);
        let mut best: Option<Contact> = None;
        for &t in self.items.get(s..e).unwrap_or(&[]) {
            let t = t as usize;
            let [a, b, cc] = self.tris[t].map(|i| self.positions[i as usize]);
            let q = closest_on_triangle(p, a, b, cc);
            let v = p - q;
            let dist = v.length();
            if dist >= r {
                continue;
            }
            let fnorm = self.normals[t];
            // Front side: push along the separation; behind the face: out through it.
            let (normal, depth) = if v.dot(fnorm) >= 0.0 && dist > 1e-7 {
                (v / dist, r - dist)
            } else {
                (fnorm, r + dist)
            };
            if best.is_none_or(|b| depth > b.depth) {
                best = Some(Contact { normal, depth });
            }
        }
        best
    }
}
