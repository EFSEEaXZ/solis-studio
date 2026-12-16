//! CPU ray picking for the editor: camera rays that match the GPU kernel's pinhole model,
//! world-to-pixel projection for overlays, and a BVH over the visible nodes that maps a hit
//! triangle back to its node.

use glam::{Vec2, Vec3};

use crate::bvh::Bvh;
use crate::graph::SceneGraph;
use crate::scene::{Camera, Triangle};

/// Ray through the continuous pixel position `(px, py)` (pixel centres at +0.5), same
/// mapping as `radiance()` in trace.wgsl.
pub fn camera_ray(cam: &Camera, width: f32, height: f32, px: f32, py: f32) -> (Vec3, Vec3) {
    let (r, u, f) = cam.basis();
    let tan = (cam.vfov_deg.to_radians() * 0.5).tan();
    let aspect = width / height.max(1.0);
    let sx = px / width.max(1.0) * 2.0 - 1.0;
    let sy = 1.0 - py / height.max(1.0) * 2.0;
    let rd = (f + r * (sx * tan * aspect) + u * (sy * tan)).normalize_or(f);
    (cam.position, rd)
}

/// Pixel position of `p`, or `None` when it is behind (or on) the camera plane.
pub fn project(cam: &Camera, width: f32, height: f32, p: Vec3) -> Option<Vec2> {
    let (r, u, f) = cam.basis();
    let d = p - cam.position;
    let z = d.dot(f);
    if z <= 1e-5 {
        return None;
    }
    let tan = (cam.vfov_deg.to_radians() * 0.5).tan();
    let aspect = width / height.max(1.0);
    let sx = d.dot(r) / (z * tan * aspect);
    let sy = d.dot(u) / (z * tan);
    Some(Vec2::new(
        (sx + 1.0) * 0.5 * width,
        (1.0 - sy) * 0.5 * height,
    ))
}

/// Orthographic camera ray matching `trace.wgsl` when `ortho_half_h > 0`.
pub fn camera_ray_ortho(
    cam: &Camera,
    width: f32,
    height: f32,
    ortho_half_h: f32,
    px: f32,
    py: f32,
) -> (Vec3, Vec3) {
    let (r, u, f) = cam.basis();
    let aspect = width / height.max(1.0);
    let sx = px / width.max(1.0) * 2.0 - 1.0;
    let sy = 1.0 - py / height.max(1.0) * 2.0;
    let ro = cam.position + r * (sx * ortho_half_h * aspect) + u * (sy * ortho_half_h);
    (ro, f)
}

/// Orthographic projection of `p` to physical viewport pixels.
pub fn project_ortho(
    cam: &Camera,
    width: f32,
    height: f32,
    ortho_half_h: f32,
    p: Vec3,
) -> Option<Vec2> {
    let (r, u, _) = cam.basis();
    let d = p - cam.position;
    let hh = ortho_half_h.max(1e-5);
    let aspect = width / height.max(1.0);
    let sx = d.dot(r) / (hh * aspect);
    let sy = d.dot(u) / hh;
    Some(Vec2::new(
        (sx + 1.0) * 0.5 * width,
        (1.0 - sy) * 0.5 * height,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickHit {
    pub node: usize,
    pub t: f32,
    pub point: Vec3,
}

/// World-space triangles of all visible nodes with a BVH and the owning node per triangle.
#[derive(Debug, Clone, Default)]
pub struct PickIndex {
    tris: Vec<Triangle>,
    node_of: Vec<u32>,
    bvh: Bvh,
}

impl PickIndex {
    pub fn build(graph: &SceneGraph) -> Self {
        let mut tris = Vec::new();
        let mut node_of = Vec::new();
        for (i, n) in graph.nodes.iter().enumerate() {
            if !n.visible {
                continue;
            }
            let t = graph.world_triangles(i);
            node_of.extend(std::iter::repeat_n(i as u32, t.len()));
            tris.extend(t);
        }
        let bvh = Bvh::build(&tris);
        Self { tris, node_of, bvh }
    }

    pub fn triangles(&self) -> usize {
        self.tris.len()
    }

    /// Closest visible node along the ray.
    pub fn pick(&self, ro: Vec3, rd: Vec3) -> Option<PickHit> {
        let (t, tri) = self.bvh.intersect(&self.tris, ro, rd, f32::INFINITY)?;
        let node = *self.node_of.get(tri)? as usize;
        Some(PickHit {
            node,
            t,
            point: ro + rd * t,
        })
    }
}
