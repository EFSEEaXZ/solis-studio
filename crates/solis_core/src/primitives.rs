//! Procedural mesh builders. CCW winding = front face (same as glTF and Blender).

use std::f32::consts::{PI, TAU};

use glam::{Quat, Vec3};

use crate::scene::Mesh;

/// Quad from four corners listed counter-clockwise as seen from the front.
pub fn quad(name: &str, corners: [Vec3; 4], material: u32) -> Mesh {
    Mesh {
        name: name.to_owned(),
        positions: corners.to_vec(),
        normals: None,
        uvs: None,
        tangents: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        material,
    }
}

/// Box corner `i` has bit0 = +x, bit1 = +y, bit2 = +z. Faces are outward CCW.
const BOX_FACES: [[u32; 4]; 6] = [
    [0, 4, 6, 2], // -x
    [1, 3, 7, 5], // +x
    [0, 1, 5, 4], // -y
    [2, 6, 7, 3], // +y
    [0, 2, 3, 1], // -z
    [4, 5, 7, 6], // +z
];
const BOX_BOTTOM: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoxSpec {
    pub center: Vec3,
    pub half: Vec3,
    pub yaw_deg: f32,
    /// Skip the -y face (box resting on a floor; avoids coplanar faces).
    pub open_bottom: bool,
}

/// Flat-shaded box rotated around +Y.
pub fn oriented_box(name: &str, spec: &BoxSpec, material: u32) -> Mesh {
    let rot = Quat::from_rotation_y(spec.yaw_deg.to_radians());
    let sign = |bit: bool| if bit { 1.0 } else { -1.0 };
    let positions = (0..8u32)
        .map(|i| {
            let s = Vec3::new(sign(i & 1 != 0), sign(i & 2 != 0), sign(i & 4 != 0));
            spec.center + rot * (s * spec.half)
        })
        .collect();
    let mut indices = Vec::with_capacity(36);
    for (f, face) in BOX_FACES.iter().enumerate() {
        if spec.open_bottom && f == BOX_BOTTOM {
            continue;
        }
        let [a, b, c, d] = *face;
        indices.extend_from_slice(&[a, b, c, a, c, d]);
    }
    Mesh {
        name: name.to_owned(),
        positions,
        normals: None,
        uvs: None,
        tangents: None,
        indices,
        material,
    }
}

/// Smooth UV sphere with analytic normals; pole triangles are emitted once.
pub fn uv_sphere(
    name: &str,
    center: Vec3,
    radius: f32,
    segments: u32,
    rings: u32,
    material: u32,
) -> Mesh {
    let segments = segments.max(3);
    let rings = rings.max(2);
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    for i in 0..=rings {
        let theta = PI * i as f32 / rings as f32;
        for j in 0..=segments {
            let phi = TAU * j as f32 / segments as f32;
            let n = Vec3::new(
                theta.sin() * phi.cos(),
                theta.cos(),
                theta.sin() * phi.sin(),
            );
            positions.push(center + n * radius);
            normals.push(n);
        }
    }
    let stride = segments + 1;
    let mut indices = Vec::new();
    for i in 0..rings {
        for j in 0..segments {
            let a = i * stride + j;
            let b = a + stride;
            let c = b + 1;
            let d = a + 1;
            if i != 0 {
                indices.extend_from_slice(&[a, d, c]);
            }
            if i != rings - 1 {
                indices.extend_from_slice(&[a, c, b]);
            }
        }
    }
    Mesh {
        name: name.to_owned(),
        positions,
        normals: Some(normals),
        uvs: None,
        tangents: None,
        indices,
        material,
    }
}
