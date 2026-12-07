//! Simple closed test/demo meshes.

use std::collections::BTreeMap;

use glam::Vec3;

use crate::mesh::TriMesh;

/// Index of the cuboid corner with sign bits (x: bit 0, y: bit 1, z: bit 2).
pub(crate) fn corner(h: Vec3, i: u32) -> Vec3 {
    let s = |bit: u32| if i & bit != 0 { 1.0 } else { -1.0 };
    Vec3::new(h.x * s(1), h.y * s(2), h.z * s(4))
}

/// Cyclic corner quads of a cuboid (orientation fixed up by callers).
pub(crate) const CUBOID_QUADS: [[u32; 4]; 6] = [
    [0, 2, 6, 4],
    [1, 3, 7, 5],
    [0, 1, 5, 4],
    [2, 3, 7, 6],
    [0, 1, 3, 2],
    [4, 5, 7, 6],
];

/// Closed axis-aligned box centred on the origin.
pub fn box_mesh(half: Vec3) -> TriMesh {
    let positions: Vec<Vec3> = (0..8).map(|i| corner(half, i)).collect();
    let mut indices = Vec::with_capacity(36);
    for q in CUBOID_QUADS {
        indices.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
    }
    orient_outward(&positions, &mut indices);
    TriMesh { positions, indices }
}

/// Geodesic sphere (subdivided icosahedron) centred on the origin.
pub fn icosphere(radius: f32, subdivisions: u32) -> TriMesh {
    let t = (1.0 + 5.0f32.sqrt()) * 0.5;
    let mut positions: Vec<Vec3> = [
        (-1.0, t, 0.0),
        (1.0, t, 0.0),
        (-1.0, -t, 0.0),
        (1.0, -t, 0.0),
        (0.0, -1.0, t),
        (0.0, 1.0, t),
        (0.0, -1.0, -t),
        (0.0, 1.0, -t),
        (t, 0.0, -1.0),
        (t, 0.0, 1.0),
        (-t, 0.0, -1.0),
        (-t, 0.0, 1.0),
    ]
    .iter()
    .map(|&(x, y, z)| Vec3::new(x, y, z).normalize() * radius)
    .collect();
    let mut faces: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..subdivisions {
        let mut cache: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut next = Vec::with_capacity(faces.len() * 4);
        for [a, b, c] in faces {
            let ab = midpoint(&mut positions, &mut cache, a, b, radius);
            let bc = midpoint(&mut positions, &mut cache, b, c, radius);
            let ca = midpoint(&mut positions, &mut cache, c, a, radius);
            next.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        faces = next;
    }
    let mut indices: Vec<u32> = faces.into_iter().flatten().collect();
    orient_outward(&positions, &mut indices);
    TriMesh { positions, indices }
}

fn midpoint(
    positions: &mut Vec<Vec3>,
    cache: &mut BTreeMap<(u32, u32), u32>,
    a: u32,
    b: u32,
    radius: f32,
) -> u32 {
    let key = (a.min(b), a.max(b));
    if let Some(&i) = cache.get(&key) {
        return i;
    }
    let pa = positions.get(a as usize).copied().unwrap_or(Vec3::ZERO);
    let pb = positions.get(b as usize).copied().unwrap_or(Vec3::ZERO);
    let p = ((pa + pb) * 0.5).normalize_or_zero() * radius;
    positions.push(p);
    let i = (positions.len() - 1) as u32;
    cache.insert(key, i);
    i
}

/// Flips triangles of an origin-centred convex mesh so they face outward.
fn orient_outward(positions: &[Vec3], indices: &mut [u32]) {
    let (tris, _) = indices.as_chunks_mut::<3>();
    for t in tris {
        let p = |i: u32| positions.get(i as usize).copied().unwrap_or(Vec3::ZERO);
        let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
        if (b - a).cross(c - a).dot(a + b + c) < 0.0 {
            t.swap(1, 2);
        }
    }
}
