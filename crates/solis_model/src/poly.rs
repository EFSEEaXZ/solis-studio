//! Indexed polygon mesh (quads, triangles, n-gons) for interactive Edit Mode modelling.
//! Keeps exact polygon topology across Extrude, Inset, Bevel, Loop Cut and Catmull-Clark
//! subdivision, and triangulates cleanly to [`solis_core::scene::Mesh`] for path tracing.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::f32::consts::{PI, TAU};

use glam::{Vec2, Vec3};
use solis_core::scene::Mesh;

/// Canonical undirected edge key (`a < b`).
#[inline]
pub fn edge_key(a: u32, b: u32) -> [u32; 2] {
    if a <= b {
        [a, b]
    } else {
        [b, a]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PolyMesh {
    pub vertices: Vec<Vec3>,
    /// Each face is an ordered CCW loop of >= 3 vertex indices.
    pub faces: Vec<Vec<u32>>,
    pub smooth: bool,
    /// User-marked UV seam edges (canonical `edge_key(a, b)`).
    pub seams: BTreeSet<[u32; 2]>,
}

impl PolyMesh {
    pub fn new(vertices: Vec<Vec3>, faces: Vec<Vec<u32>>, smooth: bool) -> Self {
        Self {
            vertices,
            faces,
            smooth,
            seams: BTreeSet::new(),
        }
    }

    /// Marks or clears UV seam flags on `edges`.
    pub fn mark_seams(&mut self, edges: &[[u32; 2]], marked: bool) {
        let nv = self.vertices.len() as u32;
        for &[a, b] in edges {
            if a >= nv || b >= nv || a == b {
                continue;
            }
            let k = edge_key(a, b);
            if marked {
                self.seams.insert(k);
            } else {
                self.seams.remove(&k);
            }
        }
    }

    /// Returns 3D endpoint pairs for all marked UV seams (for seam-aware LSCM unwrapping).
    pub fn seam_segments(&self) -> Vec<[Vec3; 2]> {
        self.seams
            .iter()
            .filter_map(|&[a, b]| {
                Some([
                    *self.vertices.get(a as usize)?,
                    *self.vertices.get(b as usize)?,
                ])
            })
            .collect()
    }

    /// Clean 6-quad cube centred at the origin.
    pub fn cube(size: Vec3) -> Self {
        let h = size.abs().max(Vec3::splat(1e-4)) * 0.5;
        let vertices = vec![
            Vec3::new(-h.x, -h.y, h.z),
            Vec3::new(h.x, -h.y, h.z),
            Vec3::new(h.x, h.y, h.z),
            Vec3::new(-h.x, h.y, h.z),
            Vec3::new(-h.x, -h.y, -h.z),
            Vec3::new(h.x, -h.y, -h.z),
            Vec3::new(h.x, h.y, -h.z),
            Vec3::new(-h.x, h.y, -h.z),
        ];
        let faces = vec![
            vec![0, 1, 2, 3], // +Z
            vec![5, 4, 7, 6], // -Z
            vec![4, 0, 3, 7], // -X
            vec![1, 5, 6, 2], // +X
            vec![3, 2, 6, 7], // +Y
            vec![4, 5, 1, 0], // -Y
        ];
        Self::new(vertices, faces, false)
    }

    /// Subdivided XZ quad grid centred at the origin (+Y normal).
    pub fn plane(size: [f32; 2], segs: [u32; 2]) -> Self {
        let nx = segs[0].clamp(1, 128) as usize;
        let nz = segs[1].clamp(1, 128) as usize;
        let sx = size[0].abs().max(1e-4);
        let sz = size[1].abs().max(1e-4);
        let mut vertices = Vec::with_capacity((nx + 1) * (nz + 1));
        for iz in 0..=nz {
            let vz = (iz as f32 / nz as f32 - 0.5) * sz;
            for ix in 0..=nx {
                let vx = (ix as f32 / nx as f32 - 0.5) * sx;
                vertices.push(Vec3::new(vx, 0.0, vz));
            }
        }
        let stride = nx + 1;
        let mut faces = Vec::with_capacity(nx * nz);
        for iz in 0..nz {
            for ix in 0..nx {
                let a = (iz * stride + ix) as u32;
                let b = a + 1;
                let c = ((iz + 1) * stride + ix + 1) as u32;
                let d = ((iz + 1) * stride + ix) as u32;
                // CCW from +Y: (x0,z0)->(x0,z1)->(x1,z1)->(x1,z0)
                faces.push(vec![a, d, c, b]);
            }
        }
        Self::new(vertices, faces, false)
    }

    /// Clean quad-sided cylinder with n-gon end caps along Y.
    pub fn cylinder(radius: f32, height: f32, segs: u32) -> Self {
        let n = segs.clamp(3, 128) as usize;
        let r = radius.abs().max(1e-4);
        let hh = height.abs().max(1e-4) * 0.5;
        let mut vertices = Vec::with_capacity(n * 2);
        for i in 0..n {
            let a = i as f32 * TAU / n as f32;
            vertices.push(Vec3::new(a.cos() * r, -hh, a.sin() * r));
        }
        for i in 0..n {
            let a = i as f32 * TAU / n as f32;
            vertices.push(Vec3::new(a.cos() * r, hh, a.sin() * r));
        }
        let mut faces = Vec::with_capacity(n + 2);
        for i in 0..n {
            let j = (i + 1) % n;
            // Outward CCW around +Y (cos a, sin a goes clockwise when viewed from +Y, so j->i is outward)
            faces.push(vec![j as u32, i as u32, (n + i) as u32, (n + j) as u32]);
        }
        // Top cap (+Y): reverse ring order for CCW from +Y
        faces.push((0..n).rev().map(|i| (n + i) as u32).collect());
        // Bottom cap (-Y): forward ring order for CCW from -Y
        faces.push((0..n).map(|i| i as u32).collect());
        Self::new(vertices, faces, false)
    }

    /// Quad-dominant UV sphere centred at the origin.
    pub fn uv_sphere(radius: f32, segs: u32, rings: u32) -> Self {
        let s = segs.clamp(4, 128) as usize;
        let r_cnt = rings.clamp(3, 64) as usize;
        let rad = radius.abs().max(1e-4);
        let mut vertices = Vec::with_capacity(2 + (r_cnt - 1) * s);
        vertices.push(Vec3::new(0.0, rad, 0.0)); // top pole = 0
        for ri in 1..r_cnt {
            let phi = ri as f32 * PI / r_cnt as f32;
            let y = rad * phi.cos();
            let rr = rad * phi.sin();
            for si in 0..s {
                let th = si as f32 * TAU / s as f32;
                vertices.push(Vec3::new(rr * th.cos(), y, rr * th.sin()));
            }
        }
        let bot = vertices.len() as u32;
        vertices.push(Vec3::new(0.0, -rad, 0.0));

        let ring_v = |ri: usize, si: usize| -> u32 { (1 + (ri - 1) * s + (si % s)) as u32 };
        let mut faces = Vec::new();
        for si in 0..s {
            faces.push(vec![0, ring_v(1, si + 1), ring_v(1, si)]);
        }
        for ri in 1..r_cnt - 1 {
            for si in 0..s {
                faces.push(vec![
                    ring_v(ri, si),
                    ring_v(ri, si + 1),
                    ring_v(ri + 1, si + 1),
                    ring_v(ri + 1, si),
                ]);
            }
        }
        for si in 0..s {
            faces.push(vec![ring_v(r_cnt - 1, si), ring_v(r_cnt - 1, si + 1), bot]);
        }
        Self::new(vertices, faces, true)
    }

    /// Converts a triangle [`Mesh`] into a welded [`PolyMesh`], merging adjacent coplanar
    /// triangle pairs into clean quads whenever convex.
    pub fn from_mesh(mesh: &Mesh) -> Self {
        if mesh.positions.is_empty() || mesh.indices.len() < 3 {
            return Self::new(Vec::new(), Vec::new(), mesh.normals.is_some());
        }
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for &p in &mesh.positions {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let diag = (hi - lo).length().max(1e-4);
        let cell = (diag * 1e-5).max(1e-7);
        let inv = 1.0 / cell;
        let cell2 = cell * cell;

        let mut lut: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
        let mut vertices: Vec<Vec3> = Vec::with_capacity(mesh.positions.len());
        let mut vmap = Vec::with_capacity(mesh.positions.len());
        for &p in &mesh.positions {
            let (gx, gy, gz) = (
                (p.x * inv).floor() as i64,
                (p.y * inv).floor() as i64,
                (p.z * inv).floor() as i64,
            );
            let mut found = None;
            'cell: for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(b) = lut.get(&(gx + dx, gy + dy, gz + dz)) {
                            for &c in b {
                                if vertices[c].distance_squared(p) <= cell2 {
                                    found = Some(c);
                                    break 'cell;
                                }
                            }
                        }
                    }
                }
            }
            let idx = match found {
                Some(i) => i,
                None => {
                    let i = vertices.len();
                    vertices.push(p);
                    lut.entry((gx, gy, gz)).or_default().push(i);
                    i
                }
            };
            vmap.push(idx as u32);
        }

        let mut tris: Vec<[u32; 3]> = Vec::with_capacity(mesh.indices.len() / 3);
        for chunk in mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = chunk.map(|i| vmap.get(i as usize).copied().unwrap_or(0));
            if a != b && b != c && c != a {
                tris.push([a, b, c]);
            }
        }

        // Pair coplanar convex adjacent triangles into quads (longest shared diagonal first).
        let mut edge_to_tris: BTreeMap<[u32; 2], Vec<usize>> = BTreeMap::new();
        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            for e in [edge_key(a, b), edge_key(b, c), edge_key(c, a)] {
                edge_to_tris.entry(e).or_default().push(ti);
            }
        }
        let tri_normal = |t: [u32; 3]| -> Option<Vec3> {
            let (a, b, c) = (
                vertices[t[0] as usize],
                vertices[t[1] as usize],
                vertices[t[2] as usize],
            );
            (b - a).cross(c - a).try_normalize()
        };
        let mut candidates: Vec<(f32, [u32; 2], usize, usize)> = Vec::new();
        for (e, list) in &edge_to_tris {
            if list.len() == 2 {
                let (t0, t1) = (list[0], list[1]);
                if let (Some(n0), Some(n1)) = (tri_normal(tris[t0]), tri_normal(tris[t1])) {
                    if n0.dot(n1) > 0.999 {
                        let len2 =
                            vertices[e[0] as usize].distance_squared(vertices[e[1] as usize]);
                        candidates.push((len2, *e, t0, t1));
                    }
                }
            }
        }
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut used = vec![false; tris.len()];
        let mut faces: Vec<Vec<u32>> = Vec::with_capacity(tris.len());
        for (_, e, t0, t1) in candidates {
            if used[t0] || used[t1] {
                continue;
            }
            if let Some(quad) = merge_tri_pair(tris[t0], tris[t1], e, &vertices) {
                used[t0] = true;
                used[t1] = true;
                faces.push(quad);
            }
        }
        for (ti, &t) in tris.iter().enumerate() {
            if !used[ti] {
                faces.push(t.to_vec());
            }
        }
        Self::new(vertices, faces, mesh.normals.is_some())
    }

    pub fn face_normal(&self, fi: usize) -> Vec3 {
        let Some(f) = self.faces.get(fi) else {
            return Vec3::Y;
        };
        if f.len() < 3 {
            return Vec3::Y;
        }
        // Newell's method handles n-gons cleanly.
        let mut n = Vec3::ZERO;
        for i in 0..f.len() {
            let a = self.vertices[f[i] as usize];
            let b = self.vertices[f[(i + 1) % f.len()] as usize];
            n.x += (a.y - b.y) * (a.z + b.z);
            n.y += (a.z - b.z) * (a.x + b.x);
            n.z += (a.x - b.x) * (a.y + b.y);
        }
        n.try_normalize().unwrap_or(Vec3::Y)
    }

    pub fn face_center(&self, fi: usize) -> Vec3 {
        let Some(f) = self.faces.get(fi) else {
            return Vec3::ZERO;
        };
        if f.is_empty() {
            return Vec3::ZERO;
        }
        let sum: Vec3 = f.iter().map(|&v| self.vertices[v as usize]).sum();
        sum / f.len() as f32
    }

    /// Deterministic sorted list of unique undirected edges.
    pub fn edges(&self) -> Vec<[u32; 2]> {
        let mut set = BTreeSet::new();
        for f in &self.faces {
            for i in 0..f.len() {
                set.insert(edge_key(f[i], f[(i + 1) % f.len()]));
            }
        }
        set.into_iter().collect()
    }

    /// Map from canonical edge `[min, max]` to incident face indices.
    pub fn edge_faces(&self) -> BTreeMap<[u32; 2], Vec<usize>> {
        let mut map: BTreeMap<[u32; 2], Vec<usize>> = BTreeMap::new();
        for (fi, f) in self.faces.iter().enumerate() {
            for i in 0..f.len() {
                map.entry(edge_key(f[i], f[(i + 1) % f.len()]))
                    .or_default()
                    .push(fi);
            }
        }
        map
    }

    /// True when every directed face half-edge `(a, b)` has an exact twin `(b, a)` once.
    pub fn is_closed(&self) -> bool {
        if self.faces.is_empty() {
            return false;
        }
        let mut counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for f in &self.faces {
            if f.len() < 3 {
                return false;
            }
            for i in 0..f.len() {
                *counts.entry((f[i], f[(i + 1) % f.len()])).or_insert(0) += 1;
            }
        }
        counts
            .iter()
            .all(|(&(a, b), &c)| c == 1 && counts.get(&(b, a)) == Some(&1))
    }

    /// Triangulates into a renderable [`Mesh`] with normals and triplanar box UVs.
    pub fn to_mesh(&self, name: &str, material: u32) -> Mesh {
        if self.smooth {
            self.to_smooth_mesh(name, material)
        } else {
            self.to_flat_mesh(name, material)
        }
    }

    fn to_smooth_mesh(&self, name: &str, material: u32) -> Mesh {
        let mut indices = Vec::with_capacity(self.faces.len() * 6);
        let mut norms = vec![Vec3::ZERO; self.vertices.len()];
        for f in &self.faces {
            triangulate_face(f, &self.vertices, |a, b, c| {
                indices.extend_from_slice(&[a, b, c]);
                let fn_ = (self.vertices[b as usize] - self.vertices[a as usize])
                    .cross(self.vertices[c as usize] - self.vertices[a as usize]);
                norms[a as usize] += fn_;
                norms[b as usize] += fn_;
                norms[c as usize] += fn_;
            });
        }
        let normals: Vec<Vec3> = norms
            .into_iter()
            .map(|n| n.try_normalize().unwrap_or(Vec3::Y))
            .collect();
        let uvs: Vec<Vec2> = self
            .vertices
            .iter()
            .zip(&normals)
            .map(|(&p, &n)| box_uv(p, n))
            .collect();
        Mesh {
            name: name.to_owned(),
            positions: self.vertices.clone(),
            normals: Some(normals),
            uvs: Some(uvs),
            tangents: None,
            indices,
            material,
        }
    }

    fn to_flat_mesh(&self, name: &str, material: u32) -> Mesh {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        for (fi, f) in self.faces.iter().enumerate() {
            if f.len() < 3 {
                continue;
            }
            let n = self.face_normal(fi);
            let base = positions.len() as u32;
            for &vi in f {
                let p = self.vertices[vi as usize];
                positions.push(p);
                normals.push(n);
                uvs.push(box_uv(p, n));
            }
            let local: Vec<u32> = (0..f.len() as u32).map(|k| base + k).collect();
            triangulate_face(&local, &positions, |a, b, c| {
                indices.extend_from_slice(&[a, b, c]);
            });
        }
        Mesh {
            name: name.to_owned(),
            positions,
            normals: Some(normals),
            uvs: Some(uvs),
            tangents: None,
            indices,
            material,
        }
    }
}

fn box_uv(p: Vec3, n: Vec3) -> Vec2 {
    let a = n.abs();
    if a.x >= a.y && a.x >= a.z {
        Vec2::new(p.z, p.y)
    } else if a.y >= a.z {
        Vec2::new(p.x, p.z)
    } else {
        Vec2::new(p.x, p.y)
    }
}

fn triangulate_face(f: &[u32], verts: &[Vec3], mut emit: impl FnMut(u32, u32, u32)) {
    match f.len() {
        0..=2 => {}
        3 => emit(f[0], f[1], f[2]),
        4 => {
            // Split along the shorter diagonal for better triangle aspect ratios.
            let d02 = verts[f[0] as usize].distance_squared(verts[f[2] as usize]);
            let d13 = verts[f[1] as usize].distance_squared(verts[f[3] as usize]);
            if d02 <= d13 {
                emit(f[0], f[1], f[2]);
                emit(f[0], f[2], f[3]);
            } else {
                emit(f[1], f[2], f[3]);
                emit(f[1], f[3], f[0]);
            }
        }
        _ => {
            // Project arbitrary (possibly non-convex) n-gon onto its Newell normal plane
            // and triangulate cleanly via 2D ear-clipping.
            let mut n = Vec3::ZERO;
            for i in 0..f.len() {
                let a = verts[f[i] as usize];
                let b = verts[f[(i + 1) % f.len()] as usize];
                n += (a - b).cross(a + b);
            }
            let n = n.normalize_or(Vec3::Y);
            let u = n.any_orthonormal_vector();
            let v = n.cross(u);
            let o = verts[f[0] as usize];
            let pts2: Vec<Vec2> = f
                .iter()
                .map(|&vi| {
                    let d = verts[vi as usize] - o;
                    Vec2::new(d.dot(u), d.dot(v))
                })
                .collect();
            for [a, b, c] in crate::poly_gen::ear_clip_2d(&pts2) {
                emit(f[a], f[b], f[c]);
            }
        }
    }
}

fn merge_tri_pair(
    t0: [u32; 3],
    t1: [u32; 3],
    shared: [u32; 2],
    verts: &[Vec3],
) -> Option<Vec<u32>> {
    // Find directed edge (u -> v) in t0 that matches `shared` and opposite vertex `o0`.
    let mut dir = None;
    let mut o0 = 0u32;
    for i in 0..3 {
        let a = t0[i];
        let b = t0[(i + 1) % 3];
        if edge_key(a, b) == shared {
            dir = Some((a, b));
            o0 = t0[(i + 2) % 3];
            break;
        }
    }
    let (u, v) = dir?;
    // Opposite vertex `o1` in t1 must not be on `shared`, and t1 must traverse (v -> u).
    let mut o1 = None;
    for i in 0..3 {
        if t1[i] == v && t1[(i + 1) % 3] == u {
            o1 = Some(t1[(i + 2) % 3]);
            break;
        }
    }
    let o1 = o1?;
    if o0 == o1 {
        return None;
    }
    let quad = [u, o1, v, o0];
    // Verify convexity: all 4 corner cross products point along the same normal.
    let n = (verts[v as usize] - verts[u as usize])
        .cross(verts[o0 as usize] - verts[u as usize])
        .try_normalize()?;
    for i in 0..4 {
        let p0 = verts[quad[i] as usize];
        let p1 = verts[quad[(i + 1) % 4] as usize];
        let p2 = verts[quad[(i + 2) % 4] as usize];
        if (p1 - p0).cross(p2 - p1).dot(n) <= 1e-8 {
            return None;
        }
    }
    Some(quad.to_vec())
}
