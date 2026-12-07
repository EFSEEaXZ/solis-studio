//! Incremental surface nets over the brick volume. Each chunk belongs to one brick key and
//! owns the cells whose minimum corner lies in that brick plus the quads of the sign-changing
//! lattice edges that start there. A vertex depends only on its cell's 8 corners (mean edge
//! crossing) and its normal on the central-difference gradients at those corners, so a
//! chunk computed alone equals the same chunk of a full remesh: editing a brick re-meshes
//! the 27 chunks around it and the assembled mesh is stitched by global cell keys.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use glam::{IVec3, Vec2, Vec3};
use solis_core::scene::Mesh;

use crate::par::par_map;
use crate::volume::{key_vec, Block, BrickKey, Volume, BRICK};

const OFF: i32 = 1 << 20;

/// Multiplicative hash for packed cell keys (much faster than SipHash; lookups only, so
/// the output order never depends on it).
#[derive(Default)]
struct CellHasher(u64);

impl Hasher for CellHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(*b)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }

    fn write_u64(&mut self, k: u64) {
        self.0 = (k ^ (k >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

type CellMap = HashMap<u64, u32, BuildHasherDefault<CellHasher>>;

/// Global cell coordinate packed into 63 bits (21 per axis).
pub fn cell_key(c: IVec3) -> u64 {
    let f = |v: i32| ((v + OFF) as u32 as u64) & 0x1F_FFFF;
    f(c.x) | (f(c.y) << 21) | (f(c.z) << 42)
}

const CORNERS: [[i32; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];
const EDGES: [[usize; 2]; 12] = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
    [0, 2],
    [1, 3],
    [4, 6],
    [5, 7],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Chunk {
    pub cells: Vec<u64>,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Cell keys of each quad, outward counter-clockwise.
    pub quads: Vec<[u64; 4]>,
}

fn grad(b: &Block, l: IVec3) -> Vec3 {
    Vec3::new(
        b.at(l + IVec3::X) - b.at(l - IVec3::X),
        b.at(l + IVec3::Y) - b.at(l - IVec3::Y),
        b.at(l + IVec3::Z) - b.at(l - IVec3::Z),
    )
}

fn cell_vertex(b: &Block, l: IVec3) -> Option<(Vec3, Vec3)> {
    let d = CORNERS.map(|c| b.at(l + IVec3::from_array(c)));
    let neg = d.iter().filter(|&&x| x < 0.0).count();
    if neg == 0 || neg == 8 {
        return None;
    }
    let (mut sum, mut cnt) = (Vec3::ZERO, 0.0f32);
    for [a, e] in EDGES {
        if (d[a] < 0.0) != (d[e] < 0.0) {
            let t = d[a] / (d[a] - d[e]);
            let (pa, pe) = (
                IVec3::from_array(CORNERS[a]).as_vec3(),
                IVec3::from_array(CORNERS[e]).as_vec3(),
            );
            sum += pa + (pe - pa) * t;
            cnt += 1.0;
        }
    }
    let f = sum / cnt;
    let mut n = Vec3::ZERO;
    for c in CORNERS {
        let cv = IVec3::from_array(c).as_vec3();
        let w = (Vec3::ONE - cv + (cv * 2.0 - Vec3::ONE) * f).element_product();
        n += grad(b, l + IVec3::from_array(c)) * w;
    }
    Some((f, n.try_normalize().unwrap_or(Vec3::Y)))
}

/// Meshes the cells and edges owned by brick `key`.
pub fn mesh_chunk(vol: &Volume, key: BrickKey) -> Chunk {
    let min = key_vec(key) * BRICK - IVec3::ONE;
    let b = vol.gather(min, IVec3::splat(BRICK + 3));
    let v = vol.voxel();
    let mut chunk = Chunk::default();
    for z in 1..=BRICK {
        for y in 1..=BRICK {
            for x in 1..=BRICK {
                let l = IVec3::new(x, y, z);
                if let Some((f, n)) = cell_vertex(&b, l) {
                    let g = min + l;
                    chunk.cells.push(cell_key(g));
                    chunk.positions.push((g.as_vec3() + f) * v);
                    chunk.normals.push(n);
                }
            }
        }
    }
    for z in 1..=BRICK {
        for y in 1..=BRICK {
            for x in 1..=BRICK {
                let l = IVec3::new(x, y, z);
                let inside = b.at(l) < 0.0;
                let g = min + l;
                let c = |dx: i32, dy: i32, dz: i32| cell_key(g + IVec3::new(dx, dy, dz));
                for axis in 0..3 {
                    let mut e = IVec3::ZERO;
                    e[axis] = 1;
                    if (b.at(l + e) < 0.0) == inside {
                        continue;
                    }
                    let mut q = match axis {
                        0 => [c(0, -1, -1), c(0, 0, -1), c(0, 0, 0), c(0, -1, 0)],
                        1 => [c(-1, 0, -1), c(-1, 0, 0), c(0, 0, 0), c(0, 0, -1)],
                        _ => [c(-1, -1, 0), c(0, -1, 0), c(0, 0, 0), c(-1, 0, 0)],
                    };
                    if !inside {
                        q.reverse();
                    }
                    chunk.quads.push(q);
                }
            }
        }
    }
    chunk
}

fn box_uv(p: Vec3, n: Vec3) -> Vec2 {
    let a = n.abs();
    if a.x >= a.y && a.x >= a.z {
        Vec2::new(p.z * n.x.signum(), p.y)
    } else if a.y >= a.z {
        Vec2::new(p.x, p.z * n.y.signum())
    } else {
        Vec2::new(-p.x * n.z.signum(), p.y)
    }
}

/// Per-brick mesh chunks plus the set of chunks waiting to be re-meshed.
#[derive(Debug, Clone, Default)]
pub struct Remesher {
    chunks: BTreeMap<BrickKey, Chunk>,
    dirty: BTreeSet<BrickKey>,
}

impl Remesher {
    /// Marks the chunks that read samples of `bricks` (each brick and its 26 neighbours).
    pub fn mark(&mut self, bricks: impl IntoIterator<Item = BrickKey>) {
        for k in bricks {
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        self.dirty.insert([k[0] + dx, k[1] + dy, k[2] + dz]);
                    }
                }
            }
        }
    }

    pub fn mark_all(&mut self, vol: &Volume) {
        self.chunks.clear();
        let keys: Vec<BrickKey> = vol.keys().copied().collect();
        self.mark(keys);
    }

    pub fn dirty_count(&self) -> usize {
        self.dirty.len()
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Re-meshes the dirty chunks (in parallel); returns how many were processed.
    pub fn update(&mut self, vol: &Volume) -> usize {
        let keys: Vec<BrickKey> = std::mem::take(&mut self.dirty).into_iter().collect();
        let chunks = par_map(&keys, |k| mesh_chunk(vol, *k));
        for (k, c) in keys.iter().zip(chunks) {
            if c.cells.is_empty() && c.quads.is_empty() {
                self.chunks.remove(k);
            } else {
                self.chunks.insert(*k, c);
            }
        }
        keys.len()
    }

    /// Stitches the chunks into one mesh (quads split on the shorter diagonal).
    pub fn assemble(&self, name: &str, material: u32) -> Mesh {
        let nv: usize = self.chunks.values().map(|c| c.cells.len()).sum();
        let nq: usize = self.chunks.values().map(|c| c.quads.len()).sum();
        let mut ids = CellMap::with_capacity_and_hasher(nv, Default::default());
        let (mut positions, mut normals) = (Vec::with_capacity(nv), Vec::with_capacity(nv));
        for c in self.chunks.values() {
            for ((k, p), n) in c.cells.iter().zip(&c.positions).zip(&c.normals) {
                ids.insert(*k, positions.len() as u32);
                positions.push(*p);
                normals.push(*n);
            }
        }
        let mut indices = Vec::with_capacity(nq * 6);
        for c in self.chunks.values() {
            for q in &c.quads {
                let (Some(&a), Some(&b), Some(&cc), Some(&d)) = (
                    ids.get(&q[0]),
                    ids.get(&q[1]),
                    ids.get(&q[2]),
                    ids.get(&q[3]),
                ) else {
                    continue;
                };
                let p = |i: u32| positions[i as usize];
                if p(a).distance_squared(p(cc)) <= p(b).distance_squared(p(d)) {
                    indices.extend_from_slice(&[a, b, cc, a, cc, d]);
                } else {
                    indices.extend_from_slice(&[a, b, d, b, cc, d]);
                }
            }
        }
        let uvs = positions
            .iter()
            .zip(&normals)
            .map(|(p, n)| box_uv(*p, *n))
            .collect();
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
