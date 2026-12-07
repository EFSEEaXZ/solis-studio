//! Surface-nets mesher: samples the distance field on a grid (skipping 8^3 blocks that the
//! 1-Lipschitz bound proves empty), puts one vertex per sign-changing cell (mean of the edge
//! crossings, then projected onto the surface along the gradient), and emits one quad per
//! sign-changing grid edge. The result is closed and consistently oriented (outward CCW),
//! with gradient normals and box-projected UVs.

use std::collections::HashMap;
use std::sync::Mutex;

use glam::{Vec2, Vec3};
use solis_core::scene::Mesh;

use crate::csg::Csg;
use crate::sdf::Sdf;

const BLOCK: usize = 8;
/// Cells added around the bounds so the surface never touches the grid border.
const PAD: f32 = 2.0;

struct Grid {
    origin: Vec3,
    h: f32,
    /// Points per axis.
    n: [usize; 3],
}

impl Grid {
    fn point(&self, i: usize, j: usize, k: usize) -> Vec3 {
        self.origin + Vec3::new(i as f32, j as f32, k as f32) * self.h
    }

    fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.n[1] + j) * self.n[0] + i
    }
}

/// Samples every grid point; far blocks get the block-centre value (same sign everywhere).
fn sample(sdf: &Sdf, g: &Grid) -> Vec<f32> {
    let plane = g.n[0] * g.n[1];
    let mut values = vec![0.0f32; plane * g.n[2]];
    let slabs: Vec<(usize, &mut [f32])> = values.chunks_mut(plane * BLOCK).enumerate().collect();
    let queue = Mutex::new(slabs.into_iter());
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let half_diag = g.h * BLOCK as f32 * 0.5 * 3f32.sqrt();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let job = queue.lock().ok().and_then(|mut q| q.next());
                let Some((slab, data)) = job else { break };
                let k0 = slab * BLOCK;
                let nk = data.len() / plane;
                for j0 in (0..g.n[1]).step_by(BLOCK) {
                    for i0 in (0..g.n[0]).step_by(BLOCK) {
                        let c = g.point(i0, j0, k0) + Vec3::splat(g.h * BLOCK as f32 * 0.5);
                        let dc = sdf.eval(c);
                        let far = dc.abs() > half_diag + 2.0 * g.h;
                        for k in 0..nk {
                            for j in j0..(j0 + BLOCK).min(g.n[1]) {
                                for i in i0..(i0 + BLOCK).min(g.n[0]) {
                                    let v = if far {
                                        dc
                                    } else {
                                        sdf.eval(g.point(i, j, k0 + k))
                                    };
                                    data[(k * g.n[1] + j) * g.n[0] + i] = v;
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    values
}

const CORNERS: [[usize; 3]; 8] = [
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

/// Vertex of cell (i, j, k): mean edge crossing, projected onto the surface.
fn cell_vertex(sdf: &Sdf, g: &Grid, v: &[f32], i: usize, j: usize, k: usize) -> Option<Vec3> {
    let d: [f32; 8] = CORNERS.map(|c| v[g.idx(i + c[0], j + c[1], k + c[2])]);
    let p: [Vec3; 8] = CORNERS.map(|c| g.point(i + c[0], j + c[1], k + c[2]));
    let (mut sum, mut n) = (Vec3::ZERO, 0.0f32);
    for [a, b] in EDGES {
        if (d[a] < 0.0) != (d[b] < 0.0) {
            let t = d[a] / (d[a] - d[b]);
            sum += p[a] + (p[b] - p[a]) * t;
            n += 1.0;
        }
    }
    if n == 0.0 {
        return None;
    }
    let lo = p[0] - Vec3::splat(g.h * 0.5);
    let hi = p[7] + Vec3::splat(g.h * 0.5);
    let mut x = sum / n;
    for _ in 0..3 {
        let dist = sdf.eval(x);
        let grad = sdf.gradient(x, g.h * 0.05);
        let g2 = grad.length_squared();
        if g2 < 1e-12 {
            break;
        }
        x = (x - grad * (dist / g2)).clamp(lo, hi);
    }
    Some(x)
}

/// Box-projected UV (1 UV unit per metre) on the dominant normal axis.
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

/// Meshes `csg` with grid spacing `cell` (metres). Errors when the field has no surface
/// inside its bounds or the grid would exceed `max_cells` per axis.
pub fn mesh_csg(name: &str, csg: &Csg, cell: f32, material: u32) -> Result<Mesh, String> {
    let b = csg.bounds();
    if !b.is_valid() || cell.is_nan() || cell <= 0.0 {
        return Err(format!("{name}: empty bounds or bad cell size"));
    }
    let h = cell;
    let origin = b.min - Vec3::splat(PAD * h);
    let ext = b.max - b.min + Vec3::splat(2.0 * PAD * h);
    let n = [0, 1, 2].map(|a| (ext[a] / h).ceil() as usize + 1);
    if n.iter().any(|&c| c > 1024) {
        return Err(format!("{name}: grid {n:?} too large, raise the cell size"));
    }
    let g = Grid { origin, h, n };
    let sdf = Sdf::new(csg);
    let v = sample(&sdf, &g);
    let mut cell_of: HashMap<usize, u32> = HashMap::new();
    let (mut positions, mut normals, mut uvs) = (Vec::new(), Vec::new(), Vec::new());
    let mut vert = |i: usize, j: usize, k: usize| -> Option<u32> {
        let key = (k * g.n[1] + j) * g.n[0] + i;
        if let Some(&id) = cell_of.get(&key) {
            return Some(id);
        }
        let p = cell_vertex(&sdf, &g, &v, i, j, k)?;
        let nrm = sdf.gradient(p, h * 0.25).try_normalize().unwrap_or(Vec3::Y);
        let id = positions.len() as u32;
        positions.push(p);
        normals.push(nrm);
        uvs.push(box_uv(p, nrm));
        cell_of.insert(key, id);
        Some(id)
    };
    let mut indices = Vec::new();
    for k in 1..g.n[2] - 1 {
        for j in 1..g.n[1] - 1 {
            for i in 1..g.n[0] - 1 {
                let inside = v[g.idx(i, j, k)] < 0.0;
                // (axis, neighbour point, the four cells around the edge in CCW order for +axis)
                let edges = [
                    (
                        (i + 1, j, k),
                        [(i, j - 1, k - 1), (i, j, k - 1), (i, j, k), (i, j - 1, k)],
                    ),
                    (
                        (i, j + 1, k),
                        [(i - 1, j, k - 1), (i - 1, j, k), (i, j, k), (i, j, k - 1)],
                    ),
                    (
                        (i, j, k + 1),
                        [(i - 1, j - 1, k), (i, j - 1, k), (i, j, k), (i - 1, j, k)],
                    ),
                ];
                for (nb, cells) in edges {
                    if nb.0 >= g.n[0] || nb.1 >= g.n[1] || nb.2 >= g.n[2] {
                        continue;
                    }
                    if (v[g.idx(nb.0, nb.1, nb.2)] < 0.0) == inside {
                        continue;
                    }
                    let mut q = [0u32; 4];
                    for (slot, c) in q.iter_mut().zip(cells) {
                        *slot = vert(c.0, c.1, c.2).ok_or_else(|| format!("{name}: open cell"))?;
                    }
                    if !inside {
                        q.reverse();
                    }
                    let (pa, pb, pc, pd) = (q[0], q[1], q[2], q[3]);
                    indices.extend_from_slice(&[pa, pb, pc, pa, pc, pd]);
                }
            }
        }
    }
    if indices.is_empty() {
        return Err(format!("{name}: no surface inside the bounds"));
    }
    Ok(Mesh {
        name: name.to_owned(),
        positions,
        normals: Some(normals),
        uvs: Some(uvs),
        tangents: None,
        indices,
        material,
    })
}

/// True when every directed edge has exactly one opposite partner (closed and oriented).
pub fn is_watertight(indices: &[u32]) -> bool {
    let mut count: HashMap<(u32, u32), i32> = HashMap::new();
    for t in indices.as_chunks::<3>().0 {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *count.entry((a, b)).or_default() += 1;
        }
    }
    !indices.is_empty()
        && count
            .iter()
            .all(|(&(a, b), &c)| count.get(&(b, a)) == Some(&c))
}

/// Signed volume (divergence theorem); positive for outward-facing closed meshes.
pub fn volume(m: &Mesh) -> f32 {
    m.indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| {
            let p = |i: u32| m.positions.get(i as usize).copied().unwrap_or(Vec3::ZERO);
            p(t[0]).dot(p(t[1]).cross(p(t[2]))) / 6.0
        })
        .sum()
}
