//! Fluid surface for the path tracer (CPU, multithreaded): particles are splatted into a
//! smoothed number-density grid with the poly6-like kernel `(1 - r^2/R^2)^3`
//! (z slabs per thread, no atomics), then a surface-nets pass puts one vertex per
//! sign-changing cell (mean of the edge crossings) and one quad per sign-changing grid
//! edge, oriented outward. Normals come from the trilinearly interpolated density
//! gradient, so the shading is smooth even at 64^3.

use std::sync::Mutex;
use std::time::Instant;

use glam::Vec3;

/// Kernel integral: `int (1 - r^2/R^2)^3 dV = KERNEL_VOLUME * R^3`.
const KERNEL_VOLUME: f32 = 4.0 * std::f32::consts::PI * 16.0 / 315.0;
const NONE: u32 = u32::MAX;

/// Surface grid: `dims` nodes per axis spaced `h` from `origin`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceSettings {
    pub origin: Vec3,
    pub h: f32,
    pub dims: [usize; 3],
    /// Rest spacing of the particles (MPM: dx / 2, 8 per cell).
    pub spacing: f32,
    /// Kernel radius in surface cells.
    pub radius_cells: f32,
    /// Iso level as a fraction of the rest density (0.5 = flat surfaces stay put).
    pub iso: f32,
}

impl SurfaceSettings {
    /// Surface grid finer than the MPM simulation grid for crisp splashes and thin water sheets.
    pub fn for_config(cfg: &crate::FluidConfig) -> Self {
        let scale = 0.75f32;
        Self {
            origin: cfg.origin,
            h: cfg.dx * scale,
            dims: cfg
                .dims
                .map(|d| ((d as f32 / scale).ceil() as usize).max(4)),
            spacing: cfg.dx * 0.5,
            radius_cells: 1.85,
            iso: 0.42,
        }
    }

    fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.dims[1] + j) * self.dims[0] + i
    }

    fn point(&self, i: usize, j: usize, k: usize) -> Vec3 {
        self.origin + Vec3::new(i as f32, j as f32, k as f32) * self.h
    }
}

/// Indexed triangle mesh of the fluid surface (outward CCW) with timings.
#[derive(Debug, Clone, Default)]
pub struct FluidMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub indices: Vec<u32>,
    pub splat_ms: f64,
    pub mesh_ms: f64,
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// Smoothed number density at every grid node from the particles whose `w` equals
/// `material` (all particles when `None`).
pub fn splat(points: &[[f32; 4]], material: Option<f32>, s: &SurfaceSettings) -> Vec<f32> {
    let [nx, ny, nz] = s.dims;
    let plane = nx * ny;
    let mut values = vec![0.0f32; plane * nz];
    if plane == 0 || nz == 0 || s.h <= 0.0 {
        return values;
    }
    let r = s.radius_cells * s.h;
    let inv_r2 = 1.0 / (r * r);
    let reach = s.radius_cells.ceil() as i64;
    // Counting sort of the particles by node z layer.
    let layer = |p: &[f32; 4]| (((p[2] - s.origin.z) / s.h).floor() as i64).clamp(0, nz as i64 - 1);
    let mut start = vec![0usize; nz + 1];
    let keep =
        |p: &&[f32; 4]| material.is_none_or(|m| p[3] == m) && p[..3].iter().all(|v| v.is_finite());
    for p in points.iter().filter(keep) {
        start[layer(p) as usize + 1] += 1;
    }
    for z in 0..nz {
        start[z + 1] += start[z];
    }
    let mut fill = start.clone();
    let mut sorted = vec![[0.0f32; 3]; start[nz]];
    for p in points.iter().filter(keep) {
        let z = layer(p) as usize;
        sorted[fill[z]] = [p[0], p[1], p[2]];
        fill[z] += 1;
    }
    let slab = nz.div_ceil(threads() * 2).max(2);
    let jobs: Vec<(usize, &mut [f32])> = values.chunks_mut(plane * slab).enumerate().collect();
    let queue = Mutex::new(jobs.into_iter());
    std::thread::scope(|sc| {
        for _ in 0..threads() {
            sc.spawn(|| loop {
                let job = queue.lock().ok().and_then(|mut q| q.next());
                let Some((n, data)) = job else { break };
                let k0 = n * slab;
                let k1 = k0 + data.len() / plane;
                let lo = (k0 as i64 - reach).max(0) as usize;
                let hi = ((k1 as i64 + reach) as usize).min(nz);
                let range = |c: f32, o: f32, n: usize, a: usize, b: usize| {
                    let i0 = ((c - r - o) / s.h).ceil().max(a as f32) as usize;
                    let i1 = ((c + r - o) / s.h).floor().min(b as f32 - 1.0);
                    (i0, if i1 < 0.0 { 0 } else { i1 as usize + 1 }.min(n))
                };
                for p in &sorted[start[lo]..start[hi]] {
                    let (i0, i1) = range(p[0], s.origin.x, nx, 0, nx);
                    let (j0, j1) = range(p[1], s.origin.y, ny, 0, ny);
                    let (q0, q1) = range(p[2], s.origin.z, k1, k0, k1);
                    for k in q0..q1 {
                        let dz = s.origin.z + k as f32 * s.h - p[2];
                        for j in j0..j1 {
                            let dy = s.origin.y + j as f32 * s.h - p[1];
                            let row = ((k - k0) * ny + j) * nx;
                            for i in i0..i1 {
                                let dx = s.origin.x + i as f32 * s.h - p[0];
                                let q = 1.0 - (dx * dx + dy * dy + dz * dz) * inv_r2;
                                if q > 0.0 {
                                    data[row + i] += q * q * q;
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

/// Central-difference density gradient at a node (one-sided at the border).
fn gradient(v: &[f32], s: &SurfaceSettings, i: usize, j: usize, k: usize) -> Vec3 {
    let d = |a: usize, n: usize| (a.saturating_sub(1), (a + 1).min(n - 1));
    let (x0, x1) = d(i, s.dims[0]);
    let (y0, y1) = d(j, s.dims[1]);
    let (z0, z1) = d(k, s.dims[2]);
    Vec3::new(
        (v[s.idx(x1, j, k)] - v[s.idx(x0, j, k)]) / ((x1 - x0).max(1) as f32),
        (v[s.idx(i, y1, k)] - v[s.idx(i, y0, k)]) / ((y1 - y0).max(1) as f32),
        (v[s.idx(i, j, z1)] - v[s.idx(i, j, z0)]) / ((z1 - z0).max(1) as f32),
    )
}

/// Surface-nets vertex and smooth normal of cell (i, j, k), if the surface crosses it.
fn cell_vertex(v: &[f32], s: &SurfaceSettings, level: f32, c: [usize; 3]) -> Option<(Vec3, Vec3)> {
    let d: [f32; 8] = CORNERS.map(|o| v[s.idx(c[0] + o[0], c[1] + o[1], c[2] + o[2])] - level);
    let inside = d.iter().filter(|x| **x >= 0.0).count();
    if inside == 0 || inside == 8 {
        return None;
    }
    let (mut sum, mut n) = (Vec3::ZERO, 0.0f32);
    for [a, b] in EDGES {
        if (d[a] >= 0.0) != (d[b] >= 0.0) {
            let t = (d[a] / (d[a] - d[b])).clamp(0.0, 1.0);
            let pa = Vec3::from_array(CORNERS[a].map(|x| x as f32));
            let pb = Vec3::from_array(CORNERS[b].map(|x| x as f32));
            sum += pa + (pb - pa) * t;
            n += 1.0;
        }
    }
    let f = sum / n.max(1.0);
    let mut g = Vec3::ZERO;
    for o in CORNERS.iter() {
        let w = [0, 1, 2].map(|a| if o[a] == 1 { f[a] } else { 1.0 - f[a] });
        let grad = gradient(v, s, c[0] + o[0], c[1] + o[1], c[2] + o[2]);
        g += grad * (w[0] * w[1] * w[2]);
    }
    let p = s.point(c[0], c[1], c[2]) + f * s.h;
    Some((p, (-g).normalize_or(Vec3::Y)))
}

/// Surface nets over `values` at `level` (inside = value >= level).
pub fn surface_nets(values: &[f32], s: &SurfaceSettings, level: f32) -> FluidMesh {
    let [nx, ny, nz] = s.dims;
    let mut out = FluidMesh::default();
    if nx < 3 || ny < 3 || nz < 3 || values.len() != nx * ny * nz {
        return out;
    }
    let cell = |i: usize, j: usize, k: usize| (k * (ny - 1) + j) * (nx - 1) + i;
    let mut vid = vec![NONE; (nx - 1) * (ny - 1) * (nz - 1)];
    for k in 0..nz - 1 {
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                if let Some((p, n)) = cell_vertex(values, s, level, [i, j, k]) {
                    vid[cell(i, j, k)] = out.positions.len() as u32;
                    out.positions.push(p);
                    out.normals.push(n);
                }
            }
        }
    }
    for k in 1..nz - 1 {
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let inside = values[s.idx(i, j, k)] >= level;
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
                    if (values[s.idx(nb.0, nb.1, nb.2)] >= level) == inside {
                        continue;
                    }
                    let q = cells.map(|c| vid[cell(c.0, c.1, c.2)]);
                    if q.contains(&NONE) {
                        continue;
                    }
                    // Inside at the edge start: CCW seen from +axis faces outward.
                    let q = if inside { q } else { [q[3], q[2], q[1], q[0]] };
                    // Split along the shorter diagonal.
                    let p = q.map(|x| out.positions[x as usize]);
                    if p[0].distance_squared(p[2]) <= p[1].distance_squared(p[3]) {
                        out.indices
                            .extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
                    } else {
                        out.indices
                            .extend_from_slice(&[q[0], q[1], q[3], q[1], q[2], q[3]]);
                    }
                }
            }
        }
    }
    out
}

/// Splat + surface nets. The iso level is `s.iso` times the rest density.
pub fn extract_surface(
    points: &[[f32; 4]],
    material: Option<f32>,
    s: &SurfaceSettings,
) -> FluidMesh {
    let t0 = Instant::now();
    let values = splat(points, material, s);
    let t1 = Instant::now();
    let r = s.radius_cells * s.h;
    let rest = KERNEL_VOLUME * r * r * r / s.spacing.max(1e-9).powi(3);
    let mut m = surface_nets(&values, s, s.iso * rest);
    m.splat_ms = (t1 - t0).as_secs_f64() * 1e3;
    m.mesh_ms = t1.elapsed().as_secs_f64() * 1e3;
    m
}
