//! Quadric Error Metrics (QEM) mesh decimation and LOD chain generation.
//!
//! Garland & Heckbert (1997) iterative edge contraction in double precision with area-weighted
//! quadrics, boundary/crease preservation, topological link-condition & normal-flip guards.

use std::collections::{BinaryHeap, HashMap};
use std::time::Instant;

use glam::DVec3;
use solis_core::scene::Mesh;

pub use crate::quadric::compute_smooth_normals;
use crate::quadric::{weld_mesh, Candidate, Quadric, WeldedMesh};

/// Settings for QEM decimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecimateConfig {
    pub target_tris: usize,
    /// Add perpendicular constraint planes along open boundary edges.
    pub preserve_boundaries: bool,
    pub boundary_weight: f64,
    /// Dihedral angle (degrees) above which an edge is weighted as a sharp crease.
    pub sharp_angle_deg: f32,
    pub sharp_weight: f64,
    /// Optional upper bound on acceptable quadric error per collapse.
    pub max_error: Option<f64>,
    /// If true, never move or collapse boundary vertices.
    pub lock_boundaries: bool,
}

impl Default for DecimateConfig {
    fn default() -> Self {
        Self {
            target_tris: 3000,
            preserve_boundaries: true,
            boundary_weight: 100.0,
            sharp_angle_deg: 45.0,
            sharp_weight: 8.0,
            max_error: None,
            lock_boundaries: false,
        }
    }
}

/// Summary metrics returned by [`decimate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecimateStats {
    pub input_tris: usize,
    pub output_tris: usize,
    pub input_verts: usize,
    pub output_verts: usize,
    pub collapses: usize,
    pub max_quadric_error: f64,
    pub elapsed_ms: f64,
}

/// One level in a generated LOD chain.
#[derive(Debug, Clone)]
pub struct LodLevel {
    pub target_tris: usize,
    pub mesh: Mesh,
    pub stats: DecimateStats,
}

fn edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

struct State {
    pos: Vec<DVec3>,
    quad: Vec<Quadric>,
    alive_v: Vec<bool>,
    boundary_v: Vec<bool>,
    rev: Vec<u32>,
    tris: Vec<[usize; 3]>,
    alive_t: Vec<bool>,
    vert_tris: Vec<Vec<usize>>,
    min_cross_len: f64,
    diag: f64,
    cfg: DecimateConfig,
}

impl State {
    fn new(pos: Vec<DVec3>, tris: Vec<[usize; 3]>, diag: f64, cfg: DecimateConfig) -> Self {
        let nv = pos.len();
        let nt = tris.len();
        let mut vert_tris = vec![Vec::new(); nv];
        let mut quad = vec![Quadric::default(); nv];
        let mut edge_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::with_capacity(nt * 2);
        let mut face_normals = vec![DVec3::ZERO; nt];

        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            vert_tris[a].push(ti);
            vert_tris[b].push(ti);
            vert_tris[c].push(ti);
            let cr = (pos[b] - pos[a]).cross(pos[c] - pos[a]);
            let len = cr.length();
            if len > 1e-18 {
                let n = cr / len;
                face_normals[ti] = n;
                let q = Quadric::from_plane(n, -n.dot(pos[a]), 0.5 * len);
                quad[a] = quad[a].add(q);
                quad[b] = quad[b].add(q);
                quad[c] = quad[c].add(q);
            }
            for (u, v) in [(a, b), (b, c), (c, a)] {
                edge_tris.entry(edge_key(u, v)).or_default().push(ti);
            }
        }

        let mut boundary_v = vec![false; nv];
        let sharp_cos = f64::from(cfg.sharp_angle_deg.clamp(1.0, 179.0).to_radians().cos());
        for (&(u, v), incident) in &edge_tris {
            let e = pos[v] - pos[u];
            let elen = e.length();
            if elen <= 1e-18 {
                continue;
            }
            if incident.len() == 1 {
                boundary_v[u] = true;
                boundary_v[v] = true;
                if cfg.preserve_boundaries {
                    let perp = e.cross(face_normals[incident[0]]);
                    let plen = perp.length();
                    if plen > 1e-18 {
                        let pn = perp / plen;
                        let q = Quadric::from_plane(
                            pn,
                            -pn.dot(pos[u]),
                            cfg.boundary_weight * elen * elen,
                        );
                        quad[u] = quad[u].add(q);
                        quad[v] = quad[v].add(q);
                    }
                }
            } else if incident.len() == 2 && cfg.sharp_weight > 0.0 {
                let (n0, n1) = (face_normals[incident[0]], face_normals[incident[1]]);
                if n0.dot(n1) < sharp_cos {
                    let w = cfg.sharp_weight * elen * elen;
                    for n in [n0, n1] {
                        let q = Quadric::from_plane(n, -n.dot(pos[u]), w);
                        quad[u] = quad[u].add(q);
                        quad[v] = quad[v].add(q);
                    }
                }
            }
        }

        Self {
            pos,
            quad,
            alive_v: vec![true; nv],
            boundary_v,
            rev: vec![0; nv],
            tris,
            alive_t: vec![true; nt],
            vert_tris,
            min_cross_len: diag * diag * 1e-10,
            diag,
            cfg,
        }
    }

    fn eval_edge(&self, u: usize, v: usize) -> Option<Candidate> {
        let (u, v) = edge_key(u, v);
        if !self.alive_v[u] || !self.alive_v[v] {
            return None;
        }
        if self.cfg.lock_boundaries && (self.boundary_v[u] || self.boundary_v[v]) {
            return None;
        }
        let q = self.quad[u].add(self.quad[v]);
        let (pu, pv) = (self.pos[u], self.pos[v]);
        let mid = 0.5 * (pu + pv);
        let elen = (pv - pu).length();

        let (best_p, best_e) = if self.boundary_v[u] && !self.boundary_v[v] {
            (pu, q.eval(pu))
        } else if self.boundary_v[v] && !self.boundary_v[u] {
            (pv, q.eval(pv))
        } else {
            let mut best_p = mid;
            let mut best_e = q.eval(mid);
            for cand in [pu, pv] {
                let e = q.eval(cand);
                if e < best_e {
                    best_e = e;
                    best_p = cand;
                }
            }
            if let Some(opt) = q.optimal_point() {
                if (opt - mid).length() <= (elen * 2.0).max(self.diag * 1e-4) {
                    let e = q.eval(opt);
                    if e < best_e {
                        best_e = e;
                        best_p = opt;
                    }
                }
            }
            (best_p, best_e)
        };

        Some(Candidate {
            cost: best_e,
            u,
            v,
            rev_u: self.rev[u],
            rev_v: self.rev[v],
            pos: best_p,
        })
    }

    fn neighbors(&self, v: usize, exclude: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for &ti in &self.vert_tris[v] {
            if !self.alive_t[ti] {
                continue;
            }
            for &k in &self.tris[ti] {
                if k != v && k != exclude && !out.contains(&k) {
                    out.push(k);
                }
            }
        }
        out
    }

    fn can_collapse(&self, u: usize, v: usize, new_pos: DVec3) -> Option<Vec<usize>> {
        let mut shared = Vec::new();
        for &ti in &self.vert_tris[u] {
            if self.alive_t[ti] && self.tris[ti].contains(&v) {
                shared.push(ti);
            }
        }
        if shared.is_empty() || shared.len() > 2 {
            return None;
        }
        if self.boundary_v[u] && self.boundary_v[v] && shared.len() != 1 {
            return None;
        }
        let nu = self.neighbors(u, v);
        let nv = self.neighbors(v, u);
        if nu.iter().filter(|k| nv.contains(k)).count() != shared.len() {
            return None;
        }
        for &ti in self.vert_tris[u].iter().chain(&self.vert_tris[v]) {
            if !self.alive_t[ti] || shared.contains(&ti) {
                continue;
            }
            let t = self.tris[ti];
            let old = [self.pos[t[0]], self.pos[t[1]], self.pos[t[2]]];
            let old_c = (old[1] - old[0]).cross(old[2] - old[0]);
            let old_len = old_c.length();
            if old_len <= 1e-18 {
                continue;
            }
            let mut np = old;
            for k in 0..3 {
                if t[k] == u || t[k] == v {
                    np[k] = new_pos;
                }
            }
            let new_c = (np[1] - np[0]).cross(np[2] - np[0]);
            let new_len = new_c.length();
            if !new_len.is_finite() || new_len <= self.min_cross_len {
                return None;
            }
            if (old_c / old_len).dot(new_c / new_len) < 0.25 {
                return None;
            }
            let max_e2 = |pts: [DVec3; 3]| {
                (pts[1] - pts[0])
                    .length_squared()
                    .max((pts[2] - pts[1]).length_squared())
                    .max((pts[0] - pts[2]).length_squared())
                    .max(1e-24)
            };
            let new_q = new_len / max_e2(np);
            let old_q = old_len / max_e2(old);
            if new_q < 1e-3 && new_q < old_q * 0.25 {
                return None;
            }
        }
        Some(shared)
    }

    fn apply_collapse(&mut self, u: usize, v: usize, new_pos: DVec3, shared: &[usize]) -> usize {
        for &ti in shared {
            self.alive_t[ti] = false;
        }
        self.pos[u] = new_pos;
        self.quad[u] = self.quad[u].add(self.quad[v]);
        self.boundary_v[u] = self.boundary_v[u] || self.boundary_v[v];
        self.alive_v[v] = false;
        self.rev[u] = self.rev[u].wrapping_add(1);
        self.rev[v] = self.rev[v].wrapping_add(1);

        let moved = std::mem::take(&mut self.vert_tris[v]);
        for ti in moved {
            if !self.alive_t[ti] {
                continue;
            }
            for slot in &mut self.tris[ti] {
                if *slot == v {
                    *slot = u;
                }
            }
            let t = self.tris[ti];
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                self.alive_t[ti] = false;
                continue;
            }
            if !self.vert_tris[u].contains(&ti) {
                self.vert_tris[u].push(ti);
            }
        }
        self.vert_tris[u].retain(|&ti| self.alive_t[ti]);
        shared.len()
    }
}

/// Decimates `mesh` toward `cfg.target_tris` using Quadric Error Metrics.
pub fn decimate(mesh: &Mesh, cfg: &DecimateConfig) -> Result<(Mesh, DecimateStats), String> {
    let t0 = Instant::now();
    let input_tris = mesh.indices.len() / 3;
    let input_verts = mesh.positions.len();
    let WeldedMesh {
        positions,
        tris,
        diag,
    } = weld_mesh(mesh)?;
    let target = cfg.target_tris.max(4);

    let mut st = State::new(positions, tris, diag, *cfg);
    let mut live_tris = st.tris.len();
    let mut collapses = 0usize;
    let mut max_err = 0.0f64;

    if live_tris > target {
        let mut heap = BinaryHeap::new();
        let mut seen_edges = HashMap::with_capacity(st.tris.len() * 2);
        for &[a, b, c] in &st.tris {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let k = edge_key(u, v);
                if seen_edges.insert(k, ()).is_none() {
                    if let Some(cand) = st.eval_edge(k.0, k.1) {
                        heap.push(cand);
                    }
                }
            }
        }

        while live_tris > target {
            let Some(cand) = heap.pop() else { break };
            if !st.alive_v[cand.u]
                || !st.alive_v[cand.v]
                || st.rev[cand.u] != cand.rev_u
                || st.rev[cand.v] != cand.rev_v
            {
                continue;
            }
            if cfg.max_error.is_some_and(|lim| cand.cost > lim) {
                break;
            }
            let Some(shared) = st.can_collapse(cand.u, cand.v, cand.pos) else {
                continue;
            };
            live_tris =
                live_tris.saturating_sub(st.apply_collapse(cand.u, cand.v, cand.pos, &shared));
            collapses += 1;
            max_err = max_err.max(cand.cost);

            for w in st.neighbors(cand.u, cand.u) {
                if let Some(next) = st.eval_edge(cand.u, w) {
                    heap.push(next);
                }
            }
        }
    }

    let mut remap = vec![u32::MAX; st.pos.len()];
    let mut out_pos = Vec::new();
    let mut out_idx = Vec::with_capacity(live_tris * 3);
    let min_area2 = (diag * diag) * 1e-14;

    for (ti, &[a, b, c]) in st.tris.iter().enumerate() {
        if !st.alive_t[ti] {
            continue;
        }
        let cross = (st.pos[b] - st.pos[a]).cross(st.pos[c] - st.pos[a]);
        if cross.length_squared() <= min_area2 {
            continue;
        }
        for v in [a, b, c] {
            if remap[v] == u32::MAX {
                remap[v] = out_pos.len() as u32;
                out_pos.push(st.pos[v].as_vec3());
            }
            out_idx.push(remap[v]);
        }
    }
    if out_idx.is_empty() {
        return Err("decimation removed all triangles".to_owned());
    }
    let normals = compute_smooth_normals(&out_pos, &out_idx);
    let output_tris = out_idx.len() / 3;
    let output_verts = out_pos.len();
    Ok((
        Mesh {
            name: mesh.name.clone(),
            positions: out_pos,
            normals: Some(normals),
            uvs: None,
            tangents: None,
            indices: out_idx,
            material: mesh.material,
        },
        DecimateStats {
            input_tris,
            output_tris,
            input_verts,
            output_verts,
            collapses,
            max_quadric_error: max_err,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        },
    ))
}

/// Generates a chain of LOD meshes (e.g. `[4000, 1500, 500]`), sorted descending.
pub fn generate_lods(
    mesh: &Mesh,
    targets: &[usize],
    base_cfg: &DecimateConfig,
) -> Result<Vec<LodLevel>, String> {
    if targets.is_empty() {
        return Err("LOD target list is empty".to_owned());
    }
    let mut sorted: Vec<usize> = targets.to_vec();
    sorted.sort_by(|a, b| b.cmp(a));
    sorted.dedup();

    let mut out = Vec::with_capacity(sorted.len());
    let mut current = mesh.clone();
    for (idx, target) in sorted.into_iter().enumerate() {
        let mut cfg = *base_cfg;
        cfg.target_tris = target;
        let (mut lod_mesh, stats) = decimate(&current, &cfg)?;
        lod_mesh.name = format!("{}_LOD{idx}", mesh.name);
        current = lod_mesh.clone();
        out.push(LodLevel {
            target_tris: target,
            mesh: lod_mesh,
            stats,
        });
    }
    Ok(out)
}
