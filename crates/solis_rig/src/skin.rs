//! Auto-skinning via BVH line-of-sight Bone Heat equilibrium (Laplacian diffusion on the
//! welded mesh graph, solved with diagonal-preconditioned Conjugate Gradient).
//!
//! Welding vertices by position ensures UV-seam splits receive identical weights (no cracks),
//! while BVH visibility + graph-only heat diffusion prevents adjacent limbs (e.g. left and
//! right legs) from pulling on each other.

use std::collections::HashMap;
use std::time::Instant;

use glam::Vec3;
use serde::{Deserialize, Serialize};
use solis_core::bvh::Bvh;
use solis_core::scene::{Mesh, Triangle};

use crate::skeleton::{BoneSegment, Skeleton};

/// Parameters controlling bone-heat auto-skinning.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkinConfig {
    /// Maximum PCG iterations per joint.
    pub heat_iterations: u32,
    /// Relative blend width across joints as a fraction of mesh bounding diagonal.
    pub blend_radius_ratio: f32,
    /// Pinning stiffness multiplier (higher = tighter to Voronoi bone regions).
    pub falloff_sharpness: f32,
    /// Maximum non-zero bone influences per vertex (1..=4).
    pub max_influences: usize,
}

impl Default for SkinConfig {
    fn default() -> Self {
        Self {
            heat_iterations: 64,
            blend_radius_ratio: 0.045,
            falloff_sharpness: 1.5,
            max_influences: 4,
        }
    }
}

/// Summary statistics returned by [`auto_skin`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SkinStats {
    pub vertices: usize,
    pub welded_vertices: usize,
    pub joints: usize,
    pub visible_seeded_ratio: f32,
    pub avg_influences: f32,
    pub min_weight_sum: f32,
    pub max_weight_sum: f32,
    pub elapsed_ms: f64,
}

/// Per-vertex skinning attributes matching glTF 2.0 `JOINTS_0` and `WEIGHTS_0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkinWeights {
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub joint_count: usize,
}

impl SkinWeights {
    /// Validates all glTF 2.0 invariants: matching lengths, in-range joints, non-negative
    /// finite weights summing to 1.0.
    pub fn validate(&self, vertex_count: usize, joint_count: usize) -> Result<(), String> {
        if self.joints.len() != vertex_count || self.weights.len() != vertex_count {
            return Err("skin weights length mismatch".to_owned());
        }
        for (vi, (js, ws)) in self.joints.iter().zip(self.weights.iter()).enumerate() {
            let mut sum = 0.0f32;
            for k in 0..4 {
                if !ws[k].is_finite() || ws[k] < 0.0 {
                    return Err(format!("vertex {vi} has invalid weight {}", ws[k]));
                }
                if ws[k] > 0.0 && js[k] as usize >= joint_count {
                    return Err(format!(
                        "vertex {vi} references out-of-range joint {}",
                        js[k]
                    ));
                }
                sum += ws[k];
            }
            if (sum - 1.0).abs() > 1e-3 {
                return Err(format!("vertex {vi} weight sum {sum} differs from 1.0"));
            }
        }
        Ok(())
    }

    /// Dominant joint index for vertex `v`.
    pub fn dominant_joint(&self, v: usize) -> usize {
        self.joints.get(v).map_or(0, |j| j[0] as usize)
    }

    /// Influence weight of `joint` on vertex `v` (`0.0..=1.0`).
    pub fn weight_of(&self, v: usize, joint: usize) -> f32 {
        let (Some(js), Some(ws)) = (self.joints.get(v), self.weights.get(v)) else {
            return 0.0;
        };
        let target = joint as u16;
        let mut sum = 0.0f32;
        for k in 0..4 {
            if js[k] == target {
                sum += ws[k];
            }
        }
        sum.clamp(0.0, 1.0)
    }
}

/// Brush mode for interactive 3D skin weight painting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightBrushMode {
    #[default]
    Add,
    Subtract,
    Smooth,
}

impl WeightBrushMode {
    pub const ALL: [Self; 3] = [Self::Add, Self::Subtract, Self::Smooth];

    pub fn label(self) -> &'static str {
        match self {
            Self::Add => "Add",
            Self::Subtract => "Sub",
            Self::Smooth => "Smooth",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "add" | "paint" => Some(Self::Add),
            "sub" | "subtract" | "erase" => Some(Self::Subtract),
            "smooth" | "blur" => Some(Self::Smooth),
            _ => None,
        }
    }
}

fn pack_top4(pairs: &mut [(u16, f32)], fallback_joint: u16) -> ([u16; 4], [f32; 4]) {
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut js = [0u16; 4];
    let mut ws = [0.0f32; 4];
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for &(j, w) in pairs.iter() {
        if w <= 1e-6 || !w.is_finite() {
            continue;
        }
        js[count] = j;
        ws[count] = w;
        sum += w;
        count += 1;
        if count == 4 {
            break;
        }
    }
    if sum <= 1e-6 {
        return ([fallback_joint, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    for w in &mut ws {
        *w /= sum;
    }
    (js, ws)
}

#[derive(Clone, Copy)]
struct WeightDab {
    joint: usize,
    center: Vec3,
    radius: f32,
    strength: f32,
    mode: WeightBrushMode,
}

fn paint_single_dab(
    mesh: &Mesh,
    skeleton: &Skeleton,
    weights: &mut SkinWeights,
    dab: WeightDab,
) -> usize {
    let positions = &mesh.positions;
    let indices = &mesh.indices;
    let r = dab.radius.max(1e-4);
    let r2 = r * r;
    let str_c = dab.strength.clamp(0.01, 1.0);
    let target_j = dab.joint as u16;
    let fallback_j = skeleton
        .joints
        .get(dab.joint)
        .and_then(|j| j.parent)
        .or_else(|| (0..skeleton.joints.len()).find(|&k| k != dab.joint))
        .unwrap_or(0) as u16;

    // Build 1-ring neighbor lookup only for Smooth mode.
    let mut neighbors: Vec<Vec<usize>> = Vec::new();
    if dab.mode == WeightBrushMode::Smooth {
        neighbors.resize_with(positions.len(), Vec::new);
        for tri in indices.as_chunks::<3>().0 {
            let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            if a < positions.len() && b < positions.len() && c < positions.len() {
                neighbors[a].push(b);
                neighbors[a].push(c);
                neighbors[b].push(a);
                neighbors[b].push(c);
                neighbors[c].push(a);
                neighbors[c].push(b);
            }
        }
    }

    let orig_j = weights.joints.clone();
    let orig_w = weights.weights.clone();
    let mut affected = 0usize;

    for (vi, &p) in positions.iter().enumerate() {
        let d2 = p.distance_squared(dab.center);
        if d2 >= r2 {
            continue;
        }
        let q = 1.0 - d2 / r2;
        let falloff = q * q;
        let amt = str_c * falloff;
        if amt <= 1e-6 {
            continue;
        }
        affected += 1;

        let mut map: HashMap<u16, f32> = HashMap::with_capacity(8);
        for k in 0..4 {
            if orig_w[vi][k] > 0.0 {
                *map.entry(orig_j[vi][k]).or_insert(0.0) += orig_w[vi][k];
            }
        }

        match dab.mode {
            WeightBrushMode::Add => {
                let cur = map.get(&target_j).copied().unwrap_or(0.0);
                let next = (cur + amt * (1.0 - cur).max(0.15)).clamp(0.0, 1.0);
                let rem = (1.0 - next).max(0.0);
                let other_sum: f32 = map
                    .iter()
                    .filter(|(&j, _)| j != target_j)
                    .map(|(_, &w)| w)
                    .sum();
                if other_sum > 1e-6 {
                    for (&j, w) in &mut map {
                        if j != target_j {
                            *w *= rem / other_sum;
                        }
                    }
                } else if rem > 1e-6 {
                    map.insert(fallback_j, rem);
                }
                map.insert(target_j, next);
            }
            WeightBrushMode::Subtract => {
                let cur = map.get(&target_j).copied().unwrap_or(0.0);
                if cur <= 1e-6 {
                    continue;
                }
                let next = (cur - amt).max(0.0);
                let rem = (1.0 - next).max(0.0);
                let other_sum: f32 = map
                    .iter()
                    .filter(|(&j, _)| j != target_j)
                    .map(|(_, &w)| w)
                    .sum();
                if other_sum > 1e-6 {
                    for (&j, w) in &mut map {
                        if j != target_j {
                            *w *= rem / other_sum;
                        }
                    }
                } else {
                    map.insert(fallback_j, rem);
                }
                map.insert(target_j, next);
            }
            WeightBrushMode::Smooth => {
                let nbs = &neighbors[vi];
                if nbs.is_empty() {
                    continue;
                }
                let mut avg: HashMap<u16, f32> = HashMap::with_capacity(8);
                let inv = 1.0 / nbs.len() as f32;
                for &nb in nbs {
                    for k in 0..4 {
                        if orig_w[nb][k] > 0.0 {
                            *avg.entry(orig_j[nb][k]).or_insert(0.0) += orig_w[nb][k] * inv;
                        }
                    }
                }
                let blend = amt.clamp(0.0, 0.85);
                for w in map.values_mut() {
                    *w *= 1.0 - blend;
                }
                for (j, aw) in avg {
                    *map.entry(j).or_insert(0.0) += aw * blend;
                }
            }
        }
        let mut pairs: Vec<(u16, f32)> = map.into_iter().collect();
        let (js, ws) = pack_top4(&mut pairs, fallback_j);
        weights.joints[vi] = js;
        weights.weights[vi] = ws;
    }
    affected
}

/// Paints or smooths skin weights for `joint` within a local-space sphere (`center`, `radius`).
/// Keeps `<= 4` influences per vertex strictly normalized to `1.0`, and mirrors onto the paired
/// `L <-> R` bone when `symmetry_x` is enabled. Returns count of affected vertices.
#[allow(clippy::too_many_arguments)]
pub fn paint_weights_sphere(
    mesh: &Mesh,
    skeleton: &Skeleton,
    weights: &mut SkinWeights,
    joint: usize,
    local_center: Vec3,
    radius: f32,
    strength: f32,
    mode: WeightBrushMode,
    symmetry_x: bool,
) -> Result<usize, String> {
    if joint >= skeleton.joints.len() {
        return Err(format!("joint {joint} out of range"));
    }
    if weights.joints.len() != mesh.positions.len() || weights.weights.len() != mesh.positions.len()
    {
        return Err("skin weights length does not match mesh vertex count".to_owned());
    }
    let mut n = paint_single_dab(
        mesh,
        skeleton,
        weights,
        WeightDab {
            joint,
            center: local_center,
            radius,
            strength,
            mode,
        },
    );
    if symmetry_x && local_center.x.abs() > 1e-4 {
        let mj = crate::pose_ops::find_mirror_joint(skeleton, joint).unwrap_or(joint);
        n += paint_single_dab(
            mesh,
            skeleton,
            weights,
            WeightDab {
                joint: mj,
                center: Vec3::new(-local_center.x, local_center.y, local_center.z),
                radius,
                strength,
                mode,
            },
        );
    }
    Ok(n)
}

/// Deterministic high-contrast RGB color for a joint index (for weight/skeleton previews).
pub fn bone_color(joint: usize) -> Vec3 {
    const PALETTE: [[f32; 3]; 12] = [
        [0.85, 0.25, 0.25],
        [0.25, 0.72, 0.35],
        [0.24, 0.52, 0.88],
        [0.92, 0.72, 0.18],
        [0.76, 0.30, 0.82],
        [0.18, 0.78, 0.78],
        [0.92, 0.48, 0.20],
        [0.52, 0.82, 0.24],
        [0.36, 0.40, 0.88],
        [0.88, 0.36, 0.58],
        [0.40, 0.72, 0.62],
        [0.78, 0.62, 0.36],
    ];
    Vec3::from(PALETTE[joint % PALETTE.len()])
}

fn closest_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 < 1e-12 {
        return a;
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    a + ab * t
}

struct WeldedMesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    /// Original vertex -> welded vertex index.
    vert_map: Vec<usize>,
    /// Undirected weighted adjacency list `(neighbor, weight)`.
    adj: Vec<Vec<(usize, f32)>>,
    diag_sum: Vec<f32>,
    avg_edge: f32,
    bounds: (Vec3, Vec3),
}

fn build_welded(mesh: &Mesh) -> Result<WeldedMesh, String> {
    if mesh.positions.is_empty() || mesh.indices.len() < 3 {
        return Err(format!("mesh '{}' has no triangles to skin", mesh.name));
    }
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for &p in &mesh.positions {
        if !p.is_finite() {
            return Err(format!("mesh '{}' contains non-finite vertex", mesh.name));
        }
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let diag = (hi - lo).length().max(1e-4);
    let cell = (diag * 1e-5).max(1e-7);
    let inv_cell = 1.0 / cell;

    let cell2 = cell * cell;
    let mut lut: HashMap<(i64, i64, i64), Vec<usize>> =
        HashMap::with_capacity(mesh.positions.len());
    let mut positions: Vec<Vec3> = Vec::with_capacity(mesh.positions.len());
    let mut vert_map = Vec::with_capacity(mesh.positions.len());
    for &p in &mesh.positions {
        let gx = (p.x * inv_cell).floor() as i64;
        let gy = (p.y * inv_cell).floor() as i64;
        let gz = (p.z * inv_cell).floor() as i64;
        let mut found = None;
        'cell: for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(bucket) = lut.get(&(gx + dx, gy + dy, gz + dz)) {
                        for &cand in bucket {
                            if positions[cand].distance_squared(p) <= cell2 {
                                found = Some(cand);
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
                let i = positions.len();
                positions.push(p);
                lut.entry((gx, gy, gz)).or_default().push(i);
                i
            }
        };
        vert_map.push(idx);
    }

    let v_count = positions.len();
    let mut normals = vec![Vec3::ZERO; v_count];
    let mut edge_set: HashMap<(usize, usize), f32> = HashMap::with_capacity(mesh.indices.len());
    let mut edge_len_sum = 0.0f64;
    let mut edge_count = 0usize;

    for tri in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| i as usize);
        if a >= vert_map.len() || b >= vert_map.len() || c >= vert_map.len() {
            continue;
        }
        let (wa, wb, wc) = (vert_map[a], vert_map[b], vert_map[c]);
        let fn_ = (positions[wb] - positions[wa]).cross(positions[wc] - positions[wa]);
        normals[wa] += fn_;
        normals[wb] += fn_;
        normals[wc] += fn_;
        for (u, v) in [(wa, wb), (wb, wc), (wc, wa)] {
            if u == v {
                continue;
            }
            let k = if u < v { (u, v) } else { (v, u) };
            edge_set.entry(k).or_insert_with(|| {
                let len = (positions[u] - positions[v]).length();
                edge_len_sum += f64::from(len);
                edge_count += 1;
                1.0 / len.max(diag * 1e-4)
            });
        }
    }

    for n in &mut normals {
        *n = n.try_normalize().unwrap_or(Vec3::Y);
    }

    let mut adj = vec![Vec::new(); v_count];
    let mut diag_sum = vec![0.0f32; v_count];
    for ((u, v), w) in edge_set {
        adj[u].push((v, w));
        adj[v].push((u, w));
        diag_sum[u] += w;
        diag_sum[v] += w;
    }

    let avg_edge = if edge_count > 0 {
        (edge_len_sum / edge_count as f64) as f32
    } else {
        diag * 0.02
    };

    Ok(WeldedMesh {
        positions,
        normals,
        vert_map,
        adj,
        diag_sum,
        avg_edge,
        bounds: (lo, hi),
    })
}

fn mesh_triangles(mesh: &Mesh) -> Vec<Triangle> {
    let mut tris = Vec::with_capacity(mesh.indices.len() / 3);
    for tri in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| i as usize);
        let (Some(&pa), Some(&pb), Some(&pc)) = (
            mesh.positions.get(a),
            mesh.positions.get(b),
            mesh.positions.get(c),
        ) else {
            continue;
        };
        if let Some(n) = (pb - pa).cross(pc - pa).try_normalize() {
            tris.push(Triangle {
                v: [pa, pb, pc],
                n: [n; 3],
                material: 0,
            });
        }
    }
    tris
}

struct SeedResult {
    nearest_joint: Vec<usize>,
    nearest_dist: Vec<f32>,
    visible: Vec<bool>,
}

/// Finds the nearest visible bone for each welded vertex using BVH line-of-sight rays and
/// outward-normal checks.
fn seed_bones(
    welded: &WeldedMesh,
    segs: &[BoneSegment],
    tris: &[Triangle],
    bvh: &Bvh,
) -> SeedResult {
    let n = welded.positions.len();
    let mut nearest_joint = vec![0usize; n];
    let mut nearest_dist = vec![f32::MAX; n];
    let mut visible = vec![false; n];
    let mut cand: Vec<(f32, usize, Vec3)> = Vec::with_capacity(segs.len());

    for vi in 0..n {
        let p = welded.positions[vi];
        let vn = welded.normals[vi];
        cand.clear();
        for seg in segs {
            let c = closest_on_segment(p, seg.start, seg.end);
            let d = (p - c).length();
            cand.push((d, seg.joint, c));
        }
        cand.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        let mut picked = None;
        for &(d, j, c) in &cand {
            if d < 1e-5 {
                picked = Some((j, d, true));
                break;
            }
            let dir = (p - c) / d;
            // Interior bone points outward toward the surface normal.
            if dir.dot(vn) < -0.25 {
                continue;
            }
            let ro = c + dir * (d * 0.002);
            let tmax = d * 0.982;
            if tmax <= 1e-6 || bvh.intersect(tris, ro, dir, tmax).is_none() {
                picked = Some((j, d, true));
                break;
            }
        }

        // Fallback if all bones are occluded (thin mesh / bone outside surface): prefer outward
        // facing bone, then absolute nearest bone.
        let (j, d, vis) = match picked {
            Some(v) => v,
            None => {
                let outward = cand
                    .iter()
                    .find(|&&(d, _, c)| d < 1e-5 || ((p - c) / d).dot(vn) >= -0.15);
                let &(d, j, _) = outward.or_else(|| cand.first()).unwrap_or(&(0.0, 0, p));
                (j, d, false)
            }
        };
        nearest_joint[vi] = j;
        nearest_dist[vi] = d;
        visible[vi] = vis;
    }

    SeedResult {
        nearest_joint,
        nearest_dist,
        visible,
    }
}

/// Solves symmetric SPD system `(diag(D*(1+h)) - W) x = D*h*p` via diagonal-preconditioned
/// Conjugate Gradient.
fn solve_pcg(
    adj: &[Vec<(usize, f32)>],
    diag_m: &[f32],
    rhs: &[f32],
    x: &mut [f32],
    max_iters: u32,
) {
    let n = diag_m.len();
    let mut r = vec![0.0f32; n];
    let mut z = vec![0.0f32; n];
    let mut p = vec![0.0f32; n];
    let mut ap = vec![0.0f32; n];

    // r = rhs - M * x
    let mut b_norm2 = 0.0f64;
    let mut rz = 0.0f64;
    for i in 0..n {
        let mut mx = diag_m[i] * x[i];
        for &(nb, w) in &adj[i] {
            mx -= w * x[nb];
        }
        r[i] = rhs[i] - mx;
        z[i] = r[i] / diag_m[i];
        p[i] = z[i];
        b_norm2 += f64::from(rhs[i]) * f64::from(rhs[i]);
        rz += f64::from(r[i]) * f64::from(z[i]);
    }
    let tol = (b_norm2 * 1e-10).max(1e-14);
    if rz <= tol {
        return;
    }

    for _ in 0..max_iters {
        let mut pap = 0.0f64;
        for i in 0..n {
            let mut v = diag_m[i] * p[i];
            for &(nb, w) in &adj[i] {
                v -= w * p[nb];
            }
            ap[i] = v;
            pap += f64::from(p[i]) * f64::from(v);
        }
        if pap <= 1e-20 || !pap.is_finite() {
            break;
        }
        let alpha = (rz / pap) as f32;
        let mut rz_new = 0.0f64;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            z[i] = r[i] / diag_m[i];
            rz_new += f64::from(r[i]) * f64::from(z[i]);
        }
        if rz_new <= tol || !rz_new.is_finite() {
            break;
        }
        let beta = (rz_new / rz) as f32;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
}

/// Computes game-ready bone-heat skinning weights (up to 4 joints per vertex, sum = 1.0).
pub fn auto_skin(
    mesh: &Mesh,
    skeleton: &Skeleton,
    cfg: &SkinConfig,
) -> Result<(SkinWeights, SkinStats), String> {
    let t0 = Instant::now();
    let j_count = skeleton.joints.len();
    if j_count == 0 {
        return Err("cannot skin to an empty skeleton".to_owned());
    }
    if j_count > u16::MAX as usize {
        return Err("skeleton exceeds 65535 joints".to_owned());
    }

    let welded = build_welded(mesh)?;
    let segs = skeleton.bone_segments(Some(welded.bounds));
    let tris = mesh_triangles(mesh);
    let bvh = Bvh::build(&tris);
    let seed = seed_bones(&welded, &segs, &tris, &bvh);

    let v_count = welded.positions.len();
    let diag = (welded.bounds.1 - welded.bounds.0).length().max(1e-4);
    let blend_r = (cfg.blend_radius_ratio.clamp(0.005, 0.25)) * diag;
    let hops = (blend_r / welded.avg_edge.max(1e-5)).clamp(1.5, 48.0);
    let h_base = (1.0 / (hops * hops)) * cfg.falloff_sharpness.clamp(0.1, 20.0);

    let mut dists_sorted = seed.nearest_dist.clone();
    dists_sorted.sort_unstable_by(f32::total_cmp);
    let d_med = dists_sorted
        .get(dists_sorted.len() / 2)
        .copied()
        .unwrap_or(diag * 0.05)
        .max(diag * 0.005);

    // Build SPD system diagonal: diag_m[u] = D[u] * (1 + h[u]) (or 1.0 for isolated verts).
    let mut diag_m = vec![1.0f32; v_count];
    let mut pin_scale = vec![1.0f32; v_count];
    let mut vis_count = 0usize;
    let mut joint_used = vec![false; j_count];
    for u in 0..v_count {
        joint_used[seed.nearest_joint[u]] = true;
        if seed.visible[u] {
            vis_count += 1;
        }
        let d_u = welded.diag_sum[u];
        if d_u <= 1e-12 {
            diag_m[u] = 1.0;
            pin_scale[u] = 1.0;
        } else {
            let h_u = if seed.visible[u] {
                let rel = (d_med / seed.nearest_dist[u].max(0.2 * d_med)).clamp(0.4, 3.0);
                h_base * rel * rel
            } else {
                h_base * 0.05
            };
            diag_m[u] = d_u * (1.0 + h_u);
            pin_scale[u] = d_u * h_u;
        }
    }

    // Solve heat equilibrium for every seeded joint.
    let mut heat = vec![vec![0.0f32; v_count]; j_count];
    let mut rhs = vec![0.0f32; v_count];
    let iters = cfg.heat_iterations.clamp(8, 256);
    for j in 0..j_count {
        if !joint_used[j] {
            continue;
        }
        for u in 0..v_count {
            let p = if seed.nearest_joint[u] == j { 1.0 } else { 0.0 };
            heat[j][u] = p;
            rhs[u] = pin_scale[u] * p;
        }
        solve_pcg(&welded.adj, &diag_m, &rhs, &mut heat[j], iters);
    }

    // Keep top-K influences per welded vertex and renormalize to exact 1.0.
    let max_inf = cfg.max_influences.clamp(1, 4);
    let mut topo_joints = vec![[0u16; 4]; v_count];
    let mut topo_weights = vec![[0.0f32; 4]; v_count];
    let mut row: Vec<(usize, f32)> = Vec::with_capacity(j_count);
    let mut inf_sum = 0usize;
    let mut min_sum = f32::MAX;
    let mut max_sum = f32::MIN;

    for u in 0..v_count {
        row.clear();
        for (j, col) in heat.iter().enumerate() {
            let w = col[u];
            if w.is_finite() && w > 1e-4 {
                row.push((j, w));
            }
        }
        row.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        row.truncate(max_inf);

        let sum: f32 = row.iter().map(|&(_, w)| w).sum();
        if !sum.is_finite() || sum <= 1e-8 {
            topo_joints[u][0] = seed.nearest_joint[u] as u16;
            topo_weights[u][0] = 1.0;
            inf_sum += 1;
            min_sum = min_sum.min(1.0);
            max_sum = max_sum.max(1.0);
            continue;
        }
        let inv = 1.0 / sum;
        let mut norm_sum = 0.0f32;
        for (k, &(j, w)) in row.iter().enumerate() {
            let nw = (w * inv).max(0.0);
            topo_joints[u][k] = j as u16;
            topo_weights[u][k] = nw;
            norm_sum += nw;
        }
        // Absorb rounding dust into the dominant weight so sum == 1.0 strictly.
        topo_weights[u][0] = (topo_weights[u][0] + (1.0 - norm_sum)).clamp(0.0, 1.0);
        let final_sum: f32 = topo_weights[u].iter().sum();
        inf_sum += row.len();
        min_sum = min_sum.min(final_sum);
        max_sum = max_sum.max(final_sum);
    }

    // Unweld back to original mesh vertices (UV seam vertices get identical weights).
    let mut joints = Vec::with_capacity(mesh.positions.len());
    let mut weights = Vec::with_capacity(mesh.positions.len());
    for &wu in &welded.vert_map {
        joints.push(topo_joints[wu]);
        weights.push(topo_weights[wu]);
    }

    let result = SkinWeights {
        joints,
        weights,
        joint_count: j_count,
    };
    result.validate(mesh.positions.len(), j_count)?;

    let stats = SkinStats {
        vertices: mesh.positions.len(),
        welded_vertices: v_count,
        joints: j_count,
        visible_seeded_ratio: vis_count as f32 / v_count.max(1) as f32,
        avg_influences: inf_sum as f32 / v_count.max(1) as f32,
        min_weight_sum: min_sum,
        max_weight_sum: max_sum,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    };
    Ok((result, stats))
}
