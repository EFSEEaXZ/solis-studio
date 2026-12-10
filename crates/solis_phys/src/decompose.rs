//! Game collision proxy generation: OBB, Capsule, vertex-budgeted QuickHull and
//! concavity-driven Multi-Hull convex decomposition (`2..=16` hulls, `<= 32` verts).

use std::time::Instant;

use glam::{Quat, Vec3};

use crate::decompose_fit::{capsule_from_points, obb_from_points, pca_frame};
use crate::hull::ConvexHull;
use crate::mesh::TriMesh;

pub use crate::decompose_fit::bounded_hull;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColliderKind {
    Box,
    Capsule,
    ConvexHull,
    #[default]
    MultiHull,
}

impl ColliderKind {
    pub const ALL: [Self; 4] = [Self::MultiHull, Self::ConvexHull, Self::Box, Self::Capsule];

    pub fn label(self) -> &'static str {
        match self {
            Self::Box => "Box",
            Self::Capsule => "Capsule",
            Self::ConvexHull => "ConvexHull",
            Self::MultiHull => "MultiHull",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "box" | "obb" => Some(Self::Box),
            "capsule" | "cap" => Some(Self::Capsule),
            "convex" | "convex_hull" | "hull" => Some(Self::ConvexHull),
            "multi" | "multi_hull" | "multihull" | "vhacd" => Some(Self::MultiHull),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecomposeConfig {
    pub kind: ColliderKind,
    pub max_hulls: usize,
    pub max_verts_per_hull: usize,
    pub min_thickness: f32,
}

impl Default for DecomposeConfig {
    fn default() -> Self {
        Self {
            kind: ColliderKind::MultiHull,
            max_hulls: 8,
            max_verts_per_hull: 32,
            min_thickness: 0.004,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ProxyShape {
    Box {
        center: Vec3,
        rotation: Quat,
        half_extents: Vec3,
    },
    Capsule {
        center: Vec3,
        rotation: Quat,
        radius: f32,
        half_height: f32,
    },
    Hull,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CollisionProxy {
    pub name: String,
    pub shape: ProxyShape,
    pub hull: ConvexHull,
    pub mesh: TriMesh,
    pub vertex_count: usize,
    pub tri_count: usize,
    pub volume: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecomposeStats {
    pub kind: ColliderKind,
    pub hull_count: usize,
    pub max_verts: usize,
    pub total_verts: usize,
    pub total_tris: usize,
    pub total_volume: f32,
    pub elapsed_ms: f64,
}

struct TriInfo {
    verts: [Vec3; 3],
    centroid: Vec3,
    area: f32,
}

struct Cluster {
    tris: Vec<usize>,
    hull: ConvexHull,
    hull_vol: f32,
    concavity: f32,
    deepest_pt: Vec3,
}

fn hull_depth(hull: &ConvexHull, p: Vec3) -> f32 {
    let mut min_d = f32::MAX;
    for f in &hull.faces {
        min_d = min_d.min(f.offset - f.normal.dot(p));
    }
    min_d.max(0.0)
}

fn sample_cluster_points(tris: &[TriInfo], idxs: &[usize], limit: usize) -> Vec<Vec3> {
    let stride = (idxs.len() / limit.max(1)).max(1);
    let mut pts = Vec::with_capacity(idxs.len().min(limit) * 3);
    for &ti in idxs.iter().step_by(stride) {
        pts.extend_from_slice(&tris[ti].verts);
    }
    pts
}

fn build_cluster(
    tris: &[TriInfo],
    idxs: Vec<usize>,
    max_verts: usize,
    min_thickness: f32,
) -> Option<Cluster> {
    if idxs.is_empty() {
        return None;
    }
    let mut pts = Vec::with_capacity(idxs.len() * 3);
    for &ti in &idxs {
        pts.extend_from_slice(&tris[ti].verts);
    }
    let hull = bounded_hull(&pts, max_verts, min_thickness)?;
    let hull_vol = hull.volume().abs().max(1e-9);
    let mut concavity = 0.0f32;
    let mut deepest_val = -1.0f32;
    let mut deepest_pt = tris[idxs[0]].centroid;
    for &ti in &idxs {
        let d = hull_depth(&hull, tris[ti].centroid);
        concavity += d * tris[ti].area;
        if d > deepest_val {
            deepest_val = d;
            deepest_pt = tris[ti].centroid;
        }
    }
    Some(Cluster {
        tris: idxs,
        hull,
        hull_vol,
        concavity,
        deepest_pt,
    })
}

fn split_cluster(
    tris: &[TriInfo],
    cluster: &Cluster,
    max_verts: usize,
    min_thickness: f32,
) -> Option<(Cluster, Cluster)> {
    if cluster.tris.len() < 8 {
        return None;
    }
    let centroids: Vec<Vec3> = cluster.tris.iter().map(|&i| tris[i].centroid).collect();
    let (_, basis) = pca_frame(&centroids);
    let axes = [basis.x_axis, basis.y_axis, basis.z_axis];

    let mut best_score = f32::MAX;
    let mut best_split: Option<(Vec<usize>, Vec<usize>)> = None;

    for axis in axes {
        let mut projs: Vec<f32> = centroids.iter().map(|c| c.dot(axis)).collect();
        projs.sort_by(f32::total_cmp);
        let n = projs.len();
        let lo = projs[0];
        let hi = projs[n - 1];
        let span = hi - lo;
        let mut planes = vec![
            projs[n / 4],
            projs[n / 2],
            projs[(n * 3) / 4],
            cluster.deepest_pt.dot(axis),
        ];
        for t in [0.15f32, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85] {
            planes.push(lo + span * t);
        }
        planes.sort_by(f32::total_cmp);
        planes.dedup_by(|a, b| (*a - *b).abs() < 1e-5);

        for d in planes {
            let mut left = Vec::new();
            let mut right = Vec::new();
            for &ti in &cluster.tris {
                if tris[ti].centroid.dot(axis) <= d {
                    left.push(ti);
                } else {
                    right.push(ti);
                }
            }
            if left.len() < 4 || right.len() < 4 {
                continue;
            }
            let l_pts = sample_cluster_points(tris, &left, 96);
            let r_pts = sample_cluster_points(tris, &right, 96);
            let Some(hl) = bounded_hull(&l_pts, 16, min_thickness) else {
                continue;
            };
            let Some(hr) = bounded_hull(&r_pts, 16, min_thickness) else {
                continue;
            };
            let vol_sum = hl.volume().abs() + hr.volume().abs();
            // Penalize clusters whose interior still contains deeply concave triangles.
            let sample_concavity = |idxs: &[usize], h: &ConvexHull| -> f32 {
                let stride = (idxs.len() / 64).max(1);
                idxs.iter()
                    .step_by(stride)
                    .map(|&ti| hull_depth(h, tris[ti].centroid) * tris[ti].area)
                    .sum::<f32>()
                    * stride as f32
            };
            let conc_sum = sample_concavity(&left, &hl) + sample_concavity(&right, &hr);
            let score = vol_sum + 2.5 * conc_sum;
            if score < best_score {
                best_score = score;
                best_split = Some((left, right));
            }
        }
    }

    let (left_idx, right_idx) = best_split?;
    let c_left = build_cluster(tris, left_idx, max_verts, min_thickness)?;
    let c_right = build_cluster(tris, right_idx, max_verts, min_thickness)?;
    Some((c_left, c_right))
}

fn proxy_from_hull(name: String, shape: ProxyShape, hull: ConvexHull) -> CollisionProxy {
    let mesh = hull.to_trimesh();
    let vertex_count = hull.vertices.len();
    let tri_count = mesh.triangle_count();
    let volume = hull.volume().abs();
    CollisionProxy {
        name,
        shape,
        hull,
        mesh,
        vertex_count,
        tri_count,
        volume,
    }
}

/// Checks that every hull vertex satisfies every half-space `n . v <= offset + eps`
/// and the hull has at least 4 faces and positive volume.
pub fn is_valid_convex_hull(hull: &ConvexHull, eps: f32) -> bool {
    if hull.faces.len() < 4 || hull.vertices.len() < 4 || hull.volume() <= 0.0 {
        return false;
    }
    for f in &hull.faces {
        if f.verts.len() < 3 || !f.normal.is_finite() || (f.normal.length() - 1.0).abs() > 1e-3 {
            return false;
        }
        for &v in &hull.vertices {
            if f.normal.dot(v) > f.offset + eps {
                return false;
            }
        }
    }
    true
}

/// Generates collision proxies (`Box`, `Capsule`, `ConvexHull`, or `MultiHull`) from `mesh`.
pub fn generate_collision_proxies(
    base_name: &str,
    mesh: &TriMesh,
    cfg: &DecomposeConfig,
) -> Result<(Vec<CollisionProxy>, DecomposeStats), String> {
    let t0 = Instant::now();
    if mesh.positions.is_empty() || mesh.indices.len() < 3 {
        return Err("mesh has no triangles for collider generation".to_owned());
    }
    let clean_pts: Vec<Vec3> = mesh
        .positions
        .iter()
        .copied()
        .filter(|p| p.is_finite())
        .collect();
    if clean_pts.is_empty() {
        return Err("mesh has no finite vertices".to_owned());
    }

    let min_thick = cfg.min_thickness.max(1e-4);
    let max_verts = cfg.max_verts_per_hull.clamp(8, 256);

    let proxies = match cfg.kind {
        ColliderKind::Box => {
            let (center, rotation, half_extents, hull) = obb_from_points(&clean_pts, min_thick);
            vec![proxy_from_hull(
                format!("{base_name}_Col_0-colonly"),
                ProxyShape::Box {
                    center,
                    rotation,
                    half_extents,
                },
                hull,
            )]
        }
        ColliderKind::Capsule => {
            let (center, rotation, radius, half_height, hull) =
                capsule_from_points(&clean_pts, min_thick);
            vec![proxy_from_hull(
                format!("{base_name}_Col_0-colonly"),
                ProxyShape::Capsule {
                    center,
                    rotation,
                    radius,
                    half_height,
                },
                hull,
            )]
        }
        ColliderKind::ConvexHull => {
            let hull = bounded_hull(&clean_pts, max_verts, min_thick)
                .ok_or_else(|| "failed to build convex hull".to_owned())?;
            vec![proxy_from_hull(
                format!("{base_name}_Col_0-colonly"),
                ProxyShape::Hull,
                hull,
            )]
        }
        ColliderKind::MultiHull => {
            let target_hulls = cfg.max_hulls.clamp(2, 16);
            let tris: Vec<TriInfo> = mesh
                .triangles()
                .filter(|&[a, b, c]| a.is_finite() && b.is_finite() && c.is_finite())
                .map(|[a, b, c]| TriInfo {
                    verts: [a, b, c],
                    centroid: (a + b + c) / 3.0,
                    area: 0.5 * (b - a).cross(c - a).length(),
                })
                .collect();
            let all_idx: Vec<usize> = (0..tris.len()).collect();
            let root = build_cluster(&tris, all_idx, max_verts, min_thick)
                .ok_or_else(|| "failed to build initial convex cluster".to_owned())?;
            let mut clusters = vec![root];
            let mut blocked = vec![false];

            while clusters.len() < target_hulls {
                let mut best_i = None;
                let mut best_metric = -1.0f32;
                for (i, c) in clusters.iter().enumerate() {
                    if blocked[i] || c.tris.len() < 8 {
                        continue;
                    }
                    let metric = c.concavity + 0.02 * c.hull_vol;
                    if metric > best_metric {
                        best_metric = metric;
                        best_i = Some(i);
                    }
                }
                let Some(idx) = best_i else {
                    break;
                };
                if let Some((cl, cr)) = split_cluster(&tris, &clusters[idx], max_verts, min_thick) {
                    clusters.swap_remove(idx);
                    blocked.swap_remove(idx);
                    clusters.push(cl);
                    blocked.push(false);
                    clusters.push(cr);
                    blocked.push(false);
                } else {
                    blocked[idx] = true;
                }
            }

            clusters
                .into_iter()
                .enumerate()
                .map(|(i, c)| {
                    proxy_from_hull(
                        format!("{base_name}_Col_{i}-colonly"),
                        ProxyShape::Hull,
                        c.hull,
                    )
                })
                .collect()
        }
    };

    let max_v = proxies.iter().map(|p| p.vertex_count).max().unwrap_or(0);
    let total_v = proxies.iter().map(|p| p.vertex_count).sum();
    let total_t = proxies.iter().map(|p| p.tri_count).sum();
    let total_vol = proxies.iter().map(|p| p.volume).sum();
    let stats = DecomposeStats {
        kind: cfg.kind,
        hull_count: proxies.len(),
        max_verts: max_v,
        total_verts: total_v,
        total_tris: total_t,
        total_volume: total_vol,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    };
    Ok((proxies, stats))
}
