//! UV chart segmentation and per-chart LSCM conformal parameterization.
//!
//! Splits a triangle mesh into angle-bounded disk-like charts, flattens each chart via
//! matrix-free Least Squares Conformal Maps (Conjugate Gradient) with a fold-over and
//! overlap verifier, and falls back to bisection if a chart overhangs itself in 2D.

use std::collections::{HashMap, HashSet, VecDeque};

use glam::{Vec2, Vec3};

use crate::uv_geom::{chart_is_valid, cross2, normalize_chart_uvs, project_ortho};

/// One flattened UV island before atlas packing.
#[derive(Debug, Clone)]
pub struct Chart {
    /// Original triangle indices belonging to this chart.
    pub tris: Vec<usize>,
    /// Local vertex list: original mesh vertex index per local vertex.
    pub orig_verts: Vec<u32>,
    /// Local indexed triangles referencing `0..orig_verts.len()`.
    pub local_tris: Vec<[usize; 3]>,
    /// Flattened 2D coordinates shifted so min == (0, 0), scaled to match 3D area.
    pub uvs: Vec<Vec2>,
    /// Bounding box width and height in 3D-scale units.
    pub size: Vec2,
    pub area_3d: f32,
}

fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Matrix-free LSCM solver via Conjugate Gradient on the conformal energy `A^T A x = A^T b`.
fn solve_lscm(
    positions: &[Vec3],
    orig_verts: &[u32],
    local_tris: &[[usize; 3]],
    init_ortho: &[Vec2],
) -> Option<Vec<Vec2>> {
    let nv = orig_verts.len();
    if nv < 3 || local_tris.is_empty() {
        return None;
    }
    let (mut pin_a, mut pin_b) = (0usize, 1usize);
    let (mut lo_x, mut hi_x) = (f32::MAX, f32::MIN);
    for (i, &u) in init_ortho.iter().enumerate() {
        if u.x < lo_x {
            lo_x = u.x;
            pin_a = i;
        }
        if u.x > hi_x {
            hi_x = u.x;
            pin_b = i;
        }
    }
    if pin_a == pin_b {
        return None;
    }

    struct TriFrame {
        v: [usize; 3],
        a: [f64; 3],
        b: [f64; 3],
    }
    let mut frames = Vec::with_capacity(local_tris.len());
    for &[i0, i1, i2] in local_tris {
        let p0 = positions[orig_verts[i0] as usize];
        let p1 = positions[orig_verts[i1] as usize];
        let p2 = positions[orig_verts[i2] as usize];
        let (e1, e2) = (p1 - p0, p2 - p0);
        let x1 = e1.length();
        if x1 <= 1e-9 {
            continue;
        }
        let ex = e1 / x1;
        let x2 = e2.dot(ex);
        let y2 = (e2 - ex * x2).length();
        if y2 <= 1e-9 {
            continue;
        }
        let inv_s = 1.0 / (f64::from(x1) * f64::from(y2)).sqrt();
        frames.push(TriFrame {
            v: [i0, i1, i2],
            a: [
                f64::from(x2 - x1) * inv_s,
                f64::from(-x2) * inv_s,
                f64::from(x1) * inv_s,
            ],
            b: [f64::from(-y2) * inv_s, f64::from(y2) * inv_s, 0.0],
        });
    }
    if frames.is_empty() {
        return None;
    }

    let dof = nv * 2;
    let mut x = vec![0.0f64; dof];
    for (i, &u) in init_ortho.iter().enumerate() {
        x[2 * i] = f64::from(u.x);
        x[2 * i + 1] = f64::from(u.y);
    }
    let is_pinned = |vi: usize| vi == pin_a || vi == pin_b;

    let apply_ata = |vec: &[f64], out: &mut [f64]| {
        out.fill(0.0);
        for f in &frames {
            let (mut r_re, mut r_im) = (0.0, 0.0);
            for k in 0..3 {
                let (u, v) = (vec[2 * f.v[k]], vec[2 * f.v[k] + 1]);
                r_re += f.a[k] * u - f.b[k] * v;
                r_im += f.b[k] * u + f.a[k] * v;
            }
            for k in 0..3 {
                let vi = f.v[k];
                if is_pinned(vi) {
                    continue;
                }
                out[2 * vi] += f.a[k] * r_re + f.b[k] * r_im;
                out[2 * vi + 1] += -f.b[k] * r_re + f.a[k] * r_im;
            }
        }
    };

    let mut r = vec![0.0f64; dof];
    apply_ata(&x, &mut r);
    for v in &mut r {
        *v = -*v;
    }
    let mut p = r.clone();
    let mut ap = vec![0.0f64; dof];
    let mut rs_old: f64 = r.iter().map(|v| v * v).sum();
    let iters = (nv * 2).clamp(40, 140);

    for _ in 0..iters {
        if rs_old < 1e-16 {
            break;
        }
        apply_ata(&p, &mut ap);
        let p_ap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if p_ap <= 1e-20 || !p_ap.is_finite() {
            break;
        }
        let alpha = rs_old / p_ap;
        let mut rs_new = 0.0;
        for i in 0..dof {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            rs_new += r[i] * r[i];
        }
        let beta = rs_new / rs_old;
        for i in 0..dof {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
    }

    let out: Vec<Vec2> = (0..nv)
        .map(|i| Vec2::new(x[2 * i] as f32, x[2 * i + 1] as f32))
        .collect();
    let signed_area: f32 = local_tris
        .iter()
        .map(|&[a, b, c]| cross2(out[a], out[b], out[c]))
        .sum();
    let out = if signed_area < 0.0 {
        out.into_iter().map(|u| Vec2::new(u.x, -u.y)).collect()
    } else {
        out
    };
    chart_is_valid(&out, local_tris).then_some(out)
}

fn build_chart_recursive(
    positions: &[Vec3],
    indices: &[u32],
    tri_ids: Vec<usize>,
    out: &mut Vec<Chart>,
) {
    if tri_ids.is_empty() {
        return;
    }
    let mut vert_map: HashMap<u32, usize> = HashMap::new();
    let mut orig_verts = Vec::new();
    let mut local_tris = Vec::with_capacity(tri_ids.len());
    let mut n_avg = Vec3::ZERO;
    let mut area_3d = 0.0f32;

    for &ti in &tri_ids {
        let base = ti * 3;
        let tri = [indices[base], indices[base + 1], indices[base + 2]];
        let p = tri.map(|i| positions[i as usize]);
        let cr = (p[1] - p[0]).cross(p[2] - p[0]);
        n_avg += cr;
        area_3d += 0.5 * cr.length();
        let mut lt = [0usize; 3];
        for (k, &vi) in tri.iter().enumerate() {
            let id = *vert_map.entry(vi).or_insert_with(|| {
                let id = orig_verts.len();
                orig_verts.push(vi);
                id
            });
            lt[k] = id;
        }
        local_tris.push(lt);
    }

    let ortho = project_ortho(positions, &orig_verts, n_avg);
    let mut chosen = solve_lscm(positions, &orig_verts, &local_tris, &ortho);
    if chosen.is_none() && chart_is_valid(&ortho, &local_tris) {
        chosen = Some(ortho);
    }

    if let Some(mut uvs) = chosen {
        let size = normalize_chart_uvs(&mut uvs, &local_tris, area_3d);
        out.push(Chart {
            tris: tri_ids,
            orig_verts,
            local_tris,
            uvs,
            size,
            area_3d,
        });
        return;
    }

    if tri_ids.len() == 1 {
        let lt = local_tris[0];
        let p0 = positions[orig_verts[lt[0]] as usize];
        let p1 = positions[orig_verts[lt[1]] as usize];
        let p2 = positions[orig_verts[lt[2]] as usize];
        let e1 = p1 - p0;
        let len1 = e1.length().max(1e-6);
        let ex = e1 / len1;
        let e2 = p2 - p0;
        let x2 = e2.dot(ex);
        let y2 = (e2 - ex * x2).length().max(1e-6);
        let mut uvs = vec![Vec2::ZERO; orig_verts.len()];
        uvs[lt[1]] = Vec2::new(len1, 0.0);
        uvs[lt[2]] = Vec2::new(x2, y2);
        let size = normalize_chart_uvs(&mut uvs, &local_tris, area_3d);
        out.push(Chart {
            tris: tri_ids,
            orig_verts,
            local_tris,
            uvs,
            size,
            area_3d,
        });
        return;
    }

    let mut centroids: Vec<(usize, Vec3)> = tri_ids
        .iter()
        .map(|&ti| {
            let b = ti * 3;
            let c = (positions[indices[b] as usize]
                + positions[indices[b + 1] as usize]
                + positions[indices[b + 2] as usize])
                / 3.0;
            (ti, c)
        })
        .collect();
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for &(_, c) in &centroids {
        lo = lo.min(c);
        hi = hi.max(c);
    }
    let ext = hi - lo;
    let axis = if ext.x >= ext.y && ext.x >= ext.z {
        0
    } else if ext.y >= ext.z {
        1
    } else {
        2
    };
    centroids.sort_by(|a, b| a.1[axis].total_cmp(&b.1[axis]));
    let mid = centroids.len() / 2;
    let left: Vec<usize> = centroids[..mid].iter().map(|&(ti, _)| ti).collect();
    let right: Vec<usize> = centroids[mid..].iter().map(|&(ti, _)| ti).collect();
    build_chart_recursive(positions, indices, left, out);
    build_chart_recursive(positions, indices, right, out);
}

type PosKey = (i64, i64, i64);

fn quant_pos(p: Vec3) -> PosKey {
    (
        (p.x * 1e4).round() as i64,
        (p.y * 1e4).round() as i64,
        (p.z * 1e4).round() as i64,
    )
}

fn seam_edge_key(a: Vec3, b: Vec3) -> (PosKey, PosKey) {
    let ka = quant_pos(a);
    let kb = quant_pos(b);
    if ka <= kb {
        (ka, kb)
    } else {
        (kb, ka)
    }
}

/// Segments a mesh into angle-bounded charts and flattens each one cleanly.
pub fn build_charts(positions: &[Vec3], indices: &[u32], angle_limit_deg: f32) -> Vec<Chart> {
    build_charts_with_seams(positions, indices, angle_limit_deg, &[], false)
}

/// Segments a mesh respecting user-marked 3D seam edges (`seam_segments`).
/// When `respect_seams_only` is true and seams are provided, charts grow strictly up to
/// marked seams (LSCM recursive bisection still prevents any fold-overs).
pub fn build_charts_with_seams(
    positions: &[Vec3],
    indices: &[u32],
    angle_limit_deg: f32,
    seam_segments: &[[Vec3; 2]],
    respect_seams_only: bool,
) -> Vec<Chart> {
    let ntris = indices.len() / 3;
    let mut normals = vec![Vec3::Y; ntris];
    let mut areas = vec![0.0f32; ntris];
    let has_seams = !seam_segments.is_empty();
    let seam_set: HashSet<(PosKey, PosKey)> = seam_segments
        .iter()
        .map(|&[a, b]| seam_edge_key(a, b))
        .collect();

    // When seams are active, also match edges by quantized 3D positions so flat-shaded
    // meshes with split vertices still group smoothly inside user seams.
    let mut edge_map: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(ntris * 2);
    let mut pos_edge_map: HashMap<(PosKey, PosKey), Vec<usize>> = if has_seams {
        HashMap::with_capacity(ntris * 2)
    } else {
        HashMap::new()
    };

    for ti in 0..ntris {
        let b = ti * 3;
        let t = [indices[b], indices[b + 1], indices[b + 2]];
        let cr = (positions[t[1] as usize] - positions[t[0] as usize])
            .cross(positions[t[2] as usize] - positions[t[0] as usize]);
        let len = cr.length();
        if len > 1e-12 {
            normals[ti] = cr / len;
            areas[ti] = 0.5 * len;
        }
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if has_seams {
                let pk = seam_edge_key(positions[u as usize], positions[v as usize]);
                if seam_set.contains(&pk) {
                    continue;
                }
                pos_edge_map.entry(pk).or_default().push(ti);
            } else {
                edge_map.entry(edge_key(u, v)).or_default().push(ti);
            }
        }
    }

    let mut adj = vec![Vec::new(); ntris];
    if has_seams {
        for list in pos_edge_map.values() {
            if list.len() == 2 {
                adj[list[0]].push(list[1]);
                adj[list[1]].push(list[0]);
            }
        }
    } else {
        for list in edge_map.values() {
            if list.len() == 2 {
                adj[list[0]].push(list[1]);
                adj[list[1]].push(list[0]);
            }
        }
    }

    for nbs in &mut adj {
        nbs.sort_unstable();
    }

    let mut order: Vec<usize> = (0..ntris).collect();
    order.sort_by(|&a, &b| areas[b].total_cmp(&areas[a]));

    let seams_only = respect_seams_only && has_seams;
    let cos_lim = angle_limit_deg.clamp(15.0, 80.0).to_radians().cos();
    let cos_dihedral = (angle_limit_deg * 1.15)
        .clamp(20.0, 85.0)
        .to_radians()
        .cos();
    let mut owner = vec![usize::MAX; ntris];
    let mut raw_charts: Vec<Vec<usize>> = Vec::new();

    for seed in order {
        if owner[seed] != usize::MAX {
            continue;
        }
        let cid = raw_charts.len();
        owner[seed] = cid;
        let seed_n = normals[seed];
        let mut avg_n = seed_n * areas[seed].max(1e-6);
        let mut members = vec![seed];
        let mut queue = VecDeque::new();
        queue.push_back(seed);

        while let Some(cur) = queue.pop_front() {
            let cur_n = normals[cur];
            let mean_n = avg_n.normalize_or(seed_n);
            for &nb in &adj[cur] {
                if owner[nb] != usize::MAX {
                    continue;
                }
                let nn = normals[nb];
                let ok = seams_only
                    || (nn.dot(seed_n) >= cos_lim
                        && nn.dot(mean_n) >= cos_lim
                        && nn.dot(cur_n) >= cos_dihedral);
                if ok {
                    owner[nb] = cid;
                    avg_n += nn * areas[nb].max(1e-6);
                    members.push(nb);
                    queue.push_back(nb);
                }
            }
        }
        raw_charts.push(members);
    }

    let merge_cos = (angle_limit_deg + 15.0)
        .clamp(30.0, 84.0)
        .to_radians()
        .cos();
    for cid in 0..raw_charts.len() {
        if raw_charts[cid].is_empty() || raw_charts[cid].len() > 2 {
            continue;
        }
        let mut best_target = None;
        let mut best_dot = merge_cos;
        for &ti in &raw_charts[cid] {
            for &nb in &adj[ti] {
                let oc = owner[nb];
                if oc != cid && oc < raw_charts.len() && raw_charts[oc].len() > 2 {
                    let d = normals[ti].dot(normals[nb]);
                    if d > best_dot {
                        best_dot = d;
                        best_target = Some(oc);
                    }
                }
            }
        }
        if let Some(target) = best_target {
            let moved = std::mem::take(&mut raw_charts[cid]);
            for ti in moved {
                owner[ti] = target;
                raw_charts[target].push(ti);
            }
        }
    }

    let mut charts = Vec::new();
    for group in raw_charts {
        if !group.is_empty() {
            build_chart_recursive(positions, indices, group, &mut charts);
        }
    }
    charts
}
