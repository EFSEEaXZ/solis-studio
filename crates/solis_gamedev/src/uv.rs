//! Automatic UV unwrapping into [0, 1]^2 with uniform texel density, honest pixel
//! padding (margin_px), MaxRects 2D packing and MikkTSpace tangent generation.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use glam::Vec2;
use solis_core::scene::Mesh;

use crate::decimate::compute_smooth_normals;
use crate::tangent::compute_tangents;
use crate::uv_charts::{build_charts, Chart};
use crate::uv_geom::{cross2, tris_overlap_2d};

/// Configuration for automatic UV unwrapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UvConfig {
    /// Target texture resolution (pixels) used to compute honest pixel margins.
    pub texture_size: u32,
    /// Minimum separation between islands (and wrap-around border) in pixels.
    pub margin_px: u32,
    /// Maximum normal angle deviation (degrees) within a single UV chart.
    pub angle_limit_deg: f32,
}

impl Default for UvConfig {
    fn default() -> Self {
        Self {
            texture_size: 1024,
            margin_px: 4,
            angle_limit_deg: 52.0,
        }
    }
}

/// Metrics returned by [`unwrap_uv`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UvStats {
    pub islands: usize,
    pub output_verts: usize,
    pub output_tris: usize,
    /// Fraction of [0, 1]^2 covered by UV triangles (0..1).
    pub coverage: f32,
    pub texture_size: u32,
    pub margin_px: u32,
    /// Ratio of max to min texel-density across triangles (1.0 = perfectly uniform).
    pub texel_density_ratio: f32,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Copy)]
struct Rect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

#[derive(Debug, Clone, Copy)]
struct Placement {
    x: f32,
    y: f32,
    rotated: bool,
}

/// MaxRects 2D bin packer (Best Short Side Fit with optional 90-degree rotation).
struct MaxRects {
    free: Vec<Rect>,
}

impl MaxRects {
    fn new(width: f32, height: f32) -> Self {
        Self {
            free: vec![Rect {
                x: 0.0,
                y: 0.0,
                w: width,
                h: height,
            }],
        }
    }

    fn insert(&mut self, w: f32, h: f32) -> Option<Placement> {
        let mut best_short = f32::MAX;
        let mut best_long = f32::MAX;
        let mut best_rect = None;
        let mut best_rot = false;

        for &f in &self.free {
            if w <= f.w && h <= f.h {
                let lo = (f.w - w).min(f.h - h);
                let hi = (f.w - w).max(f.h - h);
                if lo < best_short || (lo == best_short && hi < best_long) {
                    best_short = lo;
                    best_long = hi;
                    best_rect = Some(Rect {
                        x: f.x,
                        y: f.y,
                        w,
                        h,
                    });
                    best_rot = false;
                }
            }
            if h <= f.w && w <= f.h {
                let lo = (f.w - h).min(f.h - w);
                let hi = (f.w - h).max(f.h - w);
                if lo < best_short || (lo == best_short && hi < best_long) {
                    best_short = lo;
                    best_long = hi;
                    best_rect = Some(Rect {
                        x: f.x,
                        y: f.y,
                        w: h,
                        h: w,
                    });
                    best_rot = true;
                }
            }
        }

        let used = best_rect?;
        self.split_free(used);
        self.prune_free();
        Some(Placement {
            x: used.x,
            y: used.y,
            rotated: best_rot,
        })
    }

    fn split_free(&mut self, used: Rect) {
        let mut next = Vec::with_capacity(self.free.len() + 4);
        let eps = 1e-5;
        for f in &self.free {
            let disjoint = used.x >= f.x + f.w - eps
                || used.x + used.w <= f.x + eps
                || used.y >= f.y + f.h - eps
                || used.y + used.h <= f.y + eps;
            if disjoint {
                next.push(*f);
                continue;
            }
            if used.x > f.x + eps {
                next.push(Rect {
                    x: f.x,
                    y: f.y,
                    w: used.x - f.x,
                    h: f.h,
                });
            }
            if used.x + used.w < f.x + f.w - eps {
                next.push(Rect {
                    x: used.x + used.w,
                    y: f.y,
                    w: (f.x + f.w) - (used.x + used.w),
                    h: f.h,
                });
            }
            if used.y > f.y + eps {
                next.push(Rect {
                    x: f.x,
                    y: f.y,
                    w: f.w,
                    h: used.y - f.y,
                });
            }
            if used.y + used.h < f.y + f.h - eps {
                next.push(Rect {
                    x: f.x,
                    y: used.y + used.h,
                    w: f.w,
                    h: (f.y + f.h) - (used.y + used.h),
                });
            }
        }
        self.free = next;
    }

    fn prune_free(&mut self) {
        let eps = 1e-4;
        let n = self.free.len();
        let mut keep = vec![true; n];
        for i in 0..n {
            if !keep[i] {
                continue;
            }
            let a = self.free[i];
            for j in (i + 1)..n {
                if !keep[j] {
                    continue;
                }
                let b = self.free[j];
                let a_in_b = a.x >= b.x - eps
                    && a.y >= b.y - eps
                    && a.x + a.w <= b.x + b.w + eps
                    && a.y + a.h <= b.y + b.h + eps;
                let b_in_a = b.x >= a.x - eps
                    && b.y >= a.y - eps
                    && b.x + b.w <= a.x + a.w + eps
                    && b.y + b.h <= a.y + a.h + eps;
                if a_in_b {
                    keep[i] = false;
                    break;
                }
                if b_in_a {
                    keep[j] = false;
                }
            }
        }
        let mut idx = 0;
        self.free.retain(|_| {
            let k = keep[idx];
            idx += 1;
            k
        });
        // Guard against free-list blowup on meshes with many tiny charts.
        if self.free.len() > 2048 {
            self.free
                .sort_by(|a, b| (b.w * b.h).total_cmp(&(a.w * a.h)));
            self.free.truncate(1024);
        }
    }
}

fn try_pack(
    charts: &[Chart],
    order: &[usize],
    scale: f32,
    canvas: f32,
    pad: f32,
) -> Option<Vec<Placement>> {
    let mut packer = MaxRects::new(canvas, canvas);
    let mut out = vec![
        Placement {
            x: 0.0,
            y: 0.0,
            rotated: false,
        };
        charts.len()
    ];
    for &ci in order {
        let c = &charts[ci];
        let w = (c.size.x * scale).ceil() + pad.ceil();
        let h = (c.size.y * scale).ceil() + pad.ceil();
        if w > canvas || h > canvas {
            return None;
        }
        out[ci] = packer.insert(w, h)?;
    }
    Some(out)
}

/// Automatically unwraps `mesh` into [0, 1]^2 with honest pixel margin and MikkTSpace tangents.
pub fn unwrap_uv(mesh: &Mesh, cfg: &UvConfig) -> Result<(Mesh, UvStats), String> {
    let t0 = Instant::now();
    if mesh.positions.is_empty() || mesh.indices.len() < 3 {
        return Err("mesh has no triangles to unwrap".to_owned());
    }
    if !mesh.indices.len().is_multiple_of(3) {
        return Err("mesh index count is not a multiple of 3".to_owned());
    }
    let tex_size = cfg.texture_size.max(64) as f32;
    let margin = (cfg.margin_px.max(1) as f32).min(tex_size * 0.1);

    let normals = match &mesh.normals {
        Some(n) if n.len() == mesh.positions.len() => n.clone(),
        _ => compute_smooth_normals(&mesh.positions, &mesh.indices),
    };

    let charts = build_charts(&mesh.positions, &mesh.indices, cfg.angle_limit_deg);
    if charts.is_empty() {
        return Err("failed to build UV charts".to_owned());
    }

    // Sort charts descending by max side then area for tight MaxRects packing.
    let mut order: Vec<usize> = (0..charts.len()).collect();
    order.sort_by(|&a, &b| {
        let sa = charts[a].size.max_element();
        let sb = charts[b].size.max_element();
        sb.total_cmp(&sa)
            .then_with(|| charts[b].area_3d.total_cmp(&charts[a].area_3d))
    });

    // Usable canvas leaves half-margin border on all 4 sides, while each chart reserves
    // a full `margin` around its width/height so adjacent charts are separated by >= margin px.
    let canvas = tex_size;
    let total_box_area: f32 = charts
        .iter()
        .map(|c| (c.size.x * c.size.y).max(1e-12))
        .sum();
    let max_side: f32 = charts
        .iter()
        .map(|c| c.size.max_element())
        .fold(1e-6f32, f32::max);
    let mut hi = ((canvas - margin) / max_side)
        .min((canvas * canvas / total_box_area.max(1e-12)).sqrt())
        .max(1e-6);

    // Find a feasible lower bound by halving until packing succeeds.
    let mut lo = hi * 0.5;
    let mut best_pack = try_pack(&charts, &order, hi, canvas, margin);
    let mut best_scale = hi;
    if best_pack.is_none() {
        let mut found = false;
        for _ in 0..32 {
            if let Some(p) = try_pack(&charts, &order, lo, canvas, margin) {
                best_pack = Some(p);
                best_scale = lo;
                found = true;
                break;
            }
            hi = lo;
            lo *= 0.5;
        }
        if !found {
            return Err("UV charts could not fit with the requested margin".to_owned());
        }
        // Binary search between `lo` (feasible) and `hi` (infeasible).
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            if let Some(p) = try_pack(&charts, &order, mid, canvas, margin) {
                best_pack = Some(p);
                best_scale = mid;
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }
    let placements = best_pack.ok_or_else(|| "UV packing failed".to_owned())?;

    // Emit split mesh: one vertex copy per (chart, local_vertex) so UV seams stay crisp.
    let total_v: usize = charts.iter().map(|c| c.orig_verts.len()).sum();
    let total_t: usize = charts.iter().map(|c| c.local_tris.len()).sum();
    let mut out_pos = Vec::with_capacity(total_v);
    let mut out_nrm = Vec::with_capacity(total_v);
    let mut out_uv = Vec::with_capacity(total_v);
    let mut out_idx = Vec::with_capacity(total_t * 3);

    let inv_tex = 1.0 / tex_size;
    let half_m = 0.5 * margin;
    let mut uv_area_sum = 0.0f32;
    let mut min_density = f32::MAX;
    let mut max_density = 0.0f32;

    for (ci, chart) in charts.iter().enumerate() {
        let pl = placements[ci];
        let base_v = out_pos.len() as u32;
        for (lv, &ov) in chart.orig_verts.iter().enumerate() {
            let u = chart.uvs[lv] * best_scale;
            let placed = if pl.rotated {
                // 90-degree CCW rotation inside the allocated box preserves positive UV winding.
                let h = chart.size.y * best_scale;
                Vec2::new(pl.x + half_m + (h - u.y), pl.y + half_m + u.x)
            } else {
                Vec2::new(pl.x + half_m + u.x, pl.y + half_m + u.y)
            };
            let uv = (placed * inv_tex).clamp(Vec2::splat(1e-6), Vec2::splat(1.0 - 1e-6));
            out_pos.push(mesh.positions[ov as usize]);
            out_nrm.push(normals[ov as usize]);
            out_uv.push(uv);
        }
        for &[a, b, c] in &chart.local_tris {
            let (ia, ib, ic) = (base_v + a as u32, base_v + b as u32, base_v + c as u32);
            out_idx.push(ia);
            out_idx.push(ib);
            out_idx.push(ic);
            let a_uv = 0.5
                * cross2(
                    out_uv[ia as usize],
                    out_uv[ib as usize],
                    out_uv[ic as usize],
                );
            let a_3d = 0.5
                * (out_pos[ib as usize] - out_pos[ia as usize])
                    .cross(out_pos[ic as usize] - out_pos[ia as usize])
                    .length();
            if a_uv > 1e-12 && a_3d > 1e-12 {
                uv_area_sum += a_uv;
                let d = (a_uv / a_3d).sqrt();
                min_density = min_density.min(d);
                max_density = max_density.max(d);
            }
        }
    }

    let mut out = Mesh {
        name: mesh.name.clone(),
        positions: out_pos,
        normals: Some(out_nrm),
        uvs: Some(out_uv),
        tangents: None,
        indices: out_idx,
        material: mesh.material,
    };
    compute_tangents(&mut out)?;

    let density_ratio = if min_density.is_finite() && min_density > 1e-9 && max_density > 0.0 {
        max_density / min_density
    } else {
        1.0
    };
    let stats = UvStats {
        islands: charts.len(),
        output_verts: out.positions.len(),
        output_tris: out.indices.len() / 3,
        coverage: uv_area_sum.clamp(0.0, 1.0),
        texture_size: cfg.texture_size.max(64),
        margin_px: cfg.margin_px.max(1),
        texel_density_ratio: density_ratio,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    };
    Ok((out, stats))
}

/// Counts pairs of UV triangles that strictly overlap in [0, 1]^2 (0 = valid non-overlapping UV).
pub fn count_uv_overlaps(mesh: &Mesh) -> usize {
    let Some(uvs) = &mesh.uvs else { return 0 };
    let tris = mesh.indices.as_chunks::<3>().0;
    if tris.len() < 2 {
        return 0;
    }
    let cells = 64i32;
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        let (ua, ub, uc) = (uvs[a as usize], uvs[b as usize], uvs[c as usize]);
        let lo = (ua.min(ub).min(uc) * cells as f32).floor().as_ivec2();
        let hi = (ua.max(ub).max(uc) * cells as f32).floor().as_ivec2();
        for gx in lo.x..=hi.x {
            for gy in lo.y..=hi.y {
                grid.entry((gx, gy)).or_default().push(ti);
            }
        }
    }
    let mut seen = HashSet::new();
    let mut overlaps = 0usize;
    for bucket in grid.values() {
        for i in 0..bucket.len() {
            let a = bucket[i];
            let ta = tris[a];
            let pa = [
                uvs[ta[0] as usize],
                uvs[ta[1] as usize],
                uvs[ta[2] as usize],
            ];
            for &b in &bucket[i + 1..] {
                let key = if a < b { (a, b) } else { (b, a) };
                if !seen.insert(key) {
                    continue;
                }
                let tb = tris[b];
                let shared = ta.iter().filter(|v| tb.contains(v)).count();
                let pb = [
                    uvs[tb[0] as usize],
                    uvs[tb[1] as usize],
                    uvs[tb[2] as usize],
                ];
                if tris_overlap_2d(pa, pb, shared) {
                    overlaps += 1;
                }
            }
        }
    }
    overlaps
}
