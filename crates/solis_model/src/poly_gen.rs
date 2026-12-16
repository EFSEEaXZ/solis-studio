//! Direct clean-quad procedural mesh generators on [`PolyMesh`]:
//! - `lathe`: smooth revolved quad surfaces (with optional corner-preserving Chaikin smoothing),
//! - `extrude_2d`: 2D non-convex polygon extrusion with safe bevel rings and ear-clipping caps,
//! - `sweep_curve`: twist-free Catmull-Rom 3D curve sweep (Parallel Transport / Bishop frame).

use std::f32::consts::{PI, TAU};

use glam::{Quat, Vec2, Vec3};

use crate::poly::PolyMesh;

pub const CURVE_PRESETS: [&str; 5] = ["Cable", "ArchTube", "Handle", "CoilSpring", "RingTube"];

/// Built-in 3D control-point curves scaled to overall size `s`, returning `(points, radius, closed)`.
pub fn curve_preset(name: &str, s: f32) -> Option<(Vec<Vec3>, f32, bool)> {
    let s = s.max(1e-3);
    let out = match name
        .trim()
        .to_ascii_lowercase()
        .replace([' ', '-'], "_")
        .as_str()
    {
        "cable" | "wire" | "hose" => (
            vec![
                Vec3::new(-0.50, 0.0, 0.0),
                Vec3::new(-0.22, 0.14, 0.16),
                Vec3::new(0.05, -0.08, -0.14),
                Vec3::new(0.28, 0.16, 0.08),
                Vec3::new(0.50, 0.0, 0.0),
            ],
            0.032,
            false,
        ),
        "archtube" | "arch_tube" | "arch" => (
            vec![
                Vec3::new(-0.42, -0.45, 0.0),
                Vec3::new(-0.42, 0.08, 0.0),
                Vec3::new(-0.26, 0.40, 0.0),
                Vec3::new(0.0, 0.48, 0.0),
                Vec3::new(0.26, 0.40, 0.0),
                Vec3::new(0.42, 0.08, 0.0),
                Vec3::new(0.42, -0.45, 0.0),
            ],
            0.065,
            false,
        ),
        "handle" | "grip" => (
            vec![
                Vec3::new(0.0, -0.42, 0.0),
                Vec3::new(0.22, -0.34, 0.0),
                Vec3::new(0.32, 0.0, 0.0),
                Vec3::new(0.22, 0.34, 0.0),
                Vec3::new(0.0, 0.42, 0.0),
            ],
            0.055,
            false,
        ),
        "coilspring" | "coil_spring" | "spring" | "coil" => {
            let turns = 3usize;
            let per_turn = 10usize;
            let total = turns * per_turn + 1;
            let mut pts = Vec::with_capacity(total);
            for i in 0..total {
                let t = i as f32 / (total - 1) as f32;
                let a = t * turns as f32 * TAU;
                pts.push(Vec3::new(a.cos() * 0.24, (t - 0.5) * 0.86, a.sin() * 0.24));
            }
            (pts, 0.042, false)
        }
        "ringtube" | "ring_tube" | "knot" | "torus_curve" => {
            let n = 16usize;
            let mut pts = Vec::with_capacity(n);
            for i in 0..n {
                let a = i as f32 * TAU / n as f32;
                // Gentle trefoil-like undulation in Y for an interesting closed tube.
                let r = 0.38 + 0.07 * (3.0 * a).cos();
                let y = 0.09 * (3.0 * a).sin();
                pts.push(Vec3::new(a.cos() * r, y, a.sin() * r));
            }
            (pts, 0.055, true)
        }
        _ => return None,
    };
    let pts = out.0.into_iter().map(|p| p * s).collect();
    Some((pts, out.1 * s, out.2))
}

fn signed_area_2d(pts: &[Vec2]) -> f32 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut a = 0.0;
    for i in 0..n {
        let p = pts[i];
        let q = pts[(i + 1) % n];
        a += p.x * q.y - q.x * p.y;
    }
    0.5 * a
}

/// Corner-preserving Chaikin smoothing on a closed 2D profile; keeps sharp corners
/// (`cos_angle < 0.35`) and axis-clamped pole vertices (`r <= 1e-5`) crisp.
fn smooth_lathe_profile(pts: &[Vec2], iters: u32) -> Vec<Vec2> {
    let mut cur = pts.to_vec();
    for _ in 0..iters.min(3) {
        let n = cur.len();
        if n < 3 {
            break;
        }
        let mut next = Vec::with_capacity(n * 2);
        for i in 0..n {
            let prev = cur[(i + n - 1) % n];
            let p = cur[i];
            let nxt = cur[(i + 1) % n];
            let d0 = (p - prev).normalize_or_zero();
            let d1 = (nxt - p).normalize_or_zero();
            let sharp = p.x <= 1e-5 || d0.dot(d1) < 0.35;
            if sharp {
                next.push(p);
            } else {
                let q0 = prev.lerp(p, 0.75);
                let q1 = p.lerp(nxt, 0.25);
                next.push(Vec2::new(q0.x.max(0.0), q0.y));
                next.push(Vec2::new(q1.x.max(0.0), q1.y));
            }
        }
        cur = next;
    }
    cur
}

/// Robust 2D ear-clipping triangulation for arbitrary simple CCW polygons (including non-convex).
pub(crate) fn ear_clip_2d(pts: &[Vec2]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[0, 1, 2]];
    }
    let ccw = signed_area_2d(pts) >= 0.0;
    let mut idx: Vec<usize> = if ccw {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };
    let cross2 = |a: Vec2, b: Vec2, c: Vec2| (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    let in_tri = |p: Vec2, a: Vec2, b: Vec2, c: Vec2| {
        let c0 = cross2(a, b, p);
        let c1 = cross2(b, c, p);
        let c2 = cross2(c, a, p);
        c0 >= -1e-7 && c1 >= -1e-7 && c2 >= -1e-7
    };

    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = 0usize;
    let max_iters = n * n + 16;
    while idx.len() > 3 && guard < max_iters {
        guard += 1;
        let m = idx.len();
        let mut clipped = false;
        for i in 0..m {
            let ia = idx[(i + m - 1) % m];
            let ib = idx[i];
            let ic = idx[(i + 1) % m];
            let (a, b, c) = (pts[ia], pts[ib], pts[ic]);
            if cross2(a, b, c) <= 1e-9 {
                continue;
            }
            let any_inside = idx
                .iter()
                .copied()
                .filter(|&k| k != ia && k != ib && k != ic)
                .any(|k| in_tri(pts[k], a, b, c));
            if any_inside {
                continue;
            }
            tris.push(if ccw { [ia, ib, ic] } else { [ic, ib, ia] });
            idx.remove(i);
            clipped = true;
            break;
        }
        if !clipped {
            // Degenerate/collinear vertex fallback: clip the sharpest remaining corner.
            let ia = idx[0];
            let ib = idx[1];
            let ic = idx[2];
            tris.push(if ccw { [ia, ib, ic] } else { [ic, ib, ia] });
            idx.remove(1);
        }
    }
    if idx.len() == 3 {
        let (ia, ib, ic) = (idx[0], idx[1], idx[2]);
        tris.push(if ccw { [ia, ib, ic] } else { [ic, ib, ia] });
    }
    tris
}

/// Safe inward miter offset of a closed CCW 2D polygon for beveled extrusions.
fn inset_polygon_2d(pts: &[Vec2], dist: f32) -> Vec<Vec2> {
    let n = pts.len();
    if n < 3 || dist <= 1e-6 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let cur = pts[i];
        let next = pts[(i + 1) % n];
        let e0 = (cur - prev).normalize_or_zero();
        let e1 = (next - cur).normalize_or_zero();
        // Inward left-hand normals for CCW polygon.
        let n0 = Vec2::new(-e0.y, e0.x);
        let n1 = Vec2::new(-e1.y, e1.x);
        let bis = (n0 + n1).normalize_or(n0);
        let denom = bis.dot(n0).max(0.35);
        // Clamp inset so bevel never collapses edges.
        let max_len = (cur - prev).length().min((next - cur).length()) * 0.42;
        let step = (dist / denom).min(max_len);
        out.push(cur + bis * step);
    }
    out
}

fn catmull_rom_3d(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

impl PolyMesh {
    /// Direct clean-quad revolved mesh from a closed 2D `(radius >= 0, y)` profile around Y.
    /// `smooth_subdiv` (`0..=3`) applies corner-preserving Chaikin smoothing to curved segments.
    pub fn lathe(profile: &[[f32; 2]], segments: u32, smooth_subdiv: u32) -> Result<Self, String> {
        if profile.len() < 3 {
            return Err("lathe profile needs at least 3 points".to_owned());
        }
        let segs = segments.clamp(6, 128) as usize;
        let mut pts: Vec<Vec2> = profile
            .iter()
            .map(|&[r, y]| Vec2::new(r.max(0.0), y))
            .collect();
        if signed_area_2d(&pts) < 0.0 {
            pts.reverse();
        }
        // Remove consecutive duplicate points.
        pts.dedup_by(|a, b| a.distance_squared(*b) < 1e-10);
        if pts.len() >= 2 && pts[0].distance_squared(*pts.last().unwrap_or(&pts[0])) < 1e-10 {
            pts.pop();
        }
        if smooth_subdiv > 0 {
            pts = smooth_lathe_profile(&pts, smooth_subdiv);
        }
        let n = pts.len();
        if n < 3 {
            return Err("degenerate lathe profile".to_owned());
        }

        // Each profile point produces either a single pole vertex (r <= eps) or a ring of `segs`.
        enum Ring {
            Pole(u32),
            Loop(u32),
        }
        let mut vertices = Vec::with_capacity(n * segs);
        let mut rings = Vec::with_capacity(n);
        for &p in &pts {
            if p.x <= 1e-5 {
                let id = vertices.len() as u32;
                vertices.push(Vec3::new(0.0, p.y, 0.0));
                rings.push(Ring::Pole(id));
            } else {
                let base = vertices.len() as u32;
                for i in 0..segs {
                    let a = i as f32 * TAU / segs as f32;
                    vertices.push(Vec3::new(p.x * a.cos(), p.y, p.x * a.sin()));
                }
                rings.push(Ring::Loop(base));
            }
        }

        let mut faces = Vec::with_capacity(n * segs);
        for k in 0..n {
            let kn = (k + 1) % n;
            match (&rings[k], &rings[kn]) {
                (Ring::Pole(_), Ring::Pole(_)) => {}
                (Ring::Pole(pole), Ring::Loop(b1)) => {
                    for i in 0..segs {
                        let j = (i + 1) % segs;
                        faces.push(vec![*pole, b1 + i as u32, b1 + j as u32]);
                    }
                }
                (Ring::Loop(b0), Ring::Pole(pole)) => {
                    for i in 0..segs {
                        let j = (i + 1) % segs;
                        faces.push(vec![b0 + j as u32, b0 + i as u32, *pole]);
                    }
                }
                (Ring::Loop(b0), Ring::Loop(b1)) => {
                    for i in 0..segs {
                        let j = (i + 1) % segs;
                        faces.push(vec![
                            b0 + j as u32,
                            b0 + i as u32,
                            b1 + i as u32,
                            b1 + j as u32,
                        ]);
                    }
                }
            }
        }
        let mut pm = Self::new(vertices, faces, true);
        pm.compact_unused_vertices();
        Ok(pm)
    }

    /// Direct clean-quad 2D polygon extrusion along Z with optional beveled rims and
    /// ear-clipped end caps (works for arbitrary non-convex polygons like Gear, Star, Arch).
    pub fn extrude_2d(
        profile: &[[f32; 2]],
        depth: f32,
        bevel: f32,
        bevel_segs: u32,
    ) -> Result<Self, String> {
        if profile.len() < 3 {
            return Err("extrude profile needs at least 3 points".to_owned());
        }
        let mut pts: Vec<Vec2> = profile.iter().map(|&[x, y]| Vec2::new(x, y)).collect();
        pts.dedup_by(|a, b| a.distance_squared(*b) < 1e-10);
        if pts.len() >= 2 && pts[0].distance_squared(*pts.last().unwrap_or(&pts[0])) < 1e-10 {
            pts.pop();
        }
        if pts.len() < 3 {
            return Err("degenerate extrude profile".to_owned());
        }
        if signed_area_2d(&pts) < 0.0 {
            pts.reverse();
        }
        let n = pts.len();
        let hz = depth.abs().max(1e-4) * 0.5;
        let bev = bevel.clamp(0.0, hz * 0.45);
        let bsegs = if bev > 1e-5 {
            bevel_segs.clamp(1, 4) as usize
        } else {
            0
        };

        // Build Z rings from back (-hz) to front (+hz).
        let mut rings: Vec<(f32, Vec<Vec2>)> = Vec::new();
        if bsegs > 0 {
            for s in 0..=bsegs {
                let ang = (s as f32 / bsegs as f32) * (PI * 0.5);
                let inset = bev * (1.0 - ang.sin());
                let z = -hz + bev * (1.0 - ang.cos());
                rings.push((z, inset_polygon_2d(&pts, inset)));
            }
            for s in 0..=bsegs {
                let ang = (s as f32 / bsegs as f32) * (PI * 0.5);
                let inset = bev * (1.0 - ang.cos());
                let z = hz - bev * (1.0 - ang.sin());
                rings.push((z, inset_polygon_2d(&pts, inset)));
            }
        } else {
            rings.push((-hz, pts.clone()));
            rings.push((hz, pts.clone()));
        }

        let mut vertices = Vec::with_capacity(rings.len() * n);
        for (z, poly) in &rings {
            for p in poly {
                vertices.push(Vec3::new(p.x, p.y, *z));
            }
        }
        let mut faces = Vec::new();
        // Side quads between consecutive Z rings (outward CCW for CCW XY profile along +Z).
        for r in 0..rings.len() - 1 {
            let b0 = (r * n) as u32;
            let b1 = ((r + 1) * n) as u32;
            for i in 0..n {
                let j = (i + 1) % n;
                faces.push(vec![
                    b0 + i as u32,
                    b0 + j as u32,
                    b1 + j as u32,
                    b1 + i as u32,
                ]);
            }
        }

        // Front cap (+Z) and back cap (-Z): symmetric hub fan when strictly star-shaped
        // (Gear, Star, HexNut, Arch), or exact ear-clipping for arbitrary non-convex polygons.
        let star_center = |poly: &[Vec2]| -> Option<Vec2> {
            let c = poly.iter().copied().sum::<Vec2>() / poly.len() as f32;
            let ok = (0..poly.len()).all(|i| {
                let a = poly[i] - c;
                let b = poly[(i + 1) % poly.len()] - c;
                a.perp_dot(b) > 1e-6
            });
            ok.then_some(c)
        };
        let front_base = ((rings.len() - 1) * n) as u32;
        let front_ring = &rings[rings.len() - 1];
        if let Some(c) = star_center(&front_ring.1) {
            let hub = vertices.len() as u32;
            vertices.push(Vec3::new(c.x, c.y, front_ring.0));
            for i in 0..n {
                let j = (i + 1) % n;
                faces.push(vec![hub, front_base + i as u32, front_base + j as u32]);
            }
        } else {
            for [a, b, c] in ear_clip_2d(&front_ring.1) {
                faces.push(vec![
                    front_base + a as u32,
                    front_base + b as u32,
                    front_base + c as u32,
                ]);
            }
        }
        let back_ring = &rings[0];
        if let Some(c) = star_center(&back_ring.1) {
            let hub = vertices.len() as u32;
            vertices.push(Vec3::new(c.x, c.y, back_ring.0));
            for i in 0..n {
                let j = (i + 1) % n;
                faces.push(vec![hub, j as u32, i as u32]);
            }
        } else {
            for [a, b, c] in ear_clip_2d(&back_ring.1) {
                faces.push(vec![c as u32, b as u32, a as u32]);
            }
        }
        Ok(Self::new(vertices, faces, false))
    }

    /// Twist-free 3D Catmull-Rom curve sweep using Parallel Transport (Bishop) frames.
    pub fn sweep_curve(
        control_points: &[Vec3],
        radius: f32,
        radial_segs: u32,
        curve_steps: u32,
        closed_loop: bool,
        cap_ends: bool,
    ) -> Result<Self, String> {
        if control_points.len() < 2 {
            return Err("curve sweep needs at least 2 control points".to_owned());
        }
        let rad = radius.abs().max(1e-4);
        let r_segs = radial_segs.clamp(4, 64) as usize;
        let steps = curve_steps.clamp(1, 24) as usize;

        // Sample smooth curve points via Catmull-Rom.
        let m = control_points.len();
        let seg_count = if closed_loop { m } else { m - 1 };
        let mut spine = Vec::with_capacity(seg_count * steps + 1);
        for s in 0..seg_count {
            let (p0, p1, p2, p3) = if closed_loop {
                (
                    control_points[(s + m - 1) % m],
                    control_points[s],
                    control_points[(s + 1) % m],
                    control_points[(s + 2) % m],
                )
            } else {
                let p1 = control_points[s];
                let p2 = control_points[s + 1];
                let p0 = if s == 0 {
                    p1 + (p1 - p2)
                } else {
                    control_points[s - 1]
                };
                let p3 = if s + 2 >= m {
                    p2 + (p2 - p1)
                } else {
                    control_points[s + 2]
                };
                (p0, p1, p2, p3)
            };
            let k_end = if !closed_loop && s + 1 == seg_count {
                steps
            } else {
                steps - 1
            };
            for k in 0..=k_end {
                let t = k as f32 / steps as f32;
                spine.push(catmull_rom_3d(p0, p1, p2, p3, t));
            }
        }
        let n_rings = spine.len();
        if n_rings < 2 {
            return Err("degenerate curve".to_owned());
        }

        // Compute tangents and parallel-transported normals (Bishop frame).
        let mut tangents = Vec::with_capacity(n_rings);
        for i in 0..n_rings {
            let dir = if closed_loop {
                spine[(i + 1) % n_rings] - spine[(i + n_rings - 1) % n_rings]
            } else if i == 0 {
                spine[1] - spine[0]
            } else if i + 1 == n_rings {
                spine[i] - spine[i - 1]
            } else {
                spine[i + 1] - spine[i - 1]
            };
            tangents.push(dir.normalize_or(Vec3::Y));
        }

        let mut normals = Vec::with_capacity(n_rings);
        let mut n_cur = tangents[0].any_orthonormal_vector();
        normals.push(n_cur);
        for i in 1..n_rings {
            let t0 = tangents[i - 1];
            let t1 = tangents[i];
            let axis = t0.cross(t1);
            let axis_len = axis.length();
            if axis_len > 1e-6 {
                let ang = axis_len.atan2(t0.dot(t1));
                n_cur = (Quat::from_axis_angle(axis / axis_len, ang) * n_cur).normalize_or(n_cur);
            }
            // Re-orthogonalize against t1.
            n_cur = (n_cur - t1 * n_cur.dot(t1)).normalize_or(t1.any_orthonormal_vector());
            normals.push(n_cur);
        }

        // Distribute holonomy twist evenly across closed loops so seam aligns seamlessly.
        if closed_loop {
            let t_last = tangents[n_rings - 1];
            let t0 = tangents[0];
            let mut n_wrap = normals[n_rings - 1];
            let axis = t_last.cross(t0);
            let axis_len = axis.length();
            if axis_len > 1e-6 {
                let ang = axis_len.atan2(t_last.dot(t0));
                n_wrap = Quat::from_axis_angle(axis / axis_len, ang) * n_wrap;
            }
            n_wrap = (n_wrap - t0 * n_wrap.dot(t0)).normalize_or(normals[0]);
            let b0 = t0.cross(normals[0]);
            let twist = n_wrap.dot(b0).atan2(n_wrap.dot(normals[0]));
            for i in 0..n_rings {
                let corr = -twist * (i as f32 / n_rings as f32);
                normals[i] = Quat::from_axis_angle(tangents[i], corr) * normals[i];
            }
        }

        let mut vertices = Vec::with_capacity(n_rings * r_segs);
        for i in 0..n_rings {
            let p = spine[i];
            let t = tangents[i];
            let n = normals[i];
            let b = t.cross(n);
            for s in 0..r_segs {
                let a = s as f32 * TAU / r_segs as f32;
                vertices.push(p + (n * a.cos() + b * a.sin()) * rad);
            }
        }

        let mut faces = Vec::with_capacity(n_rings * r_segs + 2);
        let ring_pairs = if closed_loop { n_rings } else { n_rings - 1 };
        for r in 0..ring_pairs {
            let rn = (r + 1) % n_rings;
            let b0 = (r * r_segs) as u32;
            let b1 = (rn * r_segs) as u32;
            for s in 0..r_segs {
                let sn = (s + 1) % r_segs;
                faces.push(vec![
                    b0 + s as u32,
                    b0 + sn as u32,
                    b1 + sn as u32,
                    b1 + s as u32,
                ]);
            }
        }
        if !closed_loop && cap_ends {
            // Back cap (-t0) and front cap (+t_last)
            faces.push((0..r_segs).rev().map(|s| s as u32).collect());
            let last_base = ((n_rings - 1) * r_segs) as u32;
            faces.push((0..r_segs).map(|s| last_base + s as u32).collect());
        }
        Ok(Self::new(vertices, faces, true))
    }
}
