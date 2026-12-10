//! PCA frame, tight OBB, Capsule fitting and vertex-budgeted QuickHull simplification.

use glam::{Mat3, Quat, Vec3};

use crate::hull::ConvexHull;

pub(crate) fn pca_frame(pts: &[Vec3]) -> (Vec3, Mat3) {
    if pts.is_empty() {
        return (Vec3::ZERO, Mat3::IDENTITY);
    }
    let mean = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
    let mut cov = [[0.0f64; 3]; 3];
    for &p in pts {
        let d = p - mean;
        let a = [f64::from(d.x), f64::from(d.y), f64::from(d.z)];
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += a[i] * a[j];
            }
        }
    }
    let inv_n = 1.0 / pts.len() as f64;
    for row in &mut cov {
        for v in row {
            *v *= inv_n;
        }
    }

    // Jacobi eigensolver for 3x3 symmetric covariance matrix.
    let mut vecs = [[1.0f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..20 {
        let mut best_p = 0;
        let mut best_q = 1;
        let mut best_val = cov[0][1].abs();
        for (p, q) in [(0, 2), (1, 2)] {
            if cov[p][q].abs() > best_val {
                best_val = cov[p][q].abs();
                best_p = p;
                best_q = q;
            }
        }
        if best_val < 1e-12 {
            break;
        }
        let (p, q) = (best_p, best_q);
        let tau = (cov[q][q] - cov[p][p]) / (2.0 * cov[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = cov[p][p];
        let aqq = cov[q][q];
        let apq = cov[p][q];
        cov[p][p] = app - t * apq;
        cov[q][q] = aqq + t * apq;
        cov[p][q] = 0.0;
        cov[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = cov[r][p];
                let arq = cov[r][q];
                cov[r][p] = c * arp - s * arq;
                cov[p][r] = cov[r][p];
                cov[r][q] = s * arp + c * arq;
                cov[q][r] = cov[r][q];
            }
        }
        for row in &mut vecs {
            let vp = row[p];
            let vq = row[q];
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }

    let mut cols = [
        (
            cov[0][0],
            Vec3::new(vecs[0][0] as f32, vecs[1][0] as f32, vecs[2][0] as f32),
        ),
        (
            cov[1][1],
            Vec3::new(vecs[0][1] as f32, vecs[1][1] as f32, vecs[2][1] as f32),
        ),
        (
            cov[2][2],
            Vec3::new(vecs[0][2] as f32, vecs[1][2] as f32, vecs[2][2] as f32),
        ),
    ];
    cols.sort_by(|a, b| b.0.total_cmp(&a.0));
    let e0 = cols[0].1.try_normalize().unwrap_or(Vec3::X);
    let e1_raw = cols[1].1 - e0 * cols[1].1.dot(e0);
    let e1 = e1_raw
        .try_normalize()
        .unwrap_or_else(|| e0.any_orthonormal_vector());
    let e2 = e0.cross(e1).try_normalize().unwrap_or(Vec3::Z);
    (mean, Mat3::from_cols(e0, e1, e2))
}

pub(crate) fn obb_from_points(pts: &[Vec3], min_thickness: f32) -> (Vec3, Quat, Vec3, ConvexHull) {
    let (mean, basis) = pca_frame(pts);
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for &p in pts {
        let d = p - mean;
        let local = Vec3::new(
            d.dot(basis.x_axis),
            d.dot(basis.y_axis),
            d.dot(basis.z_axis),
        );
        lo = lo.min(local);
        hi = hi.max(local);
    }
    let local_c = 0.5 * (lo + hi);
    let half = (0.5 * (hi - lo)).max(Vec3::splat(min_thickness.max(1e-4)));
    let center = mean + basis * local_c;
    let rot = Quat::from_mat3(&basis).normalize();
    let base = ConvexHull::cuboid(half);
    let verts = base.vertices.iter().map(|&v| center + rot * v).collect();
    let faces = base.faces.iter().map(|f| f.verts.clone()).collect();
    let hull = ConvexHull::from_polygons(verts, faces).unwrap_or_else(|| base.translated(center));
    (center, rot, half, hull)
}

pub(crate) fn capsule_from_points(
    pts: &[Vec3],
    min_thickness: f32,
) -> (Vec3, Quat, f32, f32, ConvexHull) {
    let (mean, basis) = pca_frame(pts);
    let axis = basis.x_axis;
    let (mut t_min, mut t_max) = (f32::MAX, f32::MIN);
    let mut r_perp = 0.0f32;
    for &p in pts {
        let d = p - mean;
        let t = d.dot(axis);
        t_min = t_min.min(t);
        t_max = t_max.max(t);
        let perp = (d - axis * t).length();
        r_perp = r_perp.max(perp);
    }
    let center = mean + axis * (0.5 * (t_min + t_max));
    let half_len = 0.5 * (t_max - t_min);
    let mut radius = r_perp.max(min_thickness.max(1e-3));
    let half_height = (half_len - radius).max(0.0);
    let seg_a = center - axis * half_height;
    let seg_b = center + axis * half_height;
    let ab = seg_b - seg_a;
    let ab_len2 = ab.length_squared();
    for &p in pts {
        let proj = if ab_len2 > 1e-12 {
            ((p - seg_a).dot(ab) / ab_len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let closest = seg_a + ab * proj;
        radius = radius.max(p.distance(closest));
    }

    let rot = if axis.dot(Vec3::Y) < -0.9999 {
        Quat::from_rotation_x(std::f32::consts::PI)
    } else {
        Quat::from_rotation_arc(Vec3::Y, axis).normalize()
    };
    let segs = 8usize;
    let mut compact = Vec::with_capacity(2 + segs * 2);
    compact.push(center + rot * Vec3::new(0.0, half_height + radius, 0.0));
    compact.push(center + rot * Vec3::new(0.0, -(half_height + radius), 0.0));
    for ring_y in [half_height, -half_height] {
        for s in 0..segs {
            let a = s as f32 / segs as f32 * std::f32::consts::TAU;
            let p = Vec3::new(radius * a.cos(), ring_y, radius * a.sin());
            compact.push(center + rot * p);
        }
    }
    let hull = ConvexHull::from_points(&compact).unwrap_or_else(|| {
        let (_, _, _, obb) = obb_from_points(pts, min_thickness);
        obb
    });
    (center, rot, radius, half_height, hull)
}

/// Builds a convex hull of `pts` with at most `max_verts` vertices, falling back to a
/// thickened PCA OBB when `pts` are flat or coplanar.
pub fn bounded_hull(pts: &[Vec3], max_verts: usize, min_thickness: f32) -> Option<ConvexHull> {
    let clean: Vec<Vec3> = pts.iter().copied().filter(|p| p.is_finite()).collect();
    if clean.is_empty() {
        return None;
    }
    let budget = max_verts.clamp(8, 256);
    let Some(raw) = ConvexHull::from_points(&clean) else {
        let (_, _, _, obb) = obb_from_points(&clean, min_thickness);
        return Some(obb);
    };
    if raw.vertices.len() <= budget {
        return Some(raw);
    }

    let (_, basis) = pca_frame(&raw.vertices);
    let axes = [
        basis.x_axis,
        -basis.x_axis,
        basis.y_axis,
        -basis.y_axis,
        basis.z_axis,
        -basis.z_axis,
    ];
    let mut chosen = Vec::with_capacity(budget);
    let mut used = vec![false; raw.vertices.len()];
    for ax in axes {
        let mut best_i = 0usize;
        let mut best_d = f32::MIN;
        for (i, &v) in raw.vertices.iter().enumerate() {
            let d = v.dot(ax);
            if d > best_d {
                best_d = d;
                best_i = i;
            }
        }
        if !used[best_i] && chosen.len() < budget {
            used[best_i] = true;
            chosen.push(raw.vertices[best_i]);
        }
    }

    let mut min_dist2: Vec<f32> = raw
        .vertices
        .iter()
        .map(|&v| {
            chosen
                .iter()
                .map(|&c| v.distance_squared(c))
                .fold(f32::MAX, f32::min)
        })
        .collect();
    while chosen.len() < budget {
        let mut best_i = None;
        let mut best_d = -1.0f32;
        for (i, &d) in min_dist2.iter().enumerate() {
            if !used[i] && d > best_d {
                best_d = d;
                best_i = Some(i);
            }
        }
        let Some(idx) = best_i else {
            break;
        };
        if best_d <= 1e-12 {
            break;
        }
        used[idx] = true;
        let p = raw.vertices[idx];
        chosen.push(p);
        for (i, &v) in raw.vertices.iter().enumerate() {
            if !used[i] {
                min_dist2[i] = min_dist2[i].min(v.distance_squared(p));
            }
        }
    }

    let hull = ConvexHull::from_points(&chosen).unwrap_or_else(|| {
        let (_, _, _, obb) = obb_from_points(&clean, min_thickness);
        obb
    });
    if hull.vertices.len() <= budget {
        Some(hull)
    } else {
        let (_, _, _, obb) = obb_from_points(&clean, min_thickness);
        Some(obb)
    }
}
