//! XPBD constraint projection (Macklin, Mueller, Chentanez 2016). Every constraint keeps a
//! Lagrange multiplier that is reset at the start of each substep; with the small-steps
//! scheme (Macklin 2019) one Gauss-Seidel iteration per substep is used, so the
//! accumulation is a single update per substep but the formulation stays exact for
//! compliance: `dl = (-C - a~ l) / (sum w |grad C|^2 + a~)`, `a~ = alpha / h^2`.

use glam::Vec3;

/// Edge length constraint (stretch and shear edges of the triangle mesh).
#[derive(Debug, Clone, Copy)]
pub struct Distance {
    pub i: u32,
    pub j: u32,
    pub rest: f32,
    /// Compliance alpha (m/N) under tension; 0 = inextensible.
    pub compliance: f32,
    /// Compliance under compression: fabric resists stretch strongly but buckles easily,
    /// which also keeps gathered cloth from fighting the colliders.
    pub compression: f32,
    pub lambda: f32,
}

/// Dihedral angle constraint across the shared edge `(a, b)` of triangles `(a, b, c)` and
/// `(b, a, d)`. Gradients follow Bridson et al. 2003 (well defined for flat rest states).
#[derive(Debug, Clone, Copy)]
pub struct Bend {
    pub v: [u32; 4],
    pub rest: f32,
    pub compliance: f32,
    pub lambda: f32,
}

/// Isometric bending (Bergou et al. 2006, "A quadratic bending model"): the vector
/// `C = s * sum_k K_k x_k` of the edge stencil `[x0, x1 | x2, x3]` (cotangent weights `K`,
/// `s = sqrt(3 / (A0 + A1))`) vanishes for the flat rest state. `C` is linear in the
/// positions, so one XPBD update solves it exactly per component; very robust for cloth.
#[derive(Debug, Clone, Copy)]
pub struct IsoBend {
    pub v: [u32; 4],
    pub k: [f32; 4],
    pub rest: Vec3,
    pub compliance: f32,
    pub lambda: Vec3,
}

fn cot(a: Vec3, b: Vec3) -> f32 {
    let c = a.cross(b).length();
    if c < 1e-12 {
        0.0
    } else {
        a.dot(b) / c
    }
}

impl IsoBend {
    /// Stencil for edge `x0-x1` with wings `x2`, `x3`; `None` for degenerate triangles.
    pub fn new(v: [u32; 4], x: [Vec3; 4], compliance: f32) -> Option<Self> {
        let [x0, x1, x2, x3] = x;
        let (e0, e1, e2, e3, e4) = (x1 - x0, x2 - x0, x3 - x0, x2 - x1, x3 - x1);
        let (c01, c02) = (cot(e0, e1), cot(e0, e2));
        let (c03, c04) = (cot(-e0, e3), cot(-e0, e4));
        let area = 0.5 * (e0.cross(e1).length() + e0.cross(e2).length());
        if area < 1e-12 {
            return None;
        }
        let s = (3.0 / area).sqrt();
        let k = [
            (c03 + c04) * s,
            (c01 + c02) * s,
            (-c01 - c03) * s,
            (-c02 - c04) * s,
        ];
        let rest = x.iter().zip(&k).map(|(p, kk)| *p * *kk).sum();
        Some(Self {
            v,
            k,
            rest,
            compliance,
            lambda: Vec3::ZERO,
        })
    }
}

pub fn solve_iso_bend(c: &mut IsoBend, x: &mut [Vec3], w: &[f32], h2: f32) {
    let v = c.v.map(idx);
    if v.iter().any(|&k| k >= x.len() || k >= w.len()) {
        return;
    }
    let mut cv = -c.rest;
    let mut denom = 0.0;
    for (&i, &k) in v.iter().zip(&c.k) {
        cv += x[i] * k;
        denom += w[i] * k * k;
    }
    let alpha = c.compliance / h2;
    if denom + alpha <= 1e-12 {
        return;
    }
    let dl = (-cv - c.lambda * alpha) / (denom + alpha);
    c.lambda += dl;
    for (&i, &k) in v.iter().zip(&c.k) {
        x[i] += dl * (w[i] * k);
    }
}

/// Long range attachment (tether): particle `i` stays within `max` of pinned particle `pin`.
#[derive(Debug, Clone, Copy)]
pub struct Tether {
    pub i: u32,
    pub pin: u32,
    pub max: f32,
}

/// Global volume of a closed surface: `C = V - pressure * V0` (balloon / pressure model).
#[derive(Debug, Clone)]
pub struct Volume {
    pub rest: f32,
    pub pressure: f32,
    pub compliance: f32,
    pub lambda: f32,
}

fn idx(i: u32) -> usize {
    i as usize
}

pub fn solve_distance(c: &mut Distance, x: &mut [Vec3], w: &[f32], h2: f32) {
    let (i, j) = (idx(c.i), idx(c.j));
    let (Some(&wi), Some(&wj)) = (w.get(i), w.get(j)) else {
        return;
    };
    let wsum = wi + wj;
    if wsum <= 0.0 {
        return;
    }
    let d = x[i] - x[j];
    let len = d.length();
    if len < 1e-9 {
        return;
    }
    let n = d / len;
    let cval = len - c.rest;
    let alpha = if cval < 0.0 {
        c.compression
    } else {
        c.compliance
    } / h2;
    let dl = (-cval - alpha * c.lambda) / (wsum + alpha);
    c.lambda += dl;
    x[i] += n * (wi * dl);
    x[j] -= n * (wj * dl);
}

/// Signed dihedral angle and its gradients `[d/dc, d/dd, d/da, d/db]` for edge `a-b`,
/// wings `c` (first triangle) and `d` (second). `None` for degenerate triangles.
pub fn dihedral(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Option<(f32, [Vec3; 4])> {
    let e = b - a;
    let el = e.length();
    let n1 = (c - a).cross(c - b);
    let n2 = (d - b).cross(d - a);
    let (l1, l2) = (n1.length_squared(), n2.length_squared());
    if el < 1e-9 || l1 < 1e-18 || l2 < 1e-18 {
        return None;
    }
    let (m1, m2) = (n1 / l1, n2 / l2);
    let (u1, u2) = (n1 / l1.sqrt(), n2 / l2.sqrt());
    let eh = e / el;
    let cos = u1.dot(u2).clamp(-1.0, 1.0);
    let sin = u2.cross(u1).dot(eh);
    let theta = sin.atan2(cos);
    let gc = m1 * el;
    let gd = m2 * el;
    let ga = m1 * ((c - b).dot(e) / el) + m2 * ((d - b).dot(e) / el);
    let gb = -(m1 * ((c - a).dot(e) / el)) - m2 * ((d - a).dot(e) / el);
    Some((theta, [gc, gd, ga, gb]))
}

fn wrap(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    let mut a = a % TAU;
    if a > PI {
        a -= TAU;
    } else if a < -PI {
        a += TAU;
    }
    a
}

pub fn solve_bend(c: &mut Bend, x: &mut [Vec3], w: &[f32], h2: f32) {
    let [a, b, cc, d] = c.v.map(idx);
    if [a, b, cc, d].iter().any(|&k| k >= x.len() || k >= w.len()) {
        return;
    }
    let Some((theta, g)) = dihedral(x[a], x[b], x[cc], x[d]) else {
        return;
    };
    let order = [cc, d, a, b];
    let denom: f32 = order
        .iter()
        .zip(&g)
        .map(|(&k, gk)| w[k] * gk.length_squared())
        .sum();
    let alpha = c.compliance / h2;
    if denom + alpha <= 1e-12 {
        return;
    }
    let cval = wrap(theta - c.rest);
    let dl = (-cval - alpha * c.lambda) / (denom + alpha);
    c.lambda += dl;
    for (&k, gk) in order.iter().zip(&g) {
        x[k] += *gk * (w[k] * dl);
    }
}

pub fn solve_tether(t: &Tether, x: &mut [Vec3], w: &[f32]) {
    let (i, p) = (idx(t.i), idx(t.pin));
    if i >= x.len() || p >= x.len() || w.get(i).is_none_or(|&wi| wi <= 0.0) {
        return;
    }
    let d = x[i] - x[p];
    let len = d.length();
    if len > t.max && len > 1e-9 {
        x[i] = x[p] + d * (t.max / len);
    }
}

/// Signed volume of a closed CCW surface.
pub fn mesh_volume(x: &[Vec3], tris: &[[u32; 3]]) -> f32 {
    let mut v = 0.0f64;
    for t in tris {
        let [a, b, c] = t.map(idx);
        if let (Some(a), Some(b), Some(c)) = (x.get(a), x.get(b), x.get(c)) {
            v += f64::from(a.dot(b.cross(*c)));
        }
    }
    (v / 6.0) as f32
}

/// Projects the global volume constraint (gradient of V per vertex = sum of
/// `(x_j x x_k) / 6` over its triangles). `grad` is scratch of `x.len()`.
pub fn solve_volume(
    c: &mut Volume,
    x: &mut [Vec3],
    w: &[f32],
    tris: &[[u32; 3]],
    grad: &mut Vec<Vec3>,
    h2: f32,
) {
    grad.clear();
    grad.resize(x.len(), Vec3::ZERO);
    for t in tris {
        let [a, b, cc] = t.map(idx);
        if a >= x.len() || b >= x.len() || cc >= x.len() {
            continue;
        }
        grad[a] += x[b].cross(x[cc]) / 6.0;
        grad[b] += x[cc].cross(x[a]) / 6.0;
        grad[cc] += x[a].cross(x[b]) / 6.0;
    }
    let denom: f32 = grad
        .iter()
        .zip(w)
        .map(|(g, &wi)| wi * g.length_squared())
        .sum();
    let alpha = c.compliance / h2;
    if denom + alpha <= 1e-12 {
        return;
    }
    let cval = mesh_volume(x, tris) - c.pressure * c.rest;
    let dl = (-cval - alpha * c.lambda) / (denom + alpha);
    c.lambda += dl;
    for ((p, g), &wi) in x.iter_mut().zip(grad.iter()).zip(w) {
        *p += *g * (wi * dl);
    }
}
