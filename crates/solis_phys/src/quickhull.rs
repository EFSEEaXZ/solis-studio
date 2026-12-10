//! Incremental 3D convex hull (quickhull style: visible-face BFS + horizon).
//!
//! Deterministic: points are processed in input order, all maps are BTree.

use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;

struct Tri {
    v: [u32; 3],
    n: Vec3,
    d: f32,
    alive: bool,
}

fn tri_edges(v: [u32; 3]) -> [(u32, u32); 3] {
    [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])]
}

fn pt(points: &[Vec3], i: u32) -> Vec3 {
    points.get(i as usize).copied().unwrap_or(Vec3::ZERO)
}

fn make_tri(points: &[Vec3], v: [u32; 3]) -> Tri {
    let (a, b, c) = (pt(points, v[0]), pt(points, v[1]), pt(points, v[2]));
    let n = (b - a).cross(c - a).normalize_or_zero();
    Tri {
        v,
        n,
        d: n.dot(a),
        alive: true,
    }
}

struct Builder<'a> {
    points: &'a [Vec3],
    tris: Vec<Tri>,
    edges: BTreeMap<(u32, u32), usize>,
}

impl Builder<'_> {
    fn add(&mut self, v: [u32; 3]) -> bool {
        let (a, b, c) = (
            pt(self.points, v[0]),
            pt(self.points, v[1]),
            pt(self.points, v[2]),
        );
        if (b - a).cross(c - a).length_squared() <= 1e-20 {
            return false;
        }
        let fi = self.tris.len();
        self.tris.push(make_tri(self.points, v));
        for e in tri_edges(v) {
            self.edges.insert(e, fi);
        }
        true
    }

    fn dist(&self, f: usize, p: Vec3) -> f32 {
        self.tris.get(f).map_or(f32::MIN, |t| t.n.dot(p) - t.d)
    }

    fn verts(&self, f: usize) -> [u32; 3] {
        self.tris.get(f).map_or([0; 3], |t| t.v)
    }

    fn add_point(&mut self, pi: u32, eps: f32) {
        let p = pt(self.points, pi);
        let mut start = None;
        let mut best = eps;
        for (fi, t) in self.tris.iter().enumerate() {
            if t.alive {
                let d = t.n.dot(p) - t.d;
                if d > best {
                    best = d;
                    start = Some(fi);
                }
            }
        }
        let Some(start) = start else {
            return;
        };
        let mut visible = vec![start];
        let mut mark: BTreeSet<usize> = BTreeSet::new();
        mark.insert(start);
        let mut k = 0;
        while let Some(&f) = visible.get(k) {
            k += 1;
            for (a, b) in tri_edges(self.verts(f)) {
                if let Some(&g) = self.edges.get(&(b, a)) {
                    if !mark.contains(&g) && self.dist(g, p) > eps {
                        mark.insert(g);
                        visible.push(g);
                    }
                }
            }
        }
        let mut horizon = Vec::new();
        for &f in &visible {
            for (a, b) in tri_edges(self.verts(f)) {
                match self.edges.get(&(b, a)) {
                    Some(g) if mark.contains(g) => {}
                    _ => horizon.push((a, b)),
                }
            }
        }
        if horizon.is_empty() {
            return;
        }
        let min_area_sq = (eps * eps * 1e-3).max(1e-20);
        for &(a, b) in &horizon {
            let (pa, pb) = (pt(self.points, a), pt(self.points, b));
            if (pb - pa).cross(p - pa).length_squared() <= min_area_sq {
                return;
            }
        }
        for &f in &visible {
            let v = self.verts(f);
            if let Some(t) = self.tris.get_mut(f) {
                t.alive = false;
            }
            for e in tri_edges(v) {
                if self.edges.get(&e) == Some(&f) {
                    self.edges.remove(&e);
                }
            }
        }
        for (a, b) in horizon {
            self.add([a, b, pi]);
        }
    }
}

fn argmax<F: Fn(Vec3) -> f32>(points: &[Vec3], f: F) -> (usize, f32) {
    let mut best = (0usize, f32::MIN);
    for (i, p) in points.iter().enumerate() {
        let v = f(*p);
        if v > best.1 {
            best = (i, v);
        }
    }
    best
}

/// Outward CCW hull triangles, or None for fewer than 4 non-coplanar points.
pub(crate) fn hull_triangles(points: &[Vec3]) -> Option<Vec<[u32; 3]>> {
    if points.len() < 4 || points.iter().any(|p| !p.is_finite()) {
        return None;
    }
    let first = *points.first()?;
    let (lo, hi) = points
        .iter()
        .fold((first, first), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    let scale = (hi - lo).max_element();
    if scale.is_nan() || scale <= 0.0 {
        return None;
    }
    let eps = scale * 1e-5;
    let (i0, _) = argmax(points, |p| -p.x);
    let p0 = pt(points, i0 as u32);
    let (i1, d1) = argmax(points, |p| p.distance_squared(p0));
    let p1 = pt(points, i1 as u32);
    let axis = (p1 - p0).normalize_or_zero();
    let (i2, d2) = argmax(points, |p| (p - p0).cross(axis).length());
    let p2 = pt(points, i2 as u32);
    let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
    let (i3, d3) = argmax(points, |p| (p - p0).dot(n).abs());
    if d1.sqrt() <= eps || d2 <= eps || d3 <= eps {
        return None;
    }
    let idx = [i0 as u32, i1 as u32, i2 as u32, i3 as u32];
    let centroid = (p0 + p1 + p2 + pt(points, idx[3])) * 0.25;
    let mut b = Builder {
        points,
        tris: Vec::new(),
        edges: BTreeMap::new(),
    };
    for f in [[0usize, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]] {
        let mut v = [idx[f[0]], idx[f[1]], idx[f[2]]];
        let t = make_tri(points, v);
        if t.n.dot(centroid) - t.d > 0.0 {
            v.swap(1, 2);
        }
        b.add(v);
    }
    for pi in 0..points.len() as u32 {
        if !idx.contains(&pi) {
            b.add_point(pi, eps);
        }
    }
    let mut out = Vec::new();
    for t in &b.tris {
        if t.alive && t.n.length_squared() > 0.5 {
            out.push(t.v);
        }
    }
    (out.len() >= 4).then_some(out)
}
