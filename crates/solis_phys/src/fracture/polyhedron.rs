//! Convex polyhedron as independent polygon faces, with exact-repeatable
//! plane clipping (cap polygons are flagged as interior faces).

use std::collections::BTreeMap;

use glam::Vec3;

use crate::hull::ConvexHull;
use crate::mesh::TriMesh;

#[derive(Clone, Debug)]
pub(crate) struct Face {
    pub pts: Vec<Vec3>,
    pub interior: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Polyhedron {
    pub faces: Vec<Face>,
}

/// Welded mesh plus per-triangle interior flags and per-polygon index loops.
pub(crate) struct Welded {
    pub mesh: TriMesh,
    pub interior: Vec<bool>,
    pub tri_face: Vec<usize>,
    pub loops: Vec<Vec<u32>>,
}

fn key(p: Vec3) -> [u32; 3] {
    [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]
}

fn lex_less(a: Vec3, b: Vec3) -> bool {
    a.x.total_cmp(&b.x)
        .then(a.y.total_cmp(&b.y))
        .then(a.z.total_cmp(&b.z))
        .is_lt()
}

/// Edge/plane intersection that is bit-identical regardless of edge direction.
fn intersect(p: Vec3, sp: f32, q: Vec3, sq: f32) -> Vec3 {
    let (a, sa, b, sb) = if lex_less(q, p) {
        (q, sq, p, sp)
    } else {
        (p, sp, q, sq)
    };
    let t = sa / (sa - sb);
    a + (b - a) * t
}

fn push_unique(out: &mut Vec<Vec3>, p: Vec3) {
    if out.last().is_none_or(|l| key(*l) != key(p)) {
        out.push(p);
    }
}

impl Polyhedron {
    pub fn from_hull(h: &ConvexHull) -> Self {
        let faces = h
            .faces
            .iter()
            .map(|f| Face {
                pts: f
                    .verts
                    .iter()
                    .filter_map(|&i| h.vertices.get(i as usize).copied())
                    .collect(),
                interior: false,
            })
            .collect();
        Self { faces }
    }

    /// Keeps the half-space `n . x <= d`. Returns None when nothing remains.
    pub fn clip(&self, n: Vec3, d: f32, eps: f32) -> Option<Self> {
        let mut any_out = false;
        let mut any_in = false;
        for p in self.faces.iter().flat_map(|f| f.pts.iter()) {
            let s = n.dot(*p) - d;
            any_out |= s > eps;
            any_in |= s < -eps;
        }
        if !any_out {
            return Some(self.clone());
        }
        if !any_in {
            return None;
        }
        let mut faces = Vec::with_capacity(self.faces.len() + 1);
        let mut cap: BTreeMap<[u32; 3], Vec3> = BTreeMap::new();
        for f in &self.faces {
            let m = f.pts.len();
            let mut out = Vec::with_capacity(m + 2);
            for (k, &p) in f.pts.iter().enumerate() {
                let q = f.pts.get((k + 1) % m).copied().unwrap_or(p);
                let sp = n.dot(p) - d;
                let sq = n.dot(q) - d;
                if sp <= eps {
                    push_unique(&mut out, p);
                    if sp >= -eps {
                        cap.insert(key(p), p);
                    }
                }
                if (sp < -eps && sq > eps) || (sp > eps && sq < -eps) {
                    let x = intersect(p, sp, q, sq);
                    push_unique(&mut out, x);
                    cap.insert(key(x), x);
                }
            }
            if out.len() >= 2 && out.first().map(|p| key(*p)) == out.last().map(|p| key(*p)) {
                out.pop();
            }
            if out.len() >= 3 {
                faces.push(Face {
                    pts: out,
                    interior: f.interior,
                });
            }
        }
        let mut pts: Vec<Vec3> = cap.into_values().collect();
        if pts.len() >= 3 {
            let c = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
            let t1 = n.any_orthonormal_vector();
            let t2 = n.cross(t1);
            let ang = |p: &Vec3| (*p - c).dot(t2).atan2((*p - c).dot(t1));
            pts.sort_by(|a, b| ang(a).total_cmp(&ang(b)).then(key(*a).cmp(&key(*b))));
            faces.push(Face {
                pts,
                interior: true,
            });
        }
        if faces.len() < 4 {
            return None;
        }
        Some(Self { faces })
    }

    /// Welds vertices by exact bit pattern and fan-triangulates every face.
    pub fn weld(&self) -> Welded {
        let mut map: BTreeMap<[u32; 3], u32> = BTreeMap::new();
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        let mut interior = Vec::new();
        let mut tri_face = Vec::new();
        let mut loops = Vec::new();
        for f in &self.faces {
            let mut ids: Vec<u32> = Vec::with_capacity(f.pts.len());
            for p in &f.pts {
                let id = *map.entry(key(*p)).or_insert_with(|| {
                    positions.push(*p);
                    (positions.len() - 1) as u32
                });
                if ids.last() != Some(&id) {
                    ids.push(id);
                }
            }
            if ids.len() >= 2 && ids.first() == ids.last() {
                ids.pop();
            }
            if ids.len() < 3 {
                continue;
            }
            let first = ids.first().copied().unwrap_or(0);
            for w in ids.windows(2).skip(1) {
                indices.extend([first, w[0], w[1]]);
                interior.push(f.interior);
                tri_face.push(loops.len());
            }
            loops.push(ids);
        }
        Welded {
            mesh: TriMesh { positions, indices },
            interior,
            tri_face,
            loops,
        }
    }
}
