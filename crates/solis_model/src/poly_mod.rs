//! Non-destructive polygon modifier stack on [`PolyMesh`]: `Mirror`, `Subsurf` (Catmull-Clark),
//! `Solidify`, `Array` and `BevelEdges`. The artist edits the light base control cage while
//! the viewport renders the evaluated result; `Apply` bakes the stack into the base mesh.

use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::poly::{edge_key, PolyMesh};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PolyModifier {
    Mirror {
        /// 0 = X, 1 = Y, 2 = Z.
        axis: u8,
        merge_dist: f32,
        clip: bool,
    },
    Subsurf {
        levels: u32,
    },
    Solidify {
        thickness: f32,
        offset: f32,
    },
    Array {
        count: u32,
        offset: [f32; 3],
    },
    BevelEdges {
        width: f32,
        segments: u32,
        angle_deg: f32,
    },
}

impl PolyModifier {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Mirror { .. } => "Mirror",
            Self::Subsurf { .. } => "Subsurf",
            Self::Solidify { .. } => "Solidify",
            Self::Array { .. } => "Array",
            Self::BevelEdges { .. } => "Bevel",
        }
    }
}

impl PolyMesh {
    /// Evaluates a non-destructive modifier stack over a clone of `self`.
    pub fn apply_modifiers(&self, stack: &[PolyModifier]) -> Self {
        let mut out = self.clone();
        for m in stack {
            out.apply_modifier(m);
        }
        out
    }

    /// Applies one [`PolyModifier`] in place.
    pub fn apply_modifier(&mut self, m: &PolyModifier) {
        match *m {
            PolyModifier::Mirror {
                axis,
                merge_dist,
                clip,
            } => self.mod_mirror(axis.min(2) as usize, merge_dist.max(1e-5), clip),
            PolyModifier::Subsurf { levels } => {
                self.subdivide_catmull_clark(levels.clamp(1, 3));
                self.smooth = true;
            }
            PolyModifier::Solidify { thickness, offset } => self.mod_solidify(thickness, offset),
            PolyModifier::Array { count, offset } => {
                self.mod_array(count.clamp(1, 64), Vec3::from(offset));
            }
            PolyModifier::BevelEdges {
                width,
                segments,
                angle_deg,
            } => self.mod_bevel_sharp(width, segments.clamp(1, 4), angle_deg),
        }
    }

    fn mod_mirror(&mut self, axis: usize, merge_dist: f32, clip: bool) {
        if self.vertices.is_empty() || self.faces.is_empty() {
            return;
        }
        if clip {
            for v in &mut self.vertices {
                if v[axis].abs() <= merge_dist {
                    v[axis] = 0.0;
                }
            }
        }
        // Drop internal cap faces lying completely on the mirror plane before duplicating.
        self.faces.retain(|f| {
            !f.iter()
                .all(|&vi| self.vertices[vi as usize][axis].abs() <= merge_dist)
        });

        let orig_v = self.vertices.len();
        let orig_f = self.faces.len();
        for i in 0..orig_v {
            let mut p = self.vertices[i];
            p[axis] = -p[axis];
            self.vertices.push(p);
        }
        let base = orig_v as u32;
        for fi in 0..orig_f {
            // Reflection flips handedness -> reverse face loop to keep outward CCW normals.
            let mirrored: Vec<u32> = self.faces[fi].iter().rev().map(|&v| v + base).collect();
            self.faces.push(mirrored);
        }
        let orig_seams: Vec<[u32; 2]> = self.seams.iter().copied().collect();
        for [a, b] in orig_seams {
            self.seams.insert(edge_key(a + base, b + base));
        }
        self.merge_by_distance(merge_dist);
    }

    fn mod_solidify(&mut self, thickness: f32, offset: f32) {
        if self.vertices.is_empty() || self.faces.is_empty() || thickness.abs() < 1e-6 {
            return;
        }
        let nv = self.vertices.len();
        let mut v_norm = vec![Vec3::ZERO; nv];
        for (fi, f) in self.faces.iter().enumerate() {
            let n = self.face_normal(fi);
            for &v in f {
                v_norm[v as usize] += n;
            }
        }
        for n in &mut v_norm {
            *n = n.normalize_or(Vec3::Y);
        }

        // Find directed boundary half-edges (edges used by exactly 1 face).
        let mut edge_use: BTreeMap<[u32; 2], Vec<(u32, u32)>> = BTreeMap::new();
        for f in &self.faces {
            for i in 0..f.len() {
                let a = f[i];
                let b = f[(i + 1) % f.len()];
                edge_use.entry(edge_key(a, b)).or_default().push((a, b));
            }
        }
        let boundary: Vec<(u32, u32)> = edge_use
            .into_values()
            .filter_map(|v| (v.len() == 1).then_some(v[0]))
            .collect();

        let outer_off = offset * thickness;
        let inner_off = (offset - 1.0) * thickness;
        let mut verts = Vec::with_capacity(nv * 2);
        for i in 0..nv {
            verts.push(self.vertices[i] + v_norm[i] * outer_off);
        }
        for i in 0..nv {
            verts.push(self.vertices[i] + v_norm[i] * inner_off);
        }
        let base = nv as u32;
        let mut faces = self.faces.clone();
        // Inner shell faces have reversed winding.
        for f in &self.faces {
            faces.push(f.iter().rev().map(|&v| v + base).collect());
        }
        // Stitch open rim edges with clean quads.
        for (a, b) in boundary {
            if thickness > 0.0 {
                faces.push(vec![b, a, a + base, b + base]);
            } else {
                faces.push(vec![a, b, b + base, a + base]);
            }
        }
        self.vertices = verts;
        self.faces = faces;
    }

    fn mod_array(&mut self, count: u32, offset: Vec3) {
        if count <= 1 || self.vertices.is_empty() {
            return;
        }
        let orig_v = self.vertices.len();
        let orig_f = self.faces.len();
        let orig_seams: Vec<[u32; 2]> = self.seams.iter().copied().collect();
        for k in 1..count {
            let shift = offset * k as f32;
            let base = (orig_v * k as usize) as u32;
            for i in 0..orig_v {
                self.vertices.push(self.vertices[i] + shift);
            }
            for fi in 0..orig_f {
                let copy: Vec<u32> = self.faces[fi].iter().map(|&v| v + base).collect();
                self.faces.push(copy);
            }
            for &[a, b] in &orig_seams {
                self.seams.insert(edge_key(a + base, b + base));
            }
        }
    }

    fn mod_bevel_sharp(&mut self, width: f32, segments: u32, angle_deg: f32) {
        if width <= 1e-6 || self.faces.is_empty() {
            return;
        }
        let cos_thresh = angle_deg.clamp(1.0, 179.0).to_radians().cos();
        let mut adj: BTreeMap<[u32; 2], Vec<usize>> = BTreeMap::new();
        for (fi, f) in self.faces.iter().enumerate() {
            for i in 0..f.len() {
                adj.entry(edge_key(f[i], f[(i + 1) % f.len()]))
                    .or_default()
                    .push(fi);
            }
        }
        let mut sharp: BTreeSet<[u32; 2]> = BTreeSet::new();
        for (e, fs) in adj {
            if fs.len() == 2 {
                let n0 = self.face_normal(fs[0]);
                let n1 = self.face_normal(fs[1]);
                if n0.dot(n1) <= cos_thresh {
                    sharp.insert(e);
                }
            }
        }
        if !sharp.is_empty() {
            let list: Vec<[u32; 2]> = sharp.into_iter().collect();
            self.bevel_edges(&list, width, segments);
        }
    }
}
