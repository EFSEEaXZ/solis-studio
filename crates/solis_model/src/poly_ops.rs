//! Polygonal Edit Mode modelling operations on [`PolyMesh`]:
//! Extrude, Inset, Bevel, Loop Cut, Catmull-Clark Subdivision, Merge/Weld, Delete,
//! Flip Normals, Bridge Edges and Selection Transform.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use glam::{Quat, Vec3};

use crate::poly::{edge_key, PolyMesh};

impl PolyMesh {
    /// Transforms a set of vertex indices around `pivot`.
    pub fn transform_vertices(
        &mut self,
        verts: &[usize],
        delta: Vec3,
        rot: Quat,
        scale: Vec3,
        pivot: Vec3,
    ) {
        for &vi in verts {
            if let Some(p) = self.vertices.get_mut(vi) {
                let rel = (*p - pivot) * scale;
                *p = pivot + rot * rel + delta;
            }
        }
    }

    /// Extrudes the selected face region along its average vertex normals by `distance`.
    /// Creates side quads only along the outer boundary of the selection (no internal walls).
    /// Returns the indices of the extruded cap faces (same indices, moved to new vertices).
    pub fn extrude_faces(&mut self, face_ids: &[usize], distance: f32) -> Vec<usize> {
        let sel: BTreeSet<usize> = face_ids
            .iter()
            .copied()
            .filter(|&f| f < self.faces.len())
            .collect();
        if sel.is_empty() {
            return Vec::new();
        }

        // Count directed edges inside selection; boundary edges appear only once undirected.
        let mut edge_count: BTreeMap<[u32; 2], usize> = BTreeMap::new();
        let mut boundary_directed: Vec<(u32, u32)> = Vec::new();
        let mut vert_normals: BTreeMap<u32, Vec3> = BTreeMap::new();
        for &fi in &sel {
            let fn_ = self.face_normal(fi);
            let f = &self.faces[fi];
            for i in 0..f.len() {
                let a = f[i];
                let b = f[(i + 1) % f.len()];
                *edge_count.entry(edge_key(a, b)).or_insert(0) += 1;
                *vert_normals.entry(a).or_insert(Vec3::ZERO) += fn_;
            }
        }
        for &fi in &sel {
            let f = &self.faces[fi];
            for i in 0..f.len() {
                let a = f[i];
                let b = f[(i + 1) % f.len()];
                if edge_count.get(&edge_key(a, b)).copied().unwrap_or(0) == 1 {
                    boundary_directed.push((a, b));
                }
            }
        }

        let mut dup_map: BTreeMap<u32, u32> = BTreeMap::new();
        for (v, nsum) in vert_normals {
            let n = nsum.try_normalize().unwrap_or(Vec3::Y);
            let new_idx = self.vertices.len() as u32;
            self.vertices.push(self.vertices[v as usize] + n * distance);
            dup_map.insert(v, new_idx);
        }

        for &fi in &sel {
            for v in &mut self.faces[fi] {
                if let Some(&nv) = dup_map.get(v) {
                    *v = nv;
                }
            }
        }

        // Side wall quads connecting original boundary (a -> b) to extruded (b' -> a').
        for (a, b) in boundary_directed {
            if let (Some(&na), Some(&nb)) = (dup_map.get(&a), dup_map.get(&b)) {
                self.faces.push(vec![a, b, nb, na]);
            }
        }
        sel.into_iter().collect()
    }

    /// Insets each selected face toward its centre by `amount` (`0.02..0.95`) and optionally
    /// offsets the inset face along its normal by `depth`. Returns the inset face indices.
    pub fn inset_faces(&mut self, face_ids: &[usize], amount: f32, depth: f32) -> Vec<usize> {
        let amt = amount.clamp(0.02, 0.95);
        let sel: BTreeSet<usize> = face_ids
            .iter()
            .copied()
            .filter(|&f| f < self.faces.len())
            .collect();
        let mut out = Vec::with_capacity(sel.len());
        for fi in sel {
            let old = self.faces[fi].clone();
            if old.len() < 3 {
                continue;
            }
            let c = self.face_center(fi);
            let n = self.face_normal(fi);
            let mut inner = Vec::with_capacity(old.len());
            for &vi in &old {
                let p = self.vertices[vi as usize];
                let q = p.lerp(c, amt) + n * depth;
                let ni = self.vertices.len() as u32;
                self.vertices.push(q);
                inner.push(ni);
            }
            for i in 0..old.len() {
                let j = (i + 1) % old.len();
                self.faces.push(vec![old[i], old[j], inner[j], inner[i]]);
            }
            self.faces[fi] = inner;
            out.push(fi);
        }
        out
    }

    /// Bevels the given edges by `width` (`segments` >= 1; higher segments round the bevel).
    /// Clean vertex-split edge bevel: shrinks incident faces away from beveled edges,
    /// inserts quad strips along each beveled edge and caps beveled corners.
    pub fn bevel_edges(&mut self, edges: &[[u32; 2]], width: f32, segments: u32) {
        let w = width.abs();
        if w <= 1e-6 || edges.is_empty() {
            return;
        }
        let bevel_set: BTreeSet<[u32; 2]> = edges.iter().map(|&[a, b]| edge_key(a, b)).collect();
        let ef = self.edge_faces();

        // Which vertices touch at least one beveled edge.
        let mut bevel_verts: BTreeSet<u32> = BTreeSet::new();
        for &e in &bevel_set {
            bevel_verts.insert(e[0]);
            bevel_verts.insert(e[1]);
        }

        // For each vertex touching >= 1 beveled edge, group adjacent faces into sectors separated
        // by beveled edges (connected across non-beveled edges) so non-beveled seams stay welded.
        let mut corner_map: BTreeMap<(usize, u32), u32> = BTreeMap::new();
        let orig_verts = self.vertices.clone();
        let orig_faces = self.faces.clone();

        let mut vert_faces_all: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (fi, f) in orig_faces.iter().enumerate() {
            if f.len() < 3 {
                continue;
            }
            for &v in f {
                if bevel_verts.contains(&v) {
                    vert_faces_all.entry(v).or_default().push(fi);
                }
            }
        }
        let mut vert_bev_deg: BTreeMap<u32, usize> = BTreeMap::new();
        for &e in &bevel_set {
            *vert_bev_deg.entry(e[0]).or_insert(0) += 1;
            *vert_bev_deg.entry(e[1]).or_insert(0) += 1;
        }

        let face_offset = |fi: usize, v: u32| -> Vec3 {
            let f = &orig_faces[fi];
            let n = f.len();
            let Some(i) = f.iter().position(|&x| x == v) else {
                return Vec3::ZERO;
            };
            let prev = f[(i + n - 1) % n];
            let next = f[(i + 1) % n];
            let p = orig_verts[v as usize];
            let e_prev_bev = bevel_set.contains(&edge_key(prev, v));
            let e_next_bev = bevel_set.contains(&edge_key(v, next));
            let mut off = Vec3::ZERO;
            if e_prev_bev {
                let d = orig_verts[next as usize] - p;
                let len = d.length();
                if len > 1e-6 {
                    off += (d / len) * w.min(len * 0.45);
                }
            }
            if e_next_bev {
                let d = orig_verts[prev as usize] - p;
                let len = d.length();
                if len > 1e-6 {
                    off += (d / len) * w.min(len * 0.45);
                }
            }
            if !e_prev_bev && !e_next_bev {
                let c: Vec3 = f.iter().map(|&vi| orig_verts[vi as usize]).sum::<Vec3>() / n as f32;
                let d = c - p;
                let len = d.length();
                if len > 1e-6 {
                    off = (d / len) * w.min(len * 0.45);
                }
            }
            off
        };

        for (&v, adj_fs) in &vert_faces_all {
            let p = orig_verts[v as usize];
            let deg = vert_bev_deg.get(&v).copied().unwrap_or(0);
            if deg < 2 {
                // Terminal endpoint of a single beveled edge: split each incident face cleanly.
                for &fi in adj_fs {
                    let nv = self.vertices.len() as u32;
                    self.vertices.push(p + face_offset(fi, v));
                    corner_map.insert((fi, v), nv);
                }
                continue;
            }
            // Group faces sharing any non-beveled edge incident to `v` into one welded sector.
            let mut visited = BTreeSet::new();
            for &start_f in adj_fs {
                if !visited.insert(start_f) {
                    continue;
                }
                let mut sector = vec![start_f];
                let mut q = std::collections::VecDeque::from([start_f]);
                while let Some(cur) = q.pop_front() {
                    let f = &orig_faces[cur];
                    let n = f.len();
                    let Some(pos) = f.iter().position(|&x| x == v) else {
                        continue;
                    };
                    for nbr_v in [f[(pos + n - 1) % n], f[(pos + 1) % n]] {
                        let e = edge_key(v, nbr_v);
                        if bevel_set.contains(&e) {
                            continue;
                        }
                        if let Some(nfs) = ef.get(&e) {
                            for &nf in nfs {
                                if visited.insert(nf) {
                                    sector.push(nf);
                                    q.push_back(nf);
                                }
                            }
                        }
                    }
                }
                let avg_off: Vec3 =
                    sector.iter().map(|&fi| face_offset(fi, v)).sum::<Vec3>() / sector.len() as f32;
                let nv = self.vertices.len() as u32;
                self.vertices.push(p + avg_off);
                for fi in sector {
                    corner_map.insert((fi, v), nv);
                }
            }
        }

        // Remap original faces to their new inset corner vertices.
        for (fi, f) in self.faces.iter_mut().enumerate() {
            for v in f.iter_mut() {
                if let Some(&nv) = corner_map.get(&(fi, *v)) {
                    *v = nv;
                }
            }
        }

        // Insert bevel strips for every manifold beveled edge (2 incident faces).
        let segs = segments.clamp(1, 8) as usize;
        let mut vert_ring_edges: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
        for &e in &bevel_set {
            let Some(adj) = ef.get(&e) else { continue };
            if adj.len() != 2 {
                continue;
            }
            let (f0, f1) = (adj[0], adj[1]);
            // Order (a -> b) as traversed by f0; f1 traverses (b -> a).
            let (a, b) = directed_in_face(&orig_faces[f0], e).unwrap_or((e[0], e[1]));
            let (Some(&a0), Some(&b0), Some(&a1), Some(&b1)) = (
                corner_map.get(&(f0, a)),
                corner_map.get(&(f0, b)),
                corner_map.get(&(f1, a)),
                corner_map.get(&(f1, b)),
            ) else {
                continue;
            };
            if segs == 1 {
                self.faces.push(vec![a0, a1, b1, b0]);
                vert_ring_edges.entry(a).or_default().push((a1, a0));
                vert_ring_edges.entry(b).or_default().push((b0, b1));
            } else {
                // Multi-segment curved bevel using quadratic Bezier anchored at original edge.
                let pa = orig_verts[a as usize];
                let pb = orig_verts[b as usize];
                let (pa0, pa1) = (self.vertices[a0 as usize], self.vertices[a1 as usize]);
                let (pb0, pb1) = (self.vertices[b0 as usize], self.vertices[b1 as usize]);
                let mut col_a = Vec::with_capacity(segs + 1);
                let mut col_b = Vec::with_capacity(segs + 1);
                col_a.push(a0);
                col_b.push(b0);
                for s in 1..segs {
                    let t = s as f32 / segs as f32;
                    let u = 1.0 - t;
                    let qa = pa0 * (u * u) + pa * (2.0 * u * t) + pa1 * (t * t);
                    let qb = pb0 * (u * u) + pb * (2.0 * u * t) + pb1 * (t * t);
                    let ia = self.vertices.len() as u32;
                    self.vertices.push(qa);
                    let ib = self.vertices.len() as u32;
                    self.vertices.push(qb);
                    col_a.push(ia);
                    col_b.push(ib);
                }
                col_a.push(a1);
                col_b.push(b1);
                for s in 0..segs {
                    self.faces
                        .push(vec![col_a[s], col_a[s + 1], col_b[s + 1], col_b[s]]);
                    vert_ring_edges
                        .entry(a)
                        .or_default()
                        .push((col_a[s + 1], col_a[s]));
                    vert_ring_edges
                        .entry(b)
                        .or_default()
                        .push((col_b[s], col_b[s + 1]));
                }
            }
        }

        // Cap beveled corner vertices by stitching directed bevel-end edges into polygons.
        for (v, seg_edges) in vert_ring_edges {
            if seg_edges.len() < 3 {
                continue;
            }
            let mut next_map: BTreeMap<u32, u32> = BTreeMap::new();
            for (u, w) in &seg_edges {
                next_map.insert(*u, *w);
            }
            let start = seg_edges[0].0;
            let mut loop_v = vec![start];
            let mut cur = start;
            for _ in 0..seg_edges.len() {
                let Some(&nxt) = next_map.get(&cur) else {
                    break;
                };
                if nxt == start {
                    break;
                }
                loop_v.push(nxt);
                cur = nxt;
            }
            if loop_v.len() >= 3 && next_map.get(&cur) == Some(&start) {
                // Orient outward relative to original vertex normal approximation.
                let c: Vec3 = loop_v
                    .iter()
                    .map(|&i| self.vertices[i as usize])
                    .sum::<Vec3>()
                    / loop_v.len() as f32;
                let outward = orig_verts[v as usize] - c;
                let mut n = Vec3::ZERO;
                for i in 0..loop_v.len() {
                    let p0 = self.vertices[loop_v[i] as usize];
                    let p1 = self.vertices[loop_v[(i + 1) % loop_v.len()] as usize];
                    n += (p0 - c).cross(p1 - c);
                }
                if n.dot(outward) < 0.0 {
                    loop_v.reverse();
                }
                self.faces.push(loop_v);
            }
        }
        self.compact_unused_vertices();
    }

    /// Inserts `cuts` (`1..=16`) edge loops across the quad ring containing `seed_edge`.
    /// When `cuts == 1`, `slide` (`-0.9..=0.9`) slides the cut along the edge.
    /// Returns the newly created edge-loop edges.
    pub fn loop_cut(&mut self, seed_edge: [u32; 2], cuts: u32, slide: f32) -> Vec<[u32; 2]> {
        let seed = edge_key(seed_edge[0], seed_edge[1]);
        let ef = self.edge_faces();
        let Some(start_faces) = ef.get(&seed) else {
            return Vec::new();
        };

        // Walk the quad ring in both directions from `seed`.
        let mut ring_edges: Vec<[u32; 2]> = vec![seed];
        let mut ring_faces: Vec<usize> = Vec::new();
        let mut visited_faces: BTreeSet<usize> = BTreeSet::new();
        let mut visited_edges: BTreeSet<[u32; 2]> = BTreeSet::new();
        visited_edges.insert(seed);

        for &init_f in start_faces {
            let mut cur_e = seed;
            let mut cur_f = init_f;
            loop {
                if visited_faces.contains(&cur_f) || self.faces[cur_f].len() != 4 {
                    break;
                }
                visited_faces.insert(cur_f);
                ring_faces.push(cur_f);
                let Some(opp) = opposite_quad_edge(&self.faces[cur_f], cur_e) else {
                    break;
                };
                if visited_edges.insert(opp) {
                    ring_edges.push(opp);
                }
                let next_f = ef
                    .get(&opp)
                    .and_then(|fs| fs.iter().copied().find(|&f| !visited_faces.contains(&f)));
                match next_f {
                    Some(nf) => {
                        cur_e = opp;
                        cur_f = nf;
                    }
                    None => break,
                }
            }
        }

        if ring_faces.is_empty() {
            return Vec::new();
        }

        let n_cuts = cuts.clamp(1, 16) as usize;
        let sl = slide.clamp(-0.9, 0.9);
        // Create `n_cuts` split vertices along every ring edge (stored in canonical edge order).
        let mut split_verts: BTreeMap<[u32; 2], Vec<u32>> = BTreeMap::new();
        for &e in &ring_edges {
            let p0 = self.vertices[e[0] as usize];
            let p1 = self.vertices[e[1] as usize];
            let mut vs = Vec::with_capacity(n_cuts);
            for k in 1..=n_cuts {
                let mut t = k as f32 / (n_cuts + 1) as f32;
                if n_cuts == 1 {
                    t = (0.5 + 0.5 * sl).clamp(0.05, 0.95);
                }
                let vi = self.vertices.len() as u32;
                self.vertices.push(p0.lerp(p1, t));
                vs.push(vi);
            }
            split_verts.insert(e, vs);
        }

        let mut new_edges = Vec::new();
        for fi in ring_faces {
            let f = self.faces[fi].clone();
            // Find an edge index `i` in `f` that belongs to `split_verts`.
            let Some(i0) =
                (0..4).find(|&i| split_verts.contains_key(&edge_key(f[i], f[(i + 1) % 4])))
            else {
                continue;
            };
            let (v0, v1, v2, v3) = (f[i0], f[(i0 + 1) % 4], f[(i0 + 2) % 4], f[(i0 + 3) % 4]);
            let e_bot = edge_key(v0, v1);
            let e_top = edge_key(v3, v2);
            let (Some(bot_s), Some(top_s)) = (split_verts.get(&e_bot), split_verts.get(&e_top))
            else {
                continue;
            };
            // Orient split arrays from v0->v1 and v3->v2.
            let mut bot: Vec<u32> = Vec::with_capacity(n_cuts + 2);
            bot.push(v0);
            if v0 == e_bot[0] {
                bot.extend_from_slice(bot_s);
            } else {
                bot.extend(bot_s.iter().rev().copied());
            }
            bot.push(v1);

            let mut top: Vec<u32> = Vec::with_capacity(n_cuts + 2);
            top.push(v3);
            if v3 == e_top[0] {
                top.extend_from_slice(top_s);
            } else {
                top.extend(top_s.iter().rev().copied());
            }
            top.push(v2);

            // Replace face `fi` with first strip quad and append remaining `n_cuts` quads.
            self.faces[fi] = vec![bot[0], bot[1], top[1], top[0]];
            for k in 1..=n_cuts {
                new_edges.push(edge_key(bot[k], top[k]));
                self.faces
                    .push(vec![bot[k], bot[k + 1], top[k + 1], top[k]]);
            }
        }
        new_edges
    }

    /// Catmull-Clark smooth subdivision (`levels` clamped `1..=4`).
    pub fn subdivide_catmull_clark(&mut self, levels: u32) {
        for _ in 0..levels.clamp(1, 4) {
            self.catmull_clark_once();
        }
    }

    fn catmull_clark_once(&mut self) {
        if self.faces.is_empty() {
            return;
        }
        let nv = self.vertices.len();
        let nf = self.faces.len();
        let ef = self.edge_faces();

        // 1. Face points.
        let mut face_pts = Vec::with_capacity(nf);
        for fi in 0..nf {
            face_pts.push(self.face_center(fi));
        }

        // 2. Edge points + edge index lookup.
        let mut edge_pts: Vec<Vec3> = Vec::with_capacity(ef.len());
        let mut edge_idx: BTreeMap<[u32; 2], usize> = BTreeMap::new();
        let mut vert_edges: Vec<Vec<([u32; 2], bool)>> = vec![Vec::new(); nv];
        let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for (fi, f) in self.faces.iter().enumerate() {
            for &vi in f {
                vert_faces[vi as usize].push(fi);
            }
        }

        for (&e, adj) in &ef {
            let p0 = self.vertices[e[0] as usize];
            let p1 = self.vertices[e[1] as usize];
            let boundary = adj.len() < 2;
            let ep = if boundary {
                (p0 + p1) * 0.5
            } else {
                let fsum: Vec3 = adj.iter().map(|&fi| face_pts[fi]).sum();
                (p0 + p1 + fsum) / (2.0 + adj.len() as f32)
            };
            let idx = edge_pts.len();
            edge_pts.push(ep);
            edge_idx.insert(e, idx);
            vert_edges[e[0] as usize].push((e, boundary));
            vert_edges[e[1] as usize].push((e, boundary));
        }

        // 3. Updated original vertices (interior Catmull-Clark rule, boundary crease rule).
        let mut new_verts = Vec::with_capacity(nv + nf + edge_pts.len());
        for vi in 0..nv {
            let v = self.vertices[vi];
            let b_edges: Vec<[u32; 2]> = vert_edges[vi]
                .iter()
                .filter(|(_, b)| *b)
                .map(|(e, _)| *e)
                .collect();
            let updated = if !b_edges.is_empty() {
                if b_edges.len() == 2 {
                    let other = |e: [u32; 2]| {
                        if e[0] as usize == vi {
                            self.vertices[e[1] as usize]
                        } else {
                            self.vertices[e[0] as usize]
                        }
                    };
                    (other(b_edges[0]) + v * 6.0 + other(b_edges[1])) * 0.125
                } else {
                    v
                }
            } else {
                let n = vert_faces[vi].len() as f32;
                let ne = vert_edges[vi].len() as f32;
                if n < 1.0 || ne < 1.0 {
                    v
                } else {
                    let f_avg = vert_faces[vi].iter().map(|&fi| face_pts[fi]).sum::<Vec3>() / n;
                    let r_avg = vert_edges[vi]
                        .iter()
                        .map(|(e, _)| {
                            (self.vertices[e[0] as usize] + self.vertices[e[1] as usize]) * 0.5
                        })
                        .sum::<Vec3>()
                        / ne;
                    (f_avg + r_avg * 2.0 + v * (n - 3.0)) / n
                }
            };
            new_verts.push(updated);
        }

        let face_base = new_verts.len() as u32;
        new_verts.extend_from_slice(&face_pts);
        let edge_base = new_verts.len() as u32;
        new_verts.extend_from_slice(&edge_pts);

        // 4. Replace every polygon with N quads (V_i, E_i, F, E_{i-1}).
        let mut new_faces = Vec::with_capacity(nf * 4);
        for (fi, f) in self.faces.iter().enumerate() {
            let n = f.len();
            if n < 3 {
                continue;
            }
            let fp = face_base + fi as u32;
            for i in 0..n {
                let v = f[i];
                let prev = f[(i + n - 1) % n];
                let next = f[(i + 1) % n];
                let (Some(&ei_next), Some(&ei_prev)) = (
                    edge_idx.get(&edge_key(v, next)),
                    edge_idx.get(&edge_key(prev, v)),
                ) else {
                    continue;
                };
                new_faces.push(vec![
                    v,
                    edge_base + ei_next as u32,
                    fp,
                    edge_base + ei_prev as u32,
                ]);
            }
        }

        // Preserve UV seams across subdivision by splitting each marked edge into its two halves.
        if !self.seams.is_empty() {
            let mut next_seams = BTreeSet::new();
            for &e in &self.seams {
                if let Some(&ei) = edge_idx.get(&e) {
                    let em = edge_base + ei as u32;
                    next_seams.insert(edge_key(e[0], em));
                    next_seams.insert(edge_key(e[1], em));
                }
            }
            self.seams = next_seams;
        }
        self.vertices = new_verts;
        self.faces = new_faces;
    }

    /// Welds vertices within `threshold` distance and drops degenerate faces. Returns vertices merged.
    pub fn merge_by_distance(&mut self, threshold: f32) -> usize {
        let eps = threshold.max(1e-7);
        let inv = 1.0 / eps;
        let eps2 = eps * eps;
        let mut lut: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
        let mut out_v: Vec<Vec3> = Vec::with_capacity(self.vertices.len());
        let mut remap = vec![0u32; self.vertices.len()];
        let mut merged = 0usize;

        for (i, &p) in self.vertices.iter().enumerate() {
            let (gx, gy, gz) = (
                (p.x * inv).floor() as i64,
                (p.y * inv).floor() as i64,
                (p.z * inv).floor() as i64,
            );
            let mut found = None;
            'cell: for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(b) = lut.get(&(gx + dx, gy + dy, gz + dz)) {
                            for &c in b {
                                if out_v[c].distance_squared(p) <= eps2 {
                                    found = Some(c);
                                    break 'cell;
                                }
                            }
                        }
                    }
                }
            }
            match found {
                Some(c) => {
                    remap[i] = c as u32;
                    merged += 1;
                }
                None => {
                    let ni = out_v.len();
                    out_v.push(p);
                    lut.entry((gx, gy, gz)).or_default().push(ni);
                    remap[i] = ni as u32;
                }
            }
        }
        self.vertices = out_v;
        for f in &mut self.faces {
            for v in f.iter_mut() {
                *v = remap[*v as usize];
            }
            // Collapse consecutive duplicates (and wrap-around duplicate).
            f.dedup();
            while f.len() > 1 && f.first() == f.last() {
                f.pop();
            }
        }
        self.faces.retain(|f| f.len() >= 3);
        if !self.seams.is_empty() {
            self.seams = std::mem::take(&mut self.seams)
                .into_iter()
                .filter_map(|[a, b]| {
                    let na = remap[a as usize];
                    let nb = remap[b as usize];
                    (na != nb).then(|| edge_key(na, nb))
                })
                .collect();
        }
        merged
    }

    /// Removes the specified faces and compacts unused vertices.
    pub fn delete_faces(&mut self, face_ids: &[usize]) {
        let drop: BTreeSet<usize> = face_ids.iter().copied().collect();
        let mut keep = Vec::with_capacity(self.faces.len());
        for (i, f) in std::mem::take(&mut self.faces).into_iter().enumerate() {
            if !drop.contains(&i) {
                keep.push(f);
            }
        }
        self.faces = keep;
        self.compact_unused_vertices();
    }

    /// Removes vertices and any face referencing them.
    pub fn delete_vertices(&mut self, vert_ids: &[usize]) {
        let drop: BTreeSet<u32> = vert_ids.iter().map(|&v| v as u32).collect();
        self.faces.retain(|f| f.iter().all(|v| !drop.contains(v)));
        self.compact_unused_vertices();
    }

    /// Reverses winding on the selected faces (or all faces when `face_ids` is empty).
    pub fn flip_normals(&mut self, face_ids: &[usize]) {
        if face_ids.is_empty() {
            for f in &mut self.faces {
                f.reverse();
            }
        } else {
            for &fi in face_ids {
                if let Some(f) = self.faces.get_mut(fi) {
                    f.reverse();
                }
            }
        }
    }

    /// Bridges two edges with a new quad minimizing twist.
    pub fn bridge_edges(&mut self, e1: [u32; 2], e2: [u32; 2]) -> Result<usize, String> {
        let n = self.vertices.len() as u32;
        if e1[0] >= n || e1[1] >= n || e2[0] >= n || e2[1] >= n {
            return Err("edge index out of range".to_owned());
        }
        if e1[0] == e1[1] || e2[0] == e2[1] {
            return Err("degenerate edge".to_owned());
        }
        let d_same = self.vertices[e1[0] as usize].distance_squared(self.vertices[e2[0] as usize])
            + self.vertices[e1[1] as usize].distance_squared(self.vertices[e2[1] as usize]);
        let d_flip = self.vertices[e1[0] as usize].distance_squared(self.vertices[e2[1] as usize])
            + self.vertices[e1[1] as usize].distance_squared(self.vertices[e2[0] as usize]);
        let face = if d_same <= d_flip {
            vec![e1[0], e1[1], e2[1], e2[0]]
        } else {
            vec![e1[0], e1[1], e2[0], e2[1]]
        };
        self.faces.push(face);
        Ok(self.faces.len() - 1)
    }

    pub(crate) fn compact_unused_vertices(&mut self) {
        let mut used = vec![false; self.vertices.len()];
        for f in &self.faces {
            for &v in f {
                if let Some(u) = used.get_mut(v as usize) {
                    *u = true;
                }
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new_v = Vec::with_capacity(self.vertices.len());
        let mut map = vec![0u32; self.vertices.len()];
        for (i, &p) in self.vertices.iter().enumerate() {
            if used[i] {
                map[i] = new_v.len() as u32;
                new_v.push(p);
            }
        }
        self.vertices = new_v;
        for f in &mut self.faces {
            for v in f.iter_mut() {
                *v = map[*v as usize];
            }
        }
        if !self.seams.is_empty() {
            self.seams = std::mem::take(&mut self.seams)
                .into_iter()
                .filter_map(|[a, b]| {
                    let (ua, ub) = (a as usize, b as usize);
                    (used.get(ua) == Some(&true) && used.get(ub) == Some(&true))
                        .then(|| edge_key(map[ua], map[ub]))
                })
                .collect();
        }
    }

    /// Topological Edge Loop starting at `seed` (walks across valence-4 interior vertices
    /// or valence-2 boundary chains, matching Blender `Alt+Click`).
    pub fn edge_loop(&self, seed: [u32; 2]) -> Vec<[u32; 2]> {
        let seed = edge_key(seed[0], seed[1]);
        let mut edge_faces: BTreeMap<[u32; 2], Vec<usize>> = BTreeMap::new();
        let mut vert_edges: BTreeMap<u32, Vec<[u32; 2]>> = BTreeMap::new();
        for (fi, f) in self.faces.iter().enumerate() {
            for i in 0..f.len() {
                let e = edge_key(f[i], f[(i + 1) % f.len()]);
                edge_faces.entry(e).or_default().push(fi);
            }
        }
        if !edge_faces.contains_key(&seed) {
            return Vec::new();
        }
        for &e in edge_faces.keys() {
            vert_edges.entry(e[0]).or_default().push(e);
            vert_edges.entry(e[1]).or_default().push(e);
        }

        let mut out = vec![seed];
        let mut visited: BTreeSet<[u32; 2]> = BTreeSet::from([seed]);
        let is_boundary = |e: [u32; 2]| edge_faces.get(&e).is_some_and(|fs| fs.len() == 1);

        let walk = |mut cur_e: [u32; 2],
                    mut cur_v: u32,
                    visited: &mut BTreeSet<[u32; 2]>,
                    out: &mut Vec<[u32; 2]>| {
            for _ in 0..edge_faces.len() {
                let Some(inc) = vert_edges.get(&cur_v) else {
                    break;
                };
                let next_e = if is_boundary(cur_e) {
                    // Follow open boundary chain.
                    let b_next: Vec<[u32; 2]> = inc
                        .iter()
                        .copied()
                        .filter(|&e| e != cur_e && is_boundary(e))
                        .collect();
                    if b_next.len() == 1 {
                        Some(b_next[0])
                    } else {
                        None
                    }
                } else if inc.len() == 4 {
                    // Interior valence-4 vertex: unique incident edge sharing NO face with `cur_e`.
                    let cur_fs = &edge_faces[&cur_e];
                    inc.iter().copied().find(|&e| {
                        e != cur_e
                            && edge_faces
                                .get(&e)
                                .is_some_and(|fs| fs.iter().all(|f| !cur_fs.contains(f)))
                    })
                } else {
                    None
                };
                let Some(ne) = next_e else { break };
                if !visited.insert(ne) {
                    break;
                }
                out.push(ne);
                cur_v = if ne[0] == cur_v { ne[1] } else { ne[0] };
                cur_e = ne;
            }
        };
        walk(seed, seed[1], &mut visited, &mut out);
        walk(seed, seed[0], &mut visited, &mut out);
        out
    }

    /// Topological Edge Ring across adjacent quads starting at `seed` (`Ctrl+Alt+Click`).
    pub fn edge_ring(&self, seed: [u32; 2]) -> Vec<[u32; 2]> {
        let seed = edge_key(seed[0], seed[1]);
        let mut adj: BTreeMap<[u32; 2], Vec<usize>> = BTreeMap::new();
        for (fi, f) in self.faces.iter().enumerate() {
            for i in 0..f.len() {
                adj.entry(edge_key(f[i], f[(i + 1) % f.len()]))
                    .or_default()
                    .push(fi);
            }
        }
        let Some(start_faces) = adj.get(&seed) else {
            return Vec::new();
        };
        let mut out = vec![seed];
        let mut seen_e: BTreeSet<[u32; 2]> = BTreeSet::from([seed]);
        let mut seen_f: BTreeSet<usize> = BTreeSet::new();
        for &first_f in start_faces {
            let mut cur_e = seed;
            let mut cur_f = first_f;
            while seen_f.insert(cur_f) {
                let f = &self.faces[cur_f];
                if f.len() != 4 {
                    break;
                }
                let Some(pos) = (0..4).find(|&i| edge_key(f[i], f[(i + 1) % 4]) == cur_e) else {
                    break;
                };
                let opp = edge_key(f[(pos + 2) % 4], f[(pos + 3) % 4]);
                if seen_e.insert(opp) {
                    out.push(opp);
                }
                let next_f = adj
                    .get(&opp)
                    .and_then(|fs| fs.iter().copied().find(|&nf| nf != cur_f));
                let Some(nf) = next_f else { break };
                cur_e = opp;
                cur_f = nf;
            }
        }
        out
    }

    /// Proportional Editing (soft selection): transforms `selected` vertices with full weight
    /// and nearby vertices within `radius` with smooth cosine falloff around the selection center.
    pub fn transform_proportional(
        &mut self,
        selected: &[usize],
        delta: Vec3,
        scale: f32,
        rot: glam::Quat,
        radius: f32,
    ) {
        let valid: Vec<usize> = selected
            .iter()
            .copied()
            .filter(|&i| i < self.vertices.len())
            .collect();
        if valid.is_empty() {
            return;
        }
        let center: Vec3 =
            valid.iter().map(|&i| self.vertices[i]).sum::<Vec3>() / valid.len() as f32;
        if radius <= 1e-6 {
            self.transform_vertices(&valid, delta, rot, Vec3::splat(scale), center);
            return;
        }
        let sel_pos: Vec<Vec3> = valid.iter().map(|&i| self.vertices[i]).collect();
        let r2 = radius * radius;
        let inv_r = 1.0 / radius;
        for v in &mut self.vertices {
            let mut min_d2 = f32::MAX;
            for &sp in &sel_pos {
                let d2 = v.distance_squared(sp);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
            if min_d2 >= r2 {
                continue;
            }
            let w = if min_d2 <= 1e-12 {
                1.0
            } else {
                let t = (min_d2.sqrt() * inv_r).clamp(0.0, 1.0);
                0.5 * (1.0 + (t * std::f32::consts::PI).cos())
            };
            let s = 1.0 + (scale - 1.0) * w;
            let q = glam::Quat::IDENTITY.slerp(rot, w);
            *v = center + q * ((*v - center) * s) + delta * w;
        }
    }

    /// Knife / Bisect Cut: splits every face crossed by the plane `(plane_pt, plane_n)` into
    /// two clean polygons, sharing cut vertices across adjacent edges (no T-junctions).
    /// Returns the number of faces split.
    pub fn knife_plane(
        &mut self,
        plane_pt: Vec3,
        plane_n: Vec3,
        only_faces: Option<&[usize]>,
    ) -> usize {
        let Some(n) = plane_n.try_normalize() else {
            return 0;
        };
        let filter: Option<BTreeSet<usize>> = only_faces
            .filter(|s| !s.is_empty())
            .map(|s| s.iter().copied().collect());
        let eps = 1e-5;
        let dists: Vec<f32> = self
            .vertices
            .iter()
            .map(|&p| (p - plane_pt).dot(n))
            .collect();
        let mut edge_cut: BTreeMap<[u32; 2], u32> = BTreeMap::new();
        let mut split_count = 0usize;
        let mut next_faces = Vec::with_capacity(self.faces.len() + 16);

        let old_faces = std::mem::take(&mut self.faces);
        for (fi, f) in old_faces.into_iter().enumerate() {
            if let Some(ref flt) = filter {
                if !flt.contains(&fi) {
                    next_faces.push(f);
                    continue;
                }
            }
            let has_pos = f.iter().any(|&v| dists[v as usize] > eps);
            let has_neg = f.iter().any(|&v| dists[v as usize] < -eps);
            if !(has_pos && has_neg) {
                next_faces.push(f);
                continue;
            }
            let mut pos_poly: Vec<u32> = Vec::with_capacity(f.len());
            let mut neg_poly: Vec<u32> = Vec::with_capacity(f.len());
            for i in 0..f.len() {
                let a = f[i];
                let b = f[(i + 1) % f.len()];
                let da = dists[a as usize];
                let db = dists[b as usize];
                if da >= -eps {
                    pos_poly.push(a);
                }
                if da <= eps {
                    neg_poly.push(a);
                }
                if (da > eps && db < -eps) || (da < -eps && db > eps) {
                    let ek = edge_key(a, b);
                    let cut_v = *edge_cut.entry(ek).or_insert_with(|| {
                        let t = (da / (da - db)).clamp(0.0, 1.0);
                        let p = self.vertices[a as usize].lerp(self.vertices[b as usize], t);
                        let id = self.vertices.len() as u32;
                        self.vertices.push(p);
                        id
                    });
                    pos_poly.push(cut_v);
                    neg_poly.push(cut_v);
                }
            }
            pos_poly.dedup();
            while pos_poly.len() > 1 && pos_poly.first() == pos_poly.last() {
                pos_poly.pop();
            }
            neg_poly.dedup();
            while neg_poly.len() > 1 && neg_poly.first() == neg_poly.last() {
                neg_poly.pop();
            }
            if pos_poly.len() >= 3 && neg_poly.len() >= 3 {
                next_faces.push(pos_poly);
                next_faces.push(neg_poly);
                split_count += 1;
            } else {
                next_faces.push(f);
            }
        }
        // Preserve any seams whose edges were split by the knife cut.
        if !edge_cut.is_empty() && !self.seams.is_empty() {
            let mut updated = BTreeSet::new();
            for &e in &self.seams {
                if let Some(&cv) = edge_cut.get(&e) {
                    updated.insert(edge_key(e[0], cv));
                    updated.insert(edge_key(e[1], cv));
                } else {
                    updated.insert(e);
                }
            }
            self.seams = updated;
        }
        self.faces = next_faces;
        split_count
    }
}

fn directed_in_face(face: &[u32], e: [u32; 2]) -> Option<(u32, u32)> {
    for i in 0..face.len() {
        let a = face[i];
        let b = face[(i + 1) % face.len()];
        if edge_key(a, b) == e {
            return Some((a, b));
        }
    }
    None
}

fn opposite_quad_edge(face: &[u32], e: [u32; 2]) -> Option<[u32; 2]> {
    if face.len() != 4 {
        return None;
    }
    for i in 0..4 {
        if edge_key(face[i], face[(i + 1) % 4]) == e {
            return Some(edge_key(face[(i + 2) % 4], face[(i + 3) % 4]));
        }
    }
    None
}
