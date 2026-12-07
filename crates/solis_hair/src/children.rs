//! Interpolated children: child roots are scattered on the same scalp mask, each child
//! takes the inverse-distance-squared blend of the shapes (root-relative offsets) of its
//! 3 nearest guides with jittered weights (still convex), then clumps toward the nearest
//! guide (Blender-style: lerp to the guide point by clump * t^shape) and gets frizz.

use std::collections::HashMap;

use glam::Vec3;

use crate::groom::{collide, resample, segment_lengths, Groom, Strand};
use crate::rng::Pcg;
use crate::surface::Surface;

/// Uniform hash grid over guide roots for 3-nearest queries.
struct Grid {
    cell: f32,
    map: HashMap<(i32, i32, i32), Vec<u32>>,
}

impl Grid {
    fn key(&self, p: Vec3) -> (i32, i32, i32) {
        let q = (p / self.cell).floor();
        (q.x as i32, q.y as i32, q.z as i32)
    }

    fn new(pts: &[Vec3]) -> Self {
        let (lo, hi) = pts
            .iter()
            .fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
        let ext = (hi - lo).max_element().max(1e-6);
        let cell = ext / (pts.len() as f32).sqrt().max(1.0);
        let mut g = Self {
            cell,
            map: HashMap::new(),
        };
        for (i, p) in pts.iter().enumerate() {
            let k = g.key(*p);
            g.map.entry(k).or_default().push(i as u32);
        }
        g
    }

    /// Up to 3 nearest points (ties broken by index, so results are deterministic).
    fn nearest3(&self, p: Vec3, pts: &[Vec3]) -> Vec<(f32, u32)> {
        let mut best: Vec<(f32, u32)> = Vec::with_capacity(4);
        let c = self.key(p);
        let want = pts.len().min(3);
        for r in 0..96i32 {
            for dx in -r..=r {
                for dy in -r..=r {
                    for dz in -r..=r {
                        if dx.abs().max(dy.abs()).max(dz.abs()) != r {
                            continue;
                        }
                        let Some(list) = self.map.get(&(c.0 + dx, c.1 + dy, c.2 + dz)) else {
                            continue;
                        };
                        for &i in list {
                            let d = (pts[i as usize] - p).length_squared();
                            best.push((d, i));
                            best.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                            best.truncate(3);
                        }
                    }
                }
            }
            let reach = r as f32 * self.cell;
            if best.len() >= want && best.last().is_some_and(|b| b.0.sqrt() <= reach) {
                break;
            }
        }
        best
    }
}

/// Children of `groom` (guides excluded), deterministic for equal inputs.
pub fn child_strands(surf: &Surface, groom: &Groom) -> Vec<Strand> {
    let p = &groom.params;
    if groom.guides.is_empty() || p.children == 0 {
        return Vec::new();
    }
    let k = p.segments.max(1) as usize + 1;
    let shapes: Vec<Vec<Vec3>> = groom
        .guides
        .iter()
        .map(|g| resample(&g.points, k))
        .collect();
    let roots: Vec<Vec3> = shapes.iter().map(|s| s[0]).collect();
    let grid = Grid::new(&roots);
    let n = groom.guides.len() * p.children as usize;
    let mut rng = Pcg::new(u64::from(p.seed), 7);
    let child_roots = surf.sample_roots(&p.mask, n, &mut rng);
    let mut out = Vec::with_capacity(child_roots.len());
    for r in &child_roots {
        let nb = grid.nearest3(r.pos, &roots);
        let Some(&(_, g0)) = nb.first() else {
            continue;
        };
        let mut w: Vec<f32> = nb
            .iter()
            .map(|(d, _)| (1.0 / (d + 1e-12)) * (1.0 + 0.35 * rng.signed()))
            .collect();
        let sum: f32 = w.iter().sum();
        w.iter_mut().for_each(|x| *x /= sum.max(1e-30));
        let frizz_phase = rng.f32();
        let mut pts: Vec<Vec3> = (0..k)
            .map(|i| {
                let off: Vec3 = nb
                    .iter()
                    .zip(&w)
                    .map(|((_, g), wk)| (shapes[*g as usize][i] - roots[*g as usize]) * *wk)
                    .sum();
                r.pos + off
            })
            .collect();
        let guide = &shapes[g0 as usize];
        for (i, q) in pts.iter_mut().enumerate().skip(1) {
            let t = i as f32 / (k - 1) as f32;
            let c = (p.clump * t.powf(p.clump_shape.max(0.05))).clamp(0.0, 1.0);
            *q = q.lerp(guide[i], c);
            if p.frizz > 0.0 {
                let a = (frizz_phase + t) * 7.3;
                *q += rng.unit() * (p.frizz * t * (0.6 + 0.4 * a.sin().abs()));
            }
        }
        let len = segment_lengths(&pts);
        collide(&mut pts, &len, groom.collider, p.root_radius * 2.0);
        out.push(Strand {
            points: pts,
            radius_root: p.root_radius,
            radius_tip: p.tip_radius,
        });
    }
    out
}

/// Every render strand: the guides followed by the children.
pub fn strands(surf: &Surface, groom: &Groom) -> Vec<Strand> {
    let p = &groom.params;
    let mut out: Vec<Strand> = groom
        .guides
        .iter()
        .map(|g| Strand {
            points: g.points.clone(),
            radius_root: p.root_radius,
            radius_tip: p.tip_radius,
        })
        .collect();
    out.extend(child_strands(surf, groom));
    out
}
