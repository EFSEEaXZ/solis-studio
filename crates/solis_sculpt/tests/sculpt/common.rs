//! Shared helpers of the sculpt tests (no unwrap outside #[test] functions).

use std::collections::HashMap;

use solis_core::glam::{IVec3, Vec3};
use solis_core::scene::Mesh;
use solis_sculpt::{Sculpt, Volume, BRICK};

pub fn sphere_volume(r: f32, voxel: f32) -> Result<Volume, String> {
    Volume::from_fn(|p| p.length() - r, Vec3::splat(-r), Vec3::splat(r), voxel)
}

pub fn sphere(r: f32, voxel: f32) -> Result<Sculpt, String> {
    Ok(Sculpt::new(sphere_volume(r, voxel)?))
}

pub fn area(m: &Mesh) -> f32 {
    m.indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| {
            let p = |i: u32| m.positions[i as usize];
            (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).length() * 0.5
        })
        .sum()
}

/// Deterministic uniform numbers in [0, 1).
pub struct Lcg(pub u64);

impl Lcg {
    pub fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }

    pub fn unit(&mut self) -> Vec3 {
        let z = self.next() * 2.0 - 1.0;
        let a = self.next() * std::f32::consts::TAU;
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * a.cos(), r * a.sin(), z)
    }
}

/// Lattice samples of every brick with their distances.
pub fn samples(vol: &Volume) -> Vec<(IVec3, f32)> {
    let mut out = Vec::new();
    for k in vol.keys() {
        let base = IVec3::from_array(*k) * BRICK;
        for z in 0..BRICK {
            for y in 0..BRICK {
                for x in 0..BRICK {
                    let g = base + IVec3::new(x, y, z);
                    out.push((g, vol.sample(g)));
                }
            }
        }
    }
    out
}

/// Fraction of near-surface samples (|d| < 2 voxels, unclamped neighbours) whose
/// central-difference gradient length lies in [0.8, 1.2].
pub fn gradient_ok_fraction(vol: &Volume) -> (f32, usize) {
    let (v, c) = (vol.voxel(), vol.clamp_dist() * 0.999);
    let (mut ok, mut n) = (0usize, 0usize);
    for (g, d) in samples(vol) {
        if d.abs() >= 2.0 * v {
            continue;
        }
        let s = |o: IVec3| vol.sample(g + o);
        let axes = [IVec3::X, IVec3::Y, IVec3::Z];
        if axes.iter().any(|e| s(*e).abs() >= c || s(-*e).abs() >= c) {
            continue;
        }
        let grad = Vec3::from_array(axes.map(|e| (s(e) - s(-e)) / (2.0 * v)));
        n += 1;
        if (0.8..=1.2).contains(&grad.length()) {
            ok += 1;
        }
    }
    (ok as f32 / n.max(1) as f32, n)
}

/// Centroid of the inside samples.
pub fn inside_centroid(vol: &Volume) -> Vec3 {
    let (mut sum, mut n) = (Vec3::ZERO, 0.0f32);
    for (g, d) in samples(vol) {
        if d < 0.0 {
            sum += g.as_vec3() * vol.voxel();
            n += 1.0;
        }
    }
    sum / n.max(1.0)
}

/// Largest distance from a vertex of `m` to the nearest mirrored (x -> -x) vertex.
pub fn mirror_error(m: &Mesh, cell: f32) -> f32 {
    let key = |p: Vec3| (p / cell).floor().as_ivec3();
    let mut grid: HashMap<IVec3, Vec<Vec3>> = HashMap::new();
    for p in &m.positions {
        grid.entry(key(*p)).or_default().push(*p);
    }
    let mut worst = 0.0f32;
    for p in &m.positions {
        let q = Vec3::new(-p.x, p.y, p.z);
        let k = key(q);
        let mut best = f32::MAX;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    for c in grid
                        .get(&(k + IVec3::new(dx, dy, dz)))
                        .into_iter()
                        .flatten()
                    {
                        best = best.min(c.distance(q));
                    }
                }
            }
        }
        worst = worst.max(best);
    }
    worst
}

/// Mean (1 - cos) between each vertex normal and the radial direction (bumpiness).
pub fn roughness(m: &Mesh) -> f32 {
    let Some(ns) = m.normals.as_ref() else {
        return 0.0;
    };
    let sum: f32 = m
        .positions
        .iter()
        .zip(ns)
        .map(|(p, n)| 1.0 - p.normalize_or_zero().dot(*n))
        .sum();
    sum / m.positions.len().max(1) as f32
}
