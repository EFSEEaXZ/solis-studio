//! Groom data: guide curves rooted on the surface plus the generator parameters, and the
//! shared curve helpers (length-preserving re-chaining, resampling, collision push-out).

use glam::Vec3;

use crate::presets::Preset;

/// Root of a guide on the emitter mesh: triangle id, barycentrics (weights of v1, v2),
/// position and interpolated normal (groom local space).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Root {
    pub tri: u32,
    pub bary: [f32; 2],
    pub pos: Vec3,
    pub normal: Vec3,
}

/// Guide curve: Catmull-Rom control points, `points[0]` is the root position.
#[derive(Debug, Clone, PartialEq)]
pub struct Guide {
    pub root: Root,
    pub points: Vec<Vec3>,
}

/// Strand for rendering (guide or child): control points and root / tip radius.
#[derive(Debug, Clone, PartialEq)]
pub struct Strand {
    pub points: Vec<Vec3>,
    pub radius_root: f32,
    pub radius_tip: f32,
}

/// Scalp region: inside a sphere, normal within `min_dot` of `up`, and at least
/// `min_height` above the sphere centre along `up`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mask {
    pub center: Vec3,
    pub radius: f32,
    pub up: Vec3,
    pub min_dot: f32,
    pub min_height: f32,
}

impl Default for Mask {
    fn default() -> Self {
        Self {
            center: Vec3::ZERO,
            radius: 1.0e3,
            up: Vec3::Y,
            min_dot: 0.0,
            min_height: -1.0e3,
        }
    }
}

impl Mask {
    pub fn contains(&self, p: Vec3, n: Vec3) -> bool {
        let d = p - self.center;
        d.length() <= self.radius
            && n.dot(self.up) >= self.min_dot
            && d.dot(self.up) >= self.min_height
    }
}

/// Generator parameters (lengths in groom local units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenParams {
    pub guides: u32,
    /// Interpolated children per guide.
    pub children: u32,
    pub length: f32,
    /// Control segments per guide.
    pub segments: u32,
    /// 0 = grow along the normal, 1 = tips hang straight down.
    pub droop: f32,
    /// Curl radius and turns per strand.
    pub curl: f32,
    pub curl_turns: f32,
    /// Random displacement amplitude growing to the tip.
    pub frizz: f32,
    /// Children pulled to their guide: amount at the tip and shape exponent.
    pub clump: f32,
    pub clump_shape: f32,
    pub root_radius: f32,
    pub tip_radius: f32,
    pub seed: u32,
    pub mask: Mask,
    pub preset: Preset,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            guides: 400,
            children: 20,
            length: 0.1,
            segments: 10,
            droop: 0.6,
            curl: 0.0,
            curl_turns: 3.0,
            frizz: 0.0,
            clump: 0.3,
            clump_shape: 1.0,
            root_radius: 2.5e-4,
            tip_radius: 6e-5,
            seed: 1,
            mask: Mask::default(),
            preset: Preset::Custom,
        }
    }
}

/// A hair system: parameters, guides and the collision sphere used while styling.
#[derive(Debug, Clone, PartialEq)]
pub struct Groom {
    pub params: GenParams,
    pub guides: Vec<Guide>,
    /// Centre and radius of the head proxy that strands are kept outside of.
    pub collider: (Vec3, f32),
}

impl Groom {
    pub fn point_count(&self) -> usize {
        self.guides.iter().map(|g| g.points.len()).sum()
    }

    /// Total strand count (guides + children).
    pub fn strand_count(&self) -> usize {
        self.guides.len() * (1 + self.params.children as usize)
    }
}

pub fn segment_lengths(p: &[Vec3]) -> Vec<f32> {
    p.windows(2).map(|w| (w[1] - w[0]).length()).collect()
}

pub fn curve_length(p: &[Vec3]) -> f32 {
    segment_lengths(p).iter().sum()
}

/// Re-chains `p` from the root so segment `i` has length `len[i]` (direction kept;
/// a collapsed segment keeps the previous direction).
pub fn restore_lengths(p: &mut [Vec3], len: &[f32]) {
    let mut prev_dir = Vec3::Y;
    for i in 1..p.len() {
        let d = p[i] - p[i - 1];
        let dir = d.try_normalize().unwrap_or(prev_dir);
        let l = len.get(i - 1).copied().unwrap_or(d.length());
        p[i] = p[i - 1] + dir * l;
        prev_dir = dir;
    }
}

/// Point at arc-length fraction `f` of a polyline.
pub fn at_fraction(p: &[Vec3], f: f32) -> Vec3 {
    let len = segment_lengths(p);
    let total: f32 = len.iter().sum();
    let (Some(&first), Some(&last)) = (p.first(), p.last()) else {
        return Vec3::ZERO;
    };
    if total <= 0.0 {
        return first;
    }
    let mut target = f.clamp(0.0, 1.0) * total;
    for (i, l) in len.iter().enumerate() {
        if target <= *l && *l > 0.0 {
            return p[i].lerp(p[i + 1], target / l);
        }
        target -= l;
    }
    last
}

/// `n` points evenly spaced in arc length.
pub fn resample(p: &[Vec3], n: usize) -> Vec<Vec3> {
    let n = n.max(2);
    (0..n)
        .map(|i| at_fraction(p, i as f32 / (n - 1) as f32))
        .collect()
}

/// Pushes points 1.. outside the collider (radius never below the root's own distance),
/// then restores the segment lengths; two passes.
pub fn collide(p: &mut [Vec3], len: &[f32], collider: (Vec3, f32), margin: f32) {
    let (c, r) = collider;
    if r <= 0.0 || p.is_empty() {
        return;
    }
    let need = (p[0] - c).length().max(r) + margin;
    for _ in 0..2 {
        for q in p.iter_mut().skip(1) {
            let d = *q - c;
            let l = d.length();
            if l < need {
                *q = c + d.try_normalize().unwrap_or(Vec3::Y) * need;
            }
        }
        restore_lengths(p, len);
    }
}

/// Smooth radial falloff, 1 at the centre and 0 at `x >= 1`.
pub fn falloff(x: f32) -> f32 {
    if x >= 1.0 {
        0.0
    } else {
        let t = 1.0 - x * x;
        t * t
    }
}
