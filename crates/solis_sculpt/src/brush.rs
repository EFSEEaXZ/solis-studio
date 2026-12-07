//! Sculpt brushes applied as dabs on the distance field. Each dab edits the samples within
//! its reach (reading a snapshot, so the result does not depend on the visiting order),
//! re-distances the touched region plus the band and writes it back.
//!
//! - Draw / Carve: warp the field along the dab normal, d'(p) = d(p - n h w(p)).
//! - Inflate: offset along each sample's own gradient, d' = d - h w.
//! - Grab: warp by the drag vector, d'(p) = d(p - delta w(p)).
//! - Smooth: blend towards the 6-neighbour mean (Laplacian), then re-distance.
//! - Clay Strips: union with the half-space under a plane h above the hit point, inside a
//!   square-ish footprint (superellipse, exponent 4).
//! - Crease: pinch towards the stroke line plus a narrow carve.
//! - Flatten: blend towards the plane through the hit point.
//!
//! Ctrl (invert) flips additive brushes into subtractive ones, as in Blender.

use glam::{IVec3, Vec3};

use crate::redistance::redistance;
use crate::volume::{BrickKey, BrickSnapshot, Volume, BAND};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BrushKind {
    Draw,
    Carve,
    ClayStrips,
    Smooth,
    Inflate,
    Grab,
    Crease,
    Flatten,
}

impl BrushKind {
    pub const ALL: [Self; 8] = [
        Self::Draw,
        Self::Carve,
        Self::ClayStrips,
        Self::Smooth,
        Self::Inflate,
        Self::Grab,
        Self::Crease,
        Self::Flatten,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Draw => "Draw",
            Self::Carve => "Carve",
            Self::ClayStrips => "Clay Strips",
            Self::Smooth => "Smooth",
            Self::Inflate => "Inflate",
            Self::Grab => "Grab",
            Self::Crease => "Crease",
            Self::Flatten => "Flatten",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Draw => "draw",
            Self::Carve => "carve",
            Self::ClayStrips => "clay_strips",
            Self::Smooth => "smooth",
            Self::Inflate => "inflate",
            Self::Grab => "grab",
            Self::Crease => "crease",
            Self::Flatten => "flatten",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        let k = s.trim().to_ascii_lowercase().replace([' ', '-'], "_");
        Some(match k.as_str() {
            "draw" => Self::Draw,
            "carve" | "subtract" => Self::Carve,
            "clay_strips" | "claystrips" | "clay" => Self::ClayStrips,
            "smooth" => Self::Smooth,
            "inflate" => Self::Inflate,
            "grab" => Self::Grab,
            "crease" | "pinch" => Self::Crease,
            "flatten" => Self::Flatten,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Falloff {
    Smooth,
    Sphere,
    Sharp,
}

impl Falloff {
    pub const ALL: [Self; 3] = [Self::Smooth, Self::Sphere, Self::Sharp];

    pub fn label(self) -> &'static str {
        match self {
            Self::Smooth => "Smooth",
            Self::Sphere => "Sphere",
            Self::Sharp => "Sharp",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|f| f.label().eq_ignore_ascii_case(s.trim()))
    }

    /// Weight at normalised distance `t` (1 at the centre, 0 from t = 1 on).
    pub fn weight(self, t: f32) -> f32 {
        if t.is_nan() || t >= 1.0 {
            return 0.0;
        }
        let t = t.max(0.0);
        match self {
            Self::Smooth => {
                let x = 1.0 - t;
                x * x * (3.0 - 2.0 * x)
            }
            Self::Sphere => (1.0 - t * t).sqrt(),
            Self::Sharp => (1.0 - t) * (1.0 - t),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Brush {
    pub kind: BrushKind,
    /// Local-space radius.
    pub radius: f32,
    /// 0..1.
    pub strength: f32,
    pub falloff: Falloff,
    pub invert: bool,
    /// Mirror about the local X / Y / Z planes through the origin.
    pub symmetry: [bool; 3],
}

impl Default for Brush {
    fn default() -> Self {
        Self {
            kind: BrushKind::Draw,
            radius: 0.05,
            strength: 0.5,
            falloff: Falloff::Smooth,
            invert: false,
            symmetry: [false; 3],
        }
    }
}

impl Brush {
    /// Dab spacing along a stroke: a quarter of the radius.
    pub fn spacing(&self, voxel: f32) -> f32 {
        (self.radius * 0.25).max(voxel * 0.5)
    }

    /// +1 adds material, -1 removes it.
    pub fn sign(&self) -> f32 {
        let base = if self.kind == BrushKind::Carve {
            -1.0
        } else {
            1.0
        };
        if self.invert {
            -base
        } else {
            base
        }
    }

    /// Sign vectors of every enabled mirror combination (identity first).
    pub fn mirrors(&self) -> Vec<Vec3> {
        (0..8u32)
            .filter(|m| (0..3).all(|a| m & (1 << a) == 0 || self.symmetry[a]))
            .map(|m| {
                Vec3::from_array([0, 1, 2].map(|a| if m & (1 << a) != 0 { -1.0 } else { 1.0 }))
            })
            .collect()
    }
}

/// One brush imprint: centre, surface normal, (Grab) the drag vector and the stroke
/// direction that orients square footprints, local space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dab {
    pub center: Vec3,
    pub normal: Vec3,
    pub delta: Vec3,
    pub tangent: Vec3,
}

impl Dab {
    pub fn mirrored(&self, s: Vec3) -> Self {
        Self {
            center: self.center * s,
            normal: self.normal * s,
            delta: self.delta * s,
            tangent: self.tangent * s,
        }
    }
}

/// Applies one dab; saves modified bricks into `undo` and returns their keys.
pub fn apply_dab(
    vol: &mut Volume,
    brush: &Brush,
    dab: &Dab,
    undo: Option<&mut BrickSnapshot>,
) -> Vec<BrickKey> {
    let (v, clamp) = (vol.voxel(), vol.clamp_dist());
    let r = brush.radius.max(v * 1.5);
    let s = brush.strength.clamp(0.0, 1.0);
    let h = 0.12 * r * s;
    let n = dab.normal.try_normalize().unwrap_or(Vec3::Y);
    let footprint = if brush.kind == BrushKind::ClayStrips {
        1.42 * r
    } else {
        r
    };
    let reach = footprint + dab.delta.length() + 2.0 * h + 2.0 * v;
    let margin = BAND as i32 + 3;
    let lo = ((dab.center - Vec3::splat(reach)) / v).floor().as_ivec3();
    let hi = ((dab.center + Vec3::splat(reach)) / v).ceil().as_ivec3();
    let min = lo - margin;
    let size = hi - lo + 1 + 2 * margin;
    let old = vol.gather(min, size);
    let mut blk = old.clone();
    let mut keep = vec![true; old.data.len()];
    let t1 = (dab.tangent - n * dab.tangent.dot(n))
        .try_normalize()
        .unwrap_or_else(|| n.any_orthonormal_pair().0);
    // Only |v| enters the footprint, so the handedness flip of a mirror does not matter.
    let t2 = n.cross(t1);
    let sign = brush.sign();
    let fall = |t: f32| brush.falloff.weight(t);
    let tri = |q: Vec3| old.trilinear(q / v - min.as_vec3());
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let g = IVec3::new(x, y, z);
                let l = g - min;
                let i = old.index(l);
                let p = g.as_vec3() * v;
                let d = old.data[i];
                let rel = p - dab.center;
                let t = rel.length() / r;
                let pd = rel.dot(n);
                let depth = (1.0 - pd.abs() / r).max(0.0);
                let (u, w) = (rel.dot(t1) / r, rel.dot(t2) / r);
                let ts = (u.powi(4) + w.powi(4)).sqrt().sqrt();
                // Same test for a dab and its mirror image, so symmetric strokes stay exact.
                let influenced = match brush.kind {
                    BrushKind::ClayStrips => ts < 1.0 && depth > 0.0,
                    BrushKind::Flatten => t < 1.0 && depth > 0.0,
                    _ => t < 1.0,
                };
                if !influenced {
                    continue;
                }
                let new = match brush.kind {
                    BrushKind::Draw | BrushKind::Carve => tri(p - n * (h * fall(t) * sign)),
                    BrushKind::Inflate => d - sign * h * fall(t),
                    BrushKind::Grab => tri(p - dab.delta * fall(t)),
                    BrushKind::Smooth => {
                        let w = fall(t) * s;
                        let avg = [IVec3::X, IVec3::Y, IVec3::Z]
                            .iter()
                            .map(|e| old.at(l + *e) + old.at(l - *e))
                            .sum::<f32>()
                            / 6.0;
                        d + (avg - d) * w
                    }
                    BrushKind::Flatten => {
                        let target = if sign > 0.0 { pd } else { d + (d - pd) * 0.5 };
                        d + (target - d) * (0.5 * s * fall(t) * depth)
                    }
                    BrushKind::ClayStrips => {
                        let target = if sign > 0.0 {
                            d.min(pd - 2.0 * h)
                        } else {
                            d.max(pd + 2.0 * h)
                        };
                        d + (target - d) * (s.max(0.2) * fall(ts) * depth)
                    }
                    BrushKind::Crease => {
                        let lateral = rel - n * pd;
                        let q = p + lateral * (0.3 * s * fall(t));
                        tri(q) + sign * h * crate::brush::Falloff::Sharp.weight(t * 2.0)
                    }
                };
                let new = new.clamp(-clamp, clamp);
                keep[i] = false;
                blk.data[i] = new;
            }
        }
    }
    redistance(&mut blk, v, clamp, Some(&keep));
    vol.scatter(&blk, min + 1, size - 2, undo)
}
