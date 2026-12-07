//! Stylised presets for character work. Lengths scale with the head radius (sphere fitted
//! to the roots); the styling assumes the usual character frame: +Y up, face toward +Z.

use glam::Vec3;

use crate::generate::{fit_collider, scatter};
use crate::groom::{collide, segment_lengths, GenParams, Groom, Mask};
use crate::rng::Pcg;
use crate::style::{apply, BrushOp, StyleKind};
use crate::surface::Surface;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    Custom,
    Bangs,
    Ponytail,
    ShortSpiky,
    LongStraight,
}

impl Preset {
    pub const ALL: [Self; 5] = [
        Self::Custom,
        Self::Bangs,
        Self::Ponytail,
        Self::ShortSpiky,
        Self::LongStraight,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Custom => "Custom",
            Self::Bangs => "Bangs",
            Self::Ponytail => "Ponytail",
            Self::ShortSpiky => "Short spiky (anime)",
            Self::LongStraight => "Long straight",
        }
    }

    /// Stable id for files and MCP (`custom`, `bangs`, `ponytail`, `short_spiky`, `long_straight`).
    pub fn id(self) -> &'static str {
        match self {
            Self::Custom => "custom",
            Self::Bangs => "bangs",
            Self::Ponytail => "ponytail",
            Self::ShortSpiky => "short_spiky",
            Self::LongStraight => "long_straight",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        let s = s.to_ascii_lowercase().replace([' ', '-'], "_");
        Self::ALL
            .into_iter()
            .find(|p| p.id() == s || p.label().to_ascii_lowercase() == s)
    }

    /// Generator parameters of the preset for a head of radius `head` (keeps count, seed,
    /// mask and radii of `base`).
    pub fn params(self, base: &GenParams, head: f32) -> GenParams {
        let r = head.max(1e-4);
        let p = GenParams {
            preset: self,
            ..*base
        };
        match self {
            Self::Custom => p,
            Self::LongStraight => GenParams {
                length: 2.6 * r,
                segments: 14,
                droop: 1.0,
                curl: 0.0,
                frizz: 0.002 * r,
                clump: 0.2,
                clump_shape: 1.0,
                children: base.children.max(8),
                ..p
            },
            Self::ShortSpiky => GenParams {
                length: 0.75 * r,
                segments: 6,
                droop: 0.15,
                curl: 0.0,
                frizz: 0.0,
                clump: 0.92,
                clump_shape: 0.7,
                tip_radius: base.root_radius * 0.2,
                ..p
            },
            Self::Bangs => GenParams {
                length: 1.25 * r,
                segments: 10,
                droop: 0.8,
                curl: 0.0,
                frizz: 0.001 * r,
                clump: 0.6,
                clump_shape: 0.9,
                ..p
            },
            Self::Ponytail => GenParams {
                length: 2.2 * r,
                segments: 16,
                droop: 0.0,
                curl: 0.0,
                frizz: 0.0,
                clump: 0.35,
                clump_shape: 1.0,
                ..p
            },
        }
    }
}

/// Head radius estimate: sphere fitted to 256 roots of the mask.
pub fn head_radius(surf: &Surface, mask: &Mask, seed: u32) -> f32 {
    let roots = scatter(surf, mask, 256, seed);
    fit_collider(&roots, mask.center).1
}

/// Preset styling applied after growth (called by `generate`).
pub fn style(groom: &mut Groom) {
    match groom.params.preset {
        Preset::Bangs => bangs(groom),
        Preset::Ponytail => ponytail(groom),
        _ => {}
    }
}

/// Front strands combed forward and down over the forehead, trimmed above the eyes; side
/// locks (|x| > 0.5 R) stay long.
fn bangs(groom: &mut Groom) {
    let (c, r) = groom.collider;
    if r <= 0.0 {
        return;
    }
    let op = BrushOp {
        kind: StyleKind::Comb,
        center: c + Vec3::new(0.0, 0.75 * r, 0.75 * r),
        radius: 1.1 * r,
        strength: 1.0,
        drag: Vec3::new(0.0, -0.2 * r, 0.5 * r),
        symmetry_x: false,
    };
    for _ in 0..4 {
        apply(groom, &op);
    }
    let brow = c.y + 0.12 * r;
    for g in &mut groom.guides {
        let rel = g.root.pos - c;
        if rel.z < 0.15 * r || rel.x.abs() > 0.5 * r {
            continue;
        }
        if let Some(i) = (2..g.points.len()).find(|&i| g.points[i].y < brow) {
            g.points.truncate(i);
        }
    }
}

/// Strands gathered over the scalp to a tie at the back of the head, then a hanging tail.
fn ponytail(groom: &mut Groom) {
    let (c, r) = groom.collider;
    if r <= 0.0 {
        return;
    }
    let p = groom.params;
    let tie = c + Vec3::new(0.0, 0.3 * r, -1.08 * r);
    let mut rng = Pcg::new(u64::from(p.seed), 11);
    let segs = p.segments.max(4) as usize;
    let head_n = segs * 2 / 5;
    for g in &mut groom.guides {
        let root = g.points[0];
        let mid = (root + tie) * 0.5;
        let ctrl = c + (mid - c).try_normalize().unwrap_or(Vec3::Y) * (1.25 * r);
        let mut pts = Vec::with_capacity(segs + 1);
        for i in 0..=head_n {
            let t = i as f32 / head_n as f32;
            let a = root.lerp(ctrl, t);
            let b = ctrl.lerp(tie, t);
            pts.push(a.lerp(b, t));
        }
        let spread = Vec3::new(rng.signed(), 0.0, rng.signed() * 0.6) * (0.22 * r);
        let tail = p.length * (0.85 + 0.15 * rng.f32());
        let n_tail = segs - head_n;
        for i in 1..=n_tail {
            let t = i as f32 / n_tail as f32;
            let down = Vec3::new(0.0, -1.0, -0.45 * (1.0 - t)) * (tail * t);
            pts.push(tie + down + spread * t.sqrt());
        }
        let len = segment_lengths(&pts);
        collide(&mut pts, &len, groom.collider, p.root_radius * 2.0);
        g.points = pts;
    }
}
