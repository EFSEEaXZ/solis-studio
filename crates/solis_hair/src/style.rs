//! Styling brushes on guide curves (groom local space). Roots never move; every op that
//! bends strands re-chains them to their previous segment lengths, then pushes them out of
//! the head proxy. X symmetry repeats the op mirrored at x = 0.

use glam::Vec3;

use crate::groom::{collide, falloff, restore_lengths, segment_lengths, Groom, Guide};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StyleKind {
    Comb,
    Cut,
    Puff,
    Smooth,
    Length,
}

impl StyleKind {
    pub const ALL: [Self; 5] = [
        Self::Comb,
        Self::Cut,
        Self::Puff,
        Self::Smooth,
        Self::Length,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Comb => "Comb",
            Self::Cut => "Cut",
            Self::Puff => "Puff",
            Self::Smooth => "Smooth",
            Self::Length => "Length",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|k| k.label().eq_ignore_ascii_case(s))
    }
}

/// One brush dab: sphere of influence, strength, comb drag (world delta in groom space).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrushOp {
    pub kind: StyleKind,
    pub center: Vec3,
    pub radius: f32,
    pub strength: f32,
    pub drag: Vec3,
    pub symmetry_x: bool,
}

fn mirror(v: Vec3) -> Vec3 {
    Vec3::new(-v.x, v.y, v.z)
}

/// Applies `op` (and its mirror); returns how many guides changed.
pub fn apply(groom: &mut Groom, op: &BrushOp) -> usize {
    let mut n = apply_one(groom, op);
    let m = BrushOp {
        center: mirror(op.center),
        drag: mirror(op.drag),
        ..*op
    };
    if op.symmetry_x && (m.center - op.center).length() > op.radius * 0.25 {
        n += apply_one(groom, &m);
    }
    n
}

/// A stroke through `pts`: one dab per segment (comb drags along it).
pub fn stroke(groom: &mut Groom, op: &BrushOp, pts: &[Vec3]) -> usize {
    if pts.len() == 1 {
        return apply(
            groom,
            &BrushOp {
                center: pts[0],
                ..*op
            },
        );
    }
    pts.windows(2)
        .map(|w| {
            let d = BrushOp {
                center: w[0],
                drag: w[1] - w[0],
                ..*op
            };
            apply(groom, &d)
        })
        .sum()
}

fn apply_one(groom: &mut Groom, op: &BrushOp) -> usize {
    let r = op.radius.max(1e-6);
    let margin = groom.params.root_radius * 2.0;
    let collider = groom.collider;
    let mut changed = 0;
    for g in &mut groom.guides {
        let w: Vec<f32> = g
            .points
            .iter()
            .map(|p| falloff((*p - op.center).length() / r))
            .collect();
        if w.iter().all(|x| *x <= 0.0) {
            continue;
        }
        let len = segment_lengths(&g.points);
        let done = match op.kind {
            StyleKind::Comb => comb(g, &w, op, &len),
            StyleKind::Cut => cut_sphere(g, op.center, r),
            StyleKind::Puff => puff(g, &w, op.strength, &len),
            StyleKind::Smooth => smooth(g, &w, op.strength, &len),
            StyleKind::Length => scale_where(g, &w, op.strength, &len),
        };
        if done {
            if op.kind != StyleKind::Cut {
                let len = segment_lengths(&g.points);
                collide(&mut g.points, &len, collider, margin);
            }
            changed += 1;
        }
    }
    changed
}

fn comb(g: &mut Guide, w: &[f32], op: &BrushOp, len: &[f32]) -> bool {
    let n = g.points.len();
    for i in 1..n {
        let t = i as f32 / (n - 1) as f32;
        g.points[i] += op.drag * (w[i] * op.strength * t.sqrt());
    }
    restore_lengths(&mut g.points, len);
    true
}

/// Removes everything from the first point inside the sphere on (keeps 2 points).
fn cut_sphere(g: &mut Guide, c: Vec3, r: f32) -> bool {
    let Some(i) = g.points.iter().skip(1).position(|p| (*p - c).length() < r) else {
        return false;
    };
    let i = i + 1;
    if i == 1 {
        let (a, b) = (g.points[0], g.points[1]);
        g.points.truncate(2);
        g.points[1] = a + (b - a) * 0.3;
    } else {
        g.points.truncate(i);
    }
    true
}

/// Lifts the strand near the root toward the root normal.
fn puff(g: &mut Guide, w: &[f32], strength: f32, len: &[f32]) -> bool {
    let n = g.points.len();
    let nrm = g.root.normal;
    let mut dirs: Vec<Vec3> = g
        .points
        .windows(2)
        .map(|s| (s[1] - s[0]).try_normalize().unwrap_or(nrm))
        .collect();
    let wr = w.iter().copied().fold(0.0f32, f32::max);
    for (i, d) in dirs.iter_mut().enumerate() {
        let t = i as f32 / (n - 1).max(1) as f32;
        let k = (strength * wr * (1.0 - t) * (1.0 - t)).clamp(0.0, 1.0);
        *d = d.lerp(nrm, k).try_normalize().unwrap_or(nrm);
    }
    for i in 1..n {
        g.points[i] = g.points[i - 1] + dirs[i - 1] * len[i - 1];
    }
    true
}

fn smooth(g: &mut Guide, w: &[f32], strength: f32, len: &[f32]) -> bool {
    let n = g.points.len();
    if n < 3 {
        return false;
    }
    let old = g.points.clone();
    for i in 1..n - 1 {
        let mid = (old[i - 1] + old[i + 1]) * 0.5;
        g.points[i] = old[i].lerp(mid, (w[i] * strength).clamp(0.0, 1.0));
    }
    restore_lengths(&mut g.points, len);
    true
}

fn scale_where(g: &mut Guide, w: &[f32], strength: f32, len: &[f32]) -> bool {
    let wr = w.iter().copied().fold(0.0f32, f32::max);
    let f = (1.0 + 0.25 * strength * wr).max(0.05);
    let scaled: Vec<f32> = len.iter().map(|l| l * f).collect();
    restore_lengths(&mut g.points, &scaled);
    true
}

/// Trims every guide at the plane through `point` with normal `n` (the +n side is cut).
pub fn cut_plane(groom: &mut Groom, point: Vec3, n: Vec3) -> usize {
    let mut changed = 0;
    for g in &mut groom.guides {
        let side = |p: Vec3| (p - point).dot(n);
        let Some(i) = (1..g.points.len()).find(|&i| side(g.points[i]) > 0.0) else {
            continue;
        };
        let (a, b) = (g.points[i - 1], g.points[i]);
        let (sa, sb) = (side(a), side(b));
        let cut = if sa < 0.0 {
            a + (b - a) * (sa / (sa - sb))
        } else {
            a
        };
        g.points.truncate(i);
        if cut.distance(a) > 1e-7 || g.points.len() < 2 {
            g.points.push(cut);
        }
        if g.points.len() < 2 {
            let r = g.points[0];
            g.points.push(r + g.root.normal * 1e-4);
        }
        changed += 1;
    }
    changed
}

/// Scales every segment length by `factor`.
pub fn scale_length(groom: &mut Groom, factor: f32) {
    let f = factor.max(0.01);
    for g in &mut groom.guides {
        let len: Vec<f32> = segment_lengths(&g.points).iter().map(|l| l * f).collect();
        restore_lengths(&mut g.points, &len);
    }
}
