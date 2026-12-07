//! Persistent contact manifolds with warm-start impulse transfer.

use glam::Vec3;

use crate::body::Body;
use crate::narrow::{self, RawContact};

/// One contact point. Impulses are accumulated across solver iterations and
/// carried to the next step when the feature id (or position) matches.
#[derive(Clone, Copy, Debug, Default)]
pub struct ContactPoint {
    pub point: Vec3,
    /// From body A to body B.
    pub normal: Vec3,
    pub depth: f32,
    pub id: u32,
    pub normal_impulse: f32,
    pub tangent_impulse: [f32; 2],
    pub(crate) r_a: Vec3,
    pub(crate) r_b: Vec3,
    pub(crate) normal_mass: f32,
    pub(crate) tangent_mass: [f32; 2],
    pub(crate) tangents: [Vec3; 2],
    pub(crate) bias: f32,
}

/// Contacts between bodies `a < b`.
#[derive(Clone, Debug)]
pub struct Manifold {
    pub a: usize,
    pub b: usize,
    pub friction: f32,
    pub restitution: f32,
    pub points: Vec<ContactPoint>,
}

/// Squared distance under which an unmatched contact inherits impulses.
const MATCH_DIST2: f32 = 1e-4;

fn inherit(prev: Option<&Manifold>, c: &RawContact, cp: &mut ContactPoint) {
    let Some(pm) = prev else {
        return;
    };
    let found = pm.points.iter().find(|o| o.id == c.id).or_else(|| {
        pm.points
            .iter()
            .find(|o| o.point.distance_squared(c.point) < MATCH_DIST2)
    });
    if let Some(o) = found {
        cp.normal_impulse = o.normal_impulse;
        cp.tangent_impulse = o.tangent_impulse;
    }
}

/// Runs the narrowphase for sorted `pairs`, carrying impulses from `old`
/// (also sorted by pair) when `warm` is set.
pub(crate) fn update_manifolds(
    bodies: &[Body],
    pairs: &[(usize, usize)],
    old: &[Manifold],
    warm: bool,
) -> Vec<Manifold> {
    let mut raw = Vec::new();
    let mut out = Vec::with_capacity(pairs.len());
    for &(a, b) in pairs {
        let (Some(ba), Some(bb)) = (bodies.get(a), bodies.get(b)) else {
            continue;
        };
        narrow::collide(ba, bb, &mut raw);
        if raw.is_empty() {
            continue;
        }
        let prev = if warm {
            old.binary_search_by(|m| (m.a, m.b).cmp(&(a, b)))
                .ok()
                .and_then(|k| old.get(k))
        } else {
            None
        };
        let points = raw
            .iter()
            .map(|c| {
                let mut cp = ContactPoint {
                    point: c.point,
                    normal: c.normal,
                    depth: c.depth,
                    id: c.id,
                    ..Default::default()
                };
                inherit(prev, c, &mut cp);
                cp
            })
            .collect();
        out.push(Manifold {
            a,
            b,
            friction: (ba.friction * bb.friction).sqrt(),
            restitution: ba.restitution.max(bb.restitution),
            points,
        });
    }
    out
}
