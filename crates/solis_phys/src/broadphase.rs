//! Sweep-and-prune broadphase on the x axis (sorted, deterministic).

use crate::body::Body;

fn active(a: &Body, b: &Body) -> bool {
    a.is_awake() || b.is_awake()
}

/// Candidate pairs `(i, j)` with `i < j`, sorted ascending.
pub(crate) fn pairs(bodies: &[Body], margin: f32) -> Vec<(usize, usize)> {
    let mut boxes = Vec::with_capacity(bodies.len());
    let mut planes = Vec::new();
    for (i, b) in bodies.iter().enumerate() {
        match b.collider.aabb(b.pos, b.rot) {
            Some((lo, hi)) => boxes.push((i, lo - margin, hi + margin)),
            None => planes.push(i),
        }
    }
    boxes.sort_by(|a, b| a.1.x.total_cmp(&b.1.x).then(a.0.cmp(&b.0)));
    let mut out = Vec::new();
    for (k, (i, lo, hi)) in boxes.iter().enumerate() {
        for (j, lo2, hi2) in boxes.iter().skip(k + 1) {
            if lo2.x > hi.x {
                break;
            }
            let overlap = lo.y <= hi2.y && lo2.y <= hi.y && lo.z <= hi2.z && lo2.z <= hi.z;
            let (Some(a), Some(b)) = (bodies.get(*i), bodies.get(*j)) else {
                continue;
            };
            if overlap && active(a, b) {
                out.push(((*i).min(*j), (*i).max(*j)));
            }
        }
    }
    for &p in &planes {
        for (i, _, _) in &boxes {
            if let (Some(a), Some(b)) = (bodies.get(p), bodies.get(*i)) {
                if active(a, b) {
                    out.push((p.min(*i), p.max(*i)));
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}
