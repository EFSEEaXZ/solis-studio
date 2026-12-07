//! Island-based sleeping (union-find over contact manifolds).

use crate::body::Body;
use crate::contact::Manifold;
use crate::world::Settings;

/// Wakes sleeping dynamic bodies touched by an awake dynamic body.
pub(crate) fn wake_touched(bodies: &mut [Body], manifolds: &[Manifold]) {
    for m in manifolds {
        let (aw, bw) = match (bodies.get(m.a), bodies.get(m.b)) {
            (Some(a), Some(b)) => (a.is_awake(), b.is_awake()),
            _ => continue,
        };
        if aw && !bw {
            if let Some(b) = bodies.get_mut(m.b) {
                if b.sleeping {
                    b.wake();
                }
            }
        } else if bw && !aw {
            if let Some(a) = bodies.get_mut(m.a) {
                if a.sleeping {
                    a.wake();
                }
            }
        }
    }
}

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while let Some(&p) = parent.get(i) {
        if p == i {
            break;
        }
        let gp = parent.get(p).copied().unwrap_or(p);
        if let Some(x) = parent.get_mut(i) {
            *x = gp;
        }
        i = gp;
    }
    i
}

/// Updates per-body sleep timers and puts whole islands to sleep once every
/// member has been slow for `time_to_sleep`.
pub(crate) fn update(bodies: &mut [Body], manifolds: &[Manifold], dt: f32, s: &Settings) {
    if !s.sleep_enabled {
        return;
    }
    let lt2 = s.sleep_linear_threshold * s.sleep_linear_threshold;
    let at2 = s.sleep_angular_threshold * s.sleep_angular_threshold;
    for b in bodies.iter_mut().filter(|b| b.is_awake()) {
        if b.lin_vel.length_squared() < lt2 && b.ang_vel.length_squared() < at2 {
            b.sleep_timer += dt;
        } else {
            b.sleep_timer = 0.0;
        }
    }
    let mut parent: Vec<usize> = (0..bodies.len()).collect();
    for m in manifolds.iter().filter(|m| !m.points.is_empty()) {
        let dyn_a = bodies.get(m.a).is_some_and(|b| !b.is_static());
        let dyn_b = bodies.get(m.b).is_some_and(|b| !b.is_static());
        if dyn_a && dyn_b {
            let ra = find(&mut parent, m.a);
            let rb = find(&mut parent, m.b);
            let (lo, hi) = (ra.min(rb), ra.max(rb));
            if let Some(x) = parent.get_mut(hi) {
                *x = lo;
            }
        }
    }
    let mut min_timer = vec![f32::MAX; bodies.len()];
    for i in 0..bodies.len() {
        let root = find(&mut parent, i);
        let t = match bodies.get(i) {
            Some(b) if b.is_awake() => b.sleep_timer,
            _ => continue,
        };
        if let Some(x) = min_timer.get_mut(root) {
            *x = x.min(t);
        }
    }
    for i in 0..bodies.len() {
        let root = find(&mut parent, i);
        let island_min = min_timer.get(root).copied().unwrap_or(0.0);
        if let Some(b) = bodies.get_mut(i) {
            if b.is_awake() && island_min >= s.time_to_sleep {
                b.sleeping = true;
                b.lin_vel = glam::Vec3::ZERO;
                b.ang_vel = glam::Vec3::ZERO;
            }
        }
    }
}
