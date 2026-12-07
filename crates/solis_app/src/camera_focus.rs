//! F key: smooth camera focus on the selection. The orbit target and distance ease (smoothstep)
//! over [`FOCUS_SECS`] to frame the selected node's world AABB; every animated frame resets
//! progressive accumulation through `camera_changed`.

use std::time::Instant;

use solis_core::glam::Vec3;

use super::State;

pub const FOCUS_SECS: f32 = 0.3;
/// Extra room around the bounding sphere.
const MARGIN: f32 = 1.15;

/// Orbit target and distance that fit the AABB `min..max` in a `vfov_deg` / `aspect` view.
pub fn frame_aabb(min: Vec3, max: Vec3, vfov_deg: f32, aspect: f32) -> (Vec3, f32) {
    let target = (min + max) * 0.5;
    let radius = ((max - min).length() * 0.5).max(0.01);
    let half_v = (vfov_deg.to_radians() * 0.5).clamp(0.01, 1.5);
    let half_h = (half_v.tan() * aspect.max(0.01)).atan();
    let half = half_v.min(half_h);
    let distance = (radius * MARGIN / half.sin()).clamp(0.05, 1000.0);
    (target, distance)
}

/// Ease in-out on `0..=1`.
pub fn ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Debug, Clone, Copy)]
pub struct Focus {
    from: (Vec3, f32),
    to: (Vec3, f32),
    start: Instant,
}

impl Focus {
    /// Target and distance at `elapsed` seconds, plus whether the animation finished.
    pub fn at(&self, elapsed: f32) -> (Vec3, f32, bool) {
        let k = ease(elapsed / FOCUS_SECS);
        let target = self.from.0.lerp(self.to.0, k);
        let distance = self.from.1 + (self.to.1 - self.from.1) * k;
        (target, distance, elapsed >= FOCUS_SECS)
    }
}

impl State {
    /// Starts the F focus animation; false when nothing visible is selected.
    pub(super) fn focus_selected(&mut self) -> bool {
        let ed = &self.editor;
        let Some(corners) = ed
            .selected
            .filter(|_| ed.selected_transform().is_some())
            .and_then(|s| ed.graph.box_corners(s))
        else {
            return false;
        };
        let min = corners.iter().fold(Vec3::splat(f32::MAX), |a, &c| a.min(c));
        let max = corners.iter().fold(Vec3::splat(f32::MIN), |a, &c| a.max(c));
        let (w, h) = self.tracer.size();
        let aspect = w as f32 / h.max(1) as f32;
        let to = frame_aabb(min, max, self.orbit.vfov_deg, aspect);
        self.focus = Some(Focus {
            from: (self.orbit.target, self.orbit.distance),
            to,
            start: Instant::now(),
        });
        true
    }

    /// Advances the focus animation (call once per frame).
    pub(super) fn step_focus(&mut self) {
        let Some(f) = self.focus else {
            return;
        };
        let (target, distance, done) = f.at(f.start.elapsed().as_secs_f32());
        self.orbit.target = target;
        self.orbit.distance = distance;
        self.camera_changed();
        if done {
            self.focus = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_aabb_centres_and_fits() {
        let (t, d) = frame_aabb(
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(3.0, 2.0, 2.0),
            40.0,
            1.0,
        );
        assert!((t - Vec3::new(2.0, 1.0, 1.0)).length() < 1e-6);
        let r = 3.0_f32.sqrt();
        let want = r * MARGIN / 20.0_f32.to_radians().sin();
        assert!((d - want).abs() < 1e-4, "{d} vs {want}");
    }

    #[test]
    fn frame_aabb_uses_narrow_horizontal_fov() {
        let (_, wide) = frame_aabb(Vec3::ZERO, Vec3::ONE, 40.0, 2.0);
        let (_, tall) = frame_aabb(Vec3::ZERO, Vec3::ONE, 40.0, 0.5);
        assert!(tall > wide);
        let (_, tiny) = frame_aabb(Vec3::ZERO, Vec3::ZERO, 40.0, 1.0);
        assert!(tiny >= 0.05);
    }

    #[test]
    fn focus_eases_from_start_to_end() {
        let f = Focus {
            from: (Vec3::ZERO, 10.0),
            to: (Vec3::ONE, 2.0),
            start: Instant::now(),
        };
        let (t0, d0, done0) = f.at(0.0);
        assert!(t0.length() < 1e-6 && (d0 - 10.0).abs() < 1e-6 && !done0);
        let (tm, dm, _) = f.at(FOCUS_SECS * 0.5);
        assert!((tm - Vec3::splat(0.5)).length() < 1e-5 && (dm - 6.0).abs() < 1e-4);
        let (t1, d1, done1) = f.at(FOCUS_SECS * 2.0);
        assert!((t1 - Vec3::ONE).length() < 1e-6 && (d1 - 2.0).abs() < 1e-6 && done1);
        assert!(ease(0.25) < 0.25 && ease(0.75) > 0.75);
    }
}
