//! Orbit camera around a target (yaw around +Y, pitch clamped).

use std::f32::consts::{FRAC_PI_2, PI};

use solis_core::glam::Vec3;
use solis_core::scene::Camera;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisView {
    Front,
    Back,
    Right,
    Left,
    Top,
    Bottom,
}

impl AxisView {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "front" | "f" => Some(Self::Front),
            "back" | "rear" => Some(Self::Back),
            "right" | "r" => Some(Self::Right),
            "left" | "l" => Some(Self::Left),
            "top" | "t" => Some(Self::Top),
            "bottom" | "bot" => Some(Self::Bottom),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Orbit {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub vfov_deg: f32,
    pub ortho: bool,
}

const PITCH_LIMIT: f32 = 1.54;
const ROTATE_SPEED: f32 = 0.005;

/// Standard 35mm full-frame (24mm sensor height) focal length presets.
pub const LENS_PRESETS_MM: [f32; 5] = [24.0, 35.0, 50.0, 85.0, 135.0];

/// Converts a 35mm full-frame focal length (mm) to vertical field of view (degrees).
pub fn focal_mm_to_vfov(mm: f32) -> f32 {
    (2.0 * (12.0 / mm.clamp(8.0, 400.0)).atan())
        .to_degrees()
        .clamp(3.0, 130.0)
}

/// Converts vertical field of view (degrees) to 35mm full-frame focal length (mm).
pub fn vfov_to_focal_mm(vfov_deg: f32) -> f32 {
    let t = (vfov_deg.clamp(3.0, 130.0).to_radians() * 0.5).tan();
    (12.0 / t.max(1e-4)).clamp(8.0, 400.0)
}

impl Orbit {
    pub fn from_camera(cam: &Camera) -> Self {
        let d = cam.position - cam.target;
        let distance = d.length().max(1e-3);
        Self {
            target: cam.target,
            yaw: d.x.atan2(d.z),
            pitch: (d.y / distance).clamp(-1.0, 1.0).asin(),
            distance,
            vfov_deg: cam.vfov_deg,
            ortho: false,
        }
    }

    /// World-space half-height in orthographic mode (matches perspective size at `target`).
    pub fn ortho_half_height(&self) -> f32 {
        if self.ortho {
            (self.distance * (self.vfov_deg.to_radians() * 0.5).tan()).max(1e-3)
        } else {
            0.0
        }
    }

    pub fn set_axis_view(&mut self, view: AxisView) {
        match view {
            AxisView::Front => {
                self.yaw = 0.0;
                self.pitch = 0.0;
            }
            AxisView::Back => {
                self.yaw = PI;
                self.pitch = 0.0;
            }
            AxisView::Right => {
                self.yaw = FRAC_PI_2;
                self.pitch = 0.0;
            }
            AxisView::Left => {
                self.yaw = -FRAC_PI_2;
                self.pitch = 0.0;
            }
            AxisView::Top => {
                self.yaw = 0.0;
                self.pitch = PITCH_LIMIT;
            }
            AxisView::Bottom => {
                self.yaw = 0.0;
                self.pitch = -PITCH_LIMIT;
            }
        }
    }

    pub fn camera(&self) -> Camera {
        let cp = self.pitch.cos();
        let offset = Vec3::new(self.yaw.sin() * cp, self.pitch.sin(), self.yaw.cos() * cp);
        Camera {
            position: self.target + offset * self.distance,
            target: self.target,
            up: Vec3::Y,
            vfov_deg: self.vfov_deg,
        }
    }

    pub fn rotate(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * ROTATE_SPEED;
        self.pitch = (self.pitch + dy * ROTATE_SPEED).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }

    pub fn zoom(&mut self, lines: f32) {
        self.distance = (self.distance * 0.9f32.powf(lines)).clamp(0.05, 1000.0);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let (right, up, _) = self.camera().basis();
        let s = self.distance * 0.0015;
        self.target += (up * dy - right * dx) * s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_camera() {
        let cam = Camera {
            position: Vec3::new(1.0, 2.0, 3.0),
            target: Vec3::new(0.0, 1.0, 0.0),
            up: Vec3::Y,
            vfov_deg: 40.0,
        };
        let back = Orbit::from_camera(&cam).camera();
        assert!((back.position - cam.position).length() < 1e-5);
    }

    #[test]
    fn pitch_is_clamped() {
        let mut o = Orbit::from_camera(&Camera {
            position: Vec3::Z,
            target: Vec3::ZERO,
            up: Vec3::Y,
            vfov_deg: 40.0,
        });
        o.rotate(0.0, 1e6);
        assert!(o.pitch <= PITCH_LIMIT);
    }
}
