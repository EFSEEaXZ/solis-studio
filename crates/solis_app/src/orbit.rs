//! Orbit camera around a target (yaw around +Y, pitch clamped).

use solis_core::glam::Vec3;
use solis_core::scene::Camera;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Orbit {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub vfov_deg: f32,
}

const PITCH_LIMIT: f32 = 1.5;
const ROTATE_SPEED: f32 = 0.005;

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
