//! Wind field and per-triangle aerodynamics (drag along the normal plus lift across the
//! relative flow), distributed equally to the three triangle vertices.

use glam::Vec3;

/// Uniform wind with deterministic turbulence (a fixed sum of travelling sine waves).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wind {
    /// Direction (normalised on use).
    pub direction: Vec3,
    /// Speed in m/s.
    pub strength: f32,
    /// Relative gust amplitude, 0 = steady.
    pub turbulence: f32,
}

impl Default for Wind {
    fn default() -> Self {
        Self {
            direction: Vec3::X,
            strength: 0.0,
            turbulence: 0.3,
        }
    }
}

const WAVES: [([f32; 3], f32, f32); 4] = [
    ([0.9, 0.3, 0.4], 1.7, 0.0),
    ([-0.5, 0.8, 1.1], 2.9, 1.3),
    ([1.6, -0.7, 0.2], 4.3, 2.1),
    ([0.2, 1.4, -1.3], 6.1, 4.0),
];

impl Wind {
    pub fn is_active(&self) -> bool {
        self.strength > 0.0
    }

    /// Wind velocity at `p` and time `t`.
    pub fn velocity(&self, p: Vec3, t: f32) -> Vec3 {
        let dir = self.direction.normalize_or(Vec3::X);
        if self.strength <= 0.0 {
            return Vec3::ZERO;
        }
        if self.turbulence <= 0.0 {
            return dir * self.strength;
        }
        let mut g = [0.0f32; 4];
        for (k, (kv, w, ph)) in WAVES.iter().enumerate() {
            g[k] = (Vec3::from(*kv).dot(p) * 2.0 + w * t + ph).sin();
        }
        let gust = 0.5 * (g[0] + g[1]) * 0.7 + 0.3 * g[2];
        let side = dir.cross(Vec3::Y).normalize_or(Vec3::Z);
        let up = side.cross(dir);
        let s = self.strength * self.turbulence;
        dir * (self.strength + s * gust) + side * (0.5 * s * g[3]) + up * (0.3 * s * g[1])
    }
}

/// Aerodynamic coefficients (already include air density / 2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aero {
    pub drag: f32,
    pub lift: f32,
}

impl Default for Aero {
    fn default() -> Self {
        Self {
            drag: 0.6,
            lift: 0.2,
        }
    }
}

/// Adds aerodynamic forces of every triangle to `force`.
pub fn add_aero_forces(
    x: &[Vec3],
    v: &[Vec3],
    tris: &[[u32; 3]],
    wind: &Wind,
    aero: Aero,
    t: f32,
    force: &mut [Vec3],
) {
    for tri in tris {
        let [a, b, c] = tri.map(|i| i as usize);
        if a >= x.len() || b >= x.len() || c >= x.len() || c >= force.len() {
            continue;
        }
        let cr = (x[b] - x[a]).cross(x[c] - x[a]);
        let len = cr.length();
        if len < 1e-12 {
            continue;
        }
        let area = 0.5 * len;
        let n = cr / len;
        let centre = (x[a] + x[b] + x[c]) / 3.0;
        let vel = (v[a] + v[b] + v[c]) / 3.0;
        let rel = vel - wind.velocity(centre, t);
        let speed = rel.length();
        if speed < 1e-6 {
            continue;
        }
        let vn = rel.dot(n);
        let drag = n * (-aero.drag * area * vn * speed);
        let vh = rel / speed;
        let cos = (vn / speed).abs();
        let sin = (1.0 - cos * cos).max(0.0).sqrt();
        let ns = if vn > 0.0 { -n } else { n };
        let lift_dir = ns.cross(vh).cross(vh).normalize_or_zero();
        let lift = lift_dir * (aero.lift * area * speed * speed * cos * sin);
        let f = (drag + lift) / 3.0;
        force[a] += f;
        force[b] += f;
        force[c] += f;
    }
}
