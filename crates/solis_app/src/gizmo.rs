//! Blender-style transform gizmo over the viewport: Move / Rotate / Scale handles per axis.
//! All math is in physical viewport pixels (same space as the tracer's image and winit's
//! cursor); drawing converts to egui points. Move and Rotate use world axes, Scale uses the
//! object's own axes.

use egui::{Color32, Painter, Pos2, Shape, Stroke};
use solis_core::glam::{Quat, Vec2, Vec3};
use solis_core::graph::Transform;
use solis_core::pick::{camera_ray, camera_ray_ortho, project, project_ortho};
use solis_core::scene::Camera;

/// On-screen handle length in pixels.
pub const HANDLE_PX: f32 = 96.0;
const HIT_PX: f32 = 8.0;
const RING_SEGMENTS: usize = 48;
const AXES: [Vec3; 3] = [Vec3::X, Vec3::Y, Vec3::Z];
/// Muted X / Y / Z colours (Blender convention: red, green, blue).
const AXIS_COLORS: [Color32; 3] = [
    Color32::from_rgb(190, 74, 74),
    Color32::from_rgb(112, 164, 70),
    Color32::from_rgb(72, 118, 196),
];
const HOT: Color32 = Color32::from_rgb(236, 236, 236);
/// Selection outline colour (muted Blender orange).
pub const SELECT: Color32 = Color32::from_rgb(226, 146, 58);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    #[default]
    Move,
    Rotate,
    Scale,
}

impl Mode {
    pub const ALL: [Mode; 3] = [Mode::Move, Mode::Rotate, Mode::Scale];

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "move" | "g" => Some(Self::Move),
            "rotate" | "r" => Some(Self::Rotate),
            "scale" | "s" => Some(Self::Scale),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Move => "Move G",
            Self::Rotate => "Rotate R",
            Self::Scale => "Scale S",
        }
    }
}

/// Camera plus viewport size in physical pixels (`ortho_half_h > 0` enables orthographic mode).
#[derive(Debug, Clone, Copy)]
pub struct View {
    pub cam: Camera,
    pub width: f32,
    pub height: f32,
    pub ortho_half_h: f32,
}

impl View {
    pub fn ray(&self, px: f32, py: f32) -> (Vec3, Vec3) {
        if self.ortho_half_h > 0.0 {
            camera_ray_ortho(
                &self.cam,
                self.width,
                self.height,
                self.ortho_half_h,
                px,
                py,
            )
        } else {
            camera_ray(&self.cam, self.width, self.height, px, py)
        }
    }

    pub fn project(&self, p: Vec3) -> Option<Vec2> {
        if self.ortho_half_h > 0.0 {
            project_ortho(&self.cam, self.width, self.height, self.ortho_half_h, p)
        } else {
            project(&self.cam, self.width, self.height, p)
        }
    }

    /// World length that spans `HANDLE_PX` pixels at the depth of `centre`.
    pub fn handle_len(&self, centre: Vec3) -> f32 {
        if self.ortho_half_h > 0.0 {
            return 2.0 * self.ortho_half_h * HANDLE_PX / self.height.max(1.0);
        }
        let (_, _, f) = self.cam.basis();
        let z = (centre - self.cam.position).dot(f).max(1e-3);
        let tan = (self.cam.vfov_deg.to_radians() * 0.5).tan();
        2.0 * z * tan * HANDLE_PX / self.height.max(1.0)
    }
}

/// Handle directions in world space.
pub fn axes(mode: Mode, t: &Transform) -> [Vec3; 3] {
    match mode {
        Mode::Scale => AXES.map(|a| t.rotation() * a),
        Mode::Move | Mode::Rotate => AXES,
    }
}

/// Screen-space polyline of one handle (empty when it is behind the camera).
pub fn handle_polyline(view: &View, mode: Mode, t: &Transform, axis: usize) -> Vec<Vec2> {
    let c = t.position;
    let l = view.handle_len(c);
    let a = axes(mode, t)[axis % 3];
    let pts: Vec<Vec3> = match mode {
        Mode::Move | Mode::Scale => vec![c, c + a * l],
        Mode::Rotate => {
            let b1 = a.any_orthonormal_vector();
            let b2 = a.cross(b1);
            (0..=RING_SEGMENTS)
                .map(|k| {
                    let u = k as f32 / RING_SEGMENTS as f32 * std::f32::consts::TAU;
                    c + (b1 * u.cos() + b2 * u.sin()) * l
                })
                .collect()
        }
    };
    pts.iter()
        .map(|&p| view.project(p))
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

fn seg_dist(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
    (a + ab * t - p).length()
}

fn poly_dist(p: Vec2, pts: &[Vec2]) -> f32 {
    pts.windows(2)
        .map(|w| seg_dist(p, w[0], w[1]))
        .fold(f32::INFINITY, f32::min)
}

/// Axis whose handle is under `cursor`.
pub fn hit(view: &View, mode: Mode, t: &Transform, cursor: Vec2) -> Option<usize> {
    (0..3)
        .filter_map(|i| {
            let pts = handle_polyline(view, mode, t, i);
            let long = pts.len() > 2
                || pts
                    .first()
                    .zip(pts.last())
                    .is_some_and(|(a, b)| a.distance(*b) > 6.0);
            let d = poly_dist(cursor, &pts);
            (long && d < HIT_PX).then_some((i, d))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

/// An active handle drag.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Drag {
    pub mode: Mode,
    pub axis: usize,
    pub start: Transform,
    pub start_cursor: Vec2,
}

fn wrap_angle(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    (a + PI).rem_euclid(TAU) - PI
}

/// Transform after dragging from `d.start_cursor` to `cursor` (the start one if degenerate).
pub fn apply(view: &View, d: &Drag, cursor: Vec2) -> Transform {
    let s = d.start;
    let c = s.position;
    let l = view.handle_len(c);
    let axis = axes(d.mode, &s)[d.axis % 3];
    let Some(cp) = view.project(c) else {
        return s;
    };
    let mut out = s;
    match d.mode {
        Mode::Move | Mode::Scale => {
            let Some(tip) = view.project(c + axis * l) else {
                return s;
            };
            let a_s = tip - cp;
            if a_s.length_squared() < 1.0 {
                return s;
            }
            let k = (cursor - d.start_cursor).dot(a_s) / a_s.length_squared();
            if d.mode == Mode::Move {
                out.position = c + axis * (l * k);
            } else {
                let i = d.axis % 3;
                out.scale[i] = s.scale[i] * (1.0 + k).max(0.01);
            }
        }
        Mode::Rotate => {
            let (v0, v1) = (d.start_cursor - cp, cursor - cp);
            if v0.length() < 2.0 || v1.length() < 2.0 {
                return s;
            }
            let da = wrap_angle(v1.y.atan2(v1.x) - v0.y.atan2(v0.x));
            // Screen y points down: a visually counter-clockwise drag has da < 0. That is a
            // positive rotation when the axis points at the viewer.
            let toward = axis.dot(view.cam.basis().2) < 0.0;
            let angle = if toward { -da } else { da };
            out.set_rotation(Quat::from_axis_angle(axis, angle) * s.rotation());
        }
    }
    out
}

fn pos(p: Vec2, ppp: f32) -> Pos2 {
    Pos2::new(p.x / ppp, p.y / ppp)
}

/// Draws the gizmo; `hot` is the hovered or dragged axis.
pub fn draw(
    painter: &Painter,
    view: &View,
    mode: Mode,
    t: &Transform,
    hot: Option<usize>,
    ppp: f32,
) {
    for (i, &base) in AXIS_COLORS.iter().enumerate() {
        let pts = handle_polyline(view, mode, t, i);
        if pts.len() < 2 {
            continue;
        }
        let color = if hot == Some(i) { HOT } else { base };
        let stroke = Stroke::new(if hot == Some(i) { 2.5_f32 } else { 1.8 }, color);
        let line: Vec<Pos2> = pts.iter().map(|&p| pos(p, ppp)).collect();
        painter.add(Shape::line(line, stroke));
        let (Some(&a), Some(&b)) = (pts.first(), pts.last()) else {
            continue;
        };
        let dir = (b - a).normalize_or_zero();
        match mode {
            Mode::Move => {
                let side = Vec2::new(-dir.y, dir.x) * 5.0;
                let tri = [b + dir * 12.0, b + side, b - side].map(|p| pos(p, ppp));
                painter.add(Shape::convex_polygon(tri.to_vec(), color, Stroke::NONE));
            }
            Mode::Scale => {
                let r = egui::Rect::from_center_size(pos(b, ppp), egui::vec2(8.0, 8.0) / ppp);
                painter.rect_filled(r, 0.0, color);
            }
            Mode::Rotate => {}
        }
    }
    if let Some(c) = view.project(t.position) {
        painter.circle_filled(pos(c, ppp), 3.0, Color32::from_gray(230));
    }
}

/// Oriented bounding box outline of the selection.
pub fn draw_box(painter: &Painter, view: &View, corners: &[Vec3; 8], ppp: f32) {
    draw_box_colored(painter, view, corners, ppp, SELECT, 1.5_f32);
}

pub fn draw_box_colored(
    painter: &Painter,
    view: &View,
    corners: &[Vec3; 8],
    ppp: f32,
    color: Color32,
    width: f32,
) {
    let stroke = Stroke::new(width, color);
    for i in 0..8usize {
        for bit in [1usize, 2, 4] {
            if i & bit != 0 {
                continue;
            }
            if let (Some(a), Some(b)) = (view.project(corners[i]), view.project(corners[i | bit])) {
                painter.line_segment([pos(a, ppp), pos(b, ppp)], stroke);
            }
        }
    }
}

#[cfg(test)]
#[path = "gizmo_tests.rs"]
mod tests;
