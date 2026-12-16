//! Built-in studio lighting presets: HDRI strength / rotation and background colour plus
//! two-sided emissive area-light quads. The quads are ordinary named graph nodes
//! (`StudioLight.*`), so they save in .solis files and undo like any edit; applying a preset
//! replaces the lights of the previous one. Lights are placed around the bounds of the other
//! visible objects, relative to the camera, so a preset fits any scene scale.

use serde::{Deserialize, Serialize};
use solis_core::glam::{Quat, Vec2, Vec3};
use solis_core::graph::{Node, Transform};
use solis_core::pick::PickIndex;
use solis_core::scene::{Material, Mesh};
use solis_gpu::{AnalyticLight, AnalyticLightKind, PostProcess, SkyConfig, MAX_ANALYTIC_LIGHTS};

use super::Editor;
use crate::gizmo::View;

/// Scene-level Render, Light, Camera & Post 2.0 state (synced to GPU, saved in `.solis` v6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Render2State {
    pub sky: SkyConfig,
    pub analytic_lights: Vec<AnalyticLight>,
    pub dof_enabled: bool,
    pub dof_fstop: f32,
    pub dof_focus_dist: f32,
    pub firefly_clamp: f32,
    pub post: PostProcess,
    #[serde(skip)]
    pub selected_light: Option<usize>,
    #[serde(skip)]
    pub pick_focus_mode: bool,
    #[serde(skip)]
    pub show_light_gizmos: bool,
    #[serde(skip)]
    pub turntable_frames: u32,
    #[serde(skip)]
    pub turntable_spp: u32,
    #[serde(skip)]
    pub turntable_dir: String,
    #[serde(skip)]
    pub status: Option<String>,
}

impl Default for Render2State {
    fn default() -> Self {
        Self {
            sky: SkyConfig::default(),
            analytic_lights: Vec::new(),
            dof_enabled: false,
            dof_fstop: 2.8,
            dof_focus_dist: 2.0,
            firefly_clamp: 0.0,
            post: PostProcess::default(),
            selected_light: None,
            pick_focus_mode: false,
            show_light_gizmos: true,
            turntable_frames: 24,
            turntable_spp: 32,
            turntable_dir: "turntable".to_owned(),
            status: None,
        }
    }
}

impl Render2State {
    /// Physical thin-lens entrance pupil radius in metres (`0.0` when DoF is disabled).
    pub fn aperture_radius(&self, focal_mm: f32) -> f32 {
        if !self.dof_enabled {
            return 0.0;
        }
        (focal_mm.clamp(12.0, 250.0) * 1e-3) / (2.0 * self.dof_fstop.clamp(0.7, 32.0))
    }

    pub fn is_default(&self) -> bool {
        !self.sky.enabled
            && self.analytic_lights.is_empty()
            && !self.dof_enabled
            && self.firefly_clamp <= 1e-4
            && self.post.is_identity()
    }
}

/// Name prefix of preset light nodes and their materials.
pub const LIGHT_PREFIX: &str = "StudioLight.";
const QUAD_MESH: &str = "StudioLightQuad";

/// One area light: direction around the subject relative to the camera (azimuth 0 = from
/// the camera side, positive to the camera's right), distance and edge length in units of
/// the scene radius, and emitted radiance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightSpec {
    pub role: &'static str,
    pub azimuth_deg: f32,
    pub elevation_deg: f32,
    pub distance: f32,
    pub size: f32,
    pub radiance: [f32; 3],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightPreset {
    pub name: &'static str,
    pub env_strength: f32,
    pub env_rotation_deg: f32,
    /// Background radiance when no HDRI is loaded.
    pub background: [f32; 3],
    pub lights: &'static [LightSpec],
}

const fn l(role: &'static str, az: f32, el: f32, d: f32, s: f32, r: [f32; 3]) -> LightSpec {
    LightSpec {
        role,
        azimuth_deg: az,
        elevation_deg: el,
        distance: d,
        size: s,
        radiance: r,
    }
}

pub const LIGHT_PRESETS: [LightPreset; 3] = [
    LightPreset {
        name: "Studio Soft",
        env_strength: 0.6,
        env_rotation_deg: 0.0,
        background: [0.05, 0.05, 0.05],
        lights: &[
            l("Key", -40.0, 35.0, 2.5, 1.6, [4.0, 3.9, 3.7]),
            l("Fill", 55.0, 15.0, 2.8, 2.0, [1.5, 1.55, 1.6]),
            l("Top", 0.0, 80.0, 2.6, 1.8, [2.0, 2.0, 2.0]),
        ],
    },
    LightPreset {
        name: "Studio Key+Rim",
        env_strength: 0.25,
        env_rotation_deg: 90.0,
        background: [0.02, 0.02, 0.02],
        lights: &[
            l("Key", -45.0, 30.0, 2.4, 1.0, [10.0, 9.6, 9.0]),
            l("Rim", 160.0, 25.0, 2.4, 0.8, [14.0, 14.0, 14.0]),
            l("Fill", 60.0, 10.0, 3.0, 1.4, [1.0, 1.0, 1.05]),
        ],
    },
    LightPreset {
        name: "Product Bright",
        env_strength: 1.0,
        env_rotation_deg: 0.0,
        background: [0.35, 0.35, 0.35],
        lights: &[
            l("Key", -30.0, 40.0, 2.5, 1.8, [6.0, 6.0, 6.0]),
            l("Fill", 40.0, 20.0, 2.5, 1.8, [4.0, 4.0, 4.0]),
            l("Top", 0.0, 85.0, 2.5, 2.2, [4.0, 4.0, 4.0]),
            l("Back", 180.0, 20.0, 2.5, 1.6, [3.0, 3.0, 3.0]),
        ],
    },
];

pub fn is_light(name: &str) -> bool {
    name.starts_with(LIGHT_PREFIX)
}

fn unit_quad() -> Mesh {
    let positions = vec![
        Vec3::new(-0.5, -0.5, 0.0),
        Vec3::new(0.5, -0.5, 0.0),
        Vec3::new(0.5, 0.5, 0.0),
        Vec3::new(-0.5, 0.5, 0.0),
    ];
    Mesh {
        name: QUAD_MESH.to_owned(),
        normals: Some(vec![Vec3::Z; 4]),
        positions,
        uvs: None,
        tangents: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
    }
}

impl Editor {
    /// Centre and radius of the visible non-light objects (origin / 1 when empty).
    fn subject_bounds(&self) -> (Vec3, f32) {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for (i, n) in self.graph.nodes.iter().enumerate() {
            if !n.visible || is_light(&n.name) {
                continue;
            }
            for c in self.graph.box_corners(i).into_iter().flatten() {
                lo = lo.min(c);
                hi = hi.max(c);
            }
        }
        if !(lo.is_finite() && hi.is_finite()) || lo.x > hi.x {
            return (Vec3::ZERO, 1.0);
        }
        ((lo + hi) * 0.5, ((hi - lo).length() * 0.5).max(1e-3))
    }

    fn quad_mesh(&mut self) -> usize {
        if let Some(i) = self.graph.meshes.iter().position(|m| m.name == QUAD_MESH) {
            return i;
        }
        self.graph.meshes.push(unit_quad());
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        self.graph.meshes.len() - 1
    }

    fn light_material(&mut self, name: &str, radiance: Vec3) -> u32 {
        let mats = &mut self.graph.materials;
        let i = match mats.iter().position(|m| m.name == name) {
            Some(i) => i,
            None => {
                mats.push(Material::emitter(name, Vec3::ZERO));
                mats.len() - 1
            }
        };
        if let Some(m) = mats.get_mut(i) {
            *m = Material::emitter(name, radiance);
            m.two_sided_emission = true;
        }
        i as u32
    }

    /// Replaces the preset lights by those of `preset` (one undo step); returns their count.
    pub fn apply_light_preset(&mut self, preset: &LightPreset) -> usize {
        let before = self.graph.edit_state();
        let (centre, radius) = self.subject_bounds();
        let old = std::mem::take(&mut self.graph.nodes);
        let mut map = Vec::with_capacity(old.len());
        for n in old {
            if is_light(&n.name) {
                map.push(None);
                continue;
            }
            map.push(Some(self.graph.nodes.len()));
            self.graph.nodes.push(n);
        }
        self.remap_nodes(&map);
        let mesh = self.quad_mesh();
        let cam = self.graph.camera;
        let front = Vec3::new(cam.position.x - centre.x, 0.0, cam.position.z - centre.z)
            .try_normalize()
            .unwrap_or(Vec3::Z);
        let right = Vec3::Y.cross(front).try_normalize().unwrap_or(Vec3::X);
        for spec in preset.lights {
            let (az, el) = (
                spec.azimuth_deg.to_radians(),
                spec.elevation_deg.to_radians(),
            );
            let horiz = front * az.cos() + right * az.sin();
            let dir = (horiz * el.cos() + Vec3::Y * el.sin()).normalize_or(Vec3::Y);
            let name = format!("{LIGHT_PREFIX}{}", spec.role);
            let material = self.light_material(&name, Vec3::from(spec.radiance));
            let size = spec.size * radius;
            let mut transform = Transform {
                position: centre + dir * spec.distance * radius,
                rotation_deg: Vec3::ZERO,
                scale: Vec3::new(size, size, 1.0),
            };
            transform.set_rotation(Quat::from_rotation_arc(Vec3::Z, -dir));
            self.graph.nodes.push(Node {
                name,
                mesh,
                material,
                transform,
                visible: true,
                physics: Default::default(),
            });
        }
        self.graph.environment = Vec3::from(preset.background);
        self.geometry_dirty = true;
        self.commit_step(before);
        preset.lights.len()
    }

    /// Adds a new analytic light (up to `MAX_ANALYTIC_LIGHTS`) and selects it.
    pub fn add_analytic_light(&mut self, mut light: AnalyticLight) -> Result<usize, String> {
        if self.render2.analytic_lights.len() >= MAX_ANALYTIC_LIGHTS {
            return Err(format!(
                "maximum of {MAX_ANALYTIC_LIGHTS} analytic lights reached"
            ));
        }
        if light.name.trim().is_empty() {
            let n = self.render2.analytic_lights.len() + 1;
            light.name = format!("{}_{n}", light.kind.label());
        }
        let idx = self.render2.analytic_lights.len();
        self.render2.analytic_lights.push(light);
        self.render2.selected_light = Some(idx);
        Ok(idx)
    }

    /// Raycasts the visible scene under viewport pixel `cursor` and returns the distance along
    /// the camera's forward axis (for thin-lens DoF Click-to-Focus).
    pub fn raycast_focus_distance(&mut self, view: &View, cursor: Vec2) -> Option<f32> {
        let (ro, rd) = view.ray(cursor.x, cursor.y);
        let hit = {
            let index = self
                .pick
                .get_or_insert_with(|| PickIndex::build(&self.graph));
            index.pick(ro, rd)?
        };
        let p = ro + rd * hit.t;
        let (_, _, fwd) = view.cam.basis();
        let dist = (p - view.cam.position).dot(fwd).max(0.05);
        Some(dist)
    }

    /// Draws clean 3D viewport gizmos for enabled analytic Point / Spot / Directional lights.
    pub(super) fn draw_lights_overlay(&self, painter: &egui::Painter, view: &View, ppp: f32) {
        if !self.render2.show_light_gizmos || self.render2.analytic_lights.is_empty() {
            return;
        }
        let proj = |p: Vec3| view.project(p).map(|s| egui::pos2(s.x / ppp, s.y / ppp));
        for (idx, lt) in self.render2.analytic_lights.iter().enumerate() {
            if !lt.enabled {
                continue;
            }
            let selected = self.render2.selected_light == Some(idx);
            let col = if selected {
                egui::Color32::from_rgb(255, 212, 82)
            } else {
                egui::Color32::from_rgba_unmultiplied(235, 218, 145, 200)
            };
            let stroke = egui::Stroke::new(if selected { 1.8_f32 } else { 1.2_f32 }, col);
            let pos = Vec3::from(lt.position);
            let dir = Vec3::from(lt.direction).normalize_or(Vec3::NEG_Y);
            let Some(c) = proj(pos) else { continue };

            match lt.kind {
                AnalyticLightKind::Point => {
                    painter.circle_stroke(c, 6.5, stroke);
                    painter.circle_filled(c, 2.2, col);
                    for d in [
                        egui::vec2(10.0, 0.0),
                        egui::vec2(-10.0, 0.0),
                        egui::vec2(0.0, 10.0),
                        egui::vec2(0.0, -10.0),
                    ] {
                        painter.line_segment([c + d * 0.75, c + d * 1.25], stroke);
                    }
                }
                AnalyticLightKind::Spot => {
                    painter.circle_stroke(c, 5.5, stroke);
                    let len = 0.55f32;
                    let half = (lt.spot_deg.clamp(4.0, 160.0) * 0.5).to_radians();
                    let cone_r = len * half.tan().min(1.5);
                    let tip = pos + dir * len;
                    let t1 = dir.any_orthonormal_vector();
                    let t2 = dir.cross(t1);
                    let mut ring = Vec::with_capacity(17);
                    for k in 0..=16 {
                        let a = k as f32 / 16.0 * std::f32::consts::TAU;
                        let wp = tip + (t1 * a.cos() + t2 * a.sin()) * cone_r;
                        if let Some(sp) = proj(wp) {
                            if k % 4 == 0 && k < 16 {
                                painter.line_segment([c, sp], stroke);
                            }
                            ring.push(sp);
                        }
                    }
                    if ring.len() >= 3 {
                        painter.add(egui::Shape::line(ring, stroke));
                    }
                }
                AnalyticLightKind::Directional => {
                    painter.circle_stroke(c, 7.0, stroke);
                    painter.circle_filled(c, 2.5, col);
                    if let Some(end) = proj(pos + dir * 0.65) {
                        painter.line_segment([c, end], stroke);
                        painter.circle_filled(end, 2.2, col);
                    }
                }
            }
            painter.text(
                c + egui::vec2(9.0, -9.0),
                egui::Align2::LEFT_CENTER,
                &lt.name,
                egui::FontId::proportional(11.0),
                col,
            );
        }
    }
}

#[cfg(test)]
#[path = "editor_lights_tests.rs"]
mod tests;
