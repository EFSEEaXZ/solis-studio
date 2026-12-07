//! Built-in studio lighting presets: HDRI strength / rotation and background colour plus
//! two-sided emissive area-light quads. The quads are ordinary named graph nodes
//! (`StudioLight.*`), so they save in .solis files and undo like any edit; applying a preset
//! replaces the lights of the previous one. Lights are placed around the bounds of the other
//! visible objects, relative to the camera, so a preset fits any scene scale.

use solis_core::glam::{Quat, Vec3};
use solis_core::graph::{Node, Transform};
use solis_core::scene::{Material, Mesh};

use super::Editor;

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
        let sel = self.selected;
        let mut kept = 0usize;
        let mut new_sel = None;
        let old = std::mem::take(&mut self.graph.nodes);
        for (i, n) in old.into_iter().enumerate() {
            if is_light(&n.name) {
                continue;
            }
            if sel == Some(i) {
                new_sel = Some(kept);
            }
            kept += 1;
            self.graph.nodes.push(n);
        }
        self.selected = new_sel;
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
}

#[cfg(test)]
#[path = "editor_lights_tests.rs"]
mod tests;
