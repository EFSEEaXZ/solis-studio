//! One-click Principled material presets for the selected object (one undo step each).

use solis_core::glam::Vec3;
use solis_core::scene::{Material, MaterialKind};

use crate::editor::Editor;

/// Physically plausible Principled BSDF parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialPreset {
    pub name: &'static str,
    pub base: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub transmission: f32,
    pub ior: f32,
}

const fn p(
    name: &'static str,
    base: [f32; 3],
    metallic: f32,
    roughness: f32,
    transmission: f32,
    ior: f32,
) -> MaterialPreset {
    MaterialPreset {
        name,
        base,
        metallic,
        roughness,
        transmission,
        ior,
    }
}

pub const MATERIAL_PRESETS: [MaterialPreset; 6] = [
    p("Matte Plastic", [0.6, 0.6, 0.6], 0.0, 0.6, 0.0, 1.46),
    p("Brushed Metal", [0.9, 0.9, 0.9], 1.0, 0.35, 0.0, 1.5),
    p("Chrome", [0.95, 0.95, 0.95], 1.0, 0.05, 0.0, 1.5),
    p("Clear Glass", [1.0, 1.0, 1.0], 0.0, 0.0, 1.0, 1.5),
    p("Ceramic", [0.85, 0.85, 0.83], 0.0, 0.15, 0.0, 1.5),
    p("Warm Wood", [0.42, 0.24, 0.12], 0.0, 0.55, 0.0, 1.5),
];

impl MaterialPreset {
    /// Writes the preset into `m` (name and normal map kept; colour textures dropped).
    pub fn apply_to(&self, m: &mut Material) {
        m.kind = MaterialKind::Principled;
        m.albedo = Vec3::from(self.base);
        m.metallic = self.metallic;
        m.roughness = self.roughness;
        m.transmission = self.transmission;
        m.ior = self.ior;
        m.emission = Vec3::ZERO;
        m.absorption = Vec3::ZERO;
        m.base_tex = None;
        m.mr_tex = None;
    }
}

impl Editor {
    /// Applies `preset` to the selected object's material; false without a selection.
    pub fn apply_material_preset(&mut self, preset: &MaterialPreset) -> bool {
        let Some(mi) = self
            .selected
            .and_then(|s| self.graph.nodes.get(s))
            .map(|n| n.material as usize)
        else {
            return false;
        };
        let before = self.graph.edit_state();
        let Some(m) = self.graph.materials.get_mut(mi) else {
            return false;
        };
        preset.apply_to(m);
        self.commit_step(before);
        true
    }
}

/// Compact 2-column button grid under the material editor.
pub fn material_presets_ui(ui: &mut egui::Ui, ed: &mut Editor) {
    let enabled = ed.selected.is_some();
    let w = ((ui.available_width() - 4.0) * 0.5).max(40.0);
    egui::Grid::new("material_presets")
        .num_columns(2)
        .spacing([4.0, 3.0])
        .show(ui, |ui| {
            for (i, preset) in MATERIAL_PRESETS.iter().enumerate() {
                let b = egui::Button::new(preset.name).min_size(egui::vec2(w, 0.0));
                if ui.add_enabled(enabled, b).clicked() {
                    ed.apply_material_preset(preset);
                }
                if i % 2 == 1 {
                    ui.end_row();
                }
            }
        });
}

#[cfg(test)]
#[path = "presets_tests.rs"]
mod tests;
