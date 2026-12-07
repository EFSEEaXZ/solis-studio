//! PHYSICS panel parts for cloth / soft bodies: per-node XPBD settings and the global wind
//! and cloth substep settings.

use egui::{Color32, RichText};
use solis_core::physics_props::{BodyKind, PhysicsProps, PinPreset};

use crate::editor::Editor;

fn dim(s: &str) -> RichText {
    RichText::new(s).color(Color32::from_gray(160))
}

/// Cloth / soft body settings of the selected node (body type already chosen).
pub fn deform_settings(ui: &mut egui::Ui, p: &mut PhysicsProps) {
    let soft = p.body == BodyKind::Soft;
    ui.add(
        egui::Slider::new(&mut p.mass, 0.0..=10.0)
            .logarithmic(true)
            .text("Mass kg"),
    )
    .on_hover_text("0 = 0.3 kg per m^2 of surface");
    let d = &mut p.deform;
    ui.add(
        egui::Slider::new(&mut d.stretch_compliance, 0.0..=1e-3)
            .logarithmic(true)
            .text("Stretch"),
    )
    .on_hover_text("Edge compliance (m/N); 0 = inextensible");
    ui.add(
        egui::Slider::new(&mut d.compression_compliance, 0.0..=1e-2)
            .logarithmic(true)
            .text("Buckling"),
    )
    .on_hover_text("Edge compliance under compression; larger = folds form more easily");
    ui.add(
        egui::Slider::new(&mut d.bend_compliance, 1.0..=10000.0)
            .logarithmic(true)
            .text("Bending"),
    )
    .on_hover_text("Bending compliance; larger = softer, finer folds");
    if soft {
        ui.add(egui::Slider::new(&mut d.pressure, 0.2..=2.0).text("Pressure"))
            .on_hover_text("Target volume / rest volume");
        ui.add(
            egui::Slider::new(&mut d.volume_compliance, 0.0..=1e-2)
                .logarithmic(true)
                .text("Squash"),
        )
        .on_hover_text("Volume compliance; 0 = incompressible");
    }
    ui.add(
        egui::Slider::new(&mut d.thickness, 0.001..=0.05)
            .logarithmic(true)
            .text("Thickness"),
    );
    ui.add(egui::Slider::new(&mut d.damping, 0.0..=5.0).text("Damping"));
    ui.add(egui::Slider::new(&mut p.friction, 0.0..=1.5).text("Friction"));
    if soft {
        return;
    }
    let d = &mut p.deform;
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("phys_pin")
            .selected_text(d.pin.name())
            .width(ui.available_width() - 56.0)
            .show_ui(ui, |ui| {
                for k in PinPreset::ALL {
                    ui.selectable_value(&mut d.pin, k, k.name());
                }
            });
        ui.label(dim("Pins"));
    });
}

/// Wind and cloth substeps (world settings, fixed while simulating).
pub fn world_settings(ui: &mut egui::Ui, ed: &mut Editor) {
    ui.add_enabled_ui(!ed.phys.is_active(), |ui| {
        let w = &mut ed.phys.wind;
        ui.add(egui::Slider::new(&mut w.strength, 0.0..=20.0).text("Wind m/s"));
        let mut deg = w.direction.z.atan2(w.direction.x).to_degrees();
        if ui
            .add(egui::Slider::new(&mut deg, -180.0..=180.0).text("Wind dir"))
            .changed()
        {
            let r = deg.to_radians();
            w.direction = solis_core::glam::Vec3::new(r.cos(), 0.0, r.sin());
        }
        ui.add(egui::Slider::new(&mut w.turbulence, 0.0..=1.0).text("Gusts"));
        ui.add(egui::Slider::new(&mut ed.phys.cloth_substeps, 2..=32).text("Cloth substeps"));
    });
    let st = &ed.phys.stats;
    if st.particles > 0 {
        let path = if st.gpu_refit { "GPU refit" } else { "CPU" };
        ui.label(
            RichText::new(format!(
                "{} particles  cloth {:.2} ms  {path}",
                st.particles, st.deform_ms
            ))
            .monospace()
            .color(Color32::from_gray(170)),
        );
    }
}
