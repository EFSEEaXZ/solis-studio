//! Fluid part of the PHYSICS section: live fluid timings (particles, substeps, GPU sim,
//! surface, BVH) and the selected fluid source's settings.

use egui::{Color32, RichText};
use solis_core::physics_props::{FluidKind, FluidResolution, FluidSource, PhysicsProps};

use crate::editor::Editor;

fn dim(s: &str) -> RichText {
    RichText::new(s).color(Color32::from_gray(160))
}

fn combo<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    id: &str,
    value: &mut T,
    all: &[T],
    name: fn(T) -> &'static str,
) {
    egui::ComboBox::from_id_salt(id)
        .selected_text(name(*value))
        .width(ui.available_width() - 56.0)
        .show_ui(ui, |ui| {
            for &k in all {
                ui.selectable_value(value, k, name(k));
            }
        });
}

fn vec3(ui: &mut egui::Ui, label: &str, v: &mut solis_core::glam::Vec3, speed: f64) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        for c in [&mut v.x, &mut v.y, &mut v.z] {
            ui.add(egui::DragValue::new(c).speed(speed).max_decimals(3));
        }
        ui.label(dim(label));
    });
}

/// Timings of the running fluid (nothing when no fluid runs).
pub fn fluid_stats(ui: &mut egui::Ui, ed: &Editor) {
    let f = &ed.phys.fluid;
    if let Some(e) = &f.error {
        ui.label(RichText::new(format!("Fluid: {e}")).color(Color32::from_gray(200)));
    }
    if !f.is_running() {
        return;
    }
    let st = &f.stats;
    egui::Grid::new("fluid_stats")
        .num_columns(2)
        .spacing([10.0, 2.0])
        .show(ui, |ui| {
            let row = |ui: &mut egui::Ui, k: &str, v: String| {
                ui.label(dim(k));
                ui.label(RichText::new(v).monospace());
                ui.end_row();
            };
            let d = st.dims;
            row(
                ui,
                "Particles",
                format!("{} ({}x{}x{})", st.alive, d[0], d[1], d[2]),
            );
            let kind = if st.gpu_timed { "GPU" } else { "wall" };
            row(
                ui,
                "Fluid sim",
                format!("{:.2} ms {kind} x{}", st.sim_ms, st.substeps),
            );
            row(
                ui,
                "Surface",
                format!(
                    "{:.2}+{:.2} ms {} tris",
                    st.readback_ms, st.surface_ms, st.triangles
                ),
            );
            row(ui, "Fluid BVH", format!("{:.2} ms", ed.phys.stats.bvh_ms));
        });
}

/// Source settings of a `Fluid` node.
pub fn fluid_settings(ui: &mut egui::Ui, p: &mut PhysicsProps) {
    let f = &mut p.fluid;
    ui.horizontal(|ui| {
        combo(
            ui,
            "fluid_src",
            &mut f.source,
            &FluidSource::ALL,
            FluidSource::name,
        );
        ui.label(dim("Source"));
    });
    ui.horizontal(|ui| {
        combo(
            ui,
            "fluid_kind",
            &mut f.kind,
            &FluidKind::ALL,
            FluidKind::name,
        );
        ui.label(dim("Material"));
    });
    ui.horizontal(|ui| {
        combo(
            ui,
            "fluid_res",
            &mut f.resolution,
            &FluidResolution::ALL,
            FluidResolution::name,
        );
        ui.label(dim("Grid"));
    })
    .response
    .on_hover_text("Preview 64 cells (live), Final 128 cells (renders)");
    vec3(ui, "Velocity", &mut f.velocity, 0.01);
    if f.source == FluidSource::Nozzle {
        ui.add(
            egui::Slider::new(&mut f.radius, 0.005..=0.2)
                .logarithmic(true)
                .text("Radius"),
        );
        ui.add(
            egui::Slider::new(&mut f.rate, 100.0..=200_000.0)
                .logarithmic(true)
                .text("Rate /s"),
        );
    }
    vec3(ui, "Domain min", &mut f.domain_min, 0.01);
    vec3(ui, "Domain max", &mut f.domain_max, 0.01);
}
