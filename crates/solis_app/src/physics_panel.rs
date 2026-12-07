//! PHYSICS section of the inspector: transport (Play / Pause, Reset, step), timings,
//! world settings, the selected node's body and fracture settings and "Fracture now".

use egui::{Color32, RichText};
use solis_core::physics_props::{BodyKind, ColliderKind};

use crate::editor::Editor;
use crate::outliner::header;
use crate::physics_sim::SimState;

fn dim(s: &str) -> RichText {
    RichText::new(s).color(Color32::from_gray(160))
}

fn transport(ui: &mut egui::Ui, ed: &mut Editor) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let playing = ed.phys.state == SimState::Playing;
        if ui
            .button(if playing { "Pause" } else { "Play" })
            .on_hover_text("Space")
            .clicked()
        {
            ed.phys_toggle();
        }
        if ui.button("Step").clicked() {
            ed.phys_step(1);
        }
        let reset = ui.add_enabled(ed.phys.is_active(), egui::Button::new("Reset"));
        if reset.on_hover_text("Backspace").clicked() {
            ed.phys_reset();
        }
    });
    let st = &ed.phys.stats;
    egui::Grid::new("phys_stats")
        .num_columns(2)
        .spacing([10.0, 2.0])
        .show(ui, |ui| {
            let row = |ui: &mut egui::Ui, k: &str, v: String| {
                ui.label(dim(k));
                ui.label(RichText::new(v).monospace());
                ui.end_row();
            };
            row(
                ui,
                "Time",
                format!("{:.3} s / {}", ed.phys.sim_time(), st.steps),
            );
            row(
                ui,
                "Bodies",
                format!("{} ({} broken)", st.bodies, st.fractures),
            );
            row(
                ui,
                "Sim",
                format!("{:.2} ms x{}", st.sim_ms, st.frame_steps),
            );
            let kind = if st.full { "build" } else { "refit" };
            row(ui, "BVH", format!("{:.2} ms {kind}", st.bvh_ms));
            row(
                ui,
                "Upload",
                format!("{:.2}+{:.2} ms", st.flatten_ms, st.upload_ms),
            );
        });
    ui.add_enabled_ui(!ed.phys.is_active(), |ui| {
        ui.add(
            egui::Slider::new(&mut ed.phys.gravity.y, -20.0..=0.0)
                .step_by(0.01)
                .text("Gravity"),
        );
        ui.add(egui::Slider::new(&mut ed.phys.substeps, 1..=8).text("Substeps"));
    });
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

fn body_settings(ui: &mut egui::Ui, ed: &mut Editor, sel: usize) {
    let materials: Vec<String> = ed.graph.materials.iter().map(|m| m.name.clone()).collect();
    let Some(node) = ed.graph.nodes.get_mut(sel) else {
        return;
    };
    let p = &mut node.physics;
    ui.horizontal(|ui| {
        combo(ui, "phys_body", &mut p.body, &BodyKind::ALL, BodyKind::name);
        ui.label(dim("Body"));
    });
    if p.body == BodyKind::None {
        return;
    }
    if p.body.is_deformable() {
        crate::physics_panel_deform::deform_settings(ui, p);
        return;
    }
    if p.body == BodyKind::Fluid {
        crate::physics_panel_fluid::fluid_settings(ui, p);
        return;
    }
    ui.horizontal(|ui| {
        combo(
            ui,
            "phys_col",
            &mut p.collider,
            &ColliderKind::ALL,
            ColliderKind::name,
        );
        ui.label(dim("Shape"));
    });
    if p.body == BodyKind::Dynamic {
        ui.add(
            egui::Slider::new(&mut p.mass, 0.0..=50.0)
                .logarithmic(true)
                .text("Mass kg"),
        )
        .on_hover_text("0 = density x volume");
        ui.add_enabled_ui(p.mass <= 0.0, |ui| {
            ui.add(
                egui::Slider::new(&mut p.density, 10.0..=10000.0)
                    .logarithmic(true)
                    .text("Density"),
            );
        });
    }
    ui.add(egui::Slider::new(&mut p.friction, 0.0..=1.5).text("Friction"));
    ui.add(egui::Slider::new(&mut p.restitution, 0.0..=1.0).text("Bounce"));
    if p.body != BodyKind::Dynamic {
        return;
    }
    let f = &mut p.fracture;
    ui.checkbox(&mut f.on_impact, "Fracture on impact");
    ui.add(egui::Slider::new(&mut f.shards, 2..=64).text("Shards"));
    ui.horizontal(|ui| {
        ui.add(egui::DragValue::new(&mut f.seed).range(0..=u32::MAX as u64));
        ui.label(dim("Seed"));
    });
    ui.add_enabled_ui(f.on_impact, |ui| {
        ui.add(
            egui::Slider::new(&mut f.threshold, 0.05..=50.0)
                .logarithmic(true)
                .text("Impulse"),
        )
        .on_hover_text("Contact impulse (N s) that breaks the body");
    });
    let current = f
        .interior_material
        .and_then(|m| materials.get(m as usize))
        .map_or("same as outside", String::as_str);
    egui::ComboBox::from_id_salt("phys_interior")
        .selected_text(current)
        .width(ui.available_width() - 4.0)
        .show_ui(ui, |ui| {
            ui.selectable_value(&mut f.interior_material, None, "same as outside");
            for (i, name) in materials.iter().enumerate() {
                ui.selectable_value(&mut f.interior_material, Some(i as u32), name);
            }
        })
        .response
        .on_hover_text("Interior (cut face) material");
}

pub fn physics_section(ui: &mut egui::Ui, ed: &mut Editor) {
    header(ui, "PHYSICS");
    transport(ui, ed);
    crate::physics_panel_fluid::fluid_stats(ui, ed);
    crate::physics_panel_deform::world_settings(ui, ed);
    let Some(sel) = ed.selected.filter(|&s| s < ed.graph.nodes.len()) else {
        ui.label(dim("Select an object for body settings"));
        return;
    };
    body_settings(ui, ed, sel);
    let (count, seed) = ed.graph.nodes.get(sel).map_or((24, 1), |n| {
        (n.physics.fracture.shards, n.physics.fracture.seed)
    });
    let idle = !ed.phys.is_active()
        && ed
            .graph
            .nodes
            .get(sel)
            .is_some_and(|n| !n.physics.body.is_deformable());
    if ui
        .add_enabled(idle, egui::Button::new("Fracture now"))
        .on_hover_text("Split into Voronoi shards (undoable)")
        .clicked()
    {
        if let Err(e) = ed.fracture_node(sel, count, seed) {
            eprintln!("fracture: {e}");
        }
    }
}
