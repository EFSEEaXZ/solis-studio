//! HAIR section of the inspector: grow a groom on the selected mesh (preset, density,
//! length, droop, curl, frizz, clump, strand width), then groom it (comb, puff, smooth,
//! length, trim, per-groom undo) and edit the Principled Hair fibre inputs.

use egui::{Color32, RichText};
use solis_core::glam::Vec3;
use solis_hair::{Preset, StyleKind};

use crate::editor::Editor;
use crate::hair_build::auto_mask;
use crate::outliner::header;

fn dim(s: &str) -> RichText {
    RichText::new(s).color(Color32::from_gray(160))
}

fn row(ui: &mut egui::Ui, label: &str, add: impl FnOnce(&mut egui::Ui)) {
    ui.label(dim(label));
    add(ui);
    ui.end_row();
}

fn slider(ui: &mut egui::Ui, label: &str, v: &mut f32, range: std::ops::RangeInclusive<f32>) {
    row(ui, label, |ui| {
        ui.add(egui::Slider::new(v, range).show_value(true));
    });
}

fn generator(ui: &mut egui::Ui, ed: &mut Editor) {
    let p = &mut ed.hair.params;
    egui::Grid::new("hair_gen")
        .num_columns(2)
        .spacing([8.0, 3.0])
        .show(ui, |ui| {
            row(ui, "Preset", |ui| {
                egui::ComboBox::from_id_salt("hair_preset")
                    .selected_text(p.preset.label())
                    .show_ui(ui, |ui| {
                        for k in Preset::ALL {
                            ui.selectable_value(&mut p.preset, k, k.label());
                        }
                    });
            });
            row(ui, "Guides", |ui| {
                ui.add(egui::DragValue::new(&mut p.guides).range(1..=20_000));
            });
            row(ui, "Children", |ui| {
                ui.add(egui::DragValue::new(&mut p.children).range(0..=64));
            });
            let custom = p.preset == Preset::Custom;
            if custom {
                row(ui, "Length", |ui| {
                    ui.add(
                        egui::DragValue::new(&mut p.length)
                            .speed(0.001)
                            .range(0.001..=5.0)
                            .max_decimals(3),
                    );
                });
                slider(ui, "Droop", &mut p.droop, 0.0..=1.0);
                row(ui, "Curl", |ui| {
                    ui.add(
                        egui::DragValue::new(&mut p.curl)
                            .speed(0.0005)
                            .range(0.0..=0.1)
                            .max_decimals(4),
                    );
                    ui.add(
                        egui::DragValue::new(&mut p.curl_turns)
                            .speed(0.05)
                            .range(0.0..=20.0)
                            .suffix(" turns"),
                    );
                });
                row(ui, "Frizz", |ui| {
                    ui.add(
                        egui::DragValue::new(&mut p.frizz)
                            .speed(0.0002)
                            .range(0.0..=0.05)
                            .max_decimals(4),
                    );
                });
                slider(ui, "Clump", &mut p.clump, 0.0..=1.0);
            }
            row(ui, "Width", |ui| {
                let mut mm = p.root_radius * 2000.0;
                let r = ui.add(
                    egui::DragValue::new(&mut mm)
                        .speed(0.01)
                        .range(0.02..=5.0)
                        .max_decimals(2)
                        .suffix(" mm"),
                );
                if r.changed() {
                    let taper = p.tip_radius / p.root_radius.max(1e-9);
                    p.root_radius = mm / 2000.0;
                    p.tip_radius = p.root_radius * taper;
                }
            });
            row(ui, "Seed", |ui| {
                ui.add(egui::DragValue::new(&mut p.seed));
            });
        });
}

fn grow(ed: &mut Editor, emitter: usize) {
    let mut p = ed.hair.params;
    if ed.hair.auto_mask {
        if let Some(m) = ed
            .graph
            .nodes
            .get(emitter)
            .and_then(|n| ed.graph.meshes.get(n.mesh))
        {
            p.mask = auto_mask(&m.positions);
        }
    }
    ed.hair.error = ed.hair_generate(emitter, &p).err();
}

fn emitter_section(ui: &mut egui::Ui, ed: &mut Editor, node: usize) {
    generator(ui, ed);
    ui.horizontal(|ui| {
        let label = if ed.hair_node_for(node).is_some() {
            "Regrow hair"
        } else {
            "Grow hair"
        };
        if ui.button(label).clicked() {
            grow(ed, node);
        }
        ui.checkbox(&mut ed.hair.auto_mask, "Auto scalp")
            .on_hover_text("Fit the scalp to the top of the mesh (+Y up, face toward +Z)");
    });
}

fn shading_rows(ui: &mut egui::Ui, ed: &mut Editor, hair: usize) {
    let mi = ed.graph.nodes[hair].material as usize;
    let Some(mut sh) = ed.graph.materials.get(mi).map(|m| m.hair) else {
        return;
    };
    let old = sh;
    egui::Grid::new("hair_shade")
        .num_columns(2)
        .spacing([8.0, 3.0])
        .show(ui, |ui| {
            slider(ui, "Melanin", &mut sh.melanin, 0.0..=1.0);
            slider(ui, "Redness", &mut sh.redness, 0.0..=1.0);
            row(ui, "Tint", |ui| {
                let mut c = sh.tint.to_array();
                ui.color_edit_button_rgb(&mut c);
                sh.tint = Vec3::from(c);
            });
            slider(ui, "Roughness", &mut sh.roughness, 0.0..=1.0);
            slider(ui, "Radial", &mut sh.radial_roughness, 0.0..=1.0);
            slider(ui, "Coat", &mut sh.coat, 0.0..=1.0);
        });
    if sh != old {
        let before = ed.graph.edit_state();
        let m = &mut ed.graph.materials[mi];
        m.hair = sh;
        m.roughness = sh.roughness;
        m.refresh_hair_albedo();
        ed.hair.shading = sh;
        ed.commit(before);
    }
}

fn groom_rows(ui: &mut egui::Ui, ed: &mut Editor, hair: usize) {
    ui.horizontal(|ui| {
        ui.label(dim("Strength"));
        ui.add(egui::Slider::new(&mut ed.hair.brush.strength, 0.0..=1.0));
    });
    let s = ed.hair.brush.strength;
    let mut result = None;
    ui.horizontal_wrapped(|ui| {
        if ui.button("Comb down").clicked() {
            result = Some(ed.hair_brush_all(hair, StyleKind::Comb, s, Vec3::NEG_Y));
        }
        if ui.button("Comb back").clicked() {
            result = Some(ed.hair_brush_all(hair, StyleKind::Comb, s, Vec3::NEG_Z));
        }
        if ui.button("Puff").clicked() {
            result = Some(ed.hair_brush_all(hair, StyleKind::Puff, s, Vec3::ZERO));
        }
        if ui.button("Smooth").clicked() {
            result = Some(ed.hair_brush_all(hair, StyleKind::Smooth, s, Vec3::ZERO));
        }
    });
    ui.horizontal_wrapped(|ui| {
        if ui.button("Shorter").clicked() {
            result = Some(ed.hair_scale_length(hair, 1.0 - 0.2 * s));
        }
        if ui.button("Longer").clicked() {
            result = Some(ed.hair_scale_length(hair, 1.0 + 0.2 * s));
        }
        let undo = ed.hair_undo_len(hair);
        let b = ui.add_enabled(undo > 0, egui::Button::new(format!("Undo groom ({undo})")));
        if b.clicked() {
            result = Some(ed.hair_undo(hair).map(usize::from));
        }
    });
    ui.horizontal(|ui| {
        ui.add(
            egui::DragValue::new(&mut ed.hair.trim_y)
                .speed(0.002)
                .max_decimals(3)
                .prefix("Y "),
        );
        if ui.button("Trim below").clicked() {
            let y = ed.hair.trim_y;
            result = Some(ed.hair_cut_below(hair, y));
        }
    });
    if let Some(Err(e)) = result {
        ed.hair.error = Some(e);
    } else if result.is_some() {
        ed.hair.error = None;
    }
    if let Some(emitter) = ed.hair_system(hair).map(|s| s.emitter) {
        ui.collapsing("Generator", |ui| emitter_section(ui, ed, emitter));
    }
}

pub fn hair_section(ui: &mut egui::Ui, ed: &mut Editor) {
    header(ui, "HAIR");
    let Some(node) = ed.selected.filter(|&n| n < ed.graph.nodes.len()) else {
        ui.label(dim("Select a head to grow hair"));
        return;
    };
    if let Some(hair) = ed.hair_system(node).map(|_| node) {
        let st = ed.hair.stats;
        ui.label(
            RichText::new(format!(
                "{} guides  {} strands  {} tris\ngrow {:.0}  tessellate {:.0} ms",
                st.guides, st.strands, st.triangles, st.grow_ms, st.tessellate_ms
            ))
            .small()
            .monospace()
            .color(Color32::from_gray(150)),
        );
        shading_rows(ui, ed, hair);
        groom_rows(ui, ed, hair);
    } else {
        emitter_section(ui, ed, node);
    }
    if let Some(e) = &ed.hair.error {
        ui.label(
            RichText::new(e)
                .small()
                .color(Color32::from_rgb(200, 120, 110)),
        );
    }
}
