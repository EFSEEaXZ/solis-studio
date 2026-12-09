//! Compact `SMART TEXTURE` section of the Studio inspector.

use egui::{Color32, RichText};
use solis_gamedev::SmartPreset;

use crate::editor::Editor;
use crate::outliner::header;

const TEX_SIZES: [u32; 3] = [512, 1024, 2048];

pub fn smart_tex_section(ui: &mut egui::Ui, ed: &mut Editor) {
    header(ui, "SMART TEXTURE");
    let Some(sel) = ed.selected.filter(|&i| i < ed.graph.nodes.len()) else {
        ui.label(
            RichText::new("Select a UV-unwrapped mesh for Smart PBR")
                .small()
                .color(Color32::from_gray(140)),
        );
        return;
    };

    let has_uv = ed
        .graph
        .meshes
        .get(ed.graph.nodes[sel].mesh)
        .is_some_and(|m| m.uvs.is_some());

    let mut changed = false;
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("smart_tex_preset")
            .selected_text(ed.smart_tex.preset.label())
            .width(108.0)
            .show_ui(ui, |ui| {
                for p in SmartPreset::ALL {
                    if ui
                        .selectable_value(&mut ed.smart_tex.preset, p, p.label())
                        .changed()
                    {
                        changed = true;
                    }
                }
            });
        egui::ComboBox::from_id_salt("smart_tex_res")
            .selected_text(format!("{}", ed.smart_tex.resolution))
            .width(52.0)
            .show_ui(ui, |ui| {
                for sz in TEX_SIZES {
                    ui.selectable_value(&mut ed.smart_tex.resolution, sz, format!("{sz}"));
                }
            });
    });

    changed |= ui
        .add(
            egui::Slider::new(&mut ed.smart_tex.edge_wear, 0.0..=2.0)
                .step_by(0.05)
                .text("Edge Wear"),
        )
        .changed();
    changed |= ui
        .add(
            egui::Slider::new(&mut ed.smart_tex.dirt, 0.0..=2.0)
                .step_by(0.05)
                .text("Dirt"),
        )
        .changed();
    changed |= ui
        .add(
            egui::Slider::new(&mut ed.smart_tex.grunge, 0.0..=2.0)
                .step_by(0.05)
                .text("Grunge"),
        )
        .changed();

    if changed {
        let _ = ed.apply_smart_material(
            sel,
            ed.smart_tex.preset,
            ed.smart_tex.edge_wear,
            ed.smart_tex.dirt,
            ed.smart_tex.grunge,
        );
    }

    ui.horizontal(|ui| {
        if ui
            .add_enabled(has_uv, egui::Button::new("Bake PBR"))
            .on_hover_text("Generate BaseColor, MetallicRoughness, Normal & AO on GPU")
            .clicked()
        {
            if !ed.smart_tex.stacks.contains_key(&sel) {
                let _ = ed.apply_smart_material(
                    sel,
                    ed.smart_tex.preset,
                    ed.smart_tex.edge_wear,
                    ed.smart_tex.dirt,
                    ed.smart_tex.grunge,
                );
            }
            ed.smart_tex.pending_bake = Some((sel, false));
        }
        let has_latest = ed.smart_tex.latest_pbr.contains_key(&sel);
        if ui
            .add_enabled(has_uv, egui::Button::new("Apply to Viewport"))
            .on_hover_text("Bake (if needed) and bind Smart PBR maps to the viewport material")
            .clicked()
        {
            if has_latest {
                if let Some(pbr) = ed.smart_tex.latest_pbr.get(&sel).cloned() {
                    ed.smart_tex.status = Some(match ed.apply_smart_pbr_to_viewport(sel, pbr) {
                        Ok(_) => "applied Smart PBR to viewport".to_owned(),
                        Err(e) => format!("error: {e}"),
                    });
                }
            } else {
                if !ed.smart_tex.stacks.contains_key(&sel) {
                    let _ = ed.apply_smart_material(
                        sel,
                        ed.smart_tex.preset,
                        ed.smart_tex.edge_wear,
                        ed.smart_tex.dirt,
                        ed.smart_tex.grunge,
                    );
                }
                ed.smart_tex.pending_bake = Some((sel, true));
            }
        }
    });

    if let Some(s) = &ed.smart_tex.status {
        ui.label(RichText::new(s).small().color(Color32::from_gray(150)));
    }
}
