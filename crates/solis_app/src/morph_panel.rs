//! Compact `MORPHS & RETARGET` section of the Studio inspector: procedural blendshapes,
//! 1-click emotion presets, morph sliders, external `.glb` animation import and retargeting.

use std::collections::HashMap;
use std::path::PathBuf;

use egui::{Color32, RichText};
use solis_rig::EmotionPreset;

use crate::editor::Editor;
use crate::outliner::header;

pub fn morph_section(ui: &mut egui::Ui, ed: &mut Editor, aspect: f32) {
    header(ui, "MORPHS & RETARGET");
    let Some(sel) = ed.selected.filter(|&i| i < ed.graph.nodes.len()) else {
        ui.label(
            RichText::new("Select a rigged mesh for morphs & retarget")
                .small()
                .color(Color32::from_gray(140)),
        );
        return;
    };

    let has_rig = ed.rig_asset(sel).is_some();
    ui.horizontal(|ui| {
        if ui
            .add_enabled(has_rig, egui::Button::new("Gen Blendshapes"))
            .clicked()
        {
            ed.rig.morph_status = Some(match ed.generate_node_blendshapes(sel) {
                Ok(names) => format!("{} blendshapes", names.len()),
                Err(e) => format!("error: {e}"),
            });
        }
    });

    if let Some(targets) = ed.rig_asset(sel).and_then(|a| a.morphs.as_ref()).map(|ms| {
        ms.targets
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), ms.weights.get(i).copied().unwrap_or(0.0)))
            .collect::<Vec<_>>()
    }) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 3.0);
            for preset in [
                EmotionPreset::Neutral,
                EmotionPreset::Smile,
                EmotionPreset::Talk,
                EmotionPreset::Angry,
            ] {
                if ui.button(preset.label()).clicked() {
                    ed.rig.morph_status = Some(match ed.apply_node_emotion(sel, preset) {
                        Ok(_) => format!("preset {}", preset.label()),
                        Err(e) => format!("error: {e}"),
                    });
                }
            }
        });

        let mut changed_weight: Option<(String, f32)> = None;
        for (name, mut w) in targets {
            let prev = w;
            if ui
                .add(
                    egui::Slider::new(&mut w, 0.0..=1.0)
                        .step_by(0.02)
                        .text(&name),
                )
                .changed()
                && (w - prev).abs() > 1e-4
            {
                changed_weight = Some((name, w));
            }
        }
        if let Some((nm, val)) = changed_weight {
            let _ = ed.set_node_morph_weights(sel, &[(nm, val)], false, None);
        }
    }

    // External .glb animation import & retargeting
    ui.add(egui::TextEdit::singleline(&mut ed.rig.import_glb_path).desired_width(f32::INFINITY));
    ui.horizontal(|ui| {
        if ui.button("Import .glb").clicked() {
            let p = PathBuf::from(&ed.rig.import_glb_path);
            ed.rig.morph_status = Some(match ed.import_glb_clips(&p) {
                Ok(names) => format!("imported {} clips", names.len()),
                Err(e) => format!("error: {e}"),
            });
        }
        if let Some((_, clips)) = &ed.rig.imported_rig {
            if !clips.is_empty() {
                ed.rig.selected_imported_clip = ed.rig.selected_imported_clip.min(clips.len() - 1);
                let cur_nm = clips[ed.rig.selected_imported_clip].name.clone();
                egui::ComboBox::from_id_salt("retarget_clip_pick")
                    .selected_text(cur_nm)
                    .width(78.0)
                    .show_ui(ui, |ui| {
                        for (idx, c) in clips.iter().enumerate() {
                            ui.selectable_value(&mut ed.rig.selected_imported_clip, idx, &c.name);
                        }
                    });
            }
        }
    });

    let can_retarget = has_rig && ed.rig.imported_rig.is_some();
    ui.horizontal(|ui| {
        if ui
            .add_enabled(can_retarget, egui::Button::new("Retarget"))
            .clicked()
        {
            let fl = ed.rig.foot_lock;
            let gy = ed.rig.ground_y;
            ed.rig.morph_status = Some(
                match ed.retarget_node_clip(sel, None, HashMap::new(), fl, gy, None) {
                    Ok((nm, st)) => format!(
                        "retargeted '{nm}' ({}/{} bones, x{:.2})",
                        st.mapped_joints, st.target_joints, st.hip_scale
                    ),
                    Err(e) => format!("error: {e}"),
                },
            );
        }
        if ui
            .add_enabled(has_rig, egui::Button::new("Export Char .glb"))
            .clicked()
        {
            let p = PathBuf::from(&ed.rig.export_path);
            ed.rig.morph_status = Some(match ed.export_character_glb(sel, &p, aspect) {
                Ok(bytes) => format!("char {} ({:.1} KB)", p.display(), bytes as f64 / 1024.0),
                Err(e) => format!("error: {e}"),
            });
        }
    });

    if let Some(s) = &ed.rig.morph_status {
        ui.label(RichText::new(s).small().color(Color32::from_gray(150)));
    }
}
