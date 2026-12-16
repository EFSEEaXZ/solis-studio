//! `RIG & ANIM` section of the Studio inspector: Auto-Rig, interactive `Obj / Pose / Rest /
//! Weight` viewport modes, live FK & 2-Bone IK controls, custom bone add/delete/symmetrize,
//! Weight Paint brush, Auto-Skin (LBS/DQS), Timeline & Dope Sheet toggle, clip crossfade
//! blending, Foot-Lock Game Pack, Attachment Sockets and Animated / Prefab `.glb` export.

use std::path::PathBuf;

use egui::{Color32, DragValue, RichText};
use solis_core::glam::Vec3;
use solis_rig::{RigPreset, SkinConfig, SkinMode, WeightBrushMode};

use crate::editor::rig::RigMode;
use crate::editor::Editor;
use crate::outliner::header;

pub fn rig_section(ui: &mut egui::Ui, ed: &mut Editor, aspect: f32) {
    header(ui, "RIG & ANIM");
    let Some(sel) = ed.selected.filter(|&i| i < ed.graph.nodes.len()) else {
        ui.label(
            RichText::new("Select a mesh to rig & animate")
                .small()
                .color(Color32::from_gray(140)),
        );
        return;
    };

    // 1. Preset selector + Auto-Rig
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("rig_preset")
            .selected_text(ed.rig.preset.label())
            .width(84.0)
            .show_ui(ui, |ui| {
                for p in RigPreset::ALL {
                    ui.selectable_value(&mut ed.rig.preset, p, p.label());
                }
            });
        if ui.button("Auto-Rig").clicked() {
            ed.rig.status = Some(match ed.auto_rig_node(sel, ed.rig.preset) {
                Ok(n) => format!("rigged ({n} joints)"),
                Err(e) => format!("error: {e}"),
            });
        }
    });

    let Some(info) = ed.rig_asset(sel).map(|a| {
        let j_names: Vec<String> = a.skeleton.joints.iter().map(|j| j.name.clone()).collect();
        let j_pos = a.skeleton.world_rest_positions();
        (
            a.skeleton.joints.len(),
            a.weights.is_some(),
            a.clips.iter().map(|c| c.name.clone()).collect::<Vec<_>>(),
            a.active_clip,
            a.active_duration(),
            a.time,
            a.skin_mode,
            j_names,
            j_pos,
        )
    }) else {
        if let Some(s) = &ed.rig.status {
            ui.label(RichText::new(s).small().color(Color32::from_gray(150)));
        }
        return;
    };

    let (
        joints,
        has_weights,
        clip_names,
        mut active_clip,
        duration,
        mut time,
        mut skin_mode,
        joint_names,
        joint_pos,
    ) = info;

    ui.label(
        RichText::new(format!(
            "{joints} joints · Skin: {} · {:.1} ms",
            if has_weights { "ok" } else { "none" },
            ed.rig.last_refit_ms
        ))
        .small()
        .monospace()
        .color(Color32::from_gray(175)),
    );

    // 2. Interactive Rig Mode strip (Object / Pose / Rest Edit / Weight Paint) + Timeline button
    ui.horizontal(|ui| {
        let cur_mode = ed.rig.mode;
        for m in RigMode::ALL {
            if ui.selectable_label(cur_mode == m, m.label()).clicked() {
                ed.set_rig_mode(m);
            }
        }
        if ui
            .selectable_label(ed.rig.timeline_open, "Timeline")
            .clicked()
        {
            ed.rig.timeline_open = !ed.rig.timeline_open;
        }
    });

    // 3. Joint selector (shared across Pose / RestEdit / WeightPaint)
    if !joint_names.is_empty() {
        ed.rig.selected_joint = ed.rig.selected_joint.min(joint_names.len() - 1);
        let j_idx = ed.rig.selected_joint;
        let j_label = joint_names[j_idx].clone();
        ui.horizontal(|ui| {
            ui.label(RichText::new("Bone").small());
            egui::ComboBox::from_id_salt("rig_joint")
                .selected_text(j_label)
                .width(120.0)
                .show_ui(ui, |ui| {
                    for (idx, name) in joint_names.iter().enumerate() {
                        ui.selectable_value(&mut ed.rig.selected_joint, idx, name);
                    }
                });
        });

        match ed.rig.mode {
            RigMode::Pose => {
                ui.horizontal_wrapped(|ui| {
                    ui.toggle_value(&mut ed.rig.ik_drag, "IK Move (K)");
                    ui.toggle_value(&mut ed.rig.auto_key, "Auto-Key");
                });
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button("Key (I)").clicked() {
                        ed.rig.status = Some(match ed.rig_key_pose(sel, Some(&[j_idx]), None) {
                            Ok(n) => format!("keyed {n} bone"),
                            Err(e) => format!("error: {e}"),
                        });
                    }
                    if ui.small_button("KeyAll").clicked() {
                        ed.rig.status = Some(match ed.rig_key_pose(sel, None, None) {
                            Ok(n) => format!("keyed {n} bones"),
                            Err(e) => format!("error: {e}"),
                        });
                    }
                    if ui.small_button("Mirror").clicked() {
                        ed.rig.status = Some(match ed.rig_mirror_pose(sel) {
                            Ok(()) => "mirrored pose".to_owned(),
                            Err(e) => format!("error: {e}"),
                        });
                    }
                    if ui.small_button("Reset").clicked() {
                        let _ = ed.rig_reset_pose(sel);
                    }
                });
                ui.horizontal(|ui| {
                    if ui.small_button("Copy").clicked() && ed.rig_copy_pose(sel) {
                        ed.rig.status = Some("copied pose".to_owned());
                    }
                    let has_copy = ed.rig.copied_pose.is_some();
                    if ui
                        .add_enabled(has_copy, egui::Button::new("Paste").small())
                        .clicked()
                    {
                        let _ = ed.rig_paste_pose(sel, false);
                    }
                    if ui
                        .add_enabled(has_copy, egui::Button::new("Paste M").small())
                        .clicked()
                    {
                        let _ = ed.rig_paste_pose(sel, true);
                    }
                });
                ui.label(
                    RichText::new("Click bone · G IK-drag · R FK-rotate · I key")
                        .small()
                        .color(Color32::from_gray(130)),
                );
            }
            RigMode::RestEdit | RigMode::Object => {
                let mut jp = joint_pos[j_idx].to_array();
                let prev = jp;
                ui.horizontal(|ui| {
                    for (axis, lbl) in ["X", "Y", "Z"].iter().enumerate() {
                        ui.label(RichText::new(*lbl).small());
                        ui.add(DragValue::new(&mut jp[axis]).speed(0.005).max_decimals(3));
                    }
                });
                if jp != prev {
                    if let Err(e) =
                        ed.move_rig_joint(sel, j_idx, Vec3::from(jp), ed.rig.move_children)
                    {
                        ed.rig.status = Some(format!("error: {e}"));
                    }
                }
                if ed.rig.mode == RigMode::RestEdit {
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut ed.rig.move_children, "Children");
                        ui.checkbox(&mut ed.rig.sym_x, "SymX");
                    });
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut ed.rig.new_bone_name)
                                .desired_width(82.0),
                        );
                        if ui.small_button("+Bone").clicked() {
                            let nm = ed.rig.new_bone_name.clone();
                            let pos = joint_pos[j_idx] + Vec3::new(0.0, 0.12, 0.0);
                            ed.rig.status =
                                Some(match ed.rig_add_bone(sel, Some(j_idx), &nm, pos) {
                                    Ok(idx) => format!("added bone #{idx}"),
                                    Err(e) => format!("error: {e}"),
                                });
                        }
                        if ui.small_button("Del").clicked() {
                            ed.rig.status = Some(match ed.rig_remove_bone(sel, j_idx) {
                                Ok(()) => "removed bone".to_owned(),
                                Err(e) => format!("error: {e}"),
                            });
                        }
                        if ui
                            .small_button("Sym")
                            .on_hover_text("Mirror .L -> .R")
                            .clicked()
                        {
                            ed.rig.status = Some(match ed.rig_symmetrize_bones(sel) {
                                Ok(n) => format!("mirrored {n} bone(s)"),
                                Err(e) => format!("error: {e}"),
                            });
                        }
                    });
                }
            }
            RigMode::WeightPaint => {
                ui.horizontal(|ui| {
                    for bm in WeightBrushMode::ALL {
                        ui.selectable_value(&mut ed.rig.weight_mode, bm, bm.label());
                    }
                    ui.toggle_value(&mut ed.rig.sym_x, "SymX");
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Rad").small());
                    ui.add(
                        DragValue::new(&mut ed.rig.weight_radius)
                            .speed(0.005)
                            .range(0.01..=1.5)
                            .max_decimals(3),
                    );
                    ui.label(RichText::new("Str").small());
                    ui.add(
                        DragValue::new(&mut ed.rig.weight_strength)
                            .speed(0.02)
                            .range(0.02..=1.0)
                            .max_decimals(2),
                    );
                });
                ui.label(
                    RichText::new("Drag mesh to paint · Ctrl Sub · Shift Smooth · [ ] Rad")
                        .small()
                        .color(Color32::from_gray(130)),
                );
            }
        }
    }

    // 4. Auto-Skin + LBS/DQS mode
    ui.horizontal(|ui| {
        if ui.button("Auto-Skin").clicked() {
            ed.rig.status = Some(match ed.skin_rig_node(sel, &SkinConfig::default()) {
                Ok(st) => format!(
                    "skinned ({:.0} ms, {:.1} avg inf)",
                    st.elapsed_ms, st.avg_influences
                ),
                Err(e) => format!("error: {e}"),
            });
        }
        let prev_mode = skin_mode;
        egui::ComboBox::from_id_salt("rig_skin_mode")
            .selected_text(skin_mode.label())
            .width(54.0)
            .show_ui(ui, |ui| {
                for m in SkinMode::ALL {
                    ui.selectable_value(&mut skin_mode, m, m.label());
                }
            });
        if skin_mode != prev_mode {
            ed.rig.skin_mode = skin_mode;
            if has_weights {
                let _ = ed.rig_scrub_live(sel, None, time, Some(skin_mode));
            }
        }
    });

    // 5. Clip picker + Play / Pause / Reset + Scrubber + Crossfade Blend
    if !clip_names.is_empty() {
        let cur_name = clip_names
            .get(active_clip)
            .map_or("Clip", String::as_str)
            .to_owned();
        let prev_clip = active_clip;
        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt("rig_clip")
                .selected_text(&cur_name)
                .width(74.0)
                .show_ui(ui, |ui| {
                    for (idx, name) in clip_names.iter().enumerate() {
                        ui.selectable_value(&mut active_clip, idx, name);
                    }
                });
            let is_playing = ed.rig.playing && ed.rig.play_node == Some(sel);
            let play_label = if is_playing { "Pause" } else { "Play" };
            if ui
                .add_enabled(has_weights, egui::Button::new(play_label))
                .clicked()
            {
                if let Err(e) = ed.rig_set_playing(sel, !is_playing) {
                    ed.rig.status = Some(format!("error: {e}"));
                }
            }
            if ui
                .add_enabled(has_weights, egui::Button::new("0"))
                .on_hover_text("Reset time to 0")
                .clicked()
            {
                let _ = ed.rig_set_playing(sel, false);
                let _ = ed.rig_scrub_live(sel, Some(active_clip), 0.0, None);
            }
        });
        if active_clip != prev_clip && has_weights {
            let _ = ed.rig_scrub_live(sel, Some(active_clip), 0.0, None);
        }

        let prev_time = time;
        ui.add_enabled_ui(has_weights, |ui| {
            ui.add(
                egui::Slider::new(&mut time, 0.0..=duration)
                    .step_by(0.01)
                    .text("t"),
            );
        });
        if (time - prev_time).abs() > 1e-5 && has_weights {
            let _ = ed.rig_set_playing(sel, false);
            let _ = ed.rig_scrub_live(sel, Some(active_clip), time, None);
        }

        if clip_names.len() >= 2 {
            egui::CollapsingHeader::new(RichText::new("Clip Crossfade / Blend").small())
                .default_open(false)
                .show(ui, |ui| {
                    ed.rig.blend_clip = ed.rig.blend_clip.min(clip_names.len() - 1);
                    let tgt_name = clip_names[ed.rig.blend_clip].clone();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("To").small());
                        egui::ComboBox::from_id_salt("rig_blend_to")
                            .selected_text(&tgt_name)
                            .width(88.0)
                            .show_ui(ui, |ui| {
                                for (idx, nm) in clip_names.iter().enumerate() {
                                    ui.selectable_value(&mut ed.rig.blend_clip, idx, nm);
                                }
                            });
                    });
                    let prev_a = ed.rig.blend_alpha;
                    ui.add(egui::Slider::new(&mut ed.rig.blend_alpha, 0.0..=1.0).text("α"));
                    if (ed.rig.blend_alpha - prev_a).abs() > 1e-4 && has_weights {
                        let _ = ed.rig_scrub_live(sel, Some(active_clip), time, None);
                    }
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Dur").small());
                        ui.add(
                            DragValue::new(&mut ed.rig.blend_duration)
                                .speed(0.02)
                                .range(0.05..=5.0)
                                .max_decimals(2),
                        );
                        if ui.small_button("Bake Blend").clicked() {
                            let to = ed.rig.blend_clip;
                            let dur = ed.rig.blend_duration;
                            ed.rig.blend_alpha = 0.0;
                            ed.rig.status =
                                Some(match ed.rig_blend_clips(sel, active_clip, to, None, dur) {
                                    Ok(ci) => format!("baked transition clip #{ci}"),
                                    Err(e) => format!("error: {e}"),
                                });
                        }
                    });
                });
        }
    }

    ui.horizontal(|ui| {
        ui.checkbox(&mut ed.rig.show_skeleton, "Skeleton");
        ui.checkbox(&mut ed.rig.show_sockets, "Sockets");
    });

    // 6. Game Pack & Foot-Lock
    ui.horizontal(|ui| {
        if ui
            .checkbox(&mut ed.rig.foot_lock, "Foot-Lock")
            .on_hover_text("Clamp feet >= ground_y and lock stance")
            .changed()
            && has_weights
        {
            let _ = ed.rig_scrub_live(sel, Some(active_clip), time, None);
        }
        ui.label(RichText::new("Y").small());
        if ui
            .add(
                DragValue::new(&mut ed.rig.ground_y)
                    .speed(0.01)
                    .max_decimals(3),
            )
            .changed()
            && has_weights
        {
            let _ = ed.rig_scrub_live(sel, Some(active_clip), time, None);
        }
    });
    if ui
        .button("Bake Game Pack")
        .on_hover_text("Bake Run, Jump, AttackSlash, HitReact, Death via IK + Foot-Lock")
        .clicked()
    {
        let fl = ed.rig.foot_lock;
        let gy = ed.rig.ground_y;
        ed.rig.status = Some(match ed.bake_rig_game_pack(sel, &[], fl, gy) {
            Ok(names) => format!("baked {} clips", names.len()),
            Err(e) => format!("error: {e}"),
        });
    }

    // 7. Attachment Sockets
    let sock_info = ed.rig_asset(sel).map(|a| {
        let names: Vec<String> = a.sockets.iter().map(|s| s.name.clone()).collect();
        let atts: Vec<(String, usize)> = a
            .attachments
            .iter()
            .map(|at| (at.socket_name.clone(), at.child_node))
            .collect();
        (names, atts)
    });
    if let Some((sock_names, atts)) = sock_info {
        if !sock_names.is_empty() {
            ed.rig.selected_socket = ed.rig.selected_socket.min(sock_names.len() - 1);
            let s_name = sock_names[ed.rig.selected_socket].clone();
            let other_nodes: Vec<(usize, String)> = ed
                .graph
                .nodes
                .iter()
                .enumerate()
                .filter(|(idx, n)| *idx != sel && n.visible)
                .map(|(idx, n)| (idx, n.name.clone()))
                .collect();
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("rig_socket")
                    .selected_text(&s_name)
                    .width(96.0)
                    .show_ui(ui, |ui| {
                        for (idx, nm) in sock_names.iter().enumerate() {
                            ui.selectable_value(&mut ed.rig.selected_socket, idx, nm);
                        }
                    });
                if !other_nodes.is_empty() {
                    if !other_nodes
                        .iter()
                        .any(|(idx, _)| *idx == ed.rig.attach_target)
                    {
                        ed.rig.attach_target = other_nodes[0].0;
                    }
                    let tgt_label = other_nodes
                        .iter()
                        .find(|(idx, _)| *idx == ed.rig.attach_target)
                        .map_or("", |(_, nm)| nm.as_str())
                        .to_owned();
                    egui::ComboBox::from_id_salt("rig_attach_node")
                        .selected_text(tgt_label)
                        .width(68.0)
                        .show_ui(ui, |ui| {
                            for (idx, nm) in &other_nodes {
                                ui.selectable_value(&mut ed.rig.attach_target, *idx, nm);
                            }
                        });
                }
            });
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(!other_nodes.is_empty(), egui::Button::new("Attach"))
                    .clicked()
                {
                    let tgt = ed.rig.attach_target;
                    ed.rig.status = Some(match ed.attach_to_rig_socket(sel, &s_name, tgt, None) {
                        Ok(()) => format!("attached to {s_name}"),
                        Err(e) => format!("error: {e}"),
                    });
                }
                let is_attached = atts.iter().any(|(sn, _)| sn == &s_name);
                if ui
                    .add_enabled(is_attached, egui::Button::new("Detach"))
                    .clicked()
                {
                    ed.rig.status = Some(match ed.detach_rig_socket(sel, &s_name) {
                        Ok(true) => format!("detached {s_name}"),
                        Ok(false) => "none".to_owned(),
                        Err(e) => format!("error: {e}"),
                    });
                }
            });
        }
    }

    // 8. Export Animated / Prefab .glb
    ui.add(egui::TextEdit::singleline(&mut ed.rig.export_path).desired_width(f32::INFINITY));
    ui.horizontal(|ui| {
        if ui
            .add_enabled(has_weights, egui::Button::new("Export Anim .glb"))
            .clicked()
        {
            let p = PathBuf::from(&ed.rig.export_path);
            ed.rig.status = Some(match ed.export_animated_node_glb(sel, &p, aspect) {
                Ok(bytes) => format!("wrote {} ({:.1} KB)", p.display(), bytes as f64 / 1024.0),
                Err(e) => format!("error: {e}"),
            });
        }
        if ui
            .add_enabled(has_weights, egui::Button::new("Prefab .glb"))
            .on_hover_text("Export skinned mesh + multi-clips + sockets + attachments + -colonly")
            .clicked()
        {
            let p = PathBuf::from(&ed.rig.export_path);
            ed.rig.status = Some(
                match ed.export_game_prefab(sel, &p, true, true, true, aspect) {
                    Ok(bytes) => {
                        format!("prefab {} ({:.1} KB)", p.display(), bytes as f64 / 1024.0)
                    }
                    Err(e) => format!("error: {e}"),
                },
            );
        }
    });

    if let Some(s) = &ed.rig.status {
        ui.label(RichText::new(s).small().color(Color32::from_gray(150)));
    }
}
