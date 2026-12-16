//! Built-in Timeline & Dope Sheet window (`egui::Window`): transport bar, clip switcher,
//! `Key Sel / Key All / Del Key`, `Auto-Key`, `Linear / Cubic / Step` interpolation,
//! interactive playhead scrubbing and horizontal keyframe diamond retiming.

use egui::{Color32, DragValue, Pos2, Rect, RichText, Stroke, Vec2};
use solis_rig::Interpolation;

use crate::editor::Editor;

#[derive(Debug, Clone, Copy, PartialEq)]
struct KeyDrag {
    joint: Option<usize>,
    orig_t: f32,
    cur_t: f32,
}

fn draw_diamond(painter: &egui::Painter, c: Pos2, r: f32, fill: Color32, stroke: Stroke) {
    let pts = vec![
        Pos2::new(c.x, c.y - r),
        Pos2::new(c.x + r, c.y),
        Pos2::new(c.x, c.y + r),
        Pos2::new(c.x - r, c.y),
    ];
    painter.add(egui::Shape::convex_polygon(pts, fill, stroke));
}

/// Renders the floating Timeline & Dope Sheet window when `ed.rig.timeline_open` is true.
pub fn draw_window(ctx: &egui::Context, ed: &mut Editor) {
    if !ed.rig.timeline_open {
        return;
    }
    let mut open = ed.rig.timeline_open;

    let default_pos = Pos2::new(10.0, (ctx.screen_rect().bottom() - 225.0).max(48.0));
    let Some(sel) = ed.selected.filter(|&i| i < ed.graph.nodes.len()) else {
        egui::Window::new("Timeline & Dope Sheet")
            .open(&mut open)
            .default_pos(default_pos)
            .default_size([760.0, 210.0])
            .resizable(true)
            .show(ctx, |ui| {
                ui.label(
                    RichText::new("Select a rigged mesh to edit keyframes & timeline")
                        .color(Color32::from_gray(150)),
                );
            });
        ed.rig.timeline_open = open;
        return;
    };

    let Some(snapshot) = ed.rig_asset(sel).map(|a| {
        let clip_names: Vec<String> = a.clips.iter().map(|c| c.name.clone()).collect();
        let ci = a.active_clip.min(a.clips.len().saturating_sub(1));
        let (duration, looping, all_keys, interp, joint_rows) = if let Some(c) = a.clips.get(ci) {
            let interp = c
                .channels
                .first()
                .map_or(ed.rig.interp, |ch| ch.interpolation);
            let mut rows = Vec::new();
            for (ji, j) in a.skeleton.joints.iter().enumerate() {
                let ks = c.joint_keyframe_times(ji);
                if !ks.is_empty() || ji == ed.rig.selected_joint {
                    rows.push((ji, j.name.clone(), ks));
                }
            }
            (
                c.duration.max(0.05),
                c.looping,
                c.keyframe_times(),
                interp,
                rows,
            )
        } else {
            (1.0, true, Vec::new(), ed.rig.interp, Vec::new())
        };
        (
            a.weights.is_some(),
            clip_names,
            ci,
            a.time,
            duration,
            looping,
            all_keys,
            interp,
            joint_rows,
            ed.graph.nodes[sel].name.clone(),
        )
    }) else {
        egui::Window::new("Timeline & Dope Sheet")
            .open(&mut open)
            .default_pos(default_pos)
            .default_size([760.0, 210.0])
            .resizable(true)
            .show(ctx, |ui| {
                ui.label(
                    RichText::new("Selected object has no rig — run Auto-Rig in the Rig tab")
                        .color(Color32::from_gray(150)),
                );
            });
        ed.rig.timeline_open = open;
        return;
    };

    let (
        has_weights,
        clip_names,
        mut active_clip,
        cur_time,
        mut duration,
        mut looping,
        all_keys,
        mut interp,
        joint_rows,
        node_name,
    ) = snapshot;

    enum TimelineAct {
        None,
        Scrub(f32),
        SwitchClip(usize),
        TogglePlay,
        KeySel,
        KeyAll,
        DelKey {
            joint: Option<usize>,
            time: f32,
        },
        MoveKey {
            joint: Option<usize>,
            old_t: f32,
            new_t: f32,
        },
        NewClip,
        DupClip,
        MirrorClip,
        DelClip,
        SetProps {
            dur: Option<f32>,
            looping: Option<bool>,
            interp: Option<Interpolation>,
        },
        SelectJoint(usize),
    }

    let mut act = TimelineAct::None;
    let is_playing = ed.rig.playing && ed.rig.play_node == Some(sel);
    let sel_joint = ed.rig.selected_joint;

    // Persist active diamond drag across frames in egui temp memory.
    let drag_id = egui::Id::new("solis_timeline_key_drag");
    let mut key_drag: Option<KeyDrag> = ctx.data_mut(|d| d.get_temp(drag_id));

    egui::Window::new(format!("Timeline & Dope Sheet — {node_name}"))
        .id(egui::Id::new("solis_timeline_window"))
        .open(&mut open)
        .default_pos(default_pos)
        .default_size([820.0, 215.0])
        .resizable(true)
        .show(ctx, |ui| {
            // Row 1: Clip management + Transport + Keying
            ui.horizontal_wrapped(|ui| {
                let prev_clip = active_clip;
                let cname = clip_names
                    .get(active_clip)
                    .map_or("Clip", String::as_str)
                    .to_owned();
                egui::ComboBox::from_id_salt("tl_clip")
                    .selected_text(&cname)
                    .width(96.0)
                    .show_ui(ui, |ui| {
                        for (i, nm) in clip_names.iter().enumerate() {
                            ui.selectable_value(&mut active_clip, i, nm);
                        }
                    });
                if active_clip != prev_clip {
                    act = TimelineAct::SwitchClip(active_clip);
                }
                if ui.small_button("+New").clicked() {
                    act = TimelineAct::NewClip;
                }
                if ui.small_button("Dup").clicked() {
                    act = TimelineAct::DupClip;
                }
                if ui
                    .small_button("Mir")
                    .on_hover_text("Mirror clip L↔R")
                    .clicked()
                {
                    act = TimelineAct::MirrorClip;
                }
                if clip_names.len() > 1 && ui.small_button("Del").clicked() {
                    act = TimelineAct::DelClip;
                }
                ui.separator();

                if ui.small_button("|<").clicked() {
                    act = TimelineAct::Scrub(0.0);
                }
                if ui.small_button("<Key").clicked() {
                    if let Some(&prev) = all_keys.iter().rev().find(|&&k| k < cur_time - 1e-3) {
                        act = TimelineAct::Scrub(prev);
                    }
                }
                if ui
                    .add_enabled(
                        has_weights,
                        egui::Button::new(if is_playing { "Pause" } else { "Play" }),
                    )
                    .clicked()
                {
                    act = TimelineAct::TogglePlay;
                }
                if ui.small_button("Key>").clicked() {
                    if let Some(&next) = all_keys.iter().find(|&&k| k > cur_time + 1e-3) {
                        act = TimelineAct::Scrub(next);
                    }
                }
                if ui.small_button(">|").clicked() {
                    act = TimelineAct::Scrub(duration);
                }
                ui.separator();

                if ui.small_button("Key Sel (I)").clicked() {
                    act = TimelineAct::KeySel;
                }
                if ui.small_button("Key All").clicked() {
                    act = TimelineAct::KeyAll;
                }
                if ui.small_button("Del Key").clicked() {
                    act = TimelineAct::DelKey {
                        joint: None,
                        time: cur_time,
                    };
                }
                ui.toggle_value(&mut ed.rig.auto_key, "Auto-Key");
            });

            // Row 2: Time readout, Duration, Loop, Speed, Interpolation
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("t = {cur_time:.2}s / {duration:.2}s"))
                        .small()
                        .monospace()
                        .color(Color32::from_gray(200)),
                );
                let prev_dur = duration;
                ui.label(RichText::new("Dur").small());
                ui.add(
                    DragValue::new(&mut duration)
                        .speed(0.05)
                        .range(0.05..=30.0)
                        .max_decimals(2),
                );
                let prev_loop = looping;
                ui.checkbox(&mut looping, "Loop");

                ui.label(RichText::new("Spd").small());
                ui.add(
                    DragValue::new(&mut ed.rig.speed)
                        .speed(0.05)
                        .range(0.1..=4.0)
                        .suffix("x")
                        .max_decimals(2),
                );

                let prev_interp = interp;
                egui::ComboBox::from_id_salt("tl_interp")
                    .selected_text(interp.label())
                    .width(64.0)
                    .show_ui(ui, |ui| {
                        for m in Interpolation::ALL {
                            ui.selectable_value(&mut interp, m, m.label());
                        }
                    });
                if (duration - prev_dur).abs() > 1e-4
                    || looping != prev_loop
                    || interp != prev_interp
                {
                    ed.rig.interp = interp;
                    act = TimelineAct::SetProps {
                        dur: ((duration - prev_dur).abs() > 1e-4).then_some(duration),
                        looping: (looping != prev_loop).then_some(looping),
                        interp: (interp != prev_interp).then_some(interp),
                    };
                }
            });

            ui.separator();

            // Dope Sheet Canvas
            let label_w = 112.0f32;
            let row_h = 20.0f32;
            let ruler_h = 20.0f32;
            let total_rows = 1 + joint_rows.len();
            let content_h = (ruler_h + total_rows as f32 * row_h + 6.0).max(90.0);

            egui::ScrollArea::vertical()
                .id_salt("tl_dopesheet_scroll")
                .max_height((ui.available_height() - 4.0).max(80.0))
                .show(ui, |ui| {
                    let avail_w = ui.available_width().max(260.0);
                    let (rect, resp) = ui.allocate_exact_size(
                        Vec2::new(avail_w, content_h),
                        egui::Sense::click_and_drag(),
                    );
                    let painter = ui.painter_at(rect);
                    painter.rect_filled(rect, 2.0, Color32::from_gray(26));

                    let track_left = rect.left() + label_w;
                    let track_right = rect.right() - 10.0;
                    let track_w = (track_right - track_left).max(60.0);
                    let t_to_x = |t: f32| track_left + (t / duration).clamp(0.0, 1.0) * track_w;
                    let x_to_t = |x: f32| ((x - track_left) / track_w).clamp(0.0, 1.0) * duration;

                    // Ruler bar background & ticks
                    let ruler_rect =
                        Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.top() + ruler_h));
                    painter.rect_filled(ruler_rect, 0.0, Color32::from_gray(36));
                    let ticks = 10usize;
                    for k in 0..=ticks {
                        let u = k as f32 / ticks as f32;
                        let x = track_left + u * track_w;
                        painter.line_segment(
                            [Pos2::new(x, rect.top() + 4.0), Pos2::new(x, rect.bottom())],
                            Stroke::new(1.0_f32, Color32::from_gray(44)),
                        );
                        painter.text(
                            Pos2::new(x + 2.0, rect.top() + 3.0),
                            egui::Align2::LEFT_TOP,
                            format!("{:.2}", u * duration),
                            egui::FontId::monospace(10.0),
                            Color32::from_gray(150),
                        );
                    }

                    // Summary row (row 0) + Per-joint rows
                    let sum_y = rect.top() + ruler_h;
                    painter.rect_filled(
                        Rect::from_min_max(
                            Pos2::new(rect.left(), sum_y),
                            Pos2::new(rect.right(), sum_y + row_h),
                        ),
                        0.0,
                        Color32::from_gray(33),
                    );
                    painter.text(
                        Pos2::new(rect.left() + 6.0, sum_y + 4.0),
                        egui::Align2::LEFT_TOP,
                        "Summary",
                        egui::FontId::proportional(11.5),
                        Color32::from_rgb(235, 198, 92),
                    );
                    for &kt in &all_keys {
                        let dt = key_drag
                            .filter(|d| d.joint.is_none() && (d.orig_t - kt).abs() < 1e-3)
                            .map_or(kt, |d| d.cur_t);
                        draw_diamond(
                            &painter,
                            Pos2::new(t_to_x(dt), sum_y + row_h * 0.5),
                            4.5,
                            Color32::from_rgb(245, 192, 68),
                            Stroke::new(1.0_f32, Color32::from_gray(24)),
                        );
                    }

                    for (ri, (ji, jname, keys)) in joint_rows.iter().enumerate() {
                        let ry = sum_y + (ri + 1) as f32 * row_h;
                        let is_sel = *ji == sel_joint;
                        let bg = if is_sel {
                            Color32::from_rgba_unmultiplied(64, 118, 178, 55)
                        } else if ri % 2 == 1 {
                            Color32::from_gray(30)
                        } else {
                            Color32::from_gray(26)
                        };
                        painter.rect_filled(
                            Rect::from_min_max(
                                Pos2::new(rect.left(), ry),
                                Pos2::new(rect.right(), ry + row_h),
                            ),
                            0.0,
                            bg,
                        );
                        painter.text(
                            Pos2::new(rect.left() + 8.0, ry + 4.0),
                            egui::Align2::LEFT_TOP,
                            jname,
                            egui::FontId::proportional(11.0),
                            if is_sel {
                                Color32::from_rgb(120, 224, 255)
                            } else {
                                Color32::from_gray(185)
                            },
                        );
                        for &kt in keys {
                            let dt = key_drag
                                .filter(|d| {
                                    (d.joint == Some(*ji) || d.joint.is_none())
                                        && (d.orig_t - kt).abs() < 1e-3
                                })
                                .map_or(kt, |d| d.cur_t);
                            draw_diamond(
                                &painter,
                                Pos2::new(t_to_x(dt), ry + row_h * 0.5),
                                4.0,
                                if is_sel {
                                    Color32::from_rgb(80, 224, 255)
                                } else {
                                    Color32::from_rgb(228, 152, 60)
                                },
                                Stroke::new(1.0_f32, Color32::from_gray(24)),
                            );
                        }
                    }

                    // Label column divider
                    painter.line_segment(
                        [
                            Pos2::new(track_left, rect.top()),
                            Pos2::new(track_left, rect.bottom()),
                        ],
                        Stroke::new(1.0_f32, Color32::from_gray(58)),
                    );

                    // Red Playhead line + top marker
                    let px = t_to_x(cur_time);
                    painter.line_segment(
                        [Pos2::new(px, rect.top()), Pos2::new(px, rect.bottom())],
                        Stroke::new(1.8_f32, Color32::from_rgb(238, 76, 68)),
                    );
                    painter.rect_filled(
                        Rect::from_center_size(
                            Pos2::new(px, rect.top() + 8.0),
                            Vec2::new(8.0, 12.0),
                        ),
                        1.5,
                        Color32::from_rgb(238, 76, 68),
                    );

                    // Pointer interactions: label click, diamond drag, ruler/track scrub.
                    if let Some(pos) = resp.interact_pointer_pos() {
                        if resp.clicked() && pos.x < track_left && pos.y >= sum_y + row_h {
                            let ri = ((pos.y - (sum_y + row_h)) / row_h) as usize;
                            if let Some((ji, _, _)) = joint_rows.get(ri) {
                                act = TimelineAct::SelectJoint(*ji);
                            }
                        } else if resp.drag_started() && pos.x >= track_left {
                            if pos.y >= sum_y {
                                // Hit-test keyframe diamonds first.
                                let row = ((pos.y - sum_y) / row_h) as usize;
                                let hit = if row == 0 {
                                    all_keys
                                        .iter()
                                        .copied()
                                        .find(|&kt| (t_to_x(kt) - pos.x).abs() <= 7.0)
                                        .map(|kt| (None, kt))
                                } else {
                                    joint_rows.get(row - 1).and_then(|(ji, _, ks)| {
                                        ks.iter()
                                            .copied()
                                            .find(|&kt| (t_to_x(kt) - pos.x).abs() <= 7.0)
                                            .map(|kt| (Some(*ji), kt))
                                    })
                                };
                                if let Some((joint, orig_t)) = hit {
                                    key_drag = Some(KeyDrag {
                                        joint,
                                        orig_t,
                                        cur_t: orig_t,
                                    });
                                } else {
                                    act = TimelineAct::Scrub(x_to_t(pos.x));
                                }
                            } else {
                                act = TimelineAct::Scrub(x_to_t(pos.x));
                            }
                        } else if resp.dragged() && pos.x >= track_left {
                            if let Some(kd) = &mut key_drag {
                                kd.cur_t = x_to_t(pos.x);
                            } else {
                                act = TimelineAct::Scrub(x_to_t(pos.x));
                            }
                        } else if resp.clicked() && pos.x >= track_left {
                            act = TimelineAct::Scrub(x_to_t(pos.x));
                        }
                    }
                    if resp.drag_stopped() {
                        if let Some(kd) = key_drag.take() {
                            if (kd.cur_t - kd.orig_t).abs() > 1e-3 {
                                act = TimelineAct::MoveKey {
                                    joint: kd.joint,
                                    old_t: kd.orig_t,
                                    new_t: kd.cur_t,
                                };
                            }
                        }
                    }
                });
        });

    ctx.data_mut(|d| {
        if let Some(kd) = key_drag {
            d.insert_temp(drag_id, kd);
        } else {
            d.remove::<KeyDrag>(drag_id);
        }
    });

    ed.rig.timeline_open = open;

    match act {
        TimelineAct::None => {}
        TimelineAct::Scrub(t) => {
            let _ = ed.rig_set_playing(sel, false);
            if has_weights {
                let _ = ed.rig_scrub_live(sel, Some(active_clip), t, None);
            } else {
                let _ = ed.set_rig_time(sel, Some(active_clip), t, None, Some(false));
            }
        }
        TimelineAct::SwitchClip(ci) => {
            if has_weights {
                let _ = ed.rig_scrub_live(sel, Some(ci), 0.0, None);
            } else {
                let _ = ed.set_rig_time(sel, Some(ci), 0.0, None, Some(false));
            }
        }
        TimelineAct::TogglePlay => {
            let _ = ed.rig_set_playing(sel, !is_playing);
        }
        TimelineAct::KeySel => {
            let j = ed.rig.selected_joint;
            ed.rig.status = Some(match ed.rig_key_pose(sel, Some(&[j]), None) {
                Ok(n) => format!("keyed {n} bone at {cur_time:.2}s"),
                Err(e) => format!("error: {e}"),
            });
        }
        TimelineAct::KeyAll => {
            ed.rig.status = Some(match ed.rig_key_pose(sel, None, None) {
                Ok(n) => format!("keyed {n} bones at {cur_time:.2}s"),
                Err(e) => format!("error: {e}"),
            });
        }
        TimelineAct::DelKey { joint, time } => {
            ed.rig.status = Some(match ed.rig_delete_keyframe(sel, joint, time, 0.02) {
                Ok(n) => format!("removed {n} keys"),
                Err(e) => format!("error: {e}"),
            });
        }
        TimelineAct::MoveKey {
            joint,
            old_t,
            new_t,
        } => {
            ed.rig.status = Some(match ed.rig_move_keyframe(sel, joint, old_t, new_t, 0.02) {
                Ok(n) => format!("moved {n} keys to {new_t:.2}s"),
                Err(e) => format!("error: {e}"),
            });
        }
        TimelineAct::NewClip => {
            let nm = format!("Clip_{}", clip_names.len() + 1);
            ed.rig.status = Some(match ed.create_rig_clip(sel, &nm, None, 1.0, true) {
                Ok(_) => format!("created {nm}"),
                Err(e) => format!("error: {e}"),
            });
        }
        TimelineAct::DupClip => {
            ed.rig.status = Some(match ed.rig_duplicate_clip(sel, active_clip) {
                Ok(_) => "duplicated clip".to_owned(),
                Err(e) => format!("error: {e}"),
            });
        }
        TimelineAct::MirrorClip => {
            ed.rig.status = Some(match ed.rig_mirror_clip(sel, active_clip) {
                Ok(_) => "mirrored clip (L↔R)".to_owned(),
                Err(e) => format!("error: {e}"),
            });
        }
        TimelineAct::DelClip => {
            ed.rig.status = Some(match ed.rig_delete_clip(sel, active_clip) {
                Ok(()) => "deleted clip".to_owned(),
                Err(e) => format!("error: {e}"),
            });
        }
        TimelineAct::SetProps {
            dur,
            looping,
            interp,
        } => {
            let _ = ed.rig_set_clip_props(sel, active_clip, dur, looping, interp);
        }
        TimelineAct::SelectJoint(ji) => {
            ed.rig.selected_joint = ji;
        }
    }
}
