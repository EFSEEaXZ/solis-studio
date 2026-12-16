//! Polygonal Edit Mode inspector section: direct quad generators (Primitives, Lathe,
//! 2D Extrude, 3D Curve Sweep), non-destructive `PolyModifier` stack (Mirror, Subsurf,
//! Solidify, Array, Bevel), Vertex/Edge/Face/Loop/Ring selection, Knife, Proportional,
//! Symmetry X, UV Seams, Extrude, Inset, Bevel, Loop Cut, Catmull-Clark, Merge and Bridge.

use egui::{Color32, DragValue, RichText};
use solis_core::glam::{Quat, Vec3};
use solis_gamedev::UvConfig;
use solis_model::{PolyModifier, CURVE_PRESETS, EXTRUDE_PRESETS, LATHE_PRESETS};

use crate::editor::poly::{PolySelectMode, POLY_PRIMS};
use crate::editor::Editor;
use crate::outliner::header;

fn report(ed: &mut Editor, r: Result<String, String>) {
    ed.poly.status = Some(match r {
        Ok(s) => s,
        Err(e) => format!("error: {e}"),
    });
}

fn modifiers_ui(ui: &mut egui::Ui, ed: &mut Editor, sel: usize) {
    let mut mods = ed.poly_modifiers(sel).to_vec();
    let header_title = if mods.is_empty() {
        "POLY MODIFIERS".to_owned()
    } else {
        format!("POLY MODIFIERS ({})", mods.len())
    };
    egui::CollapsingHeader::new(RichText::new(header_title).strong().small())
        .default_open(!mods.is_empty())
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui.small_button("+Mir").clicked() {
                    let r = ed
                        .poly_add_modifier(
                            sel,
                            PolyModifier::Mirror {
                                axis: 0,
                                merge_dist: 1e-3,
                                clip: true,
                            },
                        )
                        .map(|n| format!("modifiers: {n}"));
                    report(ed, r);
                    mods = ed.poly_modifiers(sel).to_vec();
                }
                if ui.small_button("+Sub").clicked() {
                    let r = ed
                        .poly_add_modifier(sel, PolyModifier::Subsurf { levels: 1 })
                        .map(|n| format!("modifiers: {n}"));
                    report(ed, r);
                    mods = ed.poly_modifiers(sel).to_vec();
                }
                if ui.small_button("+Sol").clicked() {
                    let r = ed
                        .poly_add_modifier(
                            sel,
                            PolyModifier::Solidify {
                                thickness: 0.015,
                                offset: -1.0,
                            },
                        )
                        .map(|n| format!("modifiers: {n}"));
                    report(ed, r);
                    mods = ed.poly_modifiers(sel).to_vec();
                }
                if ui.small_button("+Arr").clicked() {
                    let r = ed
                        .poly_add_modifier(
                            sel,
                            PolyModifier::Array {
                                count: 3,
                                offset: [0.3, 0.0, 0.0],
                            },
                        )
                        .map(|n| format!("modifiers: {n}"));
                    report(ed, r);
                    mods = ed.poly_modifiers(sel).to_vec();
                }
                if ui.small_button("+Bev").clicked() {
                    let r = ed
                        .poly_add_modifier(
                            sel,
                            PolyModifier::BevelEdges {
                                width: 0.015,
                                segments: 2,
                                angle_deg: 35.0,
                            },
                        )
                        .map(|n| format!("modifiers: {n}"));
                    report(ed, r);
                    mods = ed.poly_modifiers(sel).to_vec();
                }
                if !mods.is_empty() && ui.small_button("Apply").clicked() {
                    let r = ed
                        .poly_apply_modifiers(sel)
                        .map(|nf| format!("applied stack ({nf} faces)"));
                    report(ed, r);
                    mods.clear();
                }
            });

            let mut changed = false;
            let mut remove_idx: Option<usize> = None;
            let mut move_op: Option<(usize, bool)> = None;
            let n_mods = mods.len();
            for (idx, m) in mods.iter_mut().enumerate() {
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label(RichText::new(m.label()).small().strong());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("x").clicked() {
                            remove_idx = Some(idx);
                        }
                        if idx + 1 < n_mods && ui.small_button("v").clicked() {
                            move_op = Some((idx, false));
                        }
                        if idx > 0 && ui.small_button("^").clicked() {
                            move_op = Some((idx, true));
                        }
                    });
                });
                match m {
                    PolyModifier::Mirror { axis, clip, .. } => {
                        ui.horizontal(|ui| {
                            for (a, lbl) in [(0u8, "X"), (1, "Y"), (2, "Z")] {
                                if ui.selectable_value(axis, a, lbl).changed() {
                                    changed = true;
                                }
                            }
                            if ui.checkbox(clip, "Clip").changed() {
                                changed = true;
                            }
                        });
                    }
                    PolyModifier::Subsurf { levels } => {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Levels").small());
                            if ui.add(DragValue::new(levels).range(1..=3)).changed() {
                                changed = true;
                            }
                        });
                    }
                    PolyModifier::Solidify { thickness, offset } => {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("T").small());
                            if ui
                                .add(
                                    DragValue::new(thickness)
                                        .speed(0.002)
                                        .range(-0.5..=0.5)
                                        .max_decimals(3),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            ui.label(RichText::new("Off").small());
                            if ui
                                .add(
                                    DragValue::new(offset)
                                        .speed(0.05)
                                        .range(-1.0..=1.0)
                                        .max_decimals(2),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                        });
                    }
                    PolyModifier::Array { count, offset } => {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("N").small());
                            if ui.add(DragValue::new(count).range(1..=32)).changed() {
                                changed = true;
                            }
                            for c in offset.iter_mut() {
                                if ui
                                    .add(DragValue::new(c).speed(0.01).max_decimals(2))
                                    .changed()
                                {
                                    changed = true;
                                }
                            }
                        });
                    }
                    PolyModifier::BevelEdges {
                        width,
                        segments,
                        angle_deg,
                    } => {
                        ui.horizontal(|ui| {
                            if ui
                                .add(
                                    DragValue::new(width)
                                        .speed(0.001)
                                        .range(0.001..=0.25)
                                        .max_decimals(3),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            if ui.add(DragValue::new(segments).range(1..=6)).changed() {
                                changed = true;
                            }
                            if ui
                                .add(
                                    DragValue::new(angle_deg)
                                        .speed(1.0)
                                        .range(5.0..=175.0)
                                        .suffix("°")
                                        .max_decimals(0),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                        });
                    }
                }
            }
            if let Some(i) = remove_idx {
                let r = ed
                    .poly_remove_modifier(sel, i)
                    .map(|n| format!("modifiers: {n}"));
                report(ed, r);
            } else if let Some((i, up)) = move_op {
                let _ = ed.poly_move_modifier(sel, i, up);
            } else if changed {
                let _ = ed.poly_set_modifiers(sel, mods);
            }
        });
}

pub fn poly_section(ui: &mut egui::Ui, ed: &mut Editor, at: Vec3) {
    header(ui, "POLY EDIT");
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("poly_prim")
            .selected_text(POLY_PRIMS[ed.poly.prim_kind % POLY_PRIMS.len()])
            .width(92.0)
            .show_ui(ui, |ui| {
                for (i, k) in POLY_PRIMS.iter().enumerate() {
                    ui.selectable_value(&mut ed.poly.prim_kind, i, *k);
                }
            });
        ui.add(
            DragValue::new(&mut ed.poly.prim_size)
                .speed(0.005)
                .range(0.01..=10.0)
                .max_decimals(3),
        );
        if ui.button("Add").clicked() {
            let kind = POLY_PRIMS[ed.poly.prim_kind % POLY_PRIMS.len()];
            let r = ed
                .add_poly_primitive(kind, ed.poly.prim_size, at)
                .map(|n| format!("added {}", ed.graph.nodes[n].name));
            report(ed, r);
        }
    });

    // Direct clean-quad Lathe / Extrude / 3D Curve Sweep generators.
    egui::CollapsingHeader::new(RichText::new("Quad Lathe / Extrude / Curves").small())
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("poly_lathe")
                    .selected_text(LATHE_PRESETS[ed.poly.quad_lathe_idx % LATHE_PRESETS.len()])
                    .width(78.0)
                    .show_ui(ui, |ui| {
                        for (i, p) in LATHE_PRESETS.iter().enumerate() {
                            ui.selectable_value(&mut ed.poly.quad_lathe_idx, i, *p);
                        }
                    });
                ui.add(DragValue::new(&mut ed.poly.quad_segs).range(8..=64));
                if ui.small_button("Lathe").clicked() {
                    let p = LATHE_PRESETS[ed.poly.quad_lathe_idx % LATHE_PRESETS.len()];
                    let r = ed
                        .add_poly_lathe(
                            p,
                            ed.poly.prim_size,
                            ed.poly.quad_segs,
                            ed.poly.quad_smooth,
                            at,
                        )
                        .map(|n| format!("quad lathe {}", ed.graph.nodes[n].name));
                    report(ed, r);
                }
            });
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("poly_ext2d")
                    .selected_text(
                        EXTRUDE_PRESETS[ed.poly.quad_extrude_idx % EXTRUDE_PRESETS.len()],
                    )
                    .width(78.0)
                    .show_ui(ui, |ui| {
                        for (i, p) in EXTRUDE_PRESETS.iter().enumerate() {
                            ui.selectable_value(&mut ed.poly.quad_extrude_idx, i, *p);
                        }
                    });
                ui.add(
                    DragValue::new(&mut ed.poly.extrude_depth)
                        .speed(0.005)
                        .range(0.005..=2.0)
                        .max_decimals(3),
                );
                if ui.small_button("Extr").clicked() {
                    let p = EXTRUDE_PRESETS[ed.poly.quad_extrude_idx % EXTRUDE_PRESETS.len()];
                    let r = ed
                        .add_poly_extrude_profile(
                            p,
                            ed.poly.prim_size,
                            ed.poly.extrude_depth,
                            ed.poly.extrude_bevel,
                            2,
                            at,
                        )
                        .map(|n| format!("quad extrude {}", ed.graph.nodes[n].name));
                    report(ed, r);
                }
            });
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("poly_curve")
                    .selected_text(CURVE_PRESETS[ed.poly.curve_idx % CURVE_PRESETS.len()])
                    .width(96.0)
                    .show_ui(ui, |ui| {
                        for (i, p) in CURVE_PRESETS.iter().enumerate() {
                            ui.selectable_value(&mut ed.poly.curve_idx, i, *p);
                        }
                    });
                if ui.small_button("Sweep").clicked() {
                    let p = CURVE_PRESETS[ed.poly.curve_idx % CURVE_PRESETS.len()];
                    let r = ed
                        .add_poly_curve_sweep(p, ed.poly.prim_size, 16, 6, at)
                        .map(|n| format!("curve sweep {}", ed.graph.nodes[n].name));
                    report(ed, r);
                }
            });
        });

    let Some(sel) = ed.selected.filter(|&i| i < ed.graph.nodes.len()) else {
        ui.label(
            RichText::new("Select a mesh to enter Edit Mode (Tab)")
                .small()
                .color(Color32::from_gray(140)),
        );
        return;
    };

    ui.horizontal(|ui| {
        let label = if ed.poly.active {
            "Exit Edit (Tab)"
        } else {
            "Edit Mode (Tab)"
        };
        if ui.selectable_label(ed.poly.active, label).clicked() {
            ed.toggle_poly_edit();
        }
        if ed.poly.active {
            let smooth = ed.poly_mesh(sel).is_some_and(|p| p.smooth);
            if ui.button(if smooth { "Flat" } else { "Smooth" }).clicked() {
                let r = ed
                    .poly_toggle_smooth(sel)
                    .map(|s| if s { "smooth shading" } else { "flat shading" }.to_owned());
                report(ed, r);
            }
        }
    });

    modifiers_ui(ui, ed, sel);

    if !ed.poly.active {
        if let Some(s) = &ed.poly.status {
            ui.label(RichText::new(s).small().color(Color32::from_gray(150)));
        }
        return;
    }

    if let Some(pm) = ed.poly_mesh(sel) {
        ui.label(
            RichText::new(format!(
                "{}v · {}e · {}f · {}s  (sel: {}v {}e {}f)",
                pm.vertices.len(),
                pm.edges().len(),
                pm.faces.len(),
                pm.seams.len(),
                ed.poly.verts.len(),
                ed.poly.edges.len(),
                ed.poly.faces.len()
            ))
            .small()
            .monospace()
            .color(Color32::from_gray(175)),
        );
    }

    ui.horizontal(|ui| {
        for m in PolySelectMode::ALL {
            ui.selectable_value(&mut ed.poly.select_mode, m, m.label());
        }
        if ui.small_button("All").clicked() {
            ed.poly_select_all(sel);
        }
        if ui.small_button("Inv").clicked() {
            ed.poly_select_invert(sel);
        }
        if ui.small_button("None").clicked() {
            ed.poly.clear_selection();
        }
    });

    // Interactive tools: Knife, Proportional, Symmetry X.
    ui.horizontal(|ui| {
        if ui
            .selectable_label(ed.poly.knife_active, "Knife (K)")
            .clicked()
        {
            ed.poly.knife_active = !ed.poly.knife_active;
            ed.poly.knife_line = None;
        }
        ui.toggle_value(&mut ed.poly.proportional, "Prop (O)");
        if ed.poly.proportional {
            ui.add(
                DragValue::new(&mut ed.poly.prop_radius)
                    .speed(0.005)
                    .range(0.01..=2.0)
                    .max_decimals(3),
            );
        }
        ui.toggle_value(&mut ed.poly.symmetry_x, "SymX");
    });

    // Topology loops & UV seams.
    ui.horizontal_wrapped(|ui| {
        if ui.small_button("Loop").clicked() {
            let r = ed
                .poly_select_loop(sel, None, false)
                .map(|n| format!("edge loop ({n})"));
            report(ed, r);
        }
        if ui.small_button("Ring").clicked() {
            let r = ed
                .poly_select_loop(sel, None, true)
                .map(|n| format!("edge ring ({n})"));
            report(ed, r);
        }
        if ui.small_button("Seam").clicked() {
            let r = ed
                .poly_mark_seams(sel, None, true)
                .map(|n| format!("seams: {n}"));
            report(ed, r);
        }
        if ui.small_button("ClrSeam").clicked() {
            let r = ed
                .poly_mark_seams(sel, None, false)
                .map(|n| format!("seams: {n}"));
            report(ed, r);
        }
        if ui.small_button("UV").clicked() {
            let cfg = UvConfig {
                texture_size: ed.gamedev.texture_size,
                margin_px: ed.gamedev.margin_px,
                angle_limit_deg: ed.gamedev.angle_limit_deg,
            };
            let has_seams = !ed.poly_seam_segments(sel).is_empty();
            let r = ed
                .unwrap_node_uv_with_seams(sel, &cfg, has_seams)
                .map(|st| format!("UV: {} isl ({:.0}%)", st.islands, st.coverage * 100.0));
            report(ed, r);
        }
    });

    // Extrude
    ui.horizontal(|ui| {
        ui.label(RichText::new("Ext").small());
        ui.add(
            DragValue::new(&mut ed.poly.extrude_dist)
                .speed(0.005)
                .range(-2.0..=2.0)
                .max_decimals(3),
        );
        if ui.button("Extrude (E)").clicked() {
            let d = ed.poly.extrude_dist;
            let r = ed
                .poly_extrude(sel, None, d)
                .map(|nf| format!("extruded ({nf} faces)"));
            report(ed, r);
        }
    });

    // Inset
    ui.horizontal(|ui| {
        ui.label(RichText::new("Ins").small());
        ui.add(
            DragValue::new(&mut ed.poly.inset_amount)
                .speed(0.01)
                .range(0.02..=0.95)
                .max_decimals(2),
        );
        ui.add(
            DragValue::new(&mut ed.poly.inset_depth)
                .speed(0.005)
                .range(-1.0..=1.0)
                .max_decimals(3),
        );
        if ui.button("Inset (I)").clicked() {
            let (a, d) = (ed.poly.inset_amount, ed.poly.inset_depth);
            let r = ed
                .poly_inset(sel, None, a, d)
                .map(|nf| format!("inset ({nf} faces)"));
            report(ed, r);
        }
    });

    // Bevel
    ui.horizontal(|ui| {
        ui.label(RichText::new("Bev").small());
        ui.add(
            DragValue::new(&mut ed.poly.bevel_width)
                .speed(0.002)
                .range(0.001..=0.5)
                .max_decimals(3),
        );
        ui.add(DragValue::new(&mut ed.poly.bevel_segments).range(1..=8));
        if ui.button("Bevel (B)").clicked() {
            let (w, s) = (ed.poly.bevel_width, ed.poly.bevel_segments);
            let r = ed
                .poly_bevel(sel, None, w, s)
                .map(|nf| format!("beveled ({nf} faces)"));
            report(ed, r);
        }
    });

    // Loop Cut
    ui.horizontal(|ui| {
        ui.label(RichText::new("Cut").small());
        ui.add(DragValue::new(&mut ed.poly.loop_cuts).range(1..=16));
        ui.add(
            DragValue::new(&mut ed.poly.loop_slide)
                .speed(0.02)
                .range(-0.9..=0.9)
                .max_decimals(2),
        );
        if ui.button("Loop Cut").clicked() {
            let (c, s) = (ed.poly.loop_cuts, ed.poly.loop_slide);
            let r = ed
                .poly_loop_cut(sel, None, c, s)
                .map(|nf| format!("loop cut ({nf} faces)"));
            report(ed, r);
        }
    });

    // Catmull-Clark Subdivide & Merge
    ui.horizontal(|ui| {
        ui.label(RichText::new("Sub").small());
        ui.add(DragValue::new(&mut ed.poly.subdiv_levels).range(1..=4));
        if ui.button("Subdivide").clicked() {
            let lv = ed.poly.subdiv_levels;
            let r = ed
                .poly_subdivide(sel, lv)
                .map(|nf| format!("subdivided ({nf} quads)"));
            report(ed, r);
        }
    });

    ui.horizontal(|ui| {
        ui.add(
            DragValue::new(&mut ed.poly.merge_dist)
                .speed(0.001)
                .range(0.0001..=0.5)
                .max_decimals(4),
        );
        if ui.button("Weld").clicked() {
            let d = ed.poly.merge_dist;
            let r = ed.poly_merge(sel, d).map(|n| format!("merged {n} verts"));
            report(ed, r);
        }
        if ui.button("Bridge").clicked() {
            let r = ed
                .poly_bridge_selected(sel)
                .map(|fi| format!("bridged face {fi}"));
            report(ed, r);
        }
        if ui.button("Flip").clicked() {
            let r = ed
                .poly_flip_normals(sel)
                .map(|()| "flipped normals".to_owned());
            report(ed, r);
        }
        if ui.button("Del").clicked() {
            let r = ed
                .poly_delete_selected(sel)
                .map(|nf| format!("deleted ({nf} faces left)"));
            report(ed, r);
        }
    });

    // Numeric Selection Move / Scale
    ui.horizontal(|ui| {
        for c in &mut ed.poly.move_delta {
            ui.add(DragValue::new(c).speed(0.005).max_decimals(3));
        }
        if ui.button("Move").clicked() {
            let d = Vec3::from(ed.poly.move_delta);
            let r = ed
                .poly_transform_selection(sel, None, d, Quat::IDENTITY, Vec3::ONE)
                .map(|n| format!("moved {n} verts"));
            report(ed, r);
        }
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Scale").small());
        ui.add(
            DragValue::new(&mut ed.poly.scale_factor)
                .speed(0.02)
                .range(0.05..=10.0)
                .max_decimals(2),
        );
        if ui.button("Scale Sel").clicked() {
            let s = Vec3::splat(ed.poly.scale_factor);
            let r = ed
                .poly_transform_selection(sel, None, Vec3::ZERO, Quat::IDENTITY, s)
                .map(|n| format!("scaled {n} verts"));
            report(ed, r);
        }
    });

    ui.label(
        RichText::new("G/R/S gizmo · Ctrl+Drag box · Alt+Click loop · Ctrl+E seam")
            .small()
            .color(Color32::from_gray(125)),
    );

    if let Some(s) = &ed.poly.status {
        ui.label(RichText::new(s).small().color(Color32::from_gray(150)));
    }
}
