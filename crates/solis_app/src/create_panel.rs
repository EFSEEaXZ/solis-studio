//! CREATE / PROFILES / CSG MODIFIERS / BOOLEAN / EXPORT sections of the inspector.

use std::path::PathBuf;

use egui::{Color32, DragValue, RichText};
use solis_core::glam::Vec3;
use solis_model::{extrude_preset, lathe_preset, EXTRUDE_PRESETS, LATHE_PRESETS};

use crate::editor::model::{blend_from, default_shape, BoolOp, CsgMod, KINDS};
use crate::editor::Editor;
use crate::outliner::header;

const BLENDS: [&str; 3] = ["Sharp", "Round", "Chamfer"];
const MODS: [&str; 5] = ["Mirror", "Array", "Radial", "Round", "Shell"];
const AXES: [&str; 3] = ["X", "Y", "Z"];

/// Widget state that persists between frames.
#[derive(Debug, Clone)]
pub struct CreateState {
    pub kind: usize,
    pub size: f32,
    /// Where new objects appear (the orbit target, set by the viewer every frame).
    pub at: Vec3,
    pub profile_extrude: bool,
    pub profile_preset: usize,
    pub profile_size: f32,
    pub profile_height: f32,
    pub profile_bevel: f32,
    pub mod_kind: usize,
    pub mod_axis: usize,
    pub mod_count: u32,
    pub mod_offset: [f32; 3],
    pub mod_radius: f32,
    pub csg_density: f32,
    pub tool: Option<usize>,
    pub op: BoolOp,
    pub blend: usize,
    pub radius: f32,
    pub path: String,
    pub aspect: f32,
    pub status: Option<String>,
}

impl Default for CreateState {
    fn default() -> Self {
        Self {
            kind: 0,
            size: 0.1,
            at: Vec3::ZERO,
            profile_extrude: false,
            profile_preset: 0,
            profile_size: 0.25,
            profile_height: 0.06,
            profile_bevel: 0.003,
            mod_kind: 0,
            mod_axis: 0,
            mod_count: 4,
            mod_offset: [0.15, 0.0, 0.0],
            mod_radius: 0.008,
            csg_density: 160.0,
            tool: None,
            op: BoolOp::Subtract,
            blend: 0,
            radius: 0.005,
            path: "solis_scene.glb".to_owned(),
            aspect: 16.0 / 9.0,
            status: None,
        }
    }
}

fn report(st: &mut CreateState, r: Result<String, String>) {
    st.status = Some(match r {
        Ok(s) => s,
        Err(e) => format!("error: {e}"),
    });
}

pub fn create_section(ui: &mut egui::Ui, ed: &mut Editor, st: &mut CreateState) {
    header(ui, "CREATE");
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("prim_kind")
            .selected_text(KINDS[st.kind % KINDS.len()])
            .width(96.0)
            .show_ui(ui, |ui| {
                for (i, k) in KINDS.iter().enumerate() {
                    ui.selectable_value(&mut st.kind, i, *k);
                }
            });
        ui.add(
            DragValue::new(&mut st.size)
                .speed(0.002)
                .range(0.005..=10.0)
                .max_decimals(3),
        );
        if ui.button("Add").clicked() {
            let kind = KINDS[st.kind % KINDS.len()];
            let r = default_shape(kind, st.size)
                .ok_or_else(|| format!("unknown primitive {kind}"))
                .and_then(|shape| ed.add_primitive(kind, shape, st.at))
                .map(|n| format!("added {}", ed.graph.nodes[n].name));
            report(st, r);
        }
    });

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.selectable_value(&mut st.profile_extrude, false, "Lathe");
        ui.selectable_value(&mut st.profile_extrude, true, "Extrude");
    });
    let presets = if st.profile_extrude {
        &EXTRUDE_PRESETS[..]
    } else {
        &LATHE_PRESETS[..]
    };
    let preset_name = presets[st.profile_preset % presets.len()];
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("profile_preset")
            .selected_text(preset_name)
            .width(86.0)
            .show_ui(ui, |ui| {
                for (i, p) in presets.iter().enumerate() {
                    ui.selectable_value(&mut st.profile_preset, i, *p);
                }
            });
        ui.add(
            DragValue::new(&mut st.profile_size)
                .speed(0.005)
                .range(0.02..=5.0)
                .max_decimals(2),
        );
        if ui.button("Add").clicked() {
            let r = if st.profile_extrude {
                extrude_preset(preset_name, st.profile_size)
                    .ok_or_else(|| format!("unknown preset {preset_name}"))
                    .and_then(|prof| {
                        ed.add_extrude(
                            preset_name,
                            prof,
                            st.profile_height,
                            st.profile_bevel,
                            st.at,
                        )
                    })
                    .map(|n| format!("extruded {}", ed.graph.nodes[n].name))
            } else {
                lathe_preset(preset_name, st.profile_size)
                    .ok_or_else(|| format!("unknown preset {preset_name}"))
                    .and_then(|prof| ed.add_lathe(preset_name, prof, st.profile_bevel, st.at))
                    .map(|n| format!("lathed {}", ed.graph.nodes[n].name))
            };
            report(st, r);
        }
    });
    ui.horizontal(|ui| {
        if st.profile_extrude {
            ui.label(RichText::new("H").small());
            ui.add(
                DragValue::new(&mut st.profile_height)
                    .speed(0.002)
                    .range(0.004..=2.0)
                    .max_decimals(3),
            );
        }
        ui.label(RichText::new("Bevel").small());
        ui.add(
            DragValue::new(&mut st.profile_bevel)
                .speed(0.0005)
                .range(0.0..=0.1)
                .max_decimals(4),
        );
    });
}

pub fn modifiers_section(ui: &mut egui::Ui, ed: &mut Editor, st: &mut CreateState) {
    header(ui, "CSG MODIFIERS");
    let Some(target) = ed.selected.filter(|&s| ed.node_csg(s).is_some()) else {
        ui.label(
            RichText::new("Select a CSG object to apply modifiers")
                .small()
                .color(Color32::from_gray(140)),
        );
        return;
    };
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("csg_mod_kind")
            .selected_text(MODS[st.mod_kind % MODS.len()])
            .width(74.0)
            .show_ui(ui, |ui| {
                for (i, m) in MODS.iter().enumerate() {
                    ui.selectable_value(&mut st.mod_kind, i, *m);
                }
            });
        if ui.button("Apply").clicked() {
            let m = match st.mod_kind % MODS.len() {
                0 => CsgMod::Mirror { axis: st.mod_axis },
                1 => CsgMod::Array {
                    count: st.mod_count,
                    offset: st.mod_offset,
                },
                2 => CsgMod::Radial {
                    count: st.mod_count,
                    axis: st.mod_axis,
                },
                3 => CsgMod::Round {
                    radius: st.mod_radius,
                },
                _ => CsgMod::Shell {
                    thickness: st.mod_radius.max(0.001),
                },
            };
            let r = ed
                .apply_csg_modifier(target, m)
                .map(|()| format!("{} applied", MODS[st.mod_kind % MODS.len()]));
            report(st, r);
        }
        let can_pop = ed.node_csg(target).and_then(|c| c.pop_modifier()).is_some();
        if ui
            .add_enabled(can_pop, egui::Button::new("Pop"))
            .on_hover_text("Remove the outermost CSG modifier")
            .clicked()
        {
            let r = ed
                .apply_csg_modifier(target, CsgMod::Pop)
                .map(|()| "popped modifier".to_owned());
            report(st, r);
        }
    });

    match st.mod_kind % MODS.len() {
        0 => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Axis").small());
                for (i, a) in AXES.iter().enumerate() {
                    ui.selectable_value(&mut st.mod_axis, i, *a);
                }
            });
        }
        1 => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("N").small());
                ui.add(DragValue::new(&mut st.mod_count).range(2..=32));
                for c in &mut st.mod_offset {
                    ui.add(DragValue::new(c).speed(0.005).max_decimals(2));
                }
            });
        }
        2 => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("N").small());
                ui.add(DragValue::new(&mut st.mod_count).range(2..=32));
                for (i, a) in AXES.iter().enumerate() {
                    ui.selectable_value(&mut st.mod_axis, i, *a);
                }
            });
        }
        _ => {
            ui.horizontal(|ui| {
                ui.label(RichText::new(if st.mod_kind == 3 { "Radius" } else { "Thick" }).small());
                ui.add(
                    DragValue::new(&mut st.mod_radius)
                        .speed(0.0005)
                        .range(0.0005..=0.5)
                        .max_decimals(4),
                );
            });
        }
    }

    ui.horizontal(|ui| {
        ui.label(RichText::new("Cells").small());
        ui.add(
            DragValue::new(&mut st.csg_density)
                .range(32.0..=384.0)
                .speed(2.0),
        );
        if ui.button("Remesh").clicked() {
            if let Some(csg) = ed.node_csg(target).cloned() {
                let r = ed
                    .replace_node_csg(target, csg, st.csg_density)
                    .map(|()| format!("remeshed at {:.0} cells", st.csg_density));
                report(st, r);
            }
        }
    });

    if let Some(csg) = ed.node_csg(target) {
        let rows = csg.tree_rows();
        egui::CollapsingHeader::new(format!("CSG Tree ({})", rows.len()))
            .default_open(false)
            .show(ui, |ui| {
                for (depth, label) in rows {
                    let indent = "  ".repeat(depth.min(8));
                    ui.label(
                        RichText::new(format!("{indent}{label}"))
                            .small()
                            .monospace()
                            .color(Color32::from_gray(175)),
                    );
                }
            });
    }
}

pub fn boolean_section(ui: &mut egui::Ui, ed: &mut Editor, st: &mut CreateState) {
    header(ui, "BOOLEAN");
    let target = ed.selected.filter(|&s| ed.node_csg(s).is_some());
    let Some(target) = target else {
        ui.label(
            RichText::new("Select an object made in Studio")
                .small()
                .color(Color32::from_gray(140)),
        );
        return;
    };
    let candidates: Vec<usize> = (0..ed.graph.nodes.len())
        .filter(|&i| i != target && ed.graph.nodes[i].visible && ed.node_csg(i).is_some())
        .collect();
    if st.tool.is_none_or(|t| !candidates.contains(&t)) {
        st.tool = candidates.first().copied();
    }
    let tool_name = st.tool.map_or("-", |t| ed.graph.nodes[t].name.as_str());
    egui::ComboBox::from_id_salt("bool_tool")
        .selected_text(format!("with {tool_name}"))
        .width(ui.available_width())
        .show_ui(ui, |ui| {
            for &c in &candidates {
                ui.selectable_value(&mut st.tool, Some(c), &ed.graph.nodes[c].name);
            }
        });
    ui.horizontal(|ui| {
        for op in BoolOp::ALL {
            ui.selectable_value(&mut st.op, op, op.label());
        }
    });
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("bool_blend")
            .selected_text(BLENDS[st.blend % 3])
            .width(72.0)
            .show_ui(ui, |ui| {
                for (i, b) in BLENDS.iter().enumerate() {
                    ui.selectable_value(&mut st.blend, i, *b);
                }
            });
        ui.add_enabled(
            st.blend != 0,
            DragValue::new(&mut st.radius)
                .speed(0.0005)
                .range(0.0..=1.0)
                .max_decimals(4),
        );
        if ui
            .add_enabled(st.tool.is_some(), egui::Button::new("Apply"))
            .clicked()
        {
            if let Some(tool) = st.tool {
                let blend = blend_from(BLENDS[st.blend % 3], st.radius);
                let r = ed
                    .boolean(target, tool, st.op, blend)
                    .map(|()| format!("{} applied", st.op.label()));
                report(st, r);
            }
        }
    });
}

pub fn export_section(ui: &mut egui::Ui, ed: &mut Editor, st: &mut CreateState) {
    header(ui, "EXPORT");
    ui.add(egui::TextEdit::singleline(&mut st.path).desired_width(f32::INFINITY));
    if ui.button("Export .glb").clicked() {
        let path = PathBuf::from(&st.path);
        let r = ed
            .export_glb(&path, st.aspect)
            .map(|n| format!("wrote {} ({:.1} KB)", path.display(), n as f64 / 1024.0));
        report(st, r);
    }
    if let Some(s) = &st.status {
        ui.label(RichText::new(s).small().color(Color32::from_gray(150)));
    }
}
