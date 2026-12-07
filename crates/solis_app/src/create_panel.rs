//! CREATE / BOOLEAN / EXPORT sections of the inspector (solis_model operations).

use std::path::PathBuf;

use egui::{Color32, DragValue, RichText};
use solis_core::glam::Vec3;

use crate::editor::model::{blend_from, default_shape, BoolOp, KINDS};
use crate::editor::Editor;
use crate::outliner::header;

const BLENDS: [&str; 3] = ["Sharp", "Round", "Chamfer"];

/// Widget state that persists between frames.
#[derive(Debug, Clone)]
pub struct CreateState {
    pub kind: usize,
    pub size: f32,
    /// Where new objects appear (the orbit target, set by the viewer every frame).
    pub at: Vec3,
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
