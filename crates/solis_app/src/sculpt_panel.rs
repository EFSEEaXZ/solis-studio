//! SCULPT section of the inspector (mode, brush palette, symmetry, voxel size / Remesh,
//! timings) and the brush cursor: a circle of the brush radius lying on the surface,
//! oriented by the hit normal and projected into the viewport.

use egui::{Color32, RichText, Stroke};
use solis_sculpt::{BrushKind, Falloff};

use crate::editor::Editor;
use crate::gizmo::View;
use crate::outliner::header;

fn dim(s: &str) -> RichText {
    RichText::new(s).color(Color32::from_gray(160))
}

fn convert_row(ui: &mut egui::Ui, ed: &mut Editor, node: usize) {
    ui.horizontal(|ui| {
        let voxel = &mut ed.sculpt.voxel;
        ui.add(
            egui::DragValue::new(voxel)
                .speed(0.0001)
                .range(0.0002..=0.05)
                .max_decimals(4)
                .prefix("Voxel "),
        );
        if ui.button("Convert to sculpt").clicked() {
            let v = ed.sculpt.voxel;
            if let Err(e) = ed.convert_to_sculpt(node, Some(v)) {
                ed.sculpt.error = Some(e);
            }
        }
    });
}

fn brush_rows(ui: &mut egui::Ui, ed: &mut Editor, node: usize) {
    let b = &mut ed.sculpt.brush;
    egui::Grid::new("sculpt_brush")
        .num_columns(2)
        .spacing([8.0, 3.0])
        .show(ui, |ui| {
            ui.label(dim("Brush"));
            egui::ComboBox::from_id_salt("sculpt_kind")
                .selected_text(b.kind.label())
                .show_ui(ui, |ui| {
                    for (i, k) in BrushKind::ALL.into_iter().enumerate() {
                        let text = format!("{}  {}", i + 1, k.label());
                        ui.selectable_value(&mut b.kind, k, text);
                    }
                });
            ui.end_row();
            ui.label(dim("Radius"));
            ui.add(
                egui::DragValue::new(&mut b.radius)
                    .speed(0.0005)
                    .range(0.0005..=1.0)
                    .max_decimals(4),
            );
            ui.end_row();
            ui.label(dim("Strength"));
            ui.add(egui::Slider::new(&mut b.strength, 0.0..=1.0).show_value(true));
            ui.end_row();
            ui.label(dim("Falloff"));
            egui::ComboBox::from_id_salt("sculpt_falloff")
                .selected_text(b.falloff.label())
                .show_ui(ui, |ui| {
                    for f in Falloff::ALL {
                        ui.selectable_value(&mut b.falloff, f, f.label());
                    }
                });
            ui.end_row();
            ui.label(dim("Symmetry"));
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for (a, name) in ["X", "Y", "Z"].into_iter().enumerate() {
                    let on = b.symmetry[a];
                    if ui.selectable_label(on, name).clicked() {
                        b.symmetry[a] = !on;
                    }
                }
                ui.checkbox(&mut b.invert, "Invert");
            });
            ui.end_row();
        });
    ui.horizontal(|ui| {
        ui.add(
            egui::DragValue::new(&mut ed.sculpt.voxel)
                .speed(0.0001)
                .range(0.0002..=0.05)
                .max_decimals(4)
                .prefix("Voxel "),
        );
        if ui.button("Remesh").clicked() {
            let v = ed.sculpt.voxel;
            if let Err(e) = ed.sculpt_remesh(node, v) {
                ed.sculpt.error = Some(e);
            }
        }
    });
    let t = ed.sculpt.times;
    let (u, r) = ed
        .sculpt_session(node)
        .map_or((0, 0), |s| (s.undo_len(), s.redo_len()));
    let vox = ed.sculpt_session(node).map_or(0.0, |s| s.voxel());
    ui.label(
        RichText::new(format!(
            "{} tris  voxel {:.4}  undo {u}/{r}\ndab {:.1}  remesh {:.1} ({})  mesh {:.1}  bvh {:.1} ms",
            t.triangles, vox, t.last_dab_ms, t.remesh_ms, t.chunks, t.assemble_ms, ed.bvh_ms
        ))
        .small()
        .monospace()
        .color(Color32::from_gray(150)),
    );
}

pub fn sculpt_section(ui: &mut egui::Ui, ed: &mut Editor) {
    header(ui, "SCULPT");
    let Some(node) = ed.selected else {
        ed.sculpt.active = false;
        ui.label(dim("Select an object"));
        return;
    };
    if !ed.is_sculptable(node) {
        ed.sculpt.active = false;
        convert_row(ui, ed, node);
    } else {
        ui.horizontal(|ui| {
            let active = ed.sculpt.active;
            if ui.selectable_label(!active, "Object").clicked() && active {
                ed.toggle_sculpt_mode();
            }
            let s = ui.selectable_label(active, "Sculpt").on_hover_text("Tab");
            if s.clicked() && !active {
                ed.toggle_sculpt_mode();
            }
        });
        if ed.sculpt.active {
            brush_rows(ui, ed, node);
        }
    }
    if let Some(e) = &ed.sculpt.error {
        ui.label(
            RichText::new(e)
                .small()
                .color(Color32::from_rgb(200, 120, 110)),
        );
    }
}

/// Brush circle on the surface under the cursor; the inner ring shows the strength.
pub fn draw_cursor(ctx: &egui::Context, view: &View, ed: &Editor) {
    let Some((p, n)) = ed.sculpt.cursor else {
        return;
    };
    let ppp = ctx.pixels_per_point();
    let clip = egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(view.width / ppp, view.height / ppp),
    );
    let layer = egui::LayerId::new(egui::Order::Background, egui::Id::new("sculpt_cursor"));
    let painter = ctx.layer_painter(layer).with_clip_rect(clip);
    let (t1, t2) = n.any_orthonormal_pair();
    let r = ed.sculpt.brush.radius;
    let ring = |radius: f32| -> Vec<egui::Pos2> {
        (0..=64)
            .filter_map(|k| {
                let a = k as f32 / 64.0 * std::f32::consts::TAU;
                let q = p + (t1 * a.cos() + t2 * a.sin()) * radius + n * (r * 0.02);
                view.project(q).map(|s| egui::pos2(s.x / ppp, s.y / ppp))
            })
            .collect()
    };
    let strong = Stroke::new(1.5_f32, Color32::from_gray(225));
    let faint = Stroke::new(1.0_f32, Color32::from_gray(140));
    painter.add(egui::Shape::line(ring(r), strong));
    let s = ed.sculpt.brush.strength.clamp(0.05, 1.0);
    painter.add(egui::Shape::line(ring(r * s), faint));
    if let Some(c) = view.project(p) {
        painter.circle_filled(
            egui::pos2(c.x / ppp, c.y / ppp),
            1.5,
            Color32::from_gray(225),
        );
    }
}
