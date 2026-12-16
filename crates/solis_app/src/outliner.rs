//! Scene tree, object transform and material editor sections of the inspector.

use egui::{Color32, DragValue, RichText};
use solis_core::glam::Vec3;
use solis_core::graph::MIN_SCALE;
use solis_core::scene::{Material, MaterialKind};

use crate::editor::Editor;
use crate::editor_ops::OriginMode;
use crate::gizmo::Mode;

const KINDS: [MaterialKind; 4] = [
    MaterialKind::Principled,
    MaterialKind::Diffuse,
    MaterialKind::Mirror,
    MaterialKind::Glass,
];

pub fn header(ui: &mut egui::Ui, text: &str) {
    ui.add_space(6.0);
    ui.label(RichText::new(text).color(Color32::from_gray(150)).small());
    ui.separator();
}

fn dim(text: impl Into<String>) -> RichText {
    RichText::new(text.into())
        .small()
        .color(Color32::from_gray(140))
}

fn vec3_row(ui: &mut egui::Ui, label: &str, v: &mut Vec3, speed: f64, min: f32) {
    ui.label(RichText::new(label).color(Color32::from_gray(160)));
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        for c in [&mut v.x, &mut v.y, &mut v.z] {
            ui.add(
                DragValue::new(c)
                    .speed(speed)
                    .range(min..=f32::MAX)
                    .max_decimals(3),
            );
        }
    });
    ui.end_row();
}

/// Outliner: one row per node with a visibility toggle; click selects, Shift+click multi-selects.
pub fn scene_section(ui: &mut egui::Ui, ed: &mut Editor) {
    let sel_count = ed.selected_nodes().len();
    let title = if sel_count > 1 {
        format!(
            "SCENE  {} objects · {} sel",
            ed.graph.nodes.len(),
            sel_count
        )
    } else {
        format!("SCENE  {} objects", ed.graph.nodes.len())
    };
    header(ui, &title);
    // Scroll the list to a selection made elsewhere (viewport pick, live MCP `select`).
    let last_id = egui::Id::new("outliner_last_selection");
    let last = ui.data(|d| d.get_temp::<Option<usize>>(last_id)).flatten();
    let jump = ed.selected.is_some() && ed.selected != last;
    ui.data_mut(|d| d.insert_temp(last_id, ed.selected));
    let shift = ui.input(|i| i.modifiers.shift);
    egui::ScrollArea::vertical()
        .id_salt("outliner")
        .max_height(156.0)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            for i in 0..ed.graph.nodes.len() {
                let selected = ed.selected == Some(i) || ed.multi_selected.contains(&i);
                ui.horizontal(|ui| {
                    let n = &mut ed.graph.nodes[i];
                    ui.checkbox(&mut n.visible, "").on_hover_text("Visible (H)");
                    let name = RichText::new(&n.name).monospace();
                    let name = if n.visible {
                        name
                    } else {
                        name.color(Color32::from_gray(110))
                    };
                    let row = ui.selectable_label(selected, name);
                    if ed.selected == Some(i) && jump {
                        row.scroll_to_me(Some(egui::Align::Center));
                    }
                    if row.clicked() {
                        ed.select_node(i, shift);
                    }
                });
            }
        });
}

/// Transform of the selected node, gizmo mode, surface snap and object-level mesh ops.
pub fn object_section(ui: &mut egui::Ui, ed: &mut Editor) {
    header(ui, "OBJECT");
    ui.horizontal(|ui| {
        for m in Mode::ALL {
            ui.selectable_value(&mut ed.mode, m, m.label());
        }
    });
    ui.checkbox(&mut ed.snap_to_surface, "Snap to surface")
        .on_hover_text("Drop dragged objects onto visible scene surfaces under cursor");
    let Some(sel) = ed.selected.filter(|&s| s < ed.graph.nodes.len()) else {
        ui.label(dim(
            "Click an object in the viewport (Shift+click for multi)",
        ));
        return;
    };
    {
        let node = &mut ed.graph.nodes[sel];
        ui.add(egui::TextEdit::singleline(&mut node.name).desired_width(f32::INFINITY));
        let t = &mut node.transform;
        egui::Grid::new("transform")
            .num_columns(2)
            .spacing([6.0, 3.0])
            .show(ui, |ui| {
                vec3_row(ui, "Loc", &mut t.position, 0.005, f32::MIN);
                vec3_row(ui, "Rot", &mut t.rotation_deg, 0.5, f32::MIN);
                vec3_row(ui, "Scale", &mut t.scale, 0.005, MIN_SCALE);
            });
    }
    object_ops_row(ui, ed, sel);
}

/// Compact Join / Separate / Set Origin actions shared by Scene and Model tabs.
pub fn object_ops_row(ui: &mut egui::Ui, ed: &mut Editor, sel: usize) {
    let can_join = ed.selected_nodes().len() >= 2;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(4.0, 3.0);
        if ui
            .add_enabled(can_join, egui::Button::new("Join"))
            .on_hover_text("Merge all Shift-selected objects into the active object")
            .clicked()
        {
            let _ = ed.join_selected();
        }
        if ui
            .button("Separate")
            .on_hover_text("Split disconnected mesh islands into separate objects")
            .clicked()
        {
            let _ = ed.separate_loose_parts(sel);
        }
        ui.menu_button("Origin", |ui| {
            if ui.button("To Geometry Center").clicked() {
                let _ = ed.set_origin(sel, OriginMode::GeometryCenter);
                ui.close_menu();
            }
            if ui.button("To Bottom Center").clicked() {
                let _ = ed.set_origin(sel, OriginMode::BottomCenter);
                ui.close_menu();
            }
            if ui.button("To World Origin").clicked() {
                let _ = ed.set_origin(sel, OriginMode::WorldOrigin);
                ui.close_menu();
            }
        });
    });
}

/// Material of the selected node (shared materials edit every user).
pub fn material_section(ui: &mut egui::Ui, ed: &mut Editor) {
    header(ui, "MATERIAL");
    let Some(sel) = ed.selected.filter(|&s| s < ed.graph.nodes.len()) else {
        ui.label(dim("No selection"));
        return;
    };
    let count = ed.graph.materials.len();
    let mi = ed.graph.nodes[sel].material as usize;
    let users = ed.graph.material_users(mi as u32);
    let mut choice = mi;
    egui::ComboBox::from_id_salt("material_slot")
        .selected_text(ed.graph.materials.get(mi).map_or("-", |m| m.name.as_str()))
        .width(ui.available_width())
        .show_ui(ui, |ui| {
            for (k, m) in ed.graph.materials.iter().enumerate() {
                ui.selectable_value(&mut choice, k, &m.name);
            }
        });
    if choice != mi && choice < count {
        ed.graph.nodes[sel].material = choice as u32;
    }
    if users > 1 {
        ui.label(dim(format!("shared by {users} objects")));
    }
    if let Some(m) = ed.graph.materials.get_mut(choice) {
        material_fields(ui, m);
    }
    ui.label(dim("Presets"));
    crate::presets::material_presets_ui(ui, ed);
}

fn material_fields(ui: &mut egui::Ui, m: &mut Material) {
    egui::ComboBox::from_id_salt("material_kind")
        .selected_text(m.kind.name())
        .width(ui.available_width())
        .show_ui(ui, |ui| {
            for k in KINDS {
                ui.selectable_value(&mut m.kind, k, k.name());
            }
        });
    let principled = m.kind == MaterialKind::Principled;
    let glass = m.kind == MaterialKind::Glass;
    ui.horizontal(|ui| {
        let mut c = m.albedo.to_array();
        if ui.color_edit_button_rgb(&mut c).changed() {
            m.albedo = Vec3::from(c);
        }
        ui.label("Base Color");
    });
    ui.spacing_mut().slider_width = (ui.available_width() - 112.0).max(48.0);
    for (label, v, range, on) in [
        ("Metallic", &mut m.metallic, 0.0..=1.0, principled),
        ("Roughness", &mut m.roughness, 0.0..=1.0, principled),
        ("Transm.", &mut m.transmission, 0.0..=1.0, principled),
        ("IOR", &mut m.ior, 1.0..=3.0, principled || glass),
    ] {
        ui.add_enabled(on, egui::Slider::new(v, range).max_decimals(2).text(label));
    }
    emission_row(ui, m);
    if m.base_tex.is_some() {
        ui.label(dim("Base color is multiplied by a texture"));
    }
}

/// Emission as colour times strength (strength = max component).
fn emission_row(ui: &mut egui::Ui, m: &mut Material) {
    let strength = m.emission.max_element().max(0.0);
    let mut color = if strength > 0.0 {
        (m.emission / strength).to_array()
    } else {
        [1.0; 3]
    };
    let mut s = strength;
    ui.horizontal(|ui| {
        let c = ui.color_edit_button_rgb(&mut color).changed();
        let drag = DragValue::new(&mut s).speed(0.05).range(0.0..=1.0e4);
        let d = ui.add(drag.max_decimals(2)).changed();
        ui.label("Emission");
        if c || d {
            m.emission = Vec3::from(color) * s.max(0.0);
        }
    });
}
