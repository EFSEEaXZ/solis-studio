//! `GAME ASSET & BAKER` section of the Studio `Bake` tab: 1-click asset pipeline, QEM
//! decimation, LODs, Auto-UV, UV & Texture Viewer toggle, High->Low GPU Baker with 3D Cage
//! preview and extra maps (Height, Thickness, BentNormal, Position, ColorID), Colliders and `.glb`.

use std::path::PathBuf;

use egui::{Color32, DragValue, RichText};
use solis_gamedev::{DecimateConfig, UvConfig};
use solis_phys::{ColliderKind, DecomposeConfig};

use crate::editor::gamedev::AssetProfile;
use crate::editor::Editor;
use crate::outliner::header;

const TEX_SIZES: [u32; 3] = [512, 1024, 2048];
const DEFAULT_LODS: [usize; 3] = [4000, 1500, 500];

pub fn gamedev_section(ui: &mut egui::Ui, ed: &mut Editor, aspect: f32) {
    header(ui, "GAME ASSET & BAKER");
    ui.horizontal(|ui| {
        if ui
            .toggle_value(&mut ed.gamedev.uv_viewer.open, "UV & Tex Viewer")
            .on_hover_text("Inspect UV islands, baked maps, Smart PBR channels and painted masks")
            .clicked()
        {}
    });
    let Some(sel) = ed.selected.filter(|&i| i < ed.graph.nodes.len()) else {
        ui.label(
            RichText::new("Select a mesh for retopo, UV & bake")
                .small()
                .color(Color32::from_gray(140)),
        );
        return;
    };

    let (tris, has_uv, has_maps) = {
        let n = &ed.graph.nodes[sel];
        let m = ed.graph.meshes.get(n.mesh);
        let mat = ed.graph.materials.get(n.material as usize);
        (
            m.map_or(0, |m| m.indices.len() / 3),
            m.is_some_and(|m| m.uvs.is_some()),
            mat.is_some_and(|m| m.normal_tex.is_some()),
        )
    };
    ui.label(
        RichText::new(format!(
            "{tris} tris · UV: {} · Maps: {}",
            if has_uv { "ok" } else { "none" },
            if has_maps { "baked" } else { "none" }
        ))
        .small()
        .monospace()
        .color(Color32::from_gray(175)),
    );

    // 0. One-Click Asset Pipeline
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("asset_profile")
            .selected_text(ed.gamedev.profile.label())
            .width(88.0)
            .show_ui(ui, |ui| {
                for p in AssetProfile::ALL {
                    ui.selectable_value(&mut ed.gamedev.profile, p, p.label());
                }
            });
        if ui
            .button("1-Click Pipeline")
            .on_hover_text("Decimate + LODs + Auto-UV + GPU Bake + Smart PBR + Colliders + Export")
            .clicked()
        {
            ed.gamedev.pending_pipeline = Some((sel, ed.gamedev.profile, aspect));
        }
    });

    // 1. QEM Decimation & LODs
    header(ui, "RETOPO & UV");
    ui.horizontal(|ui| {
        ui.label(RichText::new("Tris").small());
        ui.add(
            DragValue::new(&mut ed.gamedev.target_tris)
                .speed(50)
                .range(50..=500_000),
        );
        if ui.button("Decimate").clicked() {
            let cfg = DecimateConfig {
                target_tris: ed.gamedev.target_tris as usize,
                preserve_boundaries: ed.gamedev.preserve_boundaries,
                sharp_angle_deg: ed.gamedev.sharp_angle_deg,
                ..Default::default()
            };
            ed.gamedev.status = Some(match ed.decimate_node(sel, &cfg, None) {
                Ok((st, _)) => format!(
                    "{} -> {} tris ({:.0} ms)",
                    st.input_tris, st.output_tris, st.elapsed_ms
                ),
                Err(e) => format!("error: {e}"),
            });
        }
    });
    ui.horizontal(|ui| {
        ui.checkbox(&mut ed.gamedev.preserve_boundaries, "Keep borders");
        if ui
            .button("LODs")
            .on_hover_text("Generate 4000 / 1500 / 500 LODs")
            .clicked()
        {
            let cfg = DecimateConfig {
                target_tris: ed.gamedev.target_tris as usize,
                preserve_boundaries: ed.gamedev.preserve_boundaries,
                sharp_angle_deg: ed.gamedev.sharp_angle_deg,
                ..Default::default()
            };
            ed.gamedev.status = Some(match ed.decimate_node(sel, &cfg, Some(&DEFAULT_LODS)) {
                Ok((st, lods)) => format!("{} tris + {} LODs", st.output_tris, lods.len()),
                Err(e) => format!("error: {e}"),
            });
        }
    });

    // 2. Auto-UV Unwrap
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("gamedev_res")
            .selected_text(format!("{}", ed.gamedev.texture_size))
            .width(58.0)
            .show_ui(ui, |ui| {
                for sz in TEX_SIZES {
                    ui.selectable_value(&mut ed.gamedev.texture_size, sz, format!("{sz}"));
                }
            });
        ui.label(RichText::new("Pad").small());
        ui.add(DragValue::new(&mut ed.gamedev.margin_px).range(1..=32));
        if ui.button("Auto-UV").clicked() {
            let cfg = UvConfig {
                texture_size: ed.gamedev.texture_size,
                margin_px: ed.gamedev.margin_px,
                angle_limit_deg: ed.gamedev.angle_limit_deg,
            };
            ed.gamedev.status = Some(match ed.unwrap_node_uv(sel, &cfg) {
                Ok(st) => format!(
                    "{} islands ({:.0}% cov, {:.0} ms)",
                    st.islands,
                    st.coverage * 100.0,
                    st.elapsed_ms
                ),
                Err(e) => format!("error: {e}"),
            });
        }
    });

    // 3. GPU Baker (arbitrary High -> Low, Cage preview, extra maps)
    header(ui, "GPU BAKER");
    let hi_label = ed
        .gamedev
        .high_node
        .and_then(|i| ed.graph.nodes.get(i))
        .map_or("Auto (pre-decimate)", |n| n.name.as_str())
        .to_owned();
    let node_names: Vec<(usize, String)> = ed
        .graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (i, n.name.clone()))
        .collect();
    ui.horizontal(|ui| {
        ui.label(RichText::new("High").small());
        egui::ComboBox::from_id_salt("bake_high_src")
            .selected_text(hi_label)
            .width((ui.available_width() - 8.0).max(90.0))
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut ed.gamedev.high_node, None, "Auto (pre-decimate)");
                for (i, name) in &node_names {
                    ui.selectable_value(&mut ed.gamedev.high_node, Some(*i), name);
                }
            });
    });

    ui.horizontal(|ui| {
        ui.label(RichText::new("AO").small());
        ui.add(DragValue::new(&mut ed.gamedev.ao_samples).range(8..=256));
        ui.label(RichText::new("SS").small());
        egui::ComboBox::from_id_salt("bake_ss")
            .selected_text(format!("{}x", ed.gamedev.supersample))
            .width(42.0)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut ed.gamedev.supersample, 1, "1x");
                ui.selectable_value(&mut ed.gamedev.supersample, 2, "2x");
            });
        ui.checkbox(&mut ed.gamedev.show_cage, "Cage")
            .on_hover_text("Draw translucent 3D baking cage around selected mesh");
    });

    egui::CollapsingHeader::new("Ray & Extra Maps")
        .default_open(false)
        .show(ui, |ui| {
            egui::Grid::new("bake_rays")
                .num_columns(2)
                .spacing([6.0, 2.0])
                .show(ui, |ui| {
                    ui.label(RichText::new("Cage (0=auto)").small());
                    ui.add(
                        DragValue::new(&mut ed.gamedev.cage_offset)
                            .speed(0.001)
                            .range(0.0..=2.0)
                            .max_decimals(4),
                    );
                    ui.end_row();
                    ui.label(RichText::new("Max Ray").small());
                    ui.add(
                        DragValue::new(&mut ed.gamedev.max_ray_dist)
                            .speed(0.001)
                            .range(0.0..=5.0)
                            .max_decimals(4),
                    );
                    ui.end_row();
                    ui.label(RichText::new("AO Radius").small());
                    ui.add(
                        DragValue::new(&mut ed.gamedev.ao_radius)
                            .speed(0.005)
                            .range(0.0..=10.0)
                            .max_decimals(3),
                    );
                    ui.end_row();
                    ui.label(RichText::new("Curv Str").small());
                    ui.add(
                        DragValue::new(&mut ed.gamedev.curvature_strength)
                            .speed(0.005)
                            .range(0.0..=5.0)
                            .max_decimals(3),
                    );
                    ui.end_row();
                });
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut ed.gamedev.bake_height, "Height");
                ui.checkbox(&mut ed.gamedev.bake_thickness, "Thick");
                ui.checkbox(&mut ed.gamedev.bake_bent_normal, "BentN");
                ui.checkbox(&mut ed.gamedev.bake_position, "Pos");
                ui.checkbox(&mut ed.gamedev.bake_color_id, "ColorID");
            });
        });

    if ui
        .add_enabled(has_uv, egui::Button::new("Bake Maps"))
        .on_hover_text("GPU bake Normal + AO + Curvature + selected extra maps")
        .clicked()
    {
        ed.gamedev.pending_bake = Some(sel);
    }

    // 4. Game Colliders (-colonly)
    header(ui, "COLLIDERS & GLB");
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("gamedev_col_kind")
            .selected_text(ed.gamedev.collider_kind.label())
            .width(78.0)
            .show_ui(ui, |ui| {
                for k in ColliderKind::ALL {
                    ui.selectable_value(&mut ed.gamedev.collider_kind, k, k.label());
                }
            });
        if ed.gamedev.collider_kind == ColliderKind::MultiHull {
            ui.label(RichText::new("H").small());
            ui.add(DragValue::new(&mut ed.gamedev.collider_hulls).range(2..=16));
        }
        ui.label(RichText::new("V").small());
        ui.add(DragValue::new(&mut ed.gamedev.collider_max_verts).range(8..=64));
    });
    ui.horizontal(|ui| {
        if ui.button("Gen Colliders").clicked() {
            let cfg = DecomposeConfig {
                kind: ed.gamedev.collider_kind,
                max_hulls: ed.gamedev.collider_hulls.clamp(2, 16) as usize,
                max_verts_per_hull: ed.gamedev.collider_max_verts.clamp(8, 128) as usize,
                ..Default::default()
            };
            ed.gamedev.status = Some(match ed.generate_node_colliders(sel, &cfg) {
                Ok(st) => format!(
                    "{} hulls (max {} verts, {:.0} ms)",
                    st.hull_count, st.max_verts, st.elapsed_ms
                ),
                Err(e) => format!("error: {e}"),
            });
        }
        ui.checkbox(&mut ed.gamedev.show_colliders, "Preview");
    });

    // 5. Export Game .glb
    ui.add(egui::TextEdit::singleline(&mut ed.gamedev.export_path).desired_width(f32::INFINITY));
    if ui.button("Export Game .glb").clicked() {
        let p = PathBuf::from(&ed.gamedev.export_path);
        ed.gamedev.status = Some(match ed.export_game_asset(sel, &p, None, false, aspect) {
            Ok((bytes, _)) => format!("wrote {} ({:.1} KB)", p.display(), bytes as f64 / 1024.0),
            Err(e) => format!("error: {e}"),
        });
    }

    if let Some(s) = &ed.gamedev.status {
        ui.label(RichText::new(s).small().color(Color32::from_gray(150)));
    }
}
