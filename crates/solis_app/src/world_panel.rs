//! Compact `WORLD` section of the Studio inspector: biome preset, seed, terrain erosion,
//! Poisson prop scatter, modular level blockout and World `.glb` export.

use std::path::PathBuf;

use egui::{Color32, DragValue, RichText};
use solis_world::{
    BiomePreset, BlockoutConfig, BlockoutPreset, ErosionConfig, PropKind, ScatterConfig,
    TerrainConfig,
};

use crate::editor::Editor;
use crate::outliner::header;

pub fn world_section(ui: &mut egui::Ui, ed: &mut Editor, aspect: f32) {
    header(ui, "WORLD");

    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("world_biome")
            .selected_text(ed.world.biome.label())
            .width(106.0)
            .show_ui(ui, |ui| {
                for p in BiomePreset::ALL {
                    ui.selectable_value(&mut ed.world.biome, p, p.label());
                }
            });
        ui.label(RichText::new("Seed").small());
        ui.add(DragValue::new(&mut ed.world.seed).speed(1));
    });

    ui.horizontal(|ui| {
        ui.label(RichText::new("Grid").small());
        ui.add(DragValue::new(&mut ed.world.terrain_res).range(32..=512));
        ui.label(RichText::new("H").small());
        ui.add(DragValue::new(&mut ed.world.height_scale).range(2.0..=60.0));
        if ui.button("Terrain").clicked() {
            let cfg = TerrainConfig {
                preset: ed.world.biome,
                seed: ed.world.seed,
                width: ed.world.terrain_res as usize,
                depth: ed.world.terrain_res as usize,
                size_xz: [ed.world.terrain_size, ed.world.terrain_size],
                height_scale: ed.world.height_scale,
                ..Default::default()
            };
            let tex_res = ed.world.tex_res;
            ed.world.status = Some(match ed.generate_terrain(&cfg, tex_res) {
                Ok(st) => format!("terrain {} tris", st.triangles),
                Err(e) => format!("error: {e}"),
            });
        }
    });

    ui.horizontal(|ui| {
        ui.label(RichText::new("Drops").small());
        ui.add(
            DragValue::new(&mut ed.world.hydraulic_drops)
                .speed(1000)
                .range(0..=250_000),
        );
        ui.label(RichText::new("Th").small());
        ui.add(DragValue::new(&mut ed.world.thermal_iters).range(0..=150));
        if ui.button("Erode").clicked() {
            let cfg = ErosionConfig {
                seed: ed.world.seed.wrapping_add(1000),
                droplets: ed.world.hydraulic_drops as usize,
                thermal_iterations: ed.world.thermal_iters as usize,
                talus_angle_deg: ed.world.talus_angle_deg,
                ..Default::default()
            };
            let tex_res = ed.world.tex_res;
            ed.world.status = Some(match ed.erode_terrain(&cfg, tex_res) {
                Ok(st) => format!("eroded d={:.3}m", st.mean_abs_delta),
                Err(e) => format!("error: {e}"),
            });
        }
    });

    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("world_prop_kind")
            .selected_text(ed.world.scatter_kind.label())
            .width(86.0)
            .show_ui(ui, |ui| {
                for k in PropKind::ALL {
                    ui.selectable_value(&mut ed.world.scatter_kind, k, k.label());
                }
            });
        ui.add(DragValue::new(&mut ed.world.scatter_count).range(1..=500));
        if ui.button("Scatter").clicked() {
            let cfg = ScatterConfig {
                seed: ed.world.seed.wrapping_add(77),
                min_distance: ed.world.scatter_min_dist,
                max_count: ed.world.scatter_count as usize,
                max_slope_deg: ed.world.scatter_max_slope,
                ..Default::default()
            };
            let kind = ed.world.scatter_kind;
            ed.world.status = Some(match ed.scatter_world_props(Some(kind), None, cfg) {
                Ok(st) => format!("scattered {} props", st.spawned),
                Err(e) => format!("error: {e}"),
            });
        }
    });

    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("world_blockout")
            .selected_text(ed.world.blockout_preset.label())
            .width(104.0)
            .show_ui(ui, |ui| {
                for b in BlockoutPreset::ALL {
                    ui.selectable_value(&mut ed.world.blockout_preset, b, b.label());
                }
            });
        if ui.button("Blockout").clicked() {
            let cfg = BlockoutConfig {
                preset: ed.world.blockout_preset,
                seed: ed.world.seed.wrapping_add(500),
                grid_size: [
                    ed.world.blockout_tiles as usize,
                    ed.world.blockout_tiles as usize,
                ],
                tile_size: ed.world.blockout_tile_size,
                ..Default::default()
            };
            ed.world.status = Some(match ed.generate_world_blockout(cfg, true, true) {
                Ok(st) => format!("{} meshes, {} cols", st.meshes, st.colliders),
                Err(e) => format!("error: {e}"),
            });
        }
    });

    ui.add(egui::TextEdit::singleline(&mut ed.world.export_path).desired_width(f32::INFINITY));
    ui.horizontal(|ui| {
        ui.checkbox(&mut ed.world.use_gpu_instancing, "GPU Inst");
        if ui.button("Export World .glb").clicked() {
            let p = PathBuf::from(&ed.world.export_path);
            let inst = ed.world.use_gpu_instancing;
            ed.world.status = Some(
                match ed.export_world_glb_file(&p, inst, true, None, aspect) {
                    Ok((bytes, n_inst, n_col)) => format!(
                        "{:.1} KB ({n_inst} inst, {n_col} col)",
                        bytes as f64 / 1024.0
                    ),
                    Err(e) => format!("error: {e}"),
                },
            );
        }
    });

    if let Some(s) = &ed.world.status {
        ui.label(RichText::new(s).small().color(Color32::from_gray(150)));
    }
}
