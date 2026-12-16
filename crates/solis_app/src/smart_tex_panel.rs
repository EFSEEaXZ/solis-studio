//! `SMART TEXTURE` section of the Studio `Bake` tab: presets, full PBR layer stack editor,
//! 3D viewport mask brush painting and engine-specific texture pack export (Godot / Unity / UE).

use std::path::Path;

use egui::{Color32, RichText};
use solis_gamedev::{
    BlendMode, EngineTarget, MaskKind, MaterialLayer, NoiseKind, PaintBlend, PaintMask,
    SmartPreset, StampKind,
};

use crate::editor::Editor;
use crate::outliner::header;

const TEX_SIZES: [u32; 3] = [512, 1024, 2048];

pub fn smart_tex_section(ui: &mut egui::Ui, ed: &mut Editor) {
    header(ui, "SMART TEXTURE");
    let Some(sel) = ed.selected.filter(|&i| i < ed.graph.nodes.len()) else {
        ui.label(
            RichText::new("Select a UV-unwrapped mesh for Smart PBR")
                .small()
                .color(Color32::from_gray(140)),
        );
        return;
    };

    let mesh_slot = ed.graph.nodes[sel].mesh;
    let has_uv = ed
        .graph
        .meshes
        .get(mesh_slot)
        .is_some_and(|m| m.uvs.is_some());

    let mut changed = false;
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("smart_tex_preset")
            .selected_text(ed.smart_tex.preset.label())
            .width(114.0)
            .show_ui(ui, |ui| {
                for p in SmartPreset::ALL {
                    if ui
                        .selectable_value(&mut ed.smart_tex.preset, p, p.label())
                        .changed()
                    {
                        changed = true;
                    }
                }
            });
        egui::ComboBox::from_id_salt("smart_tex_res")
            .selected_text(format!("{}", ed.smart_tex.resolution))
            .width(54.0)
            .show_ui(ui, |ui| {
                for sz in TEX_SIZES {
                    ui.selectable_value(&mut ed.smart_tex.resolution, sz, format!("{sz}"));
                }
            });
    });

    changed |= ui
        .add(
            egui::Slider::new(&mut ed.smart_tex.edge_wear, 0.0..=2.0)
                .step_by(0.05)
                .text("Edge Wear"),
        )
        .changed();
    changed |= ui
        .add(
            egui::Slider::new(&mut ed.smart_tex.dirt, 0.0..=2.0)
                .step_by(0.05)
                .text("Dirt"),
        )
        .changed();
    changed |= ui
        .add(
            egui::Slider::new(&mut ed.smart_tex.grunge, 0.0..=2.0)
                .step_by(0.05)
                .text("Grunge"),
        )
        .changed();

    if changed {
        let _ = ed.apply_smart_material(
            sel,
            ed.smart_tex.preset,
            ed.smart_tex.edge_wear,
            ed.smart_tex.dirt,
            ed.smart_tex.grunge,
        );
    }

    ui.horizontal(|ui| {
        if ui
            .add_enabled(has_uv, egui::Button::new("Bake PBR"))
            .on_hover_text("Generate BaseColor, MetallicRoughness, Normal & AO on GPU")
            .clicked()
        {
            ensure_stack(ed, sel);
            ed.smart_tex.pending_bake = Some((sel, false));
        }
        let has_latest = ed.smart_tex.latest_pbr.contains_key(&sel);
        if ui
            .add_enabled(has_uv, egui::Button::new("Apply Viewport"))
            .on_hover_text("Bake (if needed) and bind Smart PBR maps to the viewport material")
            .clicked()
        {
            if has_latest {
                if let Some(pbr) = ed.smart_tex.latest_pbr.get(&sel).cloned() {
                    ed.smart_tex.status = Some(match ed.apply_smart_pbr_to_viewport(sel, pbr) {
                        Ok(_) => "applied Smart PBR to viewport".to_owned(),
                        Err(e) => format!("error: {e}"),
                    });
                }
            } else {
                ensure_stack(ed, sel);
                ed.smart_tex.pending_bake = Some((sel, true));
            }
        }
    });

    // Interactive PBR Layer Stack Editor
    egui::CollapsingHeader::new("Layer Stack Editor")
        .default_open(false)
        .show(ui, |ui| {
            ensure_stack(ed, sel);
            layer_stack_ui(ui, ed, sel);
        });

    // 3D Mask Brush Painting
    egui::CollapsingHeader::new("3D Mask Paint Brush")
        .default_open(false)
        .show(ui, |ui| {
            ensure_stack(ed, sel);
            paint_mask_ui(ui, ed, sel, mesh_slot, has_uv);
        });

    // Interactive 3D Multi-Channel PBR Texture Painting
    tex_paint_section(ui, ed, sel, has_uv);

    // Engine Texture Export Presets (glTF/Godot, Unity URP, Unreal)
    header(ui, "ENGINE TEXTURE PACK");
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("engine_pack_target")
            .selected_text(ed.smart_tex.engine_target.label())
            .width(114.0)
            .show_ui(ui, |ui| {
                for t in EngineTarget::ALL {
                    ui.selectable_value(&mut ed.smart_tex.engine_target, t, t.label());
                }
            });
        if ui
            .add_enabled(has_uv, egui::Button::new("Export Pack"))
            .on_hover_text("Write channel-packed PBR maps for the selected game engine")
            .clicked()
        {
            let dir = Path::new(&ed.smart_tex.pack_dir).to_path_buf();
            let target = ed.smart_tex.engine_target;
            ed.smart_tex.status = Some(match ed.export_engine_pack_node(sel, target, &dir) {
                Ok(files) => format!("exported {} {} PNGs", files.len(), target.label()),
                Err(e) => format!("error: {e}"),
            });
        }
    });
    ui.add(egui::TextEdit::singleline(&mut ed.smart_tex.pack_dir).desired_width(f32::INFINITY));

    if let Some(s) = &ed.smart_tex.status {
        ui.label(RichText::new(s).small().color(Color32::from_gray(150)));
    }
}

fn ensure_stack(ed: &mut Editor, sel: usize) {
    if !ed.smart_tex.stacks.contains_key(&sel) {
        let _ = ed.apply_smart_material(
            sel,
            ed.smart_tex.preset,
            ed.smart_tex.edge_wear,
            ed.smart_tex.dirt,
            ed.smart_tex.grunge,
        );
    }
}

fn layer_stack_ui(ui: &mut egui::Ui, ed: &mut Editor, sel: usize) {
    let Some(stack) = ed.smart_tex.stacks.get_mut(&sel) else {
        return;
    };
    let count = stack.layers.len();
    if count == 0 {
        return;
    }
    ed.smart_tex.active_layer = ed.smart_tex.active_layer.min(count - 1);
    let mut active = ed.smart_tex.active_layer;

    ui.horizontal(|ui| {
        if ui.button("+ Add").clicked()
            && stack.layers.len() < solis_gamedev::smart_mat::MAX_SMART_LAYERS
        {
            let mut nl = MaterialLayer {
                name: format!("Layer {}", stack.layers.len()),
                ..Default::default()
            };
            nl.mask.kind = MaskKind::Constant;
            stack.layers.push(nl);
            active = stack.layers.len() - 1;
        }
        if ui
            .add_enabled(stack.layers.len() > 1, egui::Button::new("- Del"))
            .clicked()
        {
            stack.layers.remove(active);
            active = active.min(stack.layers.len() - 1);
        }
        if ui
            .add_enabled(active > 0, egui::Button::new("^"))
            .on_hover_text("Move layer down in stack")
            .clicked()
        {
            stack.layers.swap(active, active - 1);
            active -= 1;
        }
        if ui
            .add_enabled(active + 1 < stack.layers.len(), egui::Button::new("v"))
            .on_hover_text("Move layer up in stack")
            .clicked()
        {
            stack.layers.swap(active, active + 1);
            active += 1;
        }
    });

    for (i, l) in stack.layers.iter().enumerate() {
        let tag = format!("{i}: {} ({:.0}%)", l.name, l.opacity * 100.0);
        if ui
            .selectable_label(active == i, RichText::new(tag).small())
            .clicked()
        {
            active = i;
        }
    }
    ed.smart_tex.active_layer = active;

    let mut dirty = false;
    if let Some(l) = stack.layers.get_mut(active) {
        ui.separator();
        dirty |= ui
            .add(egui::TextEdit::singleline(&mut l.name).desired_width(f32::INFINITY))
            .changed();
        ui.horizontal(|ui| {
            dirty |= ui.color_edit_button_rgb(&mut l.albedo).changed();
            ui.label("Albedo");
        });
        dirty |= ui
            .add(egui::Slider::new(&mut l.opacity, 0.0..=1.0).text("Opacity"))
            .changed();
        dirty |= ui
            .add(egui::Slider::new(&mut l.roughness, 0.04..=1.0).text("Rough"))
            .changed();
        dirty |= ui
            .add(egui::Slider::new(&mut l.metallic, 0.0..=1.0).text("Metal"))
            .changed();

        ui.horizontal(|ui| {
            ui.label(RichText::new("Blend").small());
            egui::ComboBox::from_id_salt("layer_blend")
                .selected_text(l.blend_mode.label())
                .width(96.0)
                .show_ui(ui, |ui| {
                    for b in BlendMode::ALL {
                        dirty |= ui
                            .selectable_value(&mut l.blend_mode, b, b.label())
                            .changed();
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Mask").small());
            egui::ComboBox::from_id_salt("layer_mask_kind")
                .selected_text(l.mask.kind.label())
                .width(108.0)
                .show_ui(ui, |ui| {
                    for mk in MaskKind::ALL {
                        dirty |= ui
                            .selectable_value(&mut l.mask.kind, mk, mk.label())
                            .changed();
                    }
                });
        });
        if l.mask.kind != MaskKind::Constant {
            dirty |= ui
                .add(egui::Slider::new(&mut l.mask.strength, 0.0..=2.0).text("Str"))
                .changed();
            dirty |= ui
                .add(egui::Slider::new(&mut l.mask.threshold, 0.0..=1.0).text("Thresh"))
                .changed();
            dirty |= ui
                .add(egui::Slider::new(&mut l.mask.contrast, 0.2..=10.0).text("Contr"))
                .changed();
            dirty |= ui.checkbox(&mut l.mask.invert, "Invert mask").changed();
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new("Noise").small());
            egui::ComboBox::from_id_salt("layer_noise")
                .selected_text(l.height_noise.label())
                .width(96.0)
                .show_ui(ui, |ui| {
                    for nk in NoiseKind::ALL {
                        dirty |= ui
                            .selectable_value(&mut l.height_noise, nk, nk.label())
                            .changed();
                    }
                });
        });
        dirty |= ui
            .add(egui::Slider::new(&mut l.height_scale, 0.0..=2.0).text("Bump"))
            .changed();
        dirty |= ui
            .add(egui::Slider::new(&mut l.height_freq, 1.0..=64.0).text("Freq"))
            .changed();
    }
    if dirty {
        ed.smart_tex.latest_pbr.remove(&sel);
    }
}

fn paint_mask_ui(ui: &mut egui::Ui, ed: &mut Editor, sel: usize, mesh_slot: usize, has_uv: bool) {
    let layer_names: Vec<String> = ed
        .smart_tex
        .stacks
        .get(&sel)
        .map(|s| s.layers.iter().map(|l| l.name.clone()).collect())
        .unwrap_or_default();
    if layer_names.is_empty() {
        return;
    }
    ed.smart_tex.active_layer = ed.smart_tex.active_layer.min(layer_names.len() - 1);

    ui.horizontal(|ui| {
        let lbl = if ed.smart_tex.paint_active {
            "Painting Mask (ON)"
        } else {
            "Paint Mask in 3D"
        };
        if ui
            .add_enabled(
                has_uv,
                egui::Button::new(lbl).selected(ed.smart_tex.paint_active),
            )
            .on_hover_text("LMB drag directly on the 3D mesh to paint layer mask (Ctrl erases)")
            .clicked()
        {
            ed.smart_tex.paint_active = !ed.smart_tex.paint_active;
            if ed.smart_tex.paint_active {
                ed.sculpt.active = false;
                ed.poly.active = false;
            }
        }
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Layer").small());
        egui::ComboBox::from_id_salt("paint_mask_layer")
            .selected_text(&layer_names[ed.smart_tex.active_layer])
            .width(114.0)
            .show_ui(ui, |ui| {
                for (i, name) in layer_names.iter().enumerate() {
                    ui.selectable_value(&mut ed.smart_tex.active_layer, i, format!("{i}: {name}"));
                }
            });
    });
    ui.add(
        egui::Slider::new(&mut ed.smart_tex.paint_radius, 0.005..=0.25)
            .step_by(0.005)
            .text("UV Rad"),
    );
    ui.add(
        egui::Slider::new(&mut ed.smart_tex.paint_strength, 0.05..=1.0)
            .step_by(0.05)
            .text("Strength"),
    );
    ui.checkbox(&mut ed.smart_tex.paint_erase, "Erase (or hold Ctrl)");

    let key = (mesh_slot, ed.smart_tex.active_layer);
    ui.horizontal(|ui| {
        if ui.button("Fill 1").clicked() {
            ed.smart_tex
                .paint_masks
                .entry(key)
                .or_insert_with(|| PaintMask::new_filled(256, 255))
                .fill(255);
            ed.smart_tex.tex_gen = ed.smart_tex.tex_gen.wrapping_add(1);
            ed.smart_tex.pending_paint_bake = Some(sel);
        }
        if ui.button("Fill 0").clicked() {
            ed.smart_tex
                .paint_masks
                .entry(key)
                .or_insert_with(|| PaintMask::new_filled(256, 0))
                .fill(0);
            ed.smart_tex.tex_gen = ed.smart_tex.tex_gen.wrapping_add(1);
            ed.smart_tex.pending_paint_bake = Some(sel);
        }
        if ui.button("Clear").clicked() {
            ed.smart_tex.paint_masks.remove(&key);
            ed.smart_tex.tex_gen = ed.smart_tex.tex_gen.wrapping_add(1);
            ed.smart_tex.pending_paint_bake = Some(sel);
        }
    });
}

fn tex_paint_section(ui: &mut egui::Ui, ed: &mut Editor, sel: usize, has_uv: bool) {
    header(ui, "3D PBR TEXTURE PAINT");
    let active = ed.tex_paint_active();
    ui.horizontal(|ui| {
        let lbl = if active { "Painting (ON)" } else { "3D Paint" };
        if ui
            .add_enabled(has_uv, egui::Button::new(lbl).selected(active))
            .on_hover_text("Paint Albedo/Metallic/Roughness/Height directly on the 3D mesh")
            .clicked()
        {
            ed.set_tex_paint_active(!active);
        }
        ui.add_enabled(
            has_uv,
            egui::Button::new("Fill Island").selected(ed.tex_paint.fill_island_mode),
        )
        .clicked()
        .then(|| ed.tex_paint.fill_island_mode = !ed.tex_paint.fill_island_mode);
        if ui
            .add_enabled(has_uv, egui::Button::new("Clear"))
            .on_hover_text("Reset painted canvas to base material / Smart PBR")
            .clicked()
        {
            ed.tex_paint.status = Some(match ed.paint_pbr_clear(sel) {
                Ok(()) => "cleared paint canvas".to_owned(),
                Err(e) => format!("error: {e}"),
            });
        }
    });

    ui.horizontal(|ui| {
        let b = &mut ed.tex_paint.brush;
        ui.toggle_value(&mut b.paint_color, "Col");
        ui.toggle_value(&mut b.paint_metallic, "Met");
        ui.toggle_value(&mut b.paint_roughness, "Rgh");
        ui.toggle_value(&mut b.paint_height, "Hgt");
    });

    {
        let b = &mut ed.tex_paint.brush;
        ui.horizontal(|ui| {
            ui.color_edit_button_rgb(&mut b.color);
            ui.label("Color");
            ui.checkbox(&mut b.sym_x, "Sym X");
        });
        ui.add(egui::Slider::new(&mut b.metallic, 0.0..=1.0).text("Metal"));
        ui.add(egui::Slider::new(&mut b.roughness, 0.04..=1.0).text("Rough"));
        if b.paint_height {
            ui.add(egui::Slider::new(&mut b.height, 0.0..=1.0).text("Height"));
            ui.add(
                egui::Slider::new(&mut ed.tex_paint.height_strength, 0.0..=8.0)
                    .step_by(0.25)
                    .text("Bump"),
            );
        }
        let b = &mut ed.tex_paint.brush;
        ui.add(
            egui::Slider::new(&mut b.radius, 0.005..=0.5)
                .logarithmic(true)
                .text("Radius"),
        );
        ui.add(egui::Slider::new(&mut b.hardness, 0.0..=1.0).text("Hard"));
        ui.add(egui::Slider::new(&mut b.strength, 0.02..=1.0).text("Strength"));

        ui.horizontal(|ui| {
            ui.label(RichText::new("Stamp").small());
            egui::ComboBox::from_id_salt("tex_paint_stamp")
                .selected_text(b.stamp.label())
                .width(74.0)
                .show_ui(ui, |ui| {
                    for s in StampKind::ALL {
                        ui.selectable_value(&mut b.stamp, s, s.label());
                    }
                });
            egui::ComboBox::from_id_salt("tex_paint_blend")
                .selected_text(b.blend.label())
                .width(68.0)
                .show_ui(ui, |ui| {
                    for bm in PaintBlend::ALL {
                        ui.selectable_value(&mut b.blend, bm, bm.label());
                    }
                });
        });

        let mut deg = b.angle_rad.to_degrees();
        if ui
            .add(egui::Slider::new(&mut deg, -180.0..=180.0).text("Angle°"))
            .changed()
        {
            b.angle_rad = deg.to_radians();
        }
    }

    ui.horizontal(|ui| {
        ui.label(RichText::new("Res").small());
        egui::ComboBox::from_id_salt("tex_paint_res")
            .selected_text(format!("{}", ed.tex_paint.resolution))
            .width(58.0)
            .show_ui(ui, |ui| {
                for sz in TEX_SIZES {
                    ui.selectable_value(&mut ed.tex_paint.resolution, sz, format!("{sz}"));
                }
            });
        if ui
            .add_enabled(has_uv, egui::Button::new("Fill All"))
            .on_hover_text("Flood-fill all UV islands with current brush channels")
            .clicked()
        {
            let brush = ed.tex_paint.brush;
            ed.tex_paint.status = Some(match ed.paint_pbr_fill_island(sel, None, brush) {
                Ok(n) => format!("filled {n} texels"),
                Err(e) => format!("error: {e}"),
            });
        }
    });

    ui.label(
        RichText::new("Drag paint · Ctrl erase · Alt pick · [ ] rad · X sym")
            .small()
            .color(Color32::from_gray(132)),
    );
    if let Some(s) = &ed.tex_paint.status {
        ui.label(RichText::new(s).small().color(Color32::from_gray(155)));
    }
}
