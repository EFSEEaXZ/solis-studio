//! Render, Light, Camera & Post 2.0 sections of the Studio `Render` tab:
//! 35mm Lens Presets, Thin-Lens DoF + Pick Focus, Physical Sky & Sun, Analytic Lights
//! (Point / Spot / Directional), GPU Post-Processing (Bloom, Grading, Vignette), Firefly Clamp,
//! and 1-Click Turntable Render.

use egui::{Color32, RichText};
use solis_gpu::{AnalyticLight, AnalyticLightKind, PostProcess, MAX_ANALYTIC_LIGHTS};

use crate::editor::Editor;
use crate::orbit::LENS_PRESETS_MM;
use crate::outliner::header;

#[derive(Debug, Default)]
pub struct Render2Actions {
    pub set_focal_mm: Option<f32>,
    pub start_turntable: bool,
    pub cancel_turntable: bool,
}

pub fn render2_sections(
    ui: &mut egui::Ui,
    ed: &mut Editor,
    focal_mm: f32,
    turntable_progress: Option<(u32, u32)>,
) -> Render2Actions {
    let mut act = Render2Actions::default();

    // CAMERA & LENS 2.0
    header(ui, "CAMERA & DOF");
    ui.horizontal(|ui| {
        ui.label(RichText::new("Lens").small().color(Color32::from_gray(160)));
        ui.label(RichText::new(format!("{focal_mm:.0}mm")).monospace());
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(3.0, 3.0);
        for mm in LENS_PRESETS_MM {
            let active = (focal_mm - mm).abs() < 1.5;
            if ui
                .selectable_label(active, RichText::new(format!("{mm:.0}")).small())
                .on_hover_text(format!("Set 35mm equivalent focal length to {mm:.0}mm"))
                .clicked()
            {
                act.set_focal_mm = Some(mm);
            }
        }
    });
    ui.horizontal(|ui| {
        ui.checkbox(&mut ed.render2.dof_enabled, "Depth of Field");
        let pick_lbl = if ed.render2.pick_focus_mode {
            "Click Mesh..."
        } else {
            "Pick Focus"
        };
        if ui
            .selectable_label(ed.render2.pick_focus_mode, pick_lbl)
            .on_hover_text("Click any surface in the viewport to lock focus distance")
            .clicked()
        {
            ed.render2.pick_focus_mode = !ed.render2.pick_focus_mode;
        }
    });
    ui.add_enabled_ui(ed.render2.dof_enabled, |ui| {
        ui.add(
            egui::Slider::new(&mut ed.render2.dof_fstop, 1.2..=16.0)
                .logarithmic(true)
                .step_by(0.1)
                .text("f-stop"),
        );
        ui.add(
            egui::Slider::new(&mut ed.render2.dof_focus_dist, 0.1..=25.0)
                .logarithmic(true)
                .text("Focus m"),
        );
    });
    ui.add(
        egui::Slider::new(&mut ed.render2.firefly_clamp, 0.0..=50.0)
            .step_by(0.5)
            .text("Clamp"),
    )
    .on_hover_text("Indirect firefly clamp (0 = off / unbiased)");

    // PHYSICAL SKY & SUN
    header(ui, "PHYSICAL SKY");
    ui.checkbox(&mut ed.render2.sky.enabled, "Enable Sky + Sun")
        .on_hover_text(
            "Procedural Rayleigh/Mie atmosphere with direct solar NEE (used when no HDRI)",
        );
    ui.add_enabled_ui(ed.render2.sky.enabled, |ui| {
        ui.add(
            egui::Slider::new(&mut ed.render2.sky.elevation_deg, -5.0..=88.0)
                .step_by(0.5)
                .text("Elev°"),
        );
        ui.add(
            egui::Slider::new(&mut ed.render2.sky.azimuth_deg, 0.0..=360.0)
                .step_by(1.0)
                .text("Azim°"),
        );
        ui.add(
            egui::Slider::new(&mut ed.render2.sky.sun_angular_deg, 0.25..=12.0)
                .step_by(0.05)
                .text("Sun°"),
        );
        ui.add(
            egui::Slider::new(&mut ed.render2.sky.intensity, 0.1..=4.0)
                .step_by(0.05)
                .text("Power"),
        );
        ui.add(
            egui::Slider::new(&mut ed.render2.sky.turbidity, 1.5..=8.0)
                .step_by(0.1)
                .text("Haze"),
        );
    });

    // ANALYTIC LIGHTS (Point / Spot / Directional)
    header(ui, "ANALYTIC LIGHTS");
    let can_add = ed.render2.analytic_lights.len() < MAX_ANALYTIC_LIGHTS;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        for (lbl, kind, pos, dir, power) in [
            (
                "+Pt",
                AnalyticLightKind::Point,
                [0.7, 1.1, 0.8],
                [0.0, -1.0, 0.0],
                5.0,
            ),
            (
                "+Spot",
                AnalyticLightKind::Spot,
                [-0.9, 1.4, 1.0],
                [0.5, -0.75, -0.5],
                12.0,
            ),
            (
                "+Sun",
                AnalyticLightKind::Directional,
                [0.0, 2.0, 0.0],
                [-0.45, -0.75, -0.45],
                3.0,
            ),
        ] {
            if ui.add_enabled(can_add, egui::Button::new(lbl)).clicked() {
                let n = ed.render2.analytic_lights.len() + 1;
                let _ = ed.add_analytic_light(AnalyticLight {
                    name: format!("{}_{n}", kind.label()),
                    kind,
                    enabled: true,
                    position: pos,
                    direction: dir,
                    color: [1.0, 0.95, 0.88],
                    intensity: power,
                    radius: if kind == AnalyticLightKind::Directional {
                        1.5
                    } else {
                        0.08
                    },
                    spot_deg: 46.0,
                    spot_blend: 0.35,
                });
            }
        }
        ui.toggle_value(&mut ed.render2.show_light_gizmos, "Gizmo");
    });

    let mut del_idx = None;
    for (i, lt) in ed.render2.analytic_lights.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            ui.checkbox(&mut lt.enabled, "");
            let sel = ed.render2.selected_light == Some(i);
            let tag = format!("{} ({})", lt.name, lt.kind.label());
            if ui
                .selectable_label(sel, RichText::new(tag).small())
                .clicked()
            {
                ed.render2.selected_light = Some(i);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("x").clicked() {
                    del_idx = Some(i);
                }
            });
        });
    }
    if let Some(di) = del_idx {
        ed.render2.analytic_lights.remove(di);
        ed.render2.selected_light = if ed.render2.analytic_lights.is_empty() {
            None
        } else {
            Some(di.min(ed.render2.analytic_lights.len() - 1))
        };
    }

    if let Some(sel) = ed
        .render2
        .selected_light
        .filter(|&i| i < ed.render2.analytic_lights.len())
    {
        let lt = &mut ed.render2.analytic_lights[sel];
        ui.separator();
        ui.horizontal(|ui| {
            ui.color_edit_button_rgb(&mut lt.color);
            egui::ComboBox::from_id_salt("analytic_light_kind")
                .selected_text(lt.kind.label())
                .width(86.0)
                .show_ui(ui, |ui| {
                    for k in AnalyticLightKind::ALL {
                        ui.selectable_value(&mut lt.kind, k, k.label());
                    }
                });
        });
        ui.add(
            egui::Slider::new(&mut lt.intensity, 0.0..=100.0)
                .logarithmic(true)
                .text("Power"),
        );
        let rad_lbl = if lt.kind == AnalyticLightKind::Directional {
            "Soft°"
        } else {
            "Radius"
        };
        let rad_max = if lt.kind == AnalyticLightKind::Directional {
            15.0
        } else {
            1.5
        };
        ui.add(egui::Slider::new(&mut lt.radius, 0.0..=rad_max).text(rad_lbl));
        if lt.kind != AnalyticLightKind::Directional {
            vec3_row(ui, "Pos", &mut lt.position, 0.05);
        }
        if lt.kind != AnalyticLightKind::Point {
            vec3_row(ui, "Dir", &mut lt.direction, 0.03);
        }
        if lt.kind == AnalyticLightKind::Spot {
            ui.add(egui::Slider::new(&mut lt.spot_deg, 5.0..=140.0).text("Cone°"));
            ui.add(egui::Slider::new(&mut lt.spot_blend, 0.0..=1.0).text("Blend"));
        }
    }

    // GPU POST-PROCESSING
    header(ui, "POST-PROCESSING");
    {
        let p = &mut ed.render2.post;
        ui.add(
            egui::Slider::new(&mut p.bloom_strength, 0.0..=1.5)
                .step_by(0.02)
                .text("Bloom"),
        );
        if p.bloom_strength > 0.0 {
            ui.add(
                egui::Slider::new(&mut p.bloom_threshold, 0.1..=5.0)
                    .step_by(0.05)
                    .text("Thresh"),
            );
            ui.add(
                egui::Slider::new(&mut p.bloom_radius, 0.25..=3.0)
                    .step_by(0.05)
                    .text("Radius"),
            );
        }
        ui.add(
            egui::Slider::new(&mut p.vignette, 0.0..=1.0)
                .step_by(0.02)
                .text("Vignette"),
        );
        ui.add(
            egui::Slider::new(&mut p.contrast, 0.5..=1.8)
                .step_by(0.02)
                .text("Contrast"),
        );
        ui.add(
            egui::Slider::new(&mut p.saturation, 0.0..=2.0)
                .step_by(0.02)
                .text("Satur"),
        );
        ui.add(
            egui::Slider::new(&mut p.temperature, -1.0..=1.0)
                .step_by(0.02)
                .text("Temp"),
        );
        ui.add(
            egui::Slider::new(&mut p.tint, -1.0..=1.0)
                .step_by(0.02)
                .text("Tint"),
        );
        if !p.is_identity() && ui.small_button("Reset Post").clicked() {
            *p = PostProcess::default();
        }
    }

    // 1-CLICK TURNTABLE RENDER
    header(ui, "TURNTABLE");
    ui.horizontal(|ui| {
        ui.add(
            egui::DragValue::new(&mut ed.render2.turntable_frames)
                .range(4..=120)
                .prefix("Fr "),
        );
        ui.add(
            egui::DragValue::new(&mut ed.render2.turntable_spp)
                .range(4..=512)
                .prefix("SPP "),
        );
    });
    ui.add(egui::TextEdit::singleline(&mut ed.render2.turntable_dir).desired_width(f32::INFINITY));
    if let Some((cur, total)) = turntable_progress {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("Frame {}/{total}", cur + 1))
                    .monospace()
                    .color(Color32::from_rgb(130, 210, 255)),
            );
            if ui.button("Cancel").clicked() {
                act.cancel_turntable = true;
            }
        });
    } else if ui
        .button("Render 360° Turntable")
        .on_hover_text("Orbit 360 degrees and save frame_000.png .. to folder")
        .clicked()
    {
        act.start_turntable = true;
    }

    if let Some(s) = &ed.render2.status {
        ui.label(RichText::new(s).small().color(Color32::from_gray(155)));
    }

    act
}

fn vec3_row(ui: &mut egui::Ui, label: &str, v: &mut [f32; 3], speed: f32) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).small().color(Color32::from_gray(160)));
        for (i, ax) in ["X", "Y", "Z"].iter().enumerate() {
            ui.add(
                egui::DragValue::new(&mut v[i])
                    .speed(speed)
                    .prefix(format!("{ax} "))
                    .max_decimals(2),
            );
        }
    });
}
