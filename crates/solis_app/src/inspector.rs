//! Engineering inspector (egui): neutral graphite theme in the spirit of Blender / RenderDoc,
//! no emoji, no gradients, one muted selection accent. The panel stays <= 14% of the
//! window width so the viewport keeps >= 85% of the area.

use egui::{Color32, CornerRadius, FontId, RichText, Stroke, TextStyle, Visuals};
use solis_core::tonemap::ToneMap;
use solis_gpu::ViewMode;

use crate::create_panel::{self, CreateState};
use crate::editor::lights::LIGHT_PRESETS;
use crate::editor::Editor;
use crate::orbit::AxisView;
use crate::outliner::{self, header};

/// Panel width bounds in points; the actual width is 18% of the window.
const PANEL_MIN: f32 = 228.0;
const PANEL_MAX: f32 = 284.0;

/// Panel width in points for a window `width_px` wide at `ppp` pixels per point.
pub fn panel_width(width_px: u32, ppp: f32) -> f32 {
    (0.18 * width_px as f32 / ppp.max(0.5)).clamp(PANEL_MIN, PANEL_MAX)
}

/// Top-level workspace tabs in the Studio inspector.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum WorkspaceTab {
    #[default]
    Scene,
    Model,
    Sculpt,
    Bake,
    Rig,
    World,
    Sim,
    Render,
}

impl WorkspaceTab {
    const ROW1: [Self; 4] = [Self::Scene, Self::Model, Self::Sculpt, Self::Bake];
    const ROW2: [Self; 4] = [Self::Rig, Self::World, Self::Sim, Self::Render];

    pub fn label(self) -> &'static str {
        match self {
            Self::Scene => "Scene",
            Self::Model => "Model",
            Self::Sculpt => "Sculpt",
            Self::Bake => "Bake",
            Self::Rig => "Rig",
            Self::World => "World",
            Self::Sim => "Sim",
            Self::Render => "Render",
        }
    }
}

/// User-editable render & viewport settings.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub exposure: f32,
    pub tonemap: ToneMap,
    pub env_rotation: f32,
    pub env_strength: f32,
    pub denoise: bool,
    pub dn_iterations: u32,
    pub view_mode: ViewMode,
    pub wireframe: bool,
    pub tab: WorkspaceTab,
}

/// Read-only numbers shown in the panel.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub spp: u32,
    pub mrays: f64,
    pub msamples: f64,
    pub viewport: (u32, u32),
    pub triangles: usize,
    pub adapter: String,
    pub hdri: Option<String>,
    pub last_saved: Option<String>,
    /// Last live scene update: BVH build / total ms.
    pub bvh_ms: f64,
    pub update_ms: f64,
}

#[derive(Debug, Default)]
pub struct Actions {
    pub save_png: bool,
    pub reset_camera: bool,
    /// Demos menu pick: scene name from [`crate::scenes::DEMOS`].
    pub demo: Option<&'static str>,
    pub axis_view: Option<AxisView>,
    pub toggle_ortho: bool,
    pub set_focal_mm: Option<f32>,
    pub start_turntable: bool,
    pub cancel_turntable: bool,
}

pub fn apply_theme(ctx: &egui::Context) {
    let g = Color32::from_gray;
    let mut v = Visuals::dark();
    v.panel_fill = g(42);
    v.window_fill = g(42);
    v.extreme_bg_color = g(28);
    v.faint_bg_color = g(47);
    v.code_bg_color = g(34);
    v.window_stroke = Stroke::new(1.0_f32, g(22));
    v.window_shadow = egui::Shadow::NONE;
    v.popup_shadow = egui::Shadow::NONE;
    v.window_corner_radius = CornerRadius::same(3);
    v.menu_corner_radius = CornerRadius::same(3);
    v.selection.bg_fill = Color32::from_rgb(71, 114, 179);
    v.selection.stroke = Stroke::new(1.0_f32, g(235));
    v.hyperlink_color = Color32::from_rgb(120, 156, 210);
    v.slider_trailing_fill = true;
    let ni = &mut v.widgets.noninteractive;
    ni.bg_fill = g(42);
    ni.weak_bg_fill = g(42);
    ni.bg_stroke = Stroke::new(1.0_f32, g(56));
    ni.fg_stroke = Stroke::new(1.0_f32, g(186));
    for (w, fill) in [
        (&mut v.widgets.inactive, 60u8),
        (&mut v.widgets.hovered, 72),
        (&mut v.widgets.active, 86),
        (&mut v.widgets.open, 66),
    ] {
        w.bg_fill = g(fill);
        w.weak_bg_fill = g(fill);
        w.bg_stroke = Stroke::new(1.0_f32, g(fill.saturating_sub(18)));
        w.fg_stroke = Stroke::new(1.0_f32, g(222));
        w.corner_radius = CornerRadius::same(3);
        w.expansion = 0.0;
    }
    ctx.set_visuals(v);
    ctx.style_mut(|s| {
        s.spacing.item_spacing = egui::vec2(6.0, 4.0);
        s.spacing.interact_size.y = 20.0;
        s.spacing.slider_width = 104.0;
        for (style, size) in [
            (TextStyle::Body, 13.0),
            (TextStyle::Button, 13.0),
            (TextStyle::Small, 11.0),
            (TextStyle::Heading, 14.0),
            (TextStyle::Monospace, 12.0),
        ] {
            let font = if style == TextStyle::Monospace {
                FontId::monospace(size)
            } else {
                FontId::proportional(size)
            };
            s.text_styles.insert(style, font);
        }
    });
}

/// Studio lighting presets: area lights in the graph plus HDRI / background settings.
fn light_presets(ui: &mut egui::Ui, s: &mut Settings, ed: &mut Editor) {
    ui.label(RichText::new("Lighting preset").color(Color32::from_gray(160)));
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(4.0, 3.0);
        for p in &LIGHT_PRESETS {
            if ui.button(p.name).clicked() {
                ed.apply_light_preset(p);
                s.env_strength = p.env_strength;
                s.env_rotation = p.env_rotation_deg;
            }
        }
    });
}

fn kv(ui: &mut egui::Ui, key: &str, value: String) {
    ui.label(RichText::new(key).color(Color32::from_gray(160)));
    ui.label(RichText::new(value).monospace());
    ui.end_row();
}

/// Compact floating viewport shading & camera bar at top-left of the viewport.
pub fn viewport_bar(
    ctx: &egui::Context,
    s: &mut Settings,
    ed: &mut Editor,
    ortho: bool,
    act: &mut Actions,
) {
    egui::Area::new(egui::Id::new("viewport_bar"))
        .fixed_pos(egui::pos2(8.0, 8.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(30, 32, 36, 215))
                .stroke(Stroke::new(1.0_f32, Color32::from_gray(58)))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(egui::Margin::symmetric(6, 3))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        for m in [
                            ViewMode::PathTraced,
                            ViewMode::Clay,
                            ViewMode::Normals,
                            ViewMode::UvChecker,
                        ] {
                            ui.selectable_value(&mut s.view_mode, m, m.short())
                                .on_hover_text(m.label());
                        }
                        egui::ComboBox::from_id_salt("vp_channel_mode")
                            .selected_text(
                                if matches!(
                                    s.view_mode,
                                    ViewMode::BaseColor
                                        | ViewMode::Roughness
                                        | ViewMode::Metallic
                                        | ViewMode::Ao
                                        | ViewMode::NormalMap
                                ) {
                                    s.view_mode.short()
                                } else {
                                    "Ch"
                                },
                            )
                            .width(46.0)
                            .show_ui(ui, |ui| {
                                for m in ViewMode::ALL {
                                    ui.selectable_value(&mut s.view_mode, m, m.label());
                                }
                            });
                        ui.separator();
                        ui.toggle_value(&mut s.wireframe, "Wire")
                            .on_hover_text("GPU wireframe overlay (Shift+Z)");
                        ui.toggle_value(&mut ed.show_grid, "Grid")
                            .on_hover_text("Ground grid & world axes");
                        ui.separator();
                        let proj_lbl = if ortho { "Ortho" } else { "Persp" };
                        if ui
                            .selectable_label(ortho, proj_lbl)
                            .on_hover_text("Toggle Orthographic / Perspective (Num5)")
                            .clicked()
                        {
                            act.toggle_ortho = true;
                        }
                        for (lbl, v, tip) in [
                            ("F", AxisView::Front, "Front view (Num1)"),
                            ("R", AxisView::Right, "Right view (Num3)"),
                            ("T", AxisView::Top, "Top view (Num7)"),
                        ] {
                            if ui.button(lbl).on_hover_text(tip).clicked() {
                                act.axis_view = Some(v);
                            }
                        }
                        if ed.selected.and_then(|n| ed.rig_asset(n)).is_some() {
                            ui.separator();
                            ui.toggle_value(&mut ed.rig.timeline_open, "Timeline");
                        }
                    });
                });
        });
}

fn tab_strip(ui: &mut egui::Ui, tab: &mut WorkspaceTab) {
    ui.add_space(4.0);
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(3.0, 3.0);
        ui.spacing_mut().button_padding = egui::vec2(4.0, 2.0);
        for row in [WorkspaceTab::ROW1, WorkspaceTab::ROW2] {
            ui.columns(4, |cols| {
                for (c, t) in cols.iter_mut().zip(row) {
                    c.vertical_centered_justified(|ui| {
                        ui.selectable_value(tab, t, RichText::new(t.label()).size(12.0));
                    });
                }
            });
        }
    });
    ui.separator();
}

/// Draws the right-hand tabbed inspector and floating viewport bar; returns one-shot actions.
#[allow(clippy::too_many_arguments)]
pub fn panel(
    ctx: &egui::Context,
    width: f32,
    s: &mut Settings,
    st: &Stats,
    ed: &mut Editor,
    cr: &mut CreateState,
    ortho: bool,
    focal_mm: f32,
    turntable_progress: Option<(u32, u32)>,
) -> Actions {
    let mut act = Actions::default();
    viewport_bar(ctx, s, ed, ortho, &mut act);
    egui::SidePanel::right("inspector")
        .exact_width(width)
        .resizable(false)
        .show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Solis Studio").strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.menu_button("Demos", |ui| {
                        for (name, label) in crate::scenes::DEMOS {
                            if ui.button(label).clicked() {
                                act.demo = Some(name);
                                ui.close_menu();
                            }
                        }
                    });
                });
            });
            tab_strip(ui, &mut s.tab);
            if s.tab != WorkspaceTab::Scene && s.tab != WorkspaceTab::Render {
                let active = ed
                    .selected
                    .and_then(|i| ed.graph.nodes.get(i))
                    .map_or("No active object", |n| n.name.as_str());
                ui.label(
                    RichText::new(format!("Active: {active}"))
                        .small()
                        .monospace()
                        .color(Color32::from_gray(165)),
                );
            }
            egui::ScrollArea::vertical()
                .id_salt("inspector_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| match s.tab {
                    WorkspaceTab::Scene => {
                        outliner::scene_section(ui, ed);
                        outliner::object_section(ui, ed);
                        outliner::material_section(ui, ed);
                        create_panel::export_section(ui, ed, cr);
                    }
                    WorkspaceTab::Model => {
                        create_panel::create_section(ui, ed, cr);
                        crate::poly_panel::poly_section(ui, ed, cr.at);
                        create_panel::modifiers_section(ui, ed, cr);
                        create_panel::boolean_section(ui, ed, cr);
                        if let Some(sel) = ed.selected.filter(|&i| i < ed.graph.nodes.len()) {
                            header(ui, "OBJECT OPS");
                            outliner::object_ops_row(ui, ed, sel);
                        }
                    }
                    WorkspaceTab::Sculpt => {
                        crate::sculpt_panel::sculpt_section(ui, ed);
                        crate::hair_panel::hair_section(ui, ed);
                    }
                    WorkspaceTab::Bake => {
                        crate::gamedev_panel::gamedev_section(ui, ed, cr.aspect);
                        crate::smart_tex_panel::smart_tex_section(ui, ed);
                    }
                    WorkspaceTab::Rig => {
                        crate::rig_panel::rig_section(ui, ed, cr.aspect);
                        crate::morph_panel::morph_section(ui, ed, cr.aspect);
                    }
                    WorkspaceTab::World => {
                        crate::world_panel::world_section(ui, ed, cr.aspect);
                    }
                    WorkspaceTab::Sim => {
                        crate::physics_panel::physics_section(ui, ed);
                    }
                    WorkspaceTab::Render => {
                        settings_sections(
                            ui,
                            width,
                            s,
                            st,
                            ed,
                            focal_mm,
                            turntable_progress,
                            &mut act,
                        );
                    }
                });
        });
    act
}

#[allow(clippy::too_many_arguments)]
fn settings_sections(
    ui: &mut egui::Ui,
    width: f32,
    s: &mut Settings,
    st: &Stats,
    ed: &mut Editor,
    focal_mm: f32,
    turntable_progress: Option<(u32, u32)>,
    act: &mut Actions,
) {
    header(ui, "RENDER");
    egui::Grid::new("render")
        .num_columns(2)
        .spacing([10.0, 3.0])
        .show(ui, |ui| {
            kv(ui, "Samples", format!("{} spp", st.spp));
            kv(ui, "Rays", format!("{:.0} Mrays/s", st.mrays));
            kv(ui, "Paths", format!("{:.1} M/s", st.msamples));
            kv(
                ui,
                "Viewport",
                format!("{}x{}", st.viewport.0, st.viewport.1),
            );
            kv(ui, "Triangles", st.triangles.to_string());
            kv(
                ui,
                "Rebuild",
                format!("{:.1} / {:.1} ms", st.bvh_ms, st.update_ms),
            );
            let (u, r) = (ed.history.undo_len(), ed.history.redo_len());
            kv(ui, "Undo", format!("{u} / {r}"));
        });
    header(ui, "COLOR");
    egui::ComboBox::from_id_salt("view_transform")
        .selected_text(s.tonemap.label())
        .width(width - 16.0)
        .show_ui(ui, |ui| {
            for t in ToneMap::ALL {
                ui.selectable_value(&mut s.tonemap, t, t.label());
            }
        });
    ui.add(
        egui::Slider::new(&mut s.exposure, -6.0..=6.0)
            .step_by(0.1)
            .text("EV"),
    );
    header(ui, "ENVIRONMENT");
    let hdri = st.hdri.as_deref().unwrap_or("none (scene background)");
    ui.label(RichText::new(hdri).monospace().small());
    ui.add_enabled_ui(st.hdri.is_some(), |ui| {
        ui.add(
            egui::Slider::new(&mut s.env_rotation, 0.0..=360.0)
                .step_by(1.0)
                .text("Rot"),
        );
        ui.add(
            egui::Slider::new(&mut s.env_strength, 0.0..=4.0)
                .step_by(0.05)
                .text("Str"),
        );
    });
    light_presets(ui, s, ed);
    let r2 = crate::render_panel::render2_sections(ui, ed, focal_mm, turntable_progress);
    act.set_focal_mm = r2.set_focal_mm;
    act.start_turntable = r2.start_turntable;
    act.cancel_turntable = r2.cancel_turntable;
    header(ui, "DENOISER");
    ui.checkbox(&mut s.denoise, "A-Trous (viewport)");
    ui.add_enabled_ui(s.denoise, |ui| {
        ui.add(egui::Slider::new(&mut s.dn_iterations, 1..=5).text("Iter"));
    });
    header(ui, "OUTPUT");
    ui.horizontal(|ui| {
        act.save_png = ui.button("Save PNG").clicked();
        act.reset_camera = ui.button("Reset view").clicked();
    });
    if let Some(p) = &st.last_saved {
        ui.label(RichText::new(p).small().color(Color32::from_gray(150)));
    }
    ui.add_space(6.0);
    ui.label(
        RichText::new(&st.adapter)
            .small()
            .color(Color32::from_gray(120)),
    );
}
