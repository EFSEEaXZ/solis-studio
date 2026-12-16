//! Built-in UV & Texture Viewer window (`egui::Window`): inspects baked maps, Smart PBR
//! channels, painted masks and scene textures with `RGB / R / G / B / A` channel filtering,
//! zoom/pan, live UV triangle wireframe overlay and PNG export.

use std::collections::HashSet;
use std::f32::consts::FRAC_PI_2;
use std::path::PathBuf;

use egui::{
    Color32, ColorImage, Pos2, Rect, RichText, Stroke, TextureHandle, TextureOptions, Vec2,
};
use solis_core::glam::Vec2 as GVec2;
use solis_core::history::EditState;
use solis_core::scene::Texture;
use solis_gamedev::{uv_islands, UvConfig};

use crate::editor::Editor;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TexChannel {
    #[default]
    Rgb,
    R,
    G,
    B,
    A,
}

impl TexChannel {
    const ALL: [Self; 5] = [Self::Rgb, Self::R, Self::G, Self::B, Self::A];

    fn label(self) -> &'static str {
        match self {
            Self::Rgb => "RGB",
            Self::R => "R",
            Self::G => "G",
            Self::B => "B",
            Self::A => "A",
        }
    }
}

#[derive(Clone)]
struct UvIslandDrag {
    slot: usize,
    base_uvs: Vec<GVec2>,
    verts: Vec<usize>,
    accum: GVec2,
    before: EditState,
}

#[derive(Clone)]
pub struct UvViewerState {
    pub open: bool,
    pub source_idx: usize,
    pub channel: TexChannel,
    pub show_uv: bool,
    pub edit_islands: bool,
    pub selected_island: Option<usize>,
    pub zoom: f32,
    pub pan: Vec2,
    pub save_path: String,
    pub status: Option<String>,
    cache_key: Option<(String, u64, TexChannel)>,
    handle: Option<TextureHandle>,
    drag: Option<UvIslandDrag>,
}

impl std::fmt::Debug for UvViewerState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UvViewerState")
            .field("open", &self.open)
            .field("source_idx", &self.source_idx)
            .field("channel", &self.channel)
            .finish()
    }
}

impl Default for UvViewerState {
    fn default() -> Self {
        Self {
            open: false,
            source_idx: 0,
            channel: TexChannel::Rgb,
            show_uv: true,
            edit_islands: false,
            selected_island: None,
            zoom: 1.0,
            pan: Vec2::ZERO,
            save_path: "uv_preview.png".to_owned(),
            status: None,
            cache_key: None,
            handle: None,
            drag: None,
        }
    }
}

fn point_in_tri_2d(p: GVec2, a: GVec2, b: GVec2, c: GVec2) -> bool {
    let cross =
        |o: GVec2, u: GVec2, v: GVec2| (u.x - o.x) * (v.y - o.y) - (u.y - o.y) * (v.x - o.x);
    let d1 = cross(p, a, b);
    let d2 = cross(p, b, c);
    let d3 = cross(p, c, a);
    let has_neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
    let has_pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
    !(has_neg && has_pos)
}

fn pick_island(uv: GVec2, uvs: &[GVec2], indices: &[u32], vert_island: &[usize]) -> Option<usize> {
    for tri in indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if let (Some(&u0), Some(&u1), Some(&u2)) = (uvs.get(i0), uvs.get(i1), uvs.get(i2)) {
            if point_in_tri_2d(uv, u0, u1, u2) {
                return vert_island.get(i0).copied();
            }
        }
    }
    let mut best: Option<(f32, usize)> = None;
    for (i, &u) in uvs.iter().enumerate() {
        let d2 = u.distance_squared(uv);
        if d2 <= 0.04 * 0.04 && best.is_none_or(|(bd, _)| d2 < bd) {
            if let Some(&isl) = vert_island.get(i) {
                best = Some((d2, isl));
            }
        }
    }
    best.map(|(_, isl)| isl)
}

enum TexEntry<'a> {
    Checker,
    Ref(&'a Texture),
    Owned(Texture),
    PaintChannel(usize, u8),
}

fn checker_texture() -> Texture {
    let sz = 256u32;
    let mut rgba = Vec::with_capacity((sz * sz * 4) as usize);
    for y in 0..sz {
        for x in 0..sz {
            let cx = x / 16;
            let cy = y / 16;
            let hi = ((cx + cy) & 1) == 0;
            let border = (x % 16 == 0) || (y % 16 == 0);
            let mut r = if hi { 138u8 } else { 58u8 };
            let mut g = if hi { 142u8 } else { 62u8 };
            let mut b = if hi { 154u8 } else { 72u8 };
            if border {
                r = r.saturating_sub(24);
                g = g.saturating_sub(24);
                b = b.saturating_sub(24);
            }
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
    }
    Texture {
        name: "UV Checker".to_owned(),
        width: sz,
        height: sz,
        srgb: true,
        rgba8: rgba,
    }
}

fn filter_rgba(tex: &Texture, ch: TexChannel) -> Vec<u8> {
    if ch == TexChannel::Rgb {
        return tex.rgba8.clone();
    }
    let mut out = vec![255u8; tex.rgba8.len()];
    let lane = match ch {
        TexChannel::Rgb => 0,
        TexChannel::R => 0,
        TexChannel::G => 1,
        TexChannel::B => 2,
        TexChannel::A => 3,
    };
    for (src, dst) in tex
        .rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<4>().0.iter_mut())
    {
        let v = src[lane];
        *dst = [v, v, v, 255];
    }
    out
}

fn collect_entries(ed: &Editor) -> Vec<(String, TexEntry<'_>)> {
    let mut list: Vec<(String, TexEntry<'_>)> = vec![("UV Checker".to_owned(), TexEntry::Checker)];
    if let Some(sel) = ed.selected.filter(|&i| i < ed.graph.nodes.len()) {
        let mesh_slot = ed.graph.nodes[sel].mesh;
        if let Some(b) = ed.gamedev.baked_by_mesh.get(&mesh_slot) {
            list.push(("Baked: Normal".to_owned(), TexEntry::Ref(&b.normal)));
            list.push(("Baked: AO".to_owned(), TexEntry::Ref(&b.ao)));
            list.push(("Baked: Curvature".to_owned(), TexEntry::Ref(&b.curvature)));
            if let Some(t) = &b.height {
                list.push(("Baked: Height".to_owned(), TexEntry::Ref(t)));
            }
            if let Some(t) = &b.thickness {
                list.push(("Baked: Thickness".to_owned(), TexEntry::Ref(t)));
            }
            if let Some(t) = &b.bent_normal {
                list.push(("Baked: BentNormal".to_owned(), TexEntry::Ref(t)));
            }
            if let Some(t) = &b.position {
                list.push(("Baked: Position".to_owned(), TexEntry::Ref(t)));
            }
            if let Some(t) = &b.color_id {
                list.push(("Baked: ColorID".to_owned(), TexEntry::Ref(t)));
            }
        }
        if let Some(pbr) = ed.smart_tex.latest_pbr.get(&sel) {
            list.push((
                "Smart: BaseColor".to_owned(),
                TexEntry::Ref(&pbr.base_color),
            ));
            list.push((
                "Smart: MetallicRoughness".to_owned(),
                TexEntry::Ref(&pbr.metallic_roughness),
            ));
            list.push(("Smart: Normal".to_owned(), TexEntry::Ref(&pbr.normal)));
            list.push(("Smart: AO".to_owned(), TexEntry::Ref(&pbr.ao)));
        }
        if ed.tex_paint.canvases.contains_key(&mesh_slot) {
            list.push((
                "Paint: BaseColor".to_owned(),
                TexEntry::PaintChannel(mesh_slot, 0),
            ));
            list.push((
                "Paint: Metallic".to_owned(),
                TexEntry::PaintChannel(mesh_slot, 1),
            ));
            list.push((
                "Paint: Roughness".to_owned(),
                TexEntry::PaintChannel(mesh_slot, 2),
            ));
            list.push((
                "Paint: Height".to_owned(),
                TexEntry::PaintChannel(mesh_slot, 3),
            ));
        }
        for (&(ms, li), mask) in &ed.smart_tex.paint_masks {
            if ms == mesh_slot {
                let mut rgba = Vec::with_capacity(mask.data.len() * 4);
                for &v in &mask.data {
                    rgba.extend_from_slice(&[v, v, v, 255]);
                }
                list.push((
                    format!("Paint Mask: Layer {li}"),
                    TexEntry::Owned(Texture {
                        name: format!("paint_mask_{li}"),
                        width: mask.width,
                        height: mask.height,
                        srgb: false,
                        rgba8: rgba,
                    }),
                ));
            }
        }
    }
    for (i, tex) in ed.graph.textures.iter().enumerate() {
        list.push((format!("Scene [{i}]: {}", tex.name), TexEntry::Ref(tex)));
    }
    list
}

/// Renders the floating UV & Texture Viewer window when `ed.gamedev.uv_viewer.open` is true.
pub fn draw_window(ctx: &egui::Context, ed: &mut Editor) {
    if !ed.gamedev.uv_viewer.open {
        return;
    }
    let mut open = ed.gamedev.uv_viewer.open;
    let gen = ed
        .smart_tex
        .tex_gen
        .wrapping_add(ed.graph.textures.len() as u64);

    // Snapshot entries (drop borrow of `ed` before mutating `uv_viewer` cache).
    let (labels, chosen_label, chosen_tex): (Vec<String>, String, Texture) = {
        let entries = collect_entries(ed);
        let idx = ed
            .gamedev
            .uv_viewer
            .source_idx
            .min(entries.len().saturating_sub(1));
        let labels = entries.iter().map(|(l, _)| l.clone()).collect();
        let (lbl, entry) = &entries[idx];
        let tex = match entry {
            TexEntry::Checker => checker_texture(),
            TexEntry::Ref(t) => (*t).clone(),
            TexEntry::Owned(t) => t.clone(),
            TexEntry::PaintChannel(slot, ch) => ed
                .tex_paint
                .canvases
                .get(slot)
                .map(|c| match ch {
                    0 => Texture {
                        name: "paint_albedo".to_owned(),
                        width: c.width,
                        height: c.height,
                        srgb: true,
                        rgba8: c.albedo.clone(),
                    },
                    1..=3 => {
                        let src = match ch {
                            1 => &c.metallic,
                            2 => &c.roughness,
                            _ => &c.height_map,
                        };
                        let mut rgba = Vec::with_capacity(src.len() * 4);
                        for &v in src {
                            rgba.extend_from_slice(&[v, v, v, 255]);
                        }
                        Texture {
                            name: format!("paint_ch_{ch}"),
                            width: c.width,
                            height: c.height,
                            srgb: false,
                            rgba8: rgba,
                        }
                    }
                    _ => checker_texture(),
                })
                .unwrap_or_else(checker_texture),
        };
        (labels, lbl.clone(), tex)
    };

    let mesh_uvs = ed.selected.and_then(|sel| {
        let n = ed.graph.nodes.get(sel)?;
        let m = ed.graph.meshes.get(n.mesh)?;
        let uvs = m.uvs.as_ref()?;
        let islands = uv_islands(m);
        let mut vert_island = vec![0usize; m.positions.len()];
        for (ii, vs) in islands.iter().enumerate() {
            for &v in vs {
                if v < vert_island.len() {
                    vert_island[v] = ii;
                }
            }
        }
        Some((
            sel,
            uvs.clone(),
            m.indices.clone(),
            n.name.clone(),
            islands,
            vert_island,
        ))
    });

    enum UvAction {
        None,
        UnwrapSeams(usize),
        TransformIsland {
            node: usize,
            island: usize,
            rot: f32,
            scale: f32,
        },
        BeginDrag {
            node: usize,
            verts: Vec<usize>,
            delta: GVec2,
        },
        UpdateDrag(GVec2),
        FinishDrag,
    }
    let mut action = UvAction::None;

    let uv_state = &mut ed.gamedev.uv_viewer;
    uv_state.source_idx = uv_state.source_idx.min(labels.len().saturating_sub(1));
    if let Some((_, _, _, _, islands, _)) = &mesh_uvs {
        if uv_state.selected_island.is_some_and(|i| i >= islands.len()) {
            uv_state.selected_island = None;
        }
    } else {
        uv_state.selected_island = None;
    }

    let want_key = (chosen_label.clone(), gen, uv_state.channel);
    if uv_state.cache_key.as_ref() != Some(&want_key) {
        let rgba = filter_rgba(&chosen_tex, uv_state.channel);
        let img = ColorImage::from_rgba_unmultiplied(
            [chosen_tex.width as usize, chosen_tex.height as usize],
            &rgba,
        );
        uv_state.handle =
            Some(ctx.load_texture("solis_uv_viewer_tex", img, TextureOptions::NEAREST));
        uv_state.cache_key = Some(want_key);
    }

    egui::Window::new("UV & Texture Viewer")
        .open(&mut open)
        .default_size([460.0, 520.0])
        .resizable(true)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("uv_viewer_src")
                    .selected_text(&chosen_label)
                    .width(190.0)
                    .show_ui(ui, |ui| {
                        for (i, lbl) in labels.iter().enumerate() {
                            ui.selectable_value(&mut uv_state.source_idx, i, lbl);
                        }
                    });
                for ch in TexChannel::ALL {
                    ui.selectable_value(&mut uv_state.channel, ch, ch.label());
                }
            });
            ui.horizontal(|ui| {
                ui.checkbox(&mut uv_state.show_uv, "UV Wire");
                if ui.button("Reset View").clicked() {
                    uv_state.zoom = 1.0;
                    uv_state.pan = Vec2::ZERO;
                }
                ui.label(
                    RichText::new(format!("{}x{}", chosen_tex.width, chosen_tex.height))
                        .small()
                        .monospace()
                        .color(Color32::from_gray(160)),
                );
                if let Some((_, _, indices, name, islands, _)) = &mesh_uvs {
                    ui.label(
                        RichText::new(format!(
                            "{} ({} tris · {} isl)",
                            name,
                            indices.len() / 3,
                            islands.len()
                        ))
                        .small()
                        .color(Color32::from_gray(150)),
                    );
                }
            });

            if let Some((sel_node, _, _, _, islands, _)) = &mesh_uvs {
                ui.horizontal(|ui| {
                    ui.toggle_value(&mut uv_state.edit_islands, "Edit Islands");
                    let has_isl = uv_state.selected_island.filter(|&i| i < islands.len());
                    if ui
                        .add_enabled(has_isl.is_some(), egui::Button::new("Rot -90°"))
                        .clicked()
                    {
                        if let Some(isl) = has_isl {
                            action = UvAction::TransformIsland {
                                node: *sel_node,
                                island: isl,
                                rot: -FRAC_PI_2,
                                scale: 1.0,
                            };
                        }
                    }
                    if ui
                        .add_enabled(has_isl.is_some(), egui::Button::new("Rot +90°"))
                        .clicked()
                    {
                        if let Some(isl) = has_isl {
                            action = UvAction::TransformIsland {
                                node: *sel_node,
                                island: isl,
                                rot: FRAC_PI_2,
                                scale: 1.0,
                            };
                        }
                    }
                    if ui
                        .add_enabled(has_isl.is_some(), egui::Button::new("Scale -"))
                        .clicked()
                    {
                        if let Some(isl) = has_isl {
                            action = UvAction::TransformIsland {
                                node: *sel_node,
                                island: isl,
                                rot: 0.0,
                                scale: 0.9,
                            };
                        }
                    }
                    if ui
                        .add_enabled(has_isl.is_some(), egui::Button::new("Scale +"))
                        .clicked()
                    {
                        if let Some(isl) = has_isl {
                            action = UvAction::TransformIsland {
                                node: *sel_node,
                                island: isl,
                                rot: 0.0,
                                scale: 1.1,
                            };
                        }
                    }
                    if ui.button("Unwrap (Seams)").clicked() {
                        action = UvAction::UnwrapSeams(*sel_node);
                    }
                });
            }

            // Square interactive canvas with zoom + pan (or live UV island selection & move).
            let avail = ui.available_size();
            let canvas_h = (avail.y - 30.0).max(200.0);
            let (rect, resp) = ui.allocate_exact_size(
                Vec2::new(avail.x.max(200.0), canvas_h),
                egui::Sense::click_and_drag(),
            );
            if resp.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll.abs() > 0.1 {
                    uv_state.zoom = (uv_state.zoom * (1.0 + scroll * 0.002)).clamp(0.5, 10.0);
                }
            }

            let side = rect.width().min(rect.height()) * 0.94 * uv_state.zoom;
            let center = rect.center() + uv_state.pan;
            let uv_rect = Rect::from_center_size(center, Vec2::splat(side));

            if uv_state.edit_islands {
                if let Some((sel_node, uvs, indices, _, islands, vert_island)) = &mesh_uvs {
                    if resp.clicked() {
                        if let Some(pos) = resp.interact_pointer_pos() {
                            let uv = GVec2::new(
                                (pos.x - uv_rect.left()) / uv_rect.width().max(1.0),
                                (pos.y - uv_rect.top()) / uv_rect.height().max(1.0),
                            );
                            uv_state.selected_island = pick_island(uv, uvs, indices, vert_island);
                        }
                    }
                    if resp.drag_started() {
                        if let Some(pos) = resp.interact_pointer_pos() {
                            let uv = GVec2::new(
                                (pos.x - uv_rect.left()) / uv_rect.width().max(1.0),
                                (pos.y - uv_rect.top()) / uv_rect.height().max(1.0),
                            );
                            if let Some(picked) = pick_island(uv, uvs, indices, vert_island) {
                                uv_state.selected_island = Some(picked);
                            }
                        }
                    }
                    if resp.dragged() {
                        let d = resp.drag_delta();
                        let duv = GVec2::new(
                            d.x / uv_rect.width().max(1.0),
                            d.y / uv_rect.height().max(1.0),
                        );
                        if uv_state.drag.is_some() {
                            action = UvAction::UpdateDrag(duv);
                        } else if let Some(isl) =
                            uv_state.selected_island.filter(|&i| i < islands.len())
                        {
                            action = UvAction::BeginDrag {
                                node: *sel_node,
                                verts: islands[isl].clone(),
                                delta: duv,
                            };
                        }
                    }
                    if resp.drag_stopped() && uv_state.drag.is_some() {
                        action = UvAction::FinishDrag;
                    }
                }
            } else if resp.dragged() {
                uv_state.pan += resp.drag_delta();
            }

            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 2.0, Color32::from_gray(24));

            if let Some(tex) = &uv_state.handle {
                painter.image(
                    tex.id(),
                    uv_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            painter.rect_stroke(
                uv_rect,
                0.0,
                Stroke::new(1.0_f32, Color32::from_gray(95)),
                egui::StrokeKind::Outside,
            );

            if uv_state.show_uv {
                if let Some((_, uvs, indices, _, islands, _)) = &mesh_uvs {
                    let wire =
                        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 178, 72, 165));
                    let sel_wire =
                        Stroke::new(1.6_f32, Color32::from_rgba_unmultiplied(80, 224, 255, 230));
                    let sel_verts: HashSet<usize> = uv_state
                        .selected_island
                        .and_then(|i| islands.get(i))
                        .map(|vs| vs.iter().copied().collect())
                        .unwrap_or_default();
                    let to_pt = |uv: GVec2| {
                        Pos2::new(
                            uv_rect.left() + uv.x * uv_rect.width(),
                            uv_rect.top() + uv.y * uv_rect.height(),
                        )
                    };
                    let max_tris = indices.len() / 3;
                    let step = (max_tris / 12_000).max(1);
                    for ti in (0..max_tris).step_by(step) {
                        let i0 = indices[ti * 3] as usize;
                        let i1 = indices[ti * 3 + 1] as usize;
                        let i2 = indices[ti * 3 + 2] as usize;
                        if let (Some(&u0), Some(&u1), Some(&u2)) =
                            (uvs.get(i0), uvs.get(i1), uvs.get(i2))
                        {
                            let s = if sel_verts.contains(&i0) {
                                sel_wire
                            } else {
                                wire
                            };
                            let (p0, p1, p2) = (to_pt(u0), to_pt(u1), to_pt(u2));
                            painter.line_segment([p0, p1], s);
                            painter.line_segment([p1, p2], s);
                            painter.line_segment([p2, p0], s);
                        }
                    }
                }
            }

            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut uv_state.save_path)
                        .desired_width((ui.available_width() - 80.0).max(90.0)),
                );
                if ui.button("Save PNG").clicked() {
                    let p = PathBuf::from(&uv_state.save_path);
                    let rgba = filter_rgba(&chosen_tex, uv_state.channel);
                    uv_state.status = Some(
                        match image::save_buffer(
                            &p,
                            &rgba,
                            chosen_tex.width,
                            chosen_tex.height,
                            image::ExtendedColorType::Rgba8,
                        ) {
                            Ok(()) => format!("saved {}", p.display()),
                            Err(e) => format!("error: {e}"),
                        },
                    );
                }
            });
            if let Some(s) = &uv_state.status {
                ui.label(RichText::new(s).small().color(Color32::from_gray(155)));
            }
        });

    ed.gamedev.uv_viewer.open = open;

    match action {
        UvAction::None => {}
        UvAction::UnwrapSeams(node) => {
            let cfg = UvConfig {
                texture_size: ed.gamedev.texture_size,
                margin_px: ed.gamedev.margin_px,
                angle_limit_deg: ed.gamedev.angle_limit_deg,
            };
            let has_seams = !ed.poly_seam_segments(node).is_empty();
            ed.gamedev.uv_viewer.status =
                Some(match ed.unwrap_node_uv_with_seams(node, &cfg, has_seams) {
                    Ok(st) => format!(
                        "unwrapped {} islands ({:.0}% cov)",
                        st.islands,
                        st.coverage * 100.0
                    ),
                    Err(e) => format!("error: {e}"),
                });
        }
        UvAction::TransformIsland {
            node,
            island,
            rot,
            scale,
        } => {
            ed.gamedev.uv_viewer.status = Some(
                match ed.transform_node_uv_island(node, island, GVec2::ZERO, rot, scale) {
                    Ok(n) => format!("updated island {island} ({n} UV verts)"),
                    Err(e) => format!("error: {e}"),
                },
            );
        }
        UvAction::BeginDrag { node, verts, delta } => {
            if let Some((slot, base_uvs, verts, before)) = ed.begin_uv_island_drag(node, verts) {
                ed.update_uv_island_drag(slot, &base_uvs, &verts, delta);
                ed.gamedev.uv_viewer.drag = Some(UvIslandDrag {
                    slot,
                    base_uvs,
                    verts,
                    accum: delta,
                    before,
                });
            }
        }
        UvAction::UpdateDrag(duv) => {
            if let Some(mut drag) = ed.gamedev.uv_viewer.drag.take() {
                drag.accum += duv;
                ed.update_uv_island_drag(drag.slot, &drag.base_uvs, &drag.verts, drag.accum);
                ed.gamedev.uv_viewer.drag = Some(drag);
            }
        }
        UvAction::FinishDrag => {
            if let Some(drag) = ed.gamedev.uv_viewer.drag.take() {
                ed.finish_uv_island_drag(drag.slot, drag.before);
            }
        }
    }
}
