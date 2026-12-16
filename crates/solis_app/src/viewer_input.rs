//! Viewport input for the Studio window: LMB click selects (ray pick), LMB on a gizmo handle
//! drags it, LMB drag elsewhere orbits, RMB / MMB pan. Blender keys: G / R / S gizmo mode,
//! H hide, Shift+D duplicate, X / Delete delete, F focus, Ctrl while dragging snaps, Ctrl+Z / Ctrl+Y (Ctrl+Shift+Z) undo / redo, Ctrl+S / Ctrl+Shift+S save, Ctrl+O open, Home reset view, Esc cancel /
//! deselect / quit, Space play / pause physics, Backspace reset the simulation.

use anyhow::Result;
use solis_core::glam::Vec2;
use winit::event::{KeyEvent, MouseButton};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, KeyCode, NamedKey, PhysicalKey};

use solis_gpu::ViewMode;

use super::State;
use crate::gizmo::{Mode, View};
use crate::orbit::AxisView;

/// Cursor travel below which a press + release counts as a click.
const CLICK_PX: f32 = 4.0;
/// A single cursor step longer than this right after a press is a teleport, not a drag.
const TELEPORT_PX: f32 = 64.0;

impl State {
    pub(super) fn view(&self) -> View {
        let (w, h) = self.tracer.size();
        View {
            cam: self.orbit.camera(),
            width: w as f32,
            height: h as f32,
            ortho_half_h: self.orbit.ortho_half_height(),
        }
    }

    fn cursor_vec(&self) -> Option<Vec2> {
        self.cursor.map(|(x, y)| Vec2::new(x as f32, y as f32))
    }

    fn in_viewport(&self) -> bool {
        let (w, h) = self.tracer.size();
        self.cursor
            .is_some_and(|(x, y)| x < f64::from(w) && y < f64::from(h))
    }

    pub(super) fn mouse_button(&mut self, down: bool, button: MouseButton) {
        match (button, down) {
            (MouseButton::Left, true) => {
                let Some(c) = self.cursor_vec().filter(|_| self.in_viewport()) else {
                    return;
                };
                if self.sculpt_button(true, Some(c)) {
                    return;
                }
                let view = self.view();
                if self.editor.render2.pick_focus_mode {
                    if let Some(dist) = self.editor.raycast_focus_distance(&view, c) {
                        self.editor.render2.dof_focus_dist = dist;
                        self.editor.render2.dof_enabled = true;
                        self.editor.render2.status = Some(format!("focus locked at {dist:.2}m"));
                    } else {
                        self.editor.render2.status = Some("no surface under cursor".to_owned());
                    }
                    self.editor.render2.pick_focus_mode = false;
                    return;
                }
                if self.editor.tex_paint_active()
                    && self.editor.paint_pbr_begin(
                        &view,
                        c,
                        self.mods.alt_key(),
                        self.mods.control_key(),
                    )
                {
                    return;
                }
                if self.editor.smart_tex.paint_active
                    && self.editor.paint_mask_at(&view, c, self.mods.control_key())
                {
                    self.painting_mask = true;
                    return;
                }
                if self.editor.poly.active {
                    if self.editor.poly.knife_active {
                        self.editor.poly.knife_line = Some((c, c));
                        return;
                    }
                    if self.mods.control_key() && !self.mods.alt_key() {
                        self.editor.poly.box_select = Some((c, c));
                        return;
                    }
                    if self.editor.poly_gizmo_press(&view, c) {
                        return;
                    }
                    self.press = Some(c);
                    self.travel = 0.0;
                } else if self.editor.tex_paint_active() {
                    self.press = Some(c);
                    self.travel = 0.0;
                } else if self.editor.rig_mode_active() {
                    if self.editor.rig_weight_begin(
                        &view,
                        c,
                        self.mods.control_key(),
                        self.mods.shift_key(),
                    ) || self.editor.rig_gizmo_press(&view, c)
                    {
                        return;
                    }
                    self.press = Some(c);
                    self.travel = 0.0;
                } else if !self.editor.press(&view, c) {
                    self.press = Some(c);
                    self.travel = 0.0;
                }
            }
            (MouseButton::Left, false) => {
                if self.painting_mask {
                    self.painting_mask = false;
                    return;
                }
                if self.editor.paint_pbr_end() {
                    return;
                }
                if let Some((a, b)) = self.editor.poly.knife_line.take() {
                    let view = self.view();
                    let _ = self.editor.poly_knife_screen(&view, a, b);
                    self.editor.poly.knife_active = false;
                    return;
                }
                if let Some((a, b)) = self.editor.poly.box_select.take() {
                    let view = self.view();
                    let n = self
                        .editor
                        .poly_box_select_commit(&view, a, b, self.mods.shift_key());
                    self.editor.poly.status = Some(format!("box selected {n}"));
                    return;
                }
                if self.editor.poly_gizmo_release()
                    || self.editor.rig_weight_end()
                    || self.editor.rig_gizmo_release()
                {
                    return;
                }
                if self.sculpt_button(false, None) || self.editor.release() {
                    return;
                }
                let pressed = self.press.take();
                if let (Some(_), Some(c)) = (pressed, self.cursor_vec()) {
                    if self.travel < CLICK_PX {
                        let view = self.view();
                        if self.editor.poly.active {
                            let alt = self.mods.alt_key();
                            let ctrl = self.mods.control_key();
                            self.editor.poly_click_ex(
                                &view,
                                c,
                                self.mods.shift_key(),
                                alt && !ctrl,
                                alt && ctrl,
                            );
                        } else if self.editor.tex_paint_active() {
                            // Stay in 3D Texture Paint mode while orbiting around the mesh.
                        } else if self.editor.rig_mode_active() {
                            self.editor.rig_click_bone(&view, c);
                        } else {
                            self.editor.click_ex(&view, c, self.mods.shift_key());
                        }
                    }
                }
            }
            (MouseButton::Right | MouseButton::Middle, d) => {
                self.panning = d && self.in_viewport();
            }
            _ => {}
        }
    }

    pub(super) fn cursor_moved(&mut self, x: f64, y: f64) {
        let c = Vec2::new(x as f32, y as f32);
        if self.painting_mask {
            let view = self.view();
            self.editor.paint_mask_at(&view, c, self.mods.control_key());
            self.cursor = Some((x, y));
            return;
        }
        if self.editor.tex_paint_active() {
            let view = self.view();
            if self.editor.paint_pbr_move(&view, c) {
                self.cursor = Some((x, y));
                return;
            }
        }
        if self.sculpt_move(c) {
            self.cursor = Some((x, y));
            return;
        }
        if let Some((_, end)) = &mut self.editor.poly.knife_line {
            *end = c;
            self.cursor = Some((x, y));
            return;
        }
        if let Some((_, end)) = &mut self.editor.poly.box_select {
            *end = c;
            self.cursor = Some((x, y));
            return;
        }
        if self.editor.poly.gizmo_drag.is_some() {
            self.editor.snap = self.mods.control_key();
            let view = self.view();
            self.editor.poly_gizmo_drag(&view, c);
            self.cursor = Some((x, y));
            return;
        }
        if self.editor.rig.gizmo_drag.is_some() {
            self.editor.snap = self.mods.control_key();
            let view = self.view();
            self.editor.rig_gizmo_drag(&view, c);
            self.cursor = Some((x, y));
            return;
        }
        if self.editor.rig_mode_active() {
            let view = self.view();
            if self.editor.rig_weight_move(&view, c) {
                self.cursor = Some((x, y));
                return;
            }
        }
        if let Some(prev) = self.cursor_vec() {
            let d = c - prev;
            if self.editor.is_dragging() {
                self.editor.snap = self.mods.control_key();
                let view = self.view();
                self.editor.drag_to(&view, c);
            } else if self.press.is_some() && self.travel == 0.0 && d.length() > TELEPORT_PX {
                // Synthetic or remote input can deliver the button before the cursor jump:
                // re-anchor the press instead of orbiting by the jump.
                self.press = Some(c);
            } else if self.press.is_some() {
                self.travel += d.length();
                if self.travel >= CLICK_PX {
                    self.orbit.rotate(d.x, d.y);
                    self.camera_changed();
                }
            } else if self.panning {
                self.orbit.pan(d.x, d.y);
                self.camera_changed();
            }
        }
        self.cursor = Some((x, y));
        let view = self.view();
        self.editor.hover(&view, c);
    }

    /// Editor shortcuts by physical key (layout independent); true when handled.
    fn editor_key(&mut self, code: KeyCode) -> bool {
        let (ctrl, shift) = (self.mods.control_key(), self.mods.shift_key());
        if self.sculpt_key(code) {
            return true;
        }
        match (code, ctrl) {
            (KeyCode::KeyZ, true) if shift => self.editor.redo(),
            (KeyCode::KeyZ, true) => self.editor.undo(),
            (KeyCode::KeyY, true) => self.editor.redo(),
            (KeyCode::KeyS, true) => {
                self.save_shortcut(shift);
                true
            }
            (KeyCode::KeyO, true) => {
                self.open_shortcut();
                true
            }
            (KeyCode::KeyD, false) if shift => {
                if self.editor.duplicate_selected().is_some() {
                    self.editor.mode = Mode::Move;
                }
                true
            }
            (KeyCode::KeyX | KeyCode::Delete, false) => {
                self.editor.delete_selected();
                true
            }
            (KeyCode::KeyF, false) => {
                self.focus_selected();
                true
            }
            (KeyCode::KeyG, false) => {
                self.editor.mode = Mode::Move;
                true
            }
            (KeyCode::KeyR, false) => {
                self.editor.mode = Mode::Rotate;
                true
            }
            (KeyCode::KeyS, false) => {
                self.editor.mode = Mode::Scale;
                true
            }
            (KeyCode::KeyH, false) => {
                self.editor.toggle_visible();
                true
            }
            (KeyCode::Space, false) => {
                self.editor.phys_toggle();
                true
            }
            (KeyCode::Backspace, false) => {
                self.editor.phys_reset();
                true
            }
            (KeyCode::Home, _) => {
                self.focus = None;
                self.orbit = self.home;
                self.camera_changed();
                true
            }
            (KeyCode::Numpad1, _) => {
                self.focus = None;
                self.orbit.set_axis_view(if ctrl {
                    AxisView::Back
                } else {
                    AxisView::Front
                });
                self.camera_changed();
                true
            }
            (KeyCode::Numpad3, _) => {
                self.focus = None;
                self.orbit.set_axis_view(if ctrl {
                    AxisView::Left
                } else {
                    AxisView::Right
                });
                self.camera_changed();
                true
            }
            (KeyCode::Numpad7, _) => {
                self.focus = None;
                self.orbit.set_axis_view(if ctrl {
                    AxisView::Bottom
                } else {
                    AxisView::Top
                });
                self.camera_changed();
                true
            }
            (KeyCode::Numpad5, false) => {
                self.orbit.ortho = !self.orbit.ortho;
                self.camera_changed();
                true
            }
            (KeyCode::KeyZ, false) if shift => {
                self.settings.wireframe = !self.settings.wireframe;
                true
            }
            (KeyCode::KeyZ, false) => {
                self.settings.view_mode = if self.settings.view_mode == ViewMode::PathTraced {
                    ViewMode::Clay
                } else {
                    ViewMode::PathTraced
                };
                true
            }
            _ => ctrl,
        }
    }

    pub(super) fn key(&mut self, el: &ActiveEventLoop, ev: &KeyEvent) -> Result<()> {
        // A focused egui text field owns the keyboard: no viewport hotkeys.
        if self.ui.ctx().wants_keyboard_input() {
            return Ok(());
        }
        if let PhysicalKey::Code(code) = ev.physical_key {
            if self.editor_key(code) {
                return Ok(());
            }
        }
        match &ev.logical_key {
            Key::Named(NamedKey::Escape) => {
                if self.editor.cancel_drag() {
                    // Cancelled gizmo drag, knife or box select.
                } else if self.editor.poly.active {
                    let had_sel = !self.editor.poly.verts.is_empty()
                        || !self.editor.poly.edges.is_empty()
                        || !self.editor.poly.faces.is_empty();
                    if had_sel {
                        self.editor.poly.clear_selection();
                    } else {
                        self.editor.toggle_poly_edit();
                    }
                } else if self.editor.render2.pick_focus_mode {
                    self.editor.render2.pick_focus_mode = false;
                } else if self.editor.tex_paint_active() {
                    self.editor.set_tex_paint_active(false);
                } else if self.editor.rig_mode_active() {
                    self.editor
                        .set_rig_mode(crate::editor::rig::RigMode::Object);
                } else {
                    self.editor.multi_selected.clear();
                    if self.editor.selected.take().is_none() {
                        el.exit();
                    }
                }
            }
            Key::Character(c) => match c.as_str() {
                "p" | "P" => self.save_png()?,
                "t" | "T" => self.settings.tonemap = self.settings.tonemap.toggled(),
                "d" | "D" => self.settings.denoise = !self.settings.denoise,
                "+" | "=" => self.settings.exposure += 0.5,
                "-" | "_" => self.settings.exposure -= 0.5,
                _ => {}
            },
            _ => {}
        }
        Ok(())
    }
}
