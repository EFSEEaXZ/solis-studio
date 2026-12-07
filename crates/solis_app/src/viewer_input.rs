//! Viewport input for the Studio window: LMB click selects (ray pick), LMB on a gizmo handle
//! drags it, LMB drag elsewhere orbits, RMB / MMB pan. Blender keys: G / R / S gizmo mode,
//! H hide, Shift+D duplicate, X / Delete delete, F focus, Ctrl while dragging snaps, Ctrl+Z / Ctrl+Y (Ctrl+Shift+Z) undo / redo, Ctrl+S / Ctrl+Shift+S save, Ctrl+O open, Home reset view, Esc cancel /
//! deselect / quit, Space play / pause physics, Backspace reset the simulation.

use anyhow::Result;
use solis_core::glam::Vec2;
use winit::event::{KeyEvent, MouseButton};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, KeyCode, NamedKey, PhysicalKey};

use super::State;
use crate::gizmo::{Mode, View};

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
                if !self.editor.press(&view, c) {
                    self.press = Some(c);
                    self.travel = 0.0;
                }
            }
            (MouseButton::Left, false) => {
                if self.sculpt_button(false, None) || self.editor.release() {
                    return;
                }
                let pressed = self.press.take();
                if let (Some(_), Some(c)) = (pressed, self.cursor_vec()) {
                    if self.travel < CLICK_PX {
                        let view = self.view();
                        self.editor.click(&view, c);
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
        if self.sculpt_move(c) {
            self.cursor = Some((x, y));
            return;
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
                if !self.editor.cancel_drag() && self.editor.selected.take().is_none() {
                    el.exit();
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
