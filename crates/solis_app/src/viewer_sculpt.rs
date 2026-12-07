//! Sculpt-mode input for the Studio window: LMB on the sculpt starts a stroke (Ctrl
//! inverts, Shift smooths), dragging adds dabs at the sphere-traced surface point under the
//! cursor, LMB elsewhere still orbits. Keys: Tab Object / Sculpt, [ ] radius, 1-8 brush,
//! X / Y / Z symmetry, Ctrl+Z / Ctrl+Y per-stroke undo / redo (through the editor).

use solis_core::glam::Vec2;
use solis_core::pick::camera_ray;
use solis_sculpt::BrushKind;
use winit::keyboard::KeyCode;

use super::State;

impl State {
    /// World hit and normal of the selected sculpt under viewport pixel `c`.
    fn sculpt_hit(&self, c: Vec2) -> Option<(solis_core::glam::Vec3, solis_core::glam::Vec3)> {
        let node = self.editor.sculpt_target()?;
        let view = self.view();
        let (ro, rd) = camera_ray(&view.cam, view.width, view.height, c.x, c.y);
        self.editor.sculpt_raycast(node, ro, rd)
    }

    /// LMB in sculpt mode; true when the press / release belonged to a stroke.
    pub(super) fn sculpt_button(&mut self, down: bool, c: Option<Vec2>) -> bool {
        if !self.editor.sculpt.active {
            return false;
        }
        if !down {
            return self.editor.sculpt_end();
        }
        let (Some(c), Some(node)) = (c, self.editor.sculpt_target()) else {
            return false;
        };
        let Some((p, n)) = self.sculpt_hit(c) else {
            return false;
        };
        let (ctrl, shift) = (self.mods.control_key(), self.mods.shift_key());
        if self.editor.sculpt_begin(node, ctrl, shift) {
            self.editor.sculpt_to(p, n);
            return true;
        }
        false
    }

    /// Cursor move in sculpt mode: brush cursor and stroke; true while stroking.
    pub(super) fn sculpt_move(&mut self, c: Vec2) -> bool {
        if !self.editor.sculpt.active {
            self.editor.sculpt.cursor = None;
            return false;
        }
        let hit = self.sculpt_hit(c);
        self.editor.sculpt.cursor = hit;
        if !self.editor.is_sculpting() {
            return false;
        }
        if let Some((p, n)) = hit {
            self.editor.sculpt_to(p, n);
        }
        true
    }

    /// `--sculpt`: after the scripted pick, enter sculpt mode with the cursor at the pick.
    pub(super) fn sculpt_after_pick(&mut self, c: Vec2) {
        if !std::mem::take(&mut self.editor.sculpt.start_active) {
            return;
        }
        if self.editor.sculpt_target().is_some() && !self.editor.sculpt.active {
            self.editor.toggle_sculpt_mode();
        }
        self.cursor = Some((f64::from(c.x), f64::from(c.y)));
        self.editor.sculpt.cursor = self.sculpt_hit(c);
    }

    /// Sculpt hotkeys; true when handled.
    pub(super) fn sculpt_key(&mut self, code: KeyCode) -> bool {
        if code == KeyCode::Tab {
            self.editor.toggle_sculpt_mode();
            return true;
        }
        if !self.editor.sculpt.active || self.mods.control_key() {
            return false;
        }
        let b = &mut self.editor.sculpt.brush;
        let digits = [
            KeyCode::Digit1,
            KeyCode::Digit2,
            KeyCode::Digit3,
            KeyCode::Digit4,
            KeyCode::Digit5,
            KeyCode::Digit6,
            KeyCode::Digit7,
            KeyCode::Digit8,
        ];
        if let Some(i) = digits.iter().position(|d| *d == code) {
            b.kind = BrushKind::ALL[i];
            return true;
        }
        match code {
            KeyCode::BracketLeft => b.radius = (b.radius / 1.15).max(5e-4),
            KeyCode::BracketRight => b.radius = (b.radius * 1.15).min(1.0),
            KeyCode::KeyX => b.symmetry[0] = !b.symmetry[0],
            KeyCode::KeyY => b.symmetry[1] = !b.symmetry[1],
            KeyCode::KeyZ => b.symmetry[2] = !b.symmetry[2],
            KeyCode::KeyG | KeyCode::KeyR | KeyCode::KeyS | KeyCode::Delete => {}
            _ => return false,
        }
        true
    }
}
