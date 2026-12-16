//! Sculpt-mode input for the Studio window: LMB on the sculpt starts a stroke (Ctrl
//! inverts, Shift smooths), dragging adds dabs at the sphere-traced surface point under the
//! cursor, LMB elsewhere still orbits. Keys: Tab Object / Sculpt, [ ] radius, 1-8 brush,
//! X / Y / Z symmetry, Ctrl+Z / Ctrl+Y per-stroke undo / redo (through the editor).

use solis_core::glam::Vec2;
use solis_sculpt::BrushKind;
use winit::keyboard::KeyCode;

use super::State;

impl State {
    /// World hit and normal of the selected sculpt under viewport pixel `c`.
    fn sculpt_hit(&self, c: Vec2) -> Option<(solis_core::glam::Vec3, solis_core::glam::Vec3)> {
        let node = self.editor.sculpt_target()?;
        let view = self.view();
        let (ro, rd) = view.ray(c.x, c.y);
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

    /// Sculpt and Poly Edit hotkeys; true when handled.
    pub(super) fn sculpt_key(&mut self, code: KeyCode) -> bool {
        if code == KeyCode::Tab {
            if self.editor.sculpt.active {
                self.editor.toggle_sculpt_mode();
            } else if self.editor.poly.active {
                self.editor.toggle_poly_edit();
            } else if self.editor.sculpt_target().is_some() {
                self.editor.toggle_sculpt_mode();
            } else {
                self.editor.toggle_poly_edit();
            }
            return true;
        }
        if self.editor.tex_paint_active() && !self.mods.control_key() {
            match code {
                KeyCode::BracketLeft => {
                    self.editor.tex_paint.brush.radius =
                        (self.editor.tex_paint.brush.radius / 1.15).max(0.005);
                    return true;
                }
                KeyCode::BracketRight => {
                    self.editor.tex_paint.brush.radius =
                        (self.editor.tex_paint.brush.radius * 1.15).min(1.5);
                    return true;
                }
                KeyCode::KeyX => {
                    self.editor.tex_paint.brush.sym_x = !self.editor.tex_paint.brush.sym_x;
                    return true;
                }
                _ => {}
            }
        }
        if self.editor.rig_mode_active() && !self.mods.control_key() {
            let Some(sel) = self.editor.selected else {
                return false;
            };
            match code {
                KeyCode::KeyI => {
                    let joints =
                        (!self.mods.shift_key()).then_some(vec![self.editor.rig.selected_joint]);
                    if let Ok(n) = self.editor.rig_key_pose(sel, joints.as_deref(), None) {
                        self.editor.rig.status = Some(format!("keyed {n} bone(s)"));
                    }
                    return true;
                }
                KeyCode::KeyR if self.mods.alt_key() => {
                    let _ = self.editor.rig_reset_pose(sel);
                    self.editor.rig.status = Some("reset to rest pose".to_owned());
                    return true;
                }
                KeyCode::KeyK => {
                    self.editor.rig.ik_drag = !self.editor.rig.ik_drag;
                    self.editor.rig.status = Some(if self.editor.rig.ik_drag {
                        "Move gizmo: 2-Bone IK ON".to_owned()
                    } else {
                        "Move gizmo: FK only".to_owned()
                    });
                    return true;
                }
                KeyCode::BracketLeft
                    if self.editor.rig.mode == crate::editor::rig::RigMode::WeightPaint =>
                {
                    self.editor.rig.weight_radius =
                        (self.editor.rig.weight_radius / 1.15).max(0.01);
                    return true;
                }
                KeyCode::BracketRight
                    if self.editor.rig.mode == crate::editor::rig::RigMode::WeightPaint =>
                {
                    self.editor.rig.weight_radius = (self.editor.rig.weight_radius * 1.15).min(1.5);
                    return true;
                }
                KeyCode::Space => {
                    let playing = self.editor.rig.playing && self.editor.rig.play_node == Some(sel);
                    let _ = self.editor.rig_set_playing(sel, !playing);
                    return true;
                }
                _ => {}
            }
        }
        if self.editor.poly.active {
            let Some(sel) = self.editor.selected else {
                return false;
            };
            if self.mods.control_key() {
                if code == KeyCode::KeyE {
                    let marked = !self.mods.shift_key();
                    if let Ok(n) = self.editor.poly_mark_seams(sel, None, marked) {
                        self.editor.poly.status = Some(format!(
                            "{} seam ({n} total)",
                            if marked { "marked" } else { "cleared" }
                        ));
                    }
                    return true;
                }
                return false;
            }
            match code {
                KeyCode::Digit1 => {
                    self.editor.poly.select_mode = crate::editor::poly::PolySelectMode::Vertex;
                }
                KeyCode::Digit2 => {
                    self.editor.poly.select_mode = crate::editor::poly::PolySelectMode::Edge;
                }
                KeyCode::Digit3 => {
                    self.editor.poly.select_mode = crate::editor::poly::PolySelectMode::Face;
                }
                KeyCode::KeyA if self.mods.alt_key() => self.editor.poly.clear_selection(),
                KeyCode::KeyA => self.editor.poly_select_all(sel),
                KeyCode::KeyK => {
                    self.editor.poly.knife_active = !self.editor.poly.knife_active;
                    self.editor.poly.knife_line = None;
                    self.editor.poly.status = Some(if self.editor.poly.knife_active {
                        "Knife: drag line to bisect (Esc cancel)".to_owned()
                    } else {
                        "Knife cancelled".to_owned()
                    });
                }
                KeyCode::KeyO => {
                    self.editor.poly.proportional = !self.editor.poly.proportional;
                    self.editor.poly.status = Some(if self.editor.poly.proportional {
                        format!("Proportional ON (r={:.3})", self.editor.poly.prop_radius)
                    } else {
                        "Proportional OFF".to_owned()
                    });
                }
                KeyCode::BracketLeft => {
                    self.editor.poly.prop_radius = (self.editor.poly.prop_radius / 1.15).max(0.01);
                }
                KeyCode::BracketRight => {
                    self.editor.poly.prop_radius = (self.editor.poly.prop_radius * 1.15).min(2.0);
                }
                KeyCode::KeyE => {
                    let d = self.editor.poly.extrude_dist;
                    let _ = self.editor.poly_extrude(sel, None, d);
                }
                KeyCode::KeyI => {
                    let (a, d) = (self.editor.poly.inset_amount, self.editor.poly.inset_depth);
                    let _ = self.editor.poly_inset(sel, None, a, d);
                }
                KeyCode::KeyB => {
                    let (w, s) = (
                        self.editor.poly.bevel_width,
                        self.editor.poly.bevel_segments,
                    );
                    let _ = self.editor.poly_bevel(sel, None, w, s);
                }
                KeyCode::KeyX | KeyCode::Delete => {
                    let _ = self.editor.poly_delete_selected(sel);
                }
                _ => return false,
            }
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
