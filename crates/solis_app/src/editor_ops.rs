//! Blender-style object operations on the editor (Shift+D duplicate, X / Delete delete) and
//! Ctrl-drag gizmo snapping. Snap steps: Move 0.1 world units (absolute grid on the dragged
//! axis), Rotate 15 degrees (relative to the drag start), Scale 0.1 (absolute, min 0.1).

use solis_core::glam::{Quat, Vec3};
use solis_core::graph::Transform;

use crate::editor::Editor;
use crate::gizmo::{Drag, Mode};

pub const MOVE_STEP: f32 = 0.1;
pub const ROTATE_STEP_DEG: f32 = 15.0;
pub const SCALE_STEP: f32 = 0.1;

/// Rounds `v` to the nearest multiple of `step` (`v` itself for a non-positive step).
pub fn snap_value(v: f32, step: f32) -> f32 {
    if step > 0.0 {
        (v / step).round() * step
    } else {
        v
    }
}

/// `Name.003` -> `Name`, `Name` -> `Name` (so duplicates count up like Blender).
pub fn base_name(name: &str) -> &str {
    match name.rsplit_once('.') {
        Some((base, n))
            if !base.is_empty() && n.len() == 3 && n.bytes().all(|b| b.is_ascii_digit()) =>
        {
            base
        }
        _ => name,
    }
}

/// Snaps the result `t` of the drag `d` to the Ctrl increments.
pub fn snap_transform(d: &Drag, t: Transform) -> Transform {
    let i = d.axis % 3;
    let mut out = t;
    match d.mode {
        Mode::Move => out.position[i] = snap_value(t.position[i], MOVE_STEP),
        Mode::Scale => out.scale[i] = snap_value(t.scale[i], SCALE_STEP).max(SCALE_STEP),
        Mode::Rotate => {
            let delta = t.rotation() * d.start.rotation().inverse();
            let (axis, angle) = delta.to_axis_angle();
            let world = [Vec3::X, Vec3::Y, Vec3::Z][i];
            let signed = if axis.dot(world) < 0.0 { -angle } else { angle };
            let step = ROTATE_STEP_DEG.to_radians();
            let snapped = snap_value(signed, step);
            out = d.start;
            out.set_rotation(Quat::from_axis_angle(world, snapped) * d.start.rotation());
        }
    }
    out
}

impl Editor {
    /// Shift+D: copies the selected node (same mesh, material and transform, Blender keeps
    /// the duplicate in place and starts a grab), selects it; one undo step.
    pub fn duplicate_selected(&mut self) -> Option<usize> {
        let src = self.graph.nodes.get(self.selected?)?.clone();
        let before = self.graph.edit_state();
        let mut node = src;
        node.name = self.unique_name(base_name(&node.name));
        node.visible = true;
        self.graph.nodes.push(node);
        let index = self.graph.nodes.len() - 1;
        self.commit_step(before);
        self.selected = Some(index);
        Some(index)
    }

    /// X / Delete: removes the selected node and clears the selection; one undo step.
    pub fn delete_selected(&mut self) -> bool {
        let Some(sel) = self.selected.filter(|&s| s < self.graph.nodes.len()) else {
            return false;
        };
        if self.is_dragging() {
            return false;
        }
        let before = self.graph.edit_state();
        self.graph.nodes.remove(sel);
        self.selected = None;
        self.hot_axis = None;
        self.commit_step(before);
        true
    }
}

#[cfg(test)]
#[path = "editor_ops_tests.rs"]
mod tests;
