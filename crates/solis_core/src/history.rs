//! Undo / redo for the editor. A step stores the editable state *before* a change; changes
//! that share a gesture id (one mouse drag, one slider drag) collapse into one step.
//! Meshes are not stored: they are append-only, so restoring nodes keeps every index valid.

use glam::Vec3;

use crate::graph::{Node, SceneGraph};
use crate::scene::Material;

#[derive(Debug, Clone, PartialEq)]
pub struct EditState {
    pub nodes: Vec<Node>,
    pub materials: Vec<Material>,
    pub environment: Vec3,
}

impl SceneGraph {
    pub fn edit_state(&self) -> EditState {
        EditState {
            nodes: self.nodes.clone(),
            materials: self.materials.clone(),
            environment: self.environment,
        }
    }

    /// Restores `s` and returns the state it replaced.
    pub fn restore(&mut self, s: EditState) -> EditState {
        EditState {
            nodes: std::mem::replace(&mut self.nodes, s.nodes),
            materials: std::mem::replace(&mut self.materials, s.materials),
            environment: std::mem::replace(&mut self.environment, s.environment),
        }
    }
}

#[derive(Debug, Clone)]
pub struct History {
    undo: Vec<EditState>,
    redo: Vec<EditState>,
    last_gesture: Option<u64>,
    limit: usize,
}

impl Default for History {
    fn default() -> Self {
        Self::new(256)
    }
}

impl History {
    pub fn new(limit: usize) -> Self {
        Self {
            undo: Vec::new(),
            redo: Vec::new(),
            last_gesture: None,
            limit: limit.max(1),
        }
    }

    /// Records `before` as one undo step unless the previous record had the same gesture id.
    /// Any new record clears the redo stack.
    pub fn record(&mut self, before: EditState, gesture: u64) {
        self.redo.clear();
        if self.last_gesture == Some(gesture) {
            return;
        }
        self.last_gesture = Some(gesture);
        self.undo.push(before);
        if self.undo.len() > self.limit {
            self.undo.remove(0);
        }
    }

    /// Applies the last undo step to `graph`; false when there is none.
    pub fn undo(&mut self, graph: &mut SceneGraph) -> bool {
        let Some(s) = self.undo.pop() else {
            return false;
        };
        self.redo.push(graph.restore(s));
        self.last_gesture = None;
        true
    }

    pub fn redo(&mut self, graph: &mut SceneGraph) -> bool {
        let Some(s) = self.redo.pop() else {
            return false;
        };
        self.undo.push(graph.restore(s));
        self.last_gesture = None;
        true
    }

    pub fn undo_len(&self) -> usize {
        self.undo.len()
    }

    pub fn redo_len(&self) -> usize {
        self.redo.len()
    }
}
