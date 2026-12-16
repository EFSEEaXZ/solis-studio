//! Editor side of the simulation: Play / Pause / Reset with a single undo step for the whole
//! run, the fast GPU path (BVH refit when only transforms changed), per-node physics edits
//! and the manual "Fracture now" tool (undoable).

use std::time::Instant;

use anyhow::Result;
use solis_core::physics_props::PhysicsProps;
use solis_gpu::{GpuContext, PathTracer};

use super::Editor;
use crate::physics_build::{add_shard_nodes, prepare_shards};
use crate::physics_sim::SimState;

impl Editor {
    /// Records the pre-play state as one undo step the first time a run starts.
    fn begin_run(&mut self) {
        if !self.phys.is_active() {
            let pre = self.graph.edit_state();
            self.gesture += 1;
            self.history.record(pre, self.gesture);
            self.gesture += 1;
        }
    }

    /// Space: play / pause.
    pub fn phys_toggle(&mut self) -> SimState {
        self.begin_run();
        self.phys.toggle(&mut self.graph);
        self.phys.state
    }

    pub fn phys_play(&mut self, play: bool) -> SimState {
        if play {
            self.begin_run();
            self.phys.play(&mut self.graph);
        } else {
            self.phys.pause();
        }
        self.phys.state
    }

    /// Backspace: exact pre-play transforms, shards removed, broken objects back.
    pub fn phys_reset(&mut self) -> bool {
        let ok = self.phys.reset(&mut self.graph);
        if ok {
            self.after_structure_change();
        }
        ok
    }

    /// Advances `n` fixed steps (pauses a running simulation first).
    pub fn phys_step(&mut self, n: u32) -> u32 {
        self.begin_run();
        self.phys.pause();
        let done = self.phys.step(&mut self.graph, n);
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        done
    }

    fn after_structure_change(&mut self) {
        self.pick = None;
        self.drag = None;
        if self.selected.is_some_and(|s| s >= self.graph.nodes.len()) {
            self.selected = None;
        }
    }

    /// Replaces the physics settings of `node` (one undo step).
    pub fn set_physics(&mut self, node: usize, props: PhysicsProps) -> bool {
        let before = self.graph.edit_state();
        let Some(n) = self.graph.nodes.get_mut(node) else {
            return false;
        };
        n.physics = props;
        self.commit_step(before);
        true
    }

    /// Splits `node` into `count` Voronoi shards (outer + cut nodes, dynamic bodies sharing
    /// the original mass) in place of the original. One undo step; returns the outer nodes.
    pub fn fracture_node(
        &mut self,
        node: usize,
        count: u32,
        seed: u64,
    ) -> Result<Vec<usize>, String> {
        if self.phys.is_active() {
            return Err("reset the simulation before fracturing".into());
        }
        let src = self
            .graph
            .nodes
            .get(node)
            .cloned()
            .ok_or_else(|| format!("no node {node}"))?;
        let before = self.graph.edit_state();
        let shards = prepare_shards(&mut self.graph, node, count, seed);
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        if shards.is_empty() {
            return Err(format!(
                "'{}' cannot be fractured (flat or empty mesh)",
                src.name
            ));
        }
        let total: f32 = shards.iter().map(|s| s.volume).sum::<f32>().max(1e-12);
        let mass = if src.physics.mass > 0.0 {
            src.physics.mass
        } else {
            src.physics.density.max(1e-3) * total
        };
        let (pos, rot) = (src.transform.position, src.transform.rotation());
        let old_len = self.graph.nodes.len();
        self.graph.nodes.remove(node);
        let map: Vec<Option<usize>> = (0..old_len)
            .map(|i| match i.cmp(&node) {
                std::cmp::Ordering::Less => Some(i),
                std::cmp::Ordering::Equal => None,
                std::cmp::Ordering::Greater => Some(i - 1),
            })
            .collect();
        self.remap_nodes(&map);
        let mut out = Vec::with_capacity(shards.len());
        for (i, sh) in shards.iter().enumerate() {
            let p = pos + rot * sh.centroid;
            let m = mass * sh.volume / total;
            let (outer, _) = add_shard_nodes(&mut self.graph, &src, sh, i, p, rot, m);
            out.extend(outer);
        }
        self.selected = out.first().copied();
        self.geometry_dirty = true;
        self.after_structure_change();
        self.commit_step(before);
        Ok(out)
    }

    /// Steps a playing simulation and pushes moved nodes to the GPU: BVH refit + buffer
    /// writes when only transforms changed, a full rebuild when nodes appeared or vanished.
    /// Returns false when the simulation changed nothing (the regular sync runs).
    pub(super) fn sync_physics(
        &mut self,
        ctx: &GpuContext,
        tracer: &mut PathTracer,
    ) -> Result<bool> {
        self.phys.tick(&mut self.graph);
        if !self.phys.moved {
            return Ok(false);
        }
        let t0 = Instant::now();
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        self.after_structure_change();
        let rebuild = self.phys.topology || self.geometry_dirty;
        if !rebuild && !self.materials_dirty && self.phys.deform_only() {
            if let Some(gpu) = self.phys.gpu.as_ref() {
                let verts = self.phys.deform.vertices(&self.graph);
                let pack_ms = t0.elapsed().as_secs_f64() * 1e3;
                let t = gpu.update(ctx, tracer, &verts)?;
                let st = &mut self.phys.stats;
                (st.flatten_ms, st.bvh_ms, st.upload_ms) = (pack_ms, t.dispatch_ms, t.upload_ms);
                (st.full, st.gpu_refit) = (false, true);
                self.bvh_ms = t.dispatch_ms;
                self.update_ms = t0.elapsed().as_secs_f64() * 1e3;
                self.phys.moved = false;
                self.check_refit_quality();
                return Ok(true);
            }
        }
        let scene = self.graph.bake_geometry();
        let refit = match self.phys.bvh.as_mut() {
            Some(bvh) if !rebuild => tracer.refit_geometry(ctx, &scene, bvh)?,
            _ => None,
        };
        let st = &mut self.phys.stats;
        st.gpu_refit = false;
        if let Some(t) = refit {
            (st.flatten_ms, st.bvh_ms, st.upload_ms, st.full) =
                (t.flatten_ms, t.refit_ms, t.upload_ms, false);
        } else {
            let t1 = Instant::now();
            let (ms, bvh) = tracer.update_geometry_bvh(ctx, &scene)?;
            self.phys.gpu = self.deform_refit(ctx, tracer, &bvh);
            self.phys.bvh = Some(bvh);
            let st = &mut self.phys.stats;
            (st.flatten_ms, st.bvh_ms, st.full) = (0.0, ms, true);
            st.upload_ms = (t1.elapsed().as_secs_f64() * 1e3 - ms).max(0.0);
        }
        if self.materials_dirty {
            tracer.update_materials(ctx, &self.graph.materials)?;
        }
        self.bvh_ms = self.phys.stats.bvh_ms;
        self.update_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.geometry_dirty = false;
        self.materials_dirty = false;
        self.phys.moved = false;
        self.phys.topology = false;
        Ok(true)
    }
}
