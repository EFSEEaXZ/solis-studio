//! GPU deform refit glue for the editor: build the refit pass after a full geometry upload
//! and watch the quality of the refitted tree.
//!
//! Refitting keeps the topology of the BVH built for the rest pose; for large
//! deformations (cloth falling 1 m and draping) node boxes overlap more and more. Every
//! [`QUALITY_INTERVAL`] GPU refits the CPU reference refit is run on the current triangles
//! and its SAH cost compared with the cost right after the last full build; above
//! [`MAX_SAH_GROWTH`] the next frame does a full CPU rebuild (which also rebuilds the
//! refit pass).

use solis_core::bvh::Bvh;
use solis_gpu::{DeformRefit, GpuContext, PathTracer};

use super::Editor;

pub const QUALITY_INTERVAL: u32 = 30;
pub const MAX_SAH_GROWTH: f32 = 1.3;

impl Editor {
    /// Refit pass for the deforming meshes of a running simulation (`None` without any).
    pub(super) fn deform_refit(
        &mut self,
        ctx: &GpuContext,
        tracer: &PathTracer,
        bvh: &Bvh,
    ) -> Option<DeformRefit> {
        self.phys.gpu_frames = 0;
        self.phys.sah_build = bvh.sah_cost();
        if self.phys.deform.is_empty() {
            return None;
        }
        let (maps, verts) = self.phys.deform.gpu_layout(&self.graph);
        match DeformRefit::new(ctx, tracer, bvh, &maps, verts) {
            Ok(r) => Some(r),
            Err(e) => {
                eprintln!("deform refit unavailable ({e:#}), using CPU refits");
                None
            }
        }
    }

    /// Every few GPU refits: CPU refit + SAH cost; schedules a rebuild when it degraded.
    pub(super) fn check_refit_quality(&mut self) {
        self.phys.gpu_frames += 1;
        if !self.phys.gpu_frames.is_multiple_of(QUALITY_INTERVAL) {
            return;
        }
        let Some(mut bvh) = self.phys.bvh.clone() else {
            return;
        };
        let Ok((tris, _)) = self.graph.bake_geometry().flatten_geometry() else {
            return;
        };
        if !bvh.refit(&tris) {
            self.phys.topology = true;
            return;
        }
        if bvh.sah_cost() > self.phys.sah_build * MAX_SAH_GROWTH {
            self.phys.topology = true;
            self.phys.moved = true;
            self.phys.stats.quality_rebuilds += 1;
        }
    }
}
