//! Live scene updates for the editor: replace geometry (triangles, BVH, lights) or just the
//! material table without rebuilding the pipeline, the texture atlas or the tables. Rigid
//! motion (simulation) takes the refit path: same triangles, new positions, BVH bounds
//! recomputed bottom-up and written into the existing buffers.

use std::time::Instant;

use anyhow::Result;
use solis_core::bvh::Bvh;
use solis_core::scene::{Material, Scene, Texture};

use crate::context::GpuContext;
use crate::pack::{gpu_material, order_tris, pack_geometry, pack_textures};
use crate::tracer::{env_prob, storage, PathTracer};

/// Timings of one refit update in milliseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RefitTiming {
    /// Scene flattening into world triangles.
    pub flatten_ms: f64,
    pub refit_ms: f64,
    /// Reordering + queue writes.
    pub upload_ms: f64,
}

impl PathTracer {
    /// Re-packs triangles, BVH, materials and lights from `scene` (its textures are ignored:
    /// the uploaded atlas stays) and restarts accumulation. Returns the BVH build time in ms.
    pub fn update_geometry(&mut self, ctx: &GpuContext, scene: &Scene) -> Result<f64> {
        Ok(self.update_geometry_bvh(ctx, scene)?.0)
    }

    /// Like [`PathTracer::update_geometry`], also returning the BVH for later refits.
    pub fn update_geometry_bvh(&mut self, ctx: &GpuContext, scene: &Scene) -> Result<(f64, Bvh)> {
        let g = pack_geometry(scene)?;
        let d = &ctx.device;
        self.scene_bufs[0] = storage(d, "triangles", bytemuck::cast_slice(&g.triangles));
        self.scene_bufs[1] = storage(d, "bvh_nodes", bytemuck::cast_slice(&g.nodes));
        self.scene_bufs[2] = storage(d, "materials", bytemuck::cast_slice(&g.materials));
        self.scene_bufs[3] = storage(d, "lights", bytemuck::cast_slice(&g.lights));
        self.scene_bufs[4] = storage(d, "tri_attrs", bytemuck::cast_slice(&g.attrs));
        self.params.env = scene.environment.to_array();
        self.params.light_count = g.light_count;
        self.params.light_total_area = g.light_area;
        self.params.env_prob = env_prob(self.env_layout.sampleable, g.light_count);
        self.stats.triangles = g.triangles.len();
        self.stats.bvh_nodes = g.nodes.len();
        self.stats.lights = g.light_count;
        self.stats.bvh_build_ms = g.bvh_build_ms;
        self.rebind(ctx)?;
        self.reset();
        let bvh = Bvh {
            nodes: g.nodes,
            order: g.order,
        };
        Ok((g.bvh_build_ms, bvh))
    }

    /// Moves the uploaded triangles to their positions in `scene` without rebuilding the
    /// BVH: `bvh` (from [`PathTracer::update_geometry_bvh`] of a scene with the same
    /// triangles in the same order) is refitted and written into the existing buffers.
    /// Returns `None` (nothing uploaded) when the triangle count changed; the caller then
    /// does a full update. Restarts accumulation.
    pub fn refit_geometry(
        &mut self,
        ctx: &GpuContext,
        scene: &Scene,
        bvh: &mut Bvh,
    ) -> Result<Option<RefitTiming>> {
        let t0 = Instant::now();
        let (tris, attrs) = scene.flatten_geometry()?;
        let t1 = Instant::now();
        if tris.len() != self.stats.triangles || !bvh.refit(&tris) {
            return Ok(None);
        }
        let t2 = Instant::now();
        let (gt, ga) = order_tris(&tris, &attrs, &bvh.order);
        let q = &ctx.queue;
        q.write_buffer(&self.scene_bufs[0], 0, bytemuck::cast_slice(&gt));
        q.write_buffer(&self.scene_bufs[1], 0, bytemuck::cast_slice(&bvh.nodes));
        q.write_buffer(&self.scene_bufs[4], 0, bytemuck::cast_slice(&ga));
        self.reset();
        let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
        let t3 = Instant::now();
        Ok(Some(RefitTiming {
            flatten_ms: ms(t0, t1),
            refit_ms: ms(t1, t2),
            upload_ms: ms(t2, t3),
        }))
    }

    /// Replaces the material table only. The caller must use [`PathTracer::update_geometry`]
    /// instead when the set of emissive materials changes (the light list depends on it).
    pub fn update_materials(&mut self, ctx: &GpuContext, materials: &[Material]) -> Result<()> {
        if materials.is_empty() {
            anyhow::bail!("material table cannot be empty");
        }
        let packed: Vec<_> = materials.iter().map(gpu_material).collect();
        self.scene_bufs[2] = storage(&ctx.device, "materials", bytemuck::cast_slice(&packed));
        self.rebind(ctx)?;
        self.reset();
        Ok(())
    }

    /// Replaces the uploaded texture atlas (used when baking maps or importing textured assets
    /// live in Studio) and restarts accumulation.
    pub fn update_textures(&mut self, ctx: &GpuContext, textures: &[Texture]) -> Result<()> {
        let (infos, texels) = pack_textures(textures)?;
        let texel_bytes = texels.len() as u64 * 4;
        let limit = u64::from(ctx.device.limits().max_storage_buffer_binding_size);
        if texel_bytes > limit {
            anyhow::bail!("textures need {texel_bytes} bytes, binding limit is {limit}");
        }
        self.scene_bufs[5] = storage(&ctx.device, "tex_infos", bytemuck::cast_slice(&infos));
        self.scene_bufs[6] = storage(&ctx.device, "texels", bytemuck::cast_slice(&texels));
        self.params.tex_count = textures.len() as u32;
        self.stats.textures = textures.len() as u32;
        self.stats.texture_bytes = texels.len() * 4;
        self.rebind(ctx)?;
        self.reset();
        Ok(())
    }
}
