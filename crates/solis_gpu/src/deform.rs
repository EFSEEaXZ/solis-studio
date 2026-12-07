//! GPU BVH refit for deforming meshes (cloth, soft bodies).
//!
//! The BVH topology and triangle order from the last full build are kept. Per frame only
//! the deformable vertices (position + smooth normal, 32 B each) are uploaded; a compute
//! pass rewrites the affected BVH-ordered triangles and their normals in place, then node
//! bounds are refitted bottom-up with one dispatch per tree level (deepest first, level
//! lists precomputed here). [`solis_core::bvh::Bvh::refit`] is the CPU reference.

use std::time::Instant;

use anyhow::{bail, Result};
use solis_core::bvh::{Bvh, BvhNode};
use wgpu::util::DeviceExt;

use crate::context::GpuContext;
use crate::readback::read_buffer;
use crate::tracer::PathTracer;

pub const SHADER: &str = include_str!("shaders/refit.wgsl");
const WG: u32 = 64;
/// Uniform stride for dynamic offsets (min_uniform_buffer_offset_alignment <= 256).
const RANGE_STRIDE: u64 = 256;

/// One deformable vertex: xyz position, xyz normal (w unused).
pub type DeformVertex = [f32; 8];

/// Timings of one GPU deform update in milliseconds (CPU side).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DeformTiming {
    pub upload_ms: f64,
    /// Command encoding + submit of the refit passes.
    pub dispatch_ms: f64,
}

pub struct DeformRefit {
    tris_pipe: wgpu::ComputePipeline,
    refit_pipe: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    verts: wgpu::Buffer,
    /// `(offset, count)` per level, deepest first.
    levels: Vec<(u32, u32)>,
    tri_count: u32,
    vert_count: usize,
}

/// Node indices grouped by depth, deepest level first, with `(offset, count)` per level.
pub fn level_lists(bvh: &Bvh) -> (Vec<u32>, Vec<(u32, u32)>) {
    let mut by_depth: Vec<Vec<u32>> = Vec::new();
    if bvh.nodes.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut stack = vec![(0usize, 0usize)];
    while let Some((i, d)) = stack.pop() {
        if by_depth.len() <= d {
            by_depth.resize(d + 1, Vec::new());
        }
        by_depth[d].push(i as u32);
        if let Some(n) = bvh.nodes.get(i).filter(|n| !n.is_leaf()) {
            let l = n.left_first as usize;
            stack.push((l, d + 1));
            stack.push((l + 1, d + 1));
        }
    }
    let mut flat = Vec::with_capacity(bvh.nodes.len());
    let mut ranges = Vec::with_capacity(by_depth.len());
    for level in by_depth.iter_mut().rev() {
        level.sort_unstable();
        ranges.push((flat.len() as u32, level.len() as u32));
        flat.extend_from_slice(level);
    }
    (flat, ranges)
}

fn whole(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: b.as_entire_binding(),
    }
}

fn refit_layout(d: &wgpu::Device) -> wgpu::BindGroupLayout {
    let buf =
        |binding: u32, ty: wgpu::BufferBindingType, dynamic: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: dynamic,
                min_binding_size: None,
            },
            count: None,
        };
    let rw = wgpu::BufferBindingType::Storage { read_only: false };
    let ro = wgpu::BufferBindingType::Storage { read_only: true };
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("refit"),
        entries: &[
            buf(0, rw, false),
            buf(1, rw, false),
            buf(2, rw, false),
            buf(3, ro, false),
            buf(4, ro, false),
            buf(5, ro, false),
            buf(6, wgpu::BufferBindingType::Uniform, true),
        ],
    })
}

fn ro_storage(d: &wgpu::Device, label: &str, data: &[u8]) -> wgpu::Buffer {
    d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: data,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    })
}

impl DeformRefit {
    /// `bvh` is the tree uploaded by the last full geometry update of `tracer`; `tri_map`
    /// holds `[flat triangle index, a, b, c]` (indices into the deformable vertex array of
    /// `vert_count` vertices). Rebuild this after every full geometry update.
    pub fn new(
        ctx: &GpuContext,
        tracer: &PathTracer,
        bvh: &Bvh,
        tri_map: &[[u32; 4]],
        vert_count: usize,
    ) -> Result<Self> {
        let mut slot_of = vec![u32::MAX; bvh.order.len()];
        for (slot, &t) in bvh.order.iter().enumerate() {
            if let Some(s) = slot_of.get_mut(t as usize) {
                *s = slot as u32;
            }
        }
        let mut maps = Vec::with_capacity(tri_map.len());
        for m in tri_map {
            let Some(&slot) = slot_of.get(m[0] as usize).filter(|&&s| s != u32::MAX) else {
                bail!("deformable triangle {} is not in the BVH", m[0]);
            };
            if m[1..].iter().any(|&v| v as usize >= vert_count) {
                bail!("deformable triangle {} references a missing vertex", m[0]);
            }
            maps.push([slot, m[1], m[2], m[3]]);
        }
        if maps.is_empty() || vert_count == 0 {
            bail!("no deformable geometry");
        }
        let (flat, levels) = level_lists(bvh);
        let d = &ctx.device;
        let layout = refit_layout(d);
        let (tris_pipe, refit_pipe) = ctx.validated("refit pipelines", || {
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("refit.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER.into()),
            });
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("refit"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
            let make = |entry: &str| {
                d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            (make("write_tris"), make("refit"))
        })?;
        let verts = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("deform_verts"),
            size: (vert_count * std::mem::size_of::<DeformVertex>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let maps_buf = ro_storage(d, "deform_maps", bytemuck::cast_slice(&maps));
        let levels_buf = ro_storage(d, "refit_levels", bytemuck::cast_slice(&flat));
        // Range 0 = triangle pass, then one per level.
        let mut ranges = vec![0u8; RANGE_STRIDE as usize * (levels.len() + 1)];
        let mut put = |k: usize, v: [u32; 4]| {
            let off = k * RANGE_STRIDE as usize;
            ranges[off..off + 16].copy_from_slice(bytemuck::cast_slice(&v));
        };
        put(0, [0, maps.len() as u32, 0, 0]);
        for (k, &(o, c)) in levels.iter().enumerate() {
            put(k + 1, [o, c, 0, 0]);
        }
        let range_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("refit_ranges"),
            contents: &ranges,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bufs = &tracer.scene_bufs;
        let bind_group = ctx.validated("refit bind group", || {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("refit"),
                layout: &layout,
                entries: &[
                    whole(0, &bufs[0]),
                    whole(1, &bufs[4]),
                    whole(2, &bufs[1]),
                    whole(3, &verts),
                    whole(4, &maps_buf),
                    whole(5, &levels_buf),
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &range_buf,
                            offset: 0,
                            size: wgpu::BufferSize::new(16),
                        }),
                    },
                ],
            })
        })?;
        Ok(Self {
            tris_pipe,
            refit_pipe,
            bind_group,
            verts,
            levels,
            tri_count: maps.len() as u32,
            vert_count,
        })
    }

    pub fn vertex_count(&self) -> usize {
        self.vert_count
    }

    pub fn triangle_count(&self) -> usize {
        self.tri_count as usize
    }

    /// Uploads the deformable vertices, rewrites their triangles and refits the BVH, then
    /// restarts accumulation of `tracer`.
    pub fn update(
        &self,
        ctx: &GpuContext,
        tracer: &mut PathTracer,
        verts: &[DeformVertex],
    ) -> Result<DeformTiming> {
        if verts.len() != self.vert_count {
            bail!(
                "deform update has {} vertices, expected {}",
                verts.len(),
                self.vert_count
            );
        }
        let t0 = Instant::now();
        ctx.queue
            .write_buffer(&self.verts, 0, bytemuck::cast_slice(verts));
        let t1 = Instant::now();
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("deform_refit"),
            });
        {
            // One pass per dispatch: storage writes of a level must be visible to the next.
            let groups = |n: u32| n.div_ceil(WG);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.tris_pipe);
            pass.set_bind_group(0, &self.bind_group, &[0]);
            pass.dispatch_workgroups(groups(self.tri_count), 1, 1);
            drop(pass);
            for (k, &(_, count)) in self.levels.iter().enumerate() {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.refit_pipe);
                let off = (k as u64 + 1) * RANGE_STRIDE;
                pass.set_bind_group(0, &self.bind_group, &[off as u32]);
                pass.dispatch_workgroups(groups(count), 1, 1);
            }
        }
        ctx.queue.submit([enc.finish()]);
        tracer.reset();
        let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
        Ok(DeformTiming {
            upload_ms: ms(t0, t1),
            dispatch_ms: ms(t1, Instant::now()),
        })
    }
}

impl PathTracer {
    /// Reads the uploaded BVH nodes back (tests and diagnostics).
    pub fn read_bvh_nodes(&self, ctx: &GpuContext) -> Result<Vec<BvhNode>> {
        let b = &self.scene_bufs[1];
        let bytes = read_buffer(ctx, b, b.size(), false)?;
        Ok(bytemuck::pod_collect_to_vec(&bytes))
    }
}
