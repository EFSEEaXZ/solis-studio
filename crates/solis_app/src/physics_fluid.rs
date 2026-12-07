//! Fluids in the live simulation (GPU MLS-MPM, `solis_fluid`) and their surface for the
//! path tracer.
//!
//! At Play the visible `Fluid` nodes become particle sources (block = the node's world
//! bounds, nozzle = a disk at the node origin) of one simulator on the Studio's wgpu
//! device; static rigid bodies become SDF colliders (plane / sphere / axis-aligned box of
//! the world bounds). Source nodes are hidden and one surface node per material is added
//! (all restored by Reset). Each frame the particle positions are read back (16 B each),
//! splatted and meshed with surface nets on the CPU, and the surface mesh replaces the
//! node's mesh slot (reused across replays); the caller then rebuilds the BVH.

use std::time::Instant;

use solis_core::glam::Vec3;
use solis_core::graph::{Node, SceneGraph, Transform};
use solis_core::physics_props::{
    BodyKind, ColliderKind, FluidKind, FluidResolution, FluidSource, PhysicsProps,
};
use solis_core::scene::Mesh;
use solis_fluid::{
    extract_surface, Block, Collider, ColliderShape, Emitter, FluidConfig, FluidSim, Shape,
    SurfaceSettings, MAX_COLLIDERS,
};

/// Clone of the Studio's device and queue (wgpu handles are reference counted).
#[derive(Clone)]
pub struct GpuHandle {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl GpuHandle {
    pub fn new(ctx: &solis_gpu::GpuContext) -> Self {
        Self {
            device: ctx.device.clone(),
            queue: ctx.queue.clone(),
        }
    }
}

/// Last frame of the fluid: GPU sim, surface (splat + nets) and particle readback.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FluidFrameStats {
    pub alive: u32,
    pub substeps: u32,
    pub sim_ms: f64,
    /// GPU timestamp total when available (else wall time incl. submit / sync).
    pub gpu_timed: bool,
    pub readback_ms: f64,
    pub surface_ms: f64,
    pub triangles: usize,
    pub dims: [u32; 3],
}

struct FluidRun {
    sim: FluidSim,
    surface: SurfaceSettings,
    /// Surface node per material (Water, Viscous, Sand).
    nodes: [Option<(usize, String)>; 3],
    dirty: bool,
}

#[derive(Default)]
pub struct FluidDriver {
    pub gpu: Option<GpuHandle>,
    /// Simulate every source at the Final preset (headless renders).
    pub force_final: bool,
    pub stats: FluidFrameStats,
    pub error: Option<String>,
    run: Option<FluidRun>,
    /// Surface mesh slot per material (meshes are append-only; reused on replays).
    slots: [Option<usize>; 3],
}

const SURFACE_NAMES: [&str; 3] = [
    "FluidSurface.Water",
    "FluidSurface.Viscous",
    "FluidSurface.Sand",
];
const KINDS: [FluidKind; 3] = [FluidKind::Water, FluidKind::Viscous, FluidKind::Sand];

/// World-space bounds of a node's mesh.
pub fn node_bounds(g: &SceneGraph, i: usize) -> Option<(Vec3, Vec3)> {
    let n = g.nodes.get(i)?;
    let m = g.meshes.get(n.mesh)?;
    let mat = n.transform.matrix();
    let (lo, hi) = m
        .positions
        .iter()
        .fold((Vec3::MAX, Vec3::MIN), |(l, h), p| {
            let w = mat.transform_point3(*p);
            (l.min(w), h.max(w))
        });
    (lo.cmple(hi).all()).then_some((lo, hi))
}

fn collider(g: &SceneGraph, i: usize) -> Option<Collider> {
    let n = g.nodes.get(i)?;
    let p = &n.physics;
    if !n.visible || p.body != BodyKind::Static {
        return None;
    }
    let (lo, hi) = node_bounds(g, i)?;
    let (c, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
    let shape = match p.collider {
        ColliderKind::Plane => {
            let normal = (n.transform.rotation() * Vec3::Y).normalize_or(Vec3::Y);
            let top = if normal.y >= 0.0 { hi } else { lo };
            ColliderShape::Plane {
                normal,
                offset: normal.dot(Vec3::new(c.x, top.y, c.z)),
            }
        }
        ColliderKind::Sphere => ColliderShape::Sphere {
            center: c,
            radius: half.max_element(),
        },
        ColliderKind::Box | ColliderKind::Auto => ColliderShape::Box {
            center: c,
            half_extents: half,
        },
    };
    Some(Collider {
        shape,
        friction: p.friction.clamp(0.0, 2.0),
        sticky: false,
    })
}

/// Simulation grid for a domain at a resolution preset.
pub fn fluid_config(
    p: &solis_core::physics_props::FluidProps,
    res: FluidResolution,
) -> FluidConfig {
    let (lo, hi) = (
        p.domain_min.min(p.domain_max),
        p.domain_min.max(p.domain_max),
    );
    let ext = (hi - lo).max(Vec3::splat(0.05));
    let dx = ext.max_element() / res.cells() as f32;
    let dims = [ext.x, ext.y, ext.z].map(|e| ((e / dx).ceil() as u32).max(12));
    FluidConfig {
        origin: lo,
        dx,
        dims,
        capacity: res.capacity(),
        ..FluidConfig::default()
    }
}

fn ensure_material(g: &mut SceneGraph, k: FluidKind) -> u32 {
    let m = render_material(k);
    if let Some(i) = g.materials.iter().position(|x| x.name == m.name) {
        return i as u32;
    }
    g.materials.push(m);
    (g.materials.len() - 1) as u32
}

impl FluidDriver {
    pub fn is_running(&self) -> bool {
        self.run.is_some()
    }

    pub fn particles(&self) -> u32 {
        self.run.as_ref().map_or(0, |r| r.sim.alive())
    }

    pub fn stop(&mut self) {
        self.run = None;
        self.stats = FluidFrameStats::default();
    }

    /// Builds the simulator from the graph's fluid nodes. True when fluids run.
    pub fn start(&mut self, g: &mut SceneGraph) -> bool {
        self.stop();
        self.error = None;
        let sources: Vec<usize> = (0..g.nodes.len())
            .filter(|&i| g.nodes[i].visible && g.nodes[i].physics.body == BodyKind::Fluid)
            .collect();
        let (Some(&first), Some(gpu)) = (sources.first(), self.gpu.clone()) else {
            return false;
        };
        match self.build(g, &sources, first, &gpu) {
            Ok(run) => self.run = Some(run),
            Err(e) => {
                eprintln!("fluid: {e:#}");
                self.error = Some(format!("{e:#}"));
            }
        }
        self.run.is_some()
    }

    fn build(
        &mut self,
        g: &mut SceneGraph,
        sources: &[usize],
        first: usize,
        gpu: &GpuHandle,
    ) -> anyhow::Result<FluidRun> {
        let fp = g.nodes[first].physics.fluid.clone();
        let res = if self.force_final {
            FluidResolution::Final
        } else {
            fp.resolution
        };
        let cfg = fluid_config(&fp, res);
        let mut sim = FluidSim::new(&gpu.device, cfg)?;
        let cols: Vec<Collider> = (0..g.nodes.len())
            .filter_map(|i| collider(g, i))
            .take(MAX_COLLIDERS)
            .collect();
        sim.set_colliders(&gpu.queue, &cols)?;
        let rate_scale = match res {
            FluidResolution::Preview => 1.0,
            FluidResolution::Final => 8.0,
        };
        let mut present = [false; 3];
        for &i in sources {
            let p: &PhysicsProps = &g.nodes[i].physics;
            let f = p.fluid.clone();
            let material = sim_material(f.kind);
            present[material.index()] = true;
            match f.source {
                FluidSource::Block => {
                    if let Some((min, max)) = node_bounds(g, i) {
                        let shape = Shape::Box { min, max };
                        sim.add_block(
                            &gpu.queue,
                            Block {
                                shape,
                                material,
                                velocity: f.velocity,
                            },
                        );
                    }
                }
                FluidSource::Nozzle => {
                    sim.add_emitter(Emitter {
                        origin: g.nodes[i].transform.position,
                        velocity: f.velocity,
                        radius: f.radius.max(cfg.dx * 0.5),
                        rate: f.rate.max(0.0) * rate_scale,
                        material,
                    });
                }
            }
            g.nodes[i].visible = false;
        }
        let mut nodes: [Option<(usize, String)>; 3] = [None, None, None];
        for (m, on) in present.iter().enumerate() {
            if !on {
                continue;
            }
            let material = ensure_material(g, KINDS[m]);
            let slot = match self.slots[m].filter(|&s| s < g.meshes.len()) {
                Some(s) => s,
                None => {
                    g.meshes.push(Mesh::new(
                        SURFACE_NAMES[m],
                        Vec::new(),
                        None,
                        Vec::new(),
                        material,
                    ));
                    g.meshes.len() - 1
                }
            };
            self.slots[m] = Some(slot);
            g.nodes.push(Node {
                name: SURFACE_NAMES[m].to_owned(),
                mesh: slot,
                material,
                transform: Transform::at(Vec3::ZERO),
                visible: false,
                physics: PhysicsProps::default(),
            });
            nodes[m] = Some((g.nodes.len() - 1, SURFACE_NAMES[m].to_owned()));
        }
        self.stats.dims = cfg.dims;
        Ok(FluidRun {
            surface: SurfaceSettings::for_config(&cfg),
            sim,
            nodes,
            dirty: true,
        })
    }

    /// Advances the fluid by `dt` (blocking on the GPU stats readback).
    pub fn step(&mut self, dt: f32) {
        let (Some(run), Some(gpu)) = (self.run.as_mut(), self.gpu.as_ref()) else {
            return;
        };
        match run.sim.step(&gpu.device, &gpu.queue, dt) {
            Ok(st) => {
                self.stats.alive = st.alive;
                self.stats.substeps += st.substeps;
                self.stats.sim_ms += st.gpu_ms.unwrap_or(st.wall_ms);
                self.stats.gpu_timed = st.gpu_ms.is_some();
                run.dirty = true;
            }
            Err(e) => {
                self.error = Some(format!("{e:#}"));
                self.run = None;
            }
        }
    }

    /// Clears the per-frame accumulators (called before a frame's steps).
    pub fn begin_frame(&mut self) {
        self.stats.substeps = 0;
        self.stats.sim_ms = 0.0;
    }

    /// True when a surface node is gone or renamed (structural edit while running).
    pub fn stale(&self, g: &SceneGraph) -> bool {
        self.run.as_ref().is_some_and(|r| {
            r.nodes
                .iter()
                .flatten()
                .any(|(i, name)| g.nodes.get(*i).is_none_or(|n| &n.name != name))
        })
    }

    /// Particle positions of the last step (empty when not running).
    pub fn positions(&self) -> Vec<[f32; 4]> {
        match (self.run.as_ref(), self.gpu.as_ref()) {
            (Some(r), Some(gpu)) => r
                .sim
                .readback_positions(&gpu.device, &gpu.queue)
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    /// Re-meshes the surface after new steps. True when meshes changed (BVH rebuild).
    pub fn write_back(&mut self, g: &mut SceneGraph) -> bool {
        let dirty = self.run.as_ref().is_some_and(|r| r.dirty);
        if !dirty {
            return false;
        }
        let t0 = Instant::now();
        let pts = self.positions();
        self.stats.readback_ms = t0.elapsed().as_secs_f64() * 1e3;
        let Some(run) = self.run.as_mut() else {
            return false;
        };
        let t1 = Instant::now();
        let mut tris = 0;
        for (m, entry) in run.nodes.iter().enumerate() {
            let (Some((node, _)), Some(slot)) = (entry, self.slots[m]) else {
                continue;
            };
            let s = extract_surface(&pts, Some(m as f32), &run.surface);
            tris += s.indices.len() / 3;
            let Some(n) = g.nodes.get_mut(*node) else {
                continue;
            };
            n.visible = !s.indices.is_empty();
            if let Some(mesh) = g.meshes.get_mut(slot) {
                mesh.positions = s.positions;
                mesh.normals = Some(s.normals);
                mesh.uvs = None;
                mesh.tangents = None;
                mesh.indices = s.indices;
                mesh.material = n.material;
            }
        }
        run.dirty = false;
        self.stats.triangles = tris;
        self.stats.surface_ms = t1.elapsed().as_secs_f64() * 1e3;
        true
    }
}

#[path = "physics_fluid_mat.rs"]
mod mat;
pub use mat::{render_material, sim_material};

#[cfg(test)]
#[path = "physics_fluid_tests.rs"]
mod tests;
