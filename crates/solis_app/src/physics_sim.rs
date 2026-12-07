//! Live rigid body simulation of the scene graph: Play / Pause / Reset, fixed 1/120 s steps
//! with an accumulator, transforms written back into the graph nodes, and fracture on
//! impact (shards precomputed at Play, swapped in when the contact impulse exceeds the
//! threshold). Works on a bare [`SceneGraph`] so the headless renderer and tests share it.

use std::collections::BTreeMap;
use std::time::Instant;

use solis_core::bvh::Bvh;
use solis_core::glam::Vec3;
use solis_core::graph::SceneGraph;
use solis_core::history::EditState;
use solis_core::physics_props::BodyKind;
use solis_phys::xpbd::Wind;
use solis_phys::{BodyHandle, Settings, World};

use crate::physics_build::{body_desc, prepare_shards, PreShard};
use crate::physics_deform::{DeformSim, RigidRef};
use crate::physics_fluid::FluidDriver;

pub const TIMESTEP: f32 = 1.0 / 120.0;
/// Wall-clock steps per frame cap (a slow frame drops time instead of spiralling).
const MAX_STEPS_PER_FRAME: u32 = 8;
/// Fraction of the impact impulse per unit mass released as outward shard speed.
const BURST: f32 = 0.15;
const MAX_BURST: f32 = 1.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SimState {
    #[default]
    Stopped,
    Playing,
    Paused,
}

#[derive(Debug, Clone, Default)]
pub struct SimStats {
    pub steps: u64,
    pub bodies: usize,
    pub fractures: u32,
    /// Last frame: physics steps and their total time.
    pub frame_steps: u32,
    pub sim_ms: f64,
    /// Last GPU update: flatten / BVH refit or rebuild / upload ms, `full` = rebuild path.
    pub flatten_ms: f64,
    pub bvh_ms: f64,
    pub upload_ms: f64,
    pub full: bool,
    /// Cloth / soft body particles and their share of `sim_ms`.
    pub particles: usize,
    pub deform_ms: f64,
    /// Last GPU update went through the GPU deform refit.
    pub gpu_refit: bool,
    /// Full rebuilds triggered by refit quality (SAH growth).
    pub quality_rebuilds: u32,
}

struct Fracturable {
    shards: Vec<PreShard>,
    threshold: f32,
}

struct Binding {
    node: usize,
    name: String,
    body: BodyHandle,
    /// Node origin to centre of mass, in the body frame.
    offset: Vec3,
    dynamic: bool,
    followers: Vec<usize>,
    fracture: Option<Fracturable>,
}

type ShardKey = (usize, [u32; 3], u32, u64);

pub struct PhysicsSim {
    pub state: SimState,
    pub gravity: Vec3,
    pub substeps: u32,
    /// Simulated seconds per fixed step (`TIMESTEP`; sequences shorten it for slow motion).
    pub step_dt: f32,
    /// Simulated seconds since the last start.
    elapsed: f32,
    pub stats: SimStats,
    world: World,
    bindings: Vec<Binding>,
    pre: Option<EditState>,
    acc: f32,
    last: Option<Instant>,
    /// Nodes changed since the last GPU sync / the node set changed (needs a rebuild).
    pub moved: bool,
    pub topology: bool,
    /// BVH of the uploaded geometry, for refits.
    pub bvh: Option<Bvh>,
    cache: BTreeMap<ShardKey, Vec<PreShard>>,
    /// Cloth and soft bodies.
    pub deform: DeformSim,
    pub wind: Wind,
    /// XPBD substeps per fixed step.
    pub cloth_substeps: u32,
    /// GPU refit of the deforming meshes (built after each full geometry upload).
    pub gpu: Option<solis_gpu::DeformRefit>,
    /// GPU refits since the last full build and the SAH cost of that build.
    pub gpu_frames: u32,
    pub sah_build: f32,
    /// GPU MLS-MPM fluids and their surface meshes.
    pub fluid: FluidDriver,
}

impl Default for PhysicsSim {
    fn default() -> Self {
        Self {
            state: SimState::Stopped,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            substeps: 2,
            step_dt: TIMESTEP,
            elapsed: 0.0,
            stats: SimStats::default(),
            world: World::new(),
            bindings: Vec::new(),
            pre: None,
            acc: 0.0,
            last: None,
            moved: false,
            topology: false,
            bvh: None,
            cache: BTreeMap::new(),
            deform: DeformSim::default(),
            wind: Wind {
                strength: 0.0,
                ..Wind::default()
            },
            cloth_substeps: 16,
            gpu: None,
            gpu_frames: 0,
            sah_build: 0.0,
            fluid: FluidDriver::default(),
        }
    }
}

impl PhysicsSim {
    pub fn is_active(&self) -> bool {
        self.state != SimState::Stopped
    }

    pub fn sim_time(&self) -> f32 {
        self.elapsed
    }

    /// Builds the world from the graph and remembers the pre-play state.
    fn start(&mut self, g: &mut SceneGraph) {
        self.pre = Some(g.edit_state());
        // Substeps are run here (one world step each) so impacts are seen per substep.
        self.world = World::with_settings(Settings {
            timestep: self.step_dt / self.substeps.clamp(1, 16) as f32,
            substeps: 1,
            ..Settings::default()
        });
        self.world.gravity = self.gravity;
        self.bindings.clear();
        self.stats = SimStats::default();
        self.elapsed = 0.0;
        self.acc = 0.0;
        for i in 0..g.nodes.len() {
            if !g.nodes[i].visible || g.nodes[i].physics.body == BodyKind::None {
                continue;
            }
            let Some(desc) = body_desc(g, i) else {
                continue;
            };
            let origin = g.nodes[i].transform.position;
            let body = desc.build();
            let offset = body.rot.inverse() * (body.pos - origin);
            let dynamic = !body.is_static();
            let handle = self.world.add(body);
            let fracture = if dynamic { self.prepare(g, i) } else { None };
            self.bindings.push(Binding {
                node: i,
                name: g.nodes[i].name.clone(),
                body: handle,
                offset,
                dynamic,
                followers: Vec::new(),
                fracture,
            });
        }
        for (i, n) in g.nodes.iter().enumerate() {
            let Some(leader) = n.physics.follow.as_deref().filter(|_| n.visible) else {
                continue;
            };
            if let Some(b) = self.bindings.iter_mut().find(|b| b.name == leader) {
                b.followers.push(i);
            }
        }
        self.stats.bodies = self.world.bodies.len();
        self.world.mark_initial();
        let refs: Vec<RigidRef> = self
            .bindings
            .iter()
            .map(|b| RigidRef {
                handle: b.body,
                node: b.node,
                dynamic: b.dynamic,
            })
            .collect();
        let opts = (self.gravity, self.wind, self.cloth_substeps);
        self.deform.start(g, &self.world, &refs, opts);
        self.stats.particles = self.deform.particles();
        if !self.deform.is_empty() {
            // Nodes now point at the deforming mesh copies: full upload, then GPU refits.
            self.topology = true;
            self.moved = true;
            self.gpu = None;
        }
        if self.fluid.start(g) {
            // Surface meshes change topology every frame: full uploads.
            self.topology = true;
            self.moved = true;
            self.gpu = None;
        }
    }

    /// True when only deformables move (no awake dynamic rigid body): the GPU refit path.
    pub fn deform_only(&self) -> bool {
        !self.deform.is_empty()
            && !self.fluid.is_running()
            && !self.bindings.iter().any(|b| {
                b.dynamic
                    && self
                        .world
                        .body(b.body)
                        .is_some_and(solis_phys::Body::is_awake)
            })
    }

    /// Shards for fracture on impact (cached, so replaying appends no meshes).
    fn prepare(&mut self, g: &mut SceneGraph, node: usize) -> Option<Fracturable> {
        let n = g.nodes.get(node)?;
        let f = &n.physics.fracture;
        if !f.on_impact || f.shards < 2 {
            return None;
        }
        let s = n.transform.clamped_scale();
        let key = (n.mesh, s.to_array().map(f32::to_bits), f.shards, f.seed);
        let threshold = f.threshold.max(0.0);
        let shards = self
            .cache
            .entry(key)
            .or_insert_with(|| prepare_shards(g, node, key.2, key.3))
            .clone();
        (!shards.is_empty()).then_some(Fracturable { shards, threshold })
    }

    pub fn play(&mut self, g: &mut SceneGraph) {
        if self.state == SimState::Stopped {
            self.start(g);
        }
        self.state = SimState::Playing;
        self.last = None;
    }

    pub fn pause(&mut self) {
        if self.state == SimState::Playing {
            self.state = SimState::Paused;
        }
    }

    pub fn toggle(&mut self, g: &mut SceneGraph) {
        if self.state == SimState::Playing {
            self.pause();
        } else {
            self.play(g);
        }
    }

    /// Back to the exact pre-play nodes (shards removed, broken objects intact).
    pub fn reset(&mut self, g: &mut SceneGraph) -> bool {
        if self.state == SimState::Stopped {
            return false;
        }
        if let Some(pre) = self.pre.take() {
            g.restore(pre);
        }
        self.discard();
        self.moved = true;
        self.topology = true;
        true
    }

    /// Stops without touching the graph (undo / redo / structural edits took over).
    pub fn discard(&mut self) {
        self.state = SimState::Stopped;
        self.pre = None;
        self.bindings.clear();
        self.world = World::new();
        self.deform.clear();
        self.fluid.stop();
        self.gpu = None;
        self.stats.steps = 0;
        self.elapsed = 0.0;
    }

    /// Runs `n` fixed steps (starting paused if stopped) and writes the transforms back.
    pub fn step(&mut self, g: &mut SceneGraph, n: u32) -> u32 {
        if self.state == SimState::Stopped {
            self.start(g);
            self.state = SimState::Paused;
        }
        let t0 = Instant::now();
        let subs = self.substeps.clamp(1, 16);
        let dt = self.step_dt.clamp(1e-5, TIMESTEP);
        self.world.settings.timestep = dt / subs as f32;
        let mut deform_s = 0.0;
        self.fluid.begin_frame();
        for _ in 0..n {
            for _ in 0..subs {
                self.world.step_fixed();
                self.check_impacts(g);
            }
            let td = Instant::now();
            self.deform.step(&self.world, dt);
            deform_s += td.elapsed().as_secs_f64();
            self.fluid.step(dt);
            self.stats.steps += 1;
            self.elapsed += dt;
        }
        self.write_back(g);
        self.stats.frame_steps = n;
        self.stats.deform_ms = deform_s * 1e3;
        self.stats.sim_ms = t0.elapsed().as_secs_f64() * 1e3;
        n
    }

    /// Per frame: advances by wall-clock time while playing.
    pub fn tick(&mut self, g: &mut SceneGraph) {
        if self.state != SimState::Playing {
            return;
        }
        let now = Instant::now();
        let dt = self
            .last
            .map_or(TIMESTEP, |l| (now - l).as_secs_f32().min(0.1));
        self.last = Some(now);
        self.acc += dt;
        let n = ((self.acc / TIMESTEP) as u32).min(MAX_STEPS_PER_FRAME);
        self.acc -= n as f32 * TIMESTEP;
        if n == MAX_STEPS_PER_FRAME {
            self.acc = self.acc.min(TIMESTEP);
        }
        if n > 0 {
            self.step(g, n);
        }
    }

    fn write_back(&mut self, g: &mut SceneGraph) {
        let stale = self
            .bindings
            .iter()
            .any(|b| g.nodes.get(b.node).is_none_or(|n| n.name != b.name))
            || self
                .deform
                .nodes()
                .any(|(i, name)| g.nodes.get(i).is_none_or(|n| n.name != name))
            || self.fluid.stale(g);
        if stale {
            self.discard();
            return;
        }
        for b in self.bindings.iter().filter(|b| b.dynamic) {
            let Some(body) = self.world.body(b.body) else {
                continue;
            };
            let Some(node) = g.nodes.get_mut(b.node) else {
                continue;
            };
            node.transform.position = body.pos - body.rot * b.offset;
            node.transform.set_rotation(body.rot);
            let t = node.transform;
            for &f in &b.followers {
                if let Some(fnode) = g.nodes.get_mut(f) {
                    fnode.transform.position = t.position;
                    fnode.transform.rotation_deg = t.rotation_deg;
                }
            }
        }
        self.deform.write_back(g);
        if self.fluid.write_back(g) {
            self.topology = true;
        }
        self.moved = true;
    }
}

#[path = "physics_shatter.rs"]
mod shatter;

#[cfg(test)]
#[path = "physics_tests.rs"]
mod tests;
