//! `--scene fracture`: a glazed ceramic moon jar dropped from 0.8 m onto a stone plinth; it
//! shatters on impact into 24 Voronoi shards with rough unglazed bisque on the cut faces.
//! Two studio area lights plus a soft top fill. `--sim-time T` pre-simulates T seconds
//! (headless renders and Studio start).

use std::f32::consts::TAU;

use anyhow::Result;
use solis_core::glam::Vec3;
use solis_core::graph::SceneGraph;
use solis_core::physics_props::{BodyKind, ColliderKind, FractureProps, PhysicsProps};
use solis_core::primitives::{oriented_box, quad, BoxSpec};
use solis_core::scene::{Camera, Material, Mesh, Scene};

use crate::cli::RenderOpts;
use crate::editor::Editor;
use crate::physics_sim::{PhysicsSim, TIMESTEP};

pub const NAME: &str = "fracture";
const PLINTH_TOP: f32 = 0.5;
const DROP: f32 = 0.8;
const JAR_H: f32 = 0.30;
const JAR_R: f32 = 0.15;
/// Ellipse squash: the jar is a slice of an ellipsoid (convex), foot / lip radius ~0.06 m.
const JAR_K: f32 = 0.92;

/// Solid moon jar of revolution with smooth normals and flat foot / lip caps.
fn moon_jar(material: u32) -> Mesh {
    let (rings, segs) = (28u32, 64u32);
    let half = JAR_H * 0.5;
    let base = PLINTH_TOP + DROP;
    let (mut pos, mut nrm, mut idx) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..=rings {
        let u = -1.0 + 2.0 * i as f32 / rings as f32;
        let r = JAR_R * (1.0 - (JAR_K * u).powi(2)).max(0.0).sqrt();
        let y = base + half * (1.0 + u);
        for j in 0..segs {
            let a = TAU * j as f32 / segs as f32;
            let (s, c) = a.sin_cos();
            pos.push(Vec3::new(r * c, y, r * s));
            let ny = JAR_K * JAR_K * JAR_R * JAR_R * u / half;
            nrm.push(Vec3::new(r * c, ny, r * s).normalize_or(Vec3::Y));
        }
    }
    for i in 0..rings {
        for j in 0..segs {
            let a = i * segs + j;
            let b = i * segs + (j + 1) % segs;
            let (c, d) = (a + segs, b + segs);
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    for (ring, dir) in [(0u32, -1.0f32), (rings, 1.0)] {
        let centre = pos.len() as u32;
        let y = base + half * (1.0 + dir);
        pos.push(Vec3::new(0.0, y, 0.0));
        nrm.push(Vec3::Y * dir);
        let first = pos.len() as u32;
        for j in 0..segs {
            let p = pos
                .get((ring * segs + j) as usize)
                .copied()
                .unwrap_or(Vec3::ZERO);
            pos.push(p);
            nrm.push(Vec3::Y * dir);
        }
        for j in 0..segs {
            let (a, b) = (first + j, first + (j + 1) % segs);
            if dir > 0.0 {
                idx.extend_from_slice(&[centre, b, a]);
            } else {
                idx.extend_from_slice(&[centre, a, b]);
            }
        }
    }
    Mesh::new("Vase", pos, Some(nrm), idx, material)
}

fn light(name: &str, centre: Vec3, size: f32, material: u32) -> Mesh {
    let n = (Vec3::new(0.0, 0.6, 0.0) - centre).normalize_or(Vec3::NEG_Y);
    let right = n.cross(Vec3::Y).normalize_or(Vec3::X) * (0.5 * size);
    let up = right.cross(n).normalize_or(Vec3::Z) * (0.5 * size);
    let c = [
        centre - right - up,
        centre + right - up,
        centre + right + up,
        centre - right + up,
    ];
    quad(name, c, material)
}

fn emitter(name: &str, radiance: f32) -> Material {
    let mut m = Material::emitter(name, Vec3::new(1.0, 0.97, 0.93) * radiance);
    m.two_sided_emission = true;
    m
}

pub fn scene() -> Scene {
    let materials = vec![
        Material::principled("Floor", Vec3::new(0.30, 0.30, 0.31), 0.0, 0.8),
        Material::principled("Stone", Vec3::new(0.46, 0.44, 0.41), 0.0, 0.75),
        Material::principled("Glaze", Vec3::new(0.60, 0.72, 0.66), 0.0, 0.12),
        Material::principled("Bisque", Vec3::new(0.78, 0.60, 0.46), 0.0, 0.95),
        emitter("StudioLight.Key", 9.0),
        emitter("StudioLight.Rim", 12.0),
        emitter("StudioLight.Top", 2.5),
    ];
    let floor = [
        Vec3::new(-6.0, 0.0, -6.0),
        Vec3::new(-6.0, 0.0, 6.0),
        Vec3::new(6.0, 0.0, 6.0),
        Vec3::new(6.0, 0.0, -6.0),
    ];
    let plinth = BoxSpec {
        center: Vec3::new(0.0, PLINTH_TOP * 0.5, 0.0),
        half: Vec3::new(0.3, PLINTH_TOP * 0.5, 0.3),
        yaw_deg: 0.0,
        open_bottom: true,
    };
    let meshes = vec![
        quad("Floor", floor, 0),
        oriented_box("Plinth", &plinth, 1),
        moon_jar(2),
        light("StudioLight.Key", Vec3::new(-1.6, 2.2, 1.4), 1.3, 4),
        light("StudioLight.Rim", Vec3::new(1.5, 1.6, -1.8), 0.9, 5),
        light("StudioLight.Top", Vec3::new(0.0, 3.0, 0.2), 2.0, 6),
    ];
    Scene {
        meshes,
        materials,
        camera: Camera {
            position: Vec3::new(1.0, 1.0, 1.3),
            target: Vec3::new(0.0, 0.58, 0.0),
            up: Vec3::Y,
            vfov_deg: 36.0,
        },
        environment: Vec3::splat(0.06),
        textures: Vec::new(),
    }
}

/// Physics settings of the demo nodes (by name; no-op for other scenes).
pub fn apply_physics(g: &mut SceneGraph) {
    let bisque = g.materials.iter().position(|m| m.name == "Bisque");
    for n in &mut g.nodes {
        let stat = |collider| PhysicsProps {
            body: BodyKind::Static,
            collider,
            friction: 0.7,
            ..PhysicsProps::default()
        };
        match n.name.as_str() {
            "Floor" => n.physics = stat(ColliderKind::Plane),
            "Plinth" => n.physics = stat(ColliderKind::Box),
            "Vase" => {
                n.transform.rotation_deg = Vec3::new(16.0, 0.0, 9.0);
                n.physics = PhysicsProps {
                    body: BodyKind::Dynamic,
                    collider: ColliderKind::Auto,
                    mass: 1.4,
                    friction: 0.6,
                    restitution: 0.05,
                    fracture: FractureProps {
                        on_impact: true,
                        shards: 24,
                        seed: 7,
                        threshold: 1.5,
                        interior_material: bisque.map(|b| b as u32),
                    },
                    ..PhysicsProps::default()
                };
            }
            _ => {}
        }
    }
}

pub fn steps_for(seconds: f32) -> u32 {
    (seconds.max(0.0) / TIMESTEP).round() as u32
}

/// Studio start: demo physics, then the optional `--sim-time` pre-roll (paused).
pub fn setup_editor(opts: &RenderOpts, ed: &mut Editor) {
    crate::demo_cloth::apply_demo(&opts.scene, &mut ed.graph);
    crate::demo_sculpt::setup_editor(opts, ed);
    crate::demo_hair::setup_editor(opts, ed);
    if let Some(t) = opts.sim_time {
        ed.phys_step(steps_for(t));
    }
}

/// Headless: the scene after `--sim-time` seconds of simulation (unchanged without it).
/// Fluids need `ctx` and run at the Final preset.
pub fn simulated(
    opts: &RenderOpts,
    scene: Scene,
    ctx: Option<&solis_gpu::GpuContext>,
) -> Result<Scene> {
    let Some(t) = opts.sim_time else {
        return Ok(scene);
    };
    let mut g = SceneGraph::from_scene(scene);
    crate::demo_cloth::apply_demo(&opts.scene, &mut g);
    let mut sim = PhysicsSim::default();
    sim.fluid.gpu = ctx.map(crate::physics_fluid::GpuHandle::new);
    sim.fluid.force_final = true;
    let t0 = std::time::Instant::now();
    sim.step(&mut g, steps_for(t));
    eprintln!(
        "sim: {:.3} s in {} steps, {} bodies, {} particles, {} fluid particles ({} tris, surface {:.1} ms), {} fracture(s), {:.1} ms",
        sim.sim_time(),
        sim.stats.steps,
        sim.stats.bodies,
        sim.stats.particles,
        sim.fluid.stats.alive,
        sim.fluid.stats.triangles,
        sim.fluid.stats.surface_ms,
        sim.stats.fractures,
        t0.elapsed().as_secs_f64() * 1e3
    );
    Ok(g.bake())
}
