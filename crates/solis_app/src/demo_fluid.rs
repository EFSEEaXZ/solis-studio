//! `--scene fluid`: dam break. A 0.22 x 0.32 x 0.34 m column of water collapses across a
//! studio floor and crashes into a polished stone sphere and a ceramic block. GPU
//! MLS-MPM (Preview 64 cells live, Final 128 cells for `--headless --sim-time`), surface
//! nets mesh rendered as water (IOR 1.333). Studio area lights.

use solis_core::glam::Vec3;
use solis_core::graph::SceneGraph;
use solis_core::physics_props::{
    BodyKind, ColliderKind, FluidKind, FluidProps, FluidResolution, FluidSource, PhysicsProps,
};
use solis_core::primitives::{oriented_box, quad, BoxSpec};
use solis_core::scene::{Camera, Material, Scene};

use crate::demo_cloth::ball_mesh;
use crate::physics_fluid::render_material;

pub const NAME: &str = "fluid";
const SPHERE: (Vec3, f32) = (Vec3::new(0.1, 0.13, 0.02), 0.13);
const BLOCK_C: Vec3 = Vec3::new(0.26, 0.07, -0.22);
const BLOCK_H: Vec3 = Vec3::new(0.07, 0.07, 0.07);
const WATER_MIN: Vec3 = Vec3::new(-0.06, 0.4, -0.08);
const WATER_MAX: Vec3 = Vec3::new(0.16, 0.62, 0.12);

/// Simulation domain: the floor (y = 0) sits above the 3-cell wall layer.
pub fn demo_fluid_props() -> FluidProps {
    FluidProps {
        source: FluidSource::Block,
        kind: FluidKind::Water,
        velocity: Vec3::new(0.0, -1.2, 0.0),
        resolution: FluidResolution::Preview,
        domain_min: Vec3::new(-0.5, -0.07, -0.45),
        domain_max: Vec3::new(0.6, 0.75, 0.45),
        ..FluidProps::default()
    }
}

fn light(name: &str, centre: Vec3, size: f32, material: u32) -> solis_core::scene::Mesh {
    let n = (Vec3::new(0.0, 0.1, 0.0) - centre).normalize_or(Vec3::NEG_Y);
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
        Material::principled("Floor", Vec3::new(0.56, 0.57, 0.59), 0.0, 0.42),
        Material::principled("Stone", Vec3::new(0.28, 0.29, 0.30), 0.0, 0.32),
        Material::principled("Ceramic", Vec3::new(0.82, 0.52, 0.36), 0.0, 0.28),
        render_material(FluidKind::Water),
        emitter("StudioLight.Key", 12.0),
        emitter("StudioLight.Rim", 16.0),
        emitter("StudioLight.Top", 4.5),
        Material::principled("Backdrop", Vec3::new(0.38, 0.41, 0.46), 0.0, 0.75),
    ];
    let f = 6.0;
    let floor = [
        Vec3::new(-f, 0.0, -f),
        Vec3::new(-f, 0.0, f),
        Vec3::new(f, 0.0, f),
        Vec3::new(f, 0.0, -f),
    ];
    let back = [
        Vec3::new(-f, 0.0, -1.6),
        Vec3::new(f, 0.0, -1.6),
        Vec3::new(f, 4.0, -1.6),
        Vec3::new(-f, 4.0, -1.6),
    ];
    let block = BoxSpec {
        center: BLOCK_C,
        half: BLOCK_H,
        yaw_deg: 0.0,
        open_bottom: true,
    };
    let water = BoxSpec {
        center: (WATER_MIN + WATER_MAX) * 0.5,
        half: (WATER_MAX - WATER_MIN) * 0.5,
        yaw_deg: 0.0,
        open_bottom: false,
    };
    let meshes = vec![
        quad("Floor", floor, 0),
        quad("Backdrop", back, 7),
        ball_mesh("StoneSphere", SPHERE.0, SPHERE.1, 4, 1),
        oriented_box("CeramicBlock", &block, 2),
        oriented_box("WaterColumn", &water, 3),
        light("StudioLight.Key", Vec3::new(-1.3, 1.9, 1.3), 1.2, 4),
        light("StudioLight.Rim", Vec3::new(1.2, 1.3, -1.2), 0.8, 5),
        light("StudioLight.Top", Vec3::new(0.0, 2.6, 0.2), 1.8, 6),
    ];
    Scene {
        meshes,
        materials,
        camera: Camera {
            position: Vec3::new(0.62, 0.4, 0.82),
            target: Vec3::new(0.1, 0.13, 0.0),
            up: Vec3::Y,
            vfov_deg: 34.0,
        },
        environment: Vec3::new(0.26, 0.32, 0.40),
        textures: Vec::new(),
    }
}

/// Physics settings of the demo nodes (by name).
pub fn apply_physics(g: &mut SceneGraph) {
    for n in &mut g.nodes {
        let stat = |collider| PhysicsProps {
            body: BodyKind::Static,
            collider,
            friction: 0.4,
            ..PhysicsProps::default()
        };
        match n.name.as_str() {
            "Floor" => n.physics = stat(ColliderKind::Plane),
            "StoneSphere" => n.physics = stat(ColliderKind::Sphere),
            "CeramicBlock" => n.physics = stat(ColliderKind::Box),
            "WaterColumn" => {
                n.physics = PhysicsProps {
                    body: BodyKind::Fluid,
                    fluid: demo_fluid_props(),
                    ..PhysicsProps::default()
                }
            }
            _ => {}
        }
    }
}
