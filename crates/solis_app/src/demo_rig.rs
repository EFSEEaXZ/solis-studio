//! `--scene rig`: procedural stylised humanoid mannequin built with `solis_model` CSG on a
//! studio floor with 3-point area lights, ready for auto-rigging, bone-heat skinning and
//! skeletal animation.

use anyhow::{anyhow, Result};
use solis_core::glam::Vec3;
use solis_core::primitives::quad;
use solis_core::scene::{Camera, Material, Mesh, Scene};
use solis_model::{mesh_csg, Blend, Csg, Primitive, Xform};

pub const NAME: &str = "rig";

fn prim(shape: Primitive, at: [f32; 3]) -> Csg {
    Csg::prim(shape, Xform::at(at))
}

fn round(r: f32) -> Blend {
    Blend::Round { radius: r }
}

/// Builds a watertight ~1.72 m humanoid mannequin in a clean A-pose (Y-up, facing +Z,
/// Left = +X, Right = -X, feet resting at y = 0).
pub fn humanoid_mesh(voxel: f32, material: u32) -> Result<Mesh> {
    let pelvis = prim(
        Primitive::RoundedBox {
            size: [0.25, 0.14, 0.16],
            radius: 0.055,
        },
        [0.0, 0.88, 0.0],
    );
    let waist = prim(
        Primitive::Capsule {
            radius: 0.105,
            height: 0.18,
        },
        [0.0, 1.04, 0.0],
    );
    let chest = prim(
        Primitive::RoundedBox {
            size: [0.33, 0.24, 0.19],
            radius: 0.075,
        },
        [0.0, 1.24, 0.005],
    );
    let neck = prim(
        Primitive::Cylinder {
            radius: 0.048,
            height: 0.12,
            bevel: 0.0,
        },
        [0.0, 1.43, 0.0],
    );
    let head = prim(
        Primitive::Capsule {
            radius: 0.095,
            height: 0.06,
        },
        [0.0, 1.58, 0.01],
    );
    let visor = prim(
        Primitive::RoundedBox {
            size: [0.13, 0.045, 0.06],
            radius: 0.018,
        },
        [0.0, 1.59, 0.085],
    );

    let leg = |side: f32| {
        let x = side * 0.115;
        let thigh = prim(
            Primitive::Capsule {
                radius: 0.070,
                height: 0.34,
            },
            [x, 0.64, 0.0],
        );
        let knee = prim(Primitive::Sphere { radius: 0.062 }, [x, 0.45, 0.01]);
        let calf = prim(
            Primitive::Capsule {
                radius: 0.052,
                height: 0.33,
            },
            [x, 0.26, -0.005],
        );
        let foot = prim(
            Primitive::RoundedBox {
                size: [0.095, 0.075, 0.22],
                radius: 0.025,
            },
            [x, 0.04, 0.045],
        );
        thigh
            .union(knee, round(0.015))
            .union(calf, round(0.015))
            .union(foot, round(0.012))
    };

    let arm = |side: f32| {
        let shoulder = prim(
            Primitive::Sphere { radius: 0.066 },
            [side * 0.20, 1.32, 0.0],
        );
        let upper = Csg::prim(
            Primitive::Capsule {
                radius: 0.052,
                height: 0.24,
            },
            Xform {
                translation: [side * 0.31, 1.22, 0.0],
                rotation_deg: [0.0, 0.0, side * 48.0],
                scale: 1.0,
            },
        );
        let elbow = prim(
            Primitive::Sphere { radius: 0.048 },
            [side * 0.41, 1.13, -0.005],
        );
        let lower = Csg::prim(
            Primitive::Capsule {
                radius: 0.043,
                height: 0.23,
            },
            Xform {
                translation: [side * 0.51, 1.04, 0.005],
                rotation_deg: [0.0, 0.0, side * 48.0],
                scale: 1.0,
            },
        );
        let hand = prim(
            Primitive::RoundedBox {
                size: [0.095, 0.075, 0.055],
                radius: 0.024,
            },
            [side * 0.61, 0.95, 0.015],
        );
        shoulder
            .union(upper, round(0.014))
            .union(elbow, round(0.012))
            .union(lower, round(0.012))
            .union(hand, round(0.01))
    };

    let csg = pelvis
        .union(waist, round(0.02))
        .union(chest, round(0.022))
        .union(neck, round(0.015))
        .union(head, round(0.015))
        .union(visor, round(0.008))
        .union(leg(1.0), round(0.015))
        .union(leg(-1.0), round(0.015))
        .union(arm(1.0), round(0.015))
        .union(arm(-1.0), round(0.015));

    mesh_csg("Golem", &csg, voxel, material).map_err(|e| anyhow!(e))
}

fn light(name: &str, centre: Vec3, size: f32, material: u32) -> Mesh {
    let n = (Vec3::new(0.0, 0.9, 0.0) - centre).normalize_or(Vec3::NEG_Y);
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

pub fn scene() -> Result<Scene> {
    let golem = humanoid_mesh(0.016, 1)?;
    let materials = vec![
        Material::principled("Floor", Vec3::new(0.20, 0.21, 0.23), 0.0, 0.85),
        Material::principled("Mannequin", Vec3::new(0.56, 0.59, 0.64), 0.15, 0.45),
        emitter("StudioLight.Key", 10.0),
        emitter("StudioLight.Rim", 13.0),
        emitter("StudioLight.Top", 3.0),
    ];
    let floor = [
        Vec3::new(-8.0, 0.0, -8.0),
        Vec3::new(-8.0, 0.0, 8.0),
        Vec3::new(8.0, 0.0, 8.0),
        Vec3::new(8.0, 0.0, -8.0),
    ];
    Ok(Scene {
        meshes: vec![
            quad("Floor", floor, 0),
            golem,
            light("StudioLight.Key", Vec3::new(-2.0, 2.6, 2.2), 1.6, 2),
            light("StudioLight.Rim", Vec3::new(1.9, 2.2, -2.0), 1.3, 3),
            light("StudioLight.Top", Vec3::new(0.0, 3.8, 0.4), 2.0, 4),
        ],
        materials,
        camera: Camera {
            position: Vec3::new(1.45, 1.25, 2.55),
            target: Vec3::new(0.0, 0.88, 0.0),
            up: Vec3::Y,
            vfov_deg: 36.0,
        },
        environment: Vec3::splat(0.06),
        textures: Vec::new(),
    })
}
