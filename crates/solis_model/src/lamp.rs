//! Demo hard-surface model built only with solis_model: an architect desk lamp (graphite
//! base with a filleted groove, radial feet and a mirrored yoke, twin steel arms made with
//! linear arrays, a hollow shell shade with a rolled rim, an emissive bulb) on a desk slab.

use glam::Vec3;
use solis_core::scene::{Camera, Material, Scene};

use crate::csg::{Blend, Csg, Primitive, Xform};
use crate::mesher::mesh_csg;

/// One mesh of a model: CSG in world space, grid spacing, material.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub name: String,
    pub csg: Csg,
    pub cell: f32,
    pub material: Material,
}

/// Meshes every part (one material per part) into a scene with a black background.
pub fn parts_to_scene(parts: &[Part], camera: Camera) -> Result<Scene, String> {
    let mut meshes = Vec::with_capacity(parts.len());
    let mut materials = Vec::with_capacity(parts.len());
    for (i, p) in parts.iter().enumerate() {
        meshes.push(mesh_csg(&p.name, &p.csg, p.cell, i as u32)?);
        materials.push(p.material.clone());
    }
    Ok(Scene {
        meshes,
        materials,
        camera,
        environment: Vec3::ZERO,
        textures: Vec::new(),
    })
}

fn round(r: f32) -> Blend {
    Blend::Round { radius: r }
}

fn cyl(radius: f32, height: f32, bevel: f32, x: Xform) -> Csg {
    Csg::prim(
        Primitive::Cylinder {
            radius,
            height,
            bevel,
        },
        x,
    )
}

/// Capsule from `a` to `b` (Y axis aligned with b - a by a rotation about Z).
fn rod(a: Vec3, b: Vec3, radius: f32) -> Csg {
    let d = b - a;
    let angle = (-d.x).atan2(d.y).to_degrees();
    let mid = (a + b) * 0.5;
    Csg::prim(
        Primitive::Capsule {
            radius,
            height: d.length(),
        },
        Xform::at(mid.to_array()).rotated([0.0, 0.0, angle]),
    )
}

/// Pivot pin along Z.
fn pin(c: Vec3, radius: f32, length: f32) -> Csg {
    cyl(
        radius,
        length,
        radius * 0.25,
        Xform::at(c.to_array()).rotated([90.0, 0.0, 0.0]),
    )
}

fn twin_rod(a: Vec3, b: Vec3, radius: f32, gap: f32) -> Csg {
    let shift = Vec3::new(0.0, 0.0, -gap * 0.5);
    rod(a + shift, b + shift, radius).array(2, [0.0, 0.0, gap])
}

const J0: Vec3 = Vec3::new(0.0, 0.05, 0.0);
const J1: Vec3 = Vec3::new(0.10, 0.25, 0.0);
const J2: Vec3 = Vec3::new(0.25, 0.30, 0.0);
const SHADE_TILT: f32 = 35.0;
const SHADE_H: f32 = 0.09;
const SOCKET_TOP: f32 = SHADE_H * 0.5 + 0.027;

fn base() -> Csg {
    let disc = cyl(0.085, 0.022, 0.006, Xform::at([0.0, 0.016, 0.0]));
    let groove = Csg::prim(
        Primitive::Torus {
            major: 0.068,
            minor: 0.0035,
        },
        Xform::at([0.0, 0.027, 0.0]),
    );
    let feet = cyl(0.011, 0.008, 0.002, Xform::at([0.062, 0.004, 0.0])).radial(3, 1);
    let neck = cyl(0.02, 0.026, 0.004, Xform::at([0.0, 0.036, 0.0]));
    let plate = Csg::prim(
        Primitive::RoundedBox {
            size: [0.03, 0.046, 0.004],
            radius: 0.0015,
        },
        Xform::at([0.0, 0.05, 0.012]),
    )
    .mirrored(2);
    disc.subtract(groove, round(0.0015))
        .union(feet, Blend::Sharp)
        .union(neck, round(0.005))
        .union(plate, Blend::Chamfer { radius: 0.003 })
        .union(pin(J0, 0.007, 0.032), Blend::Sharp)
}

fn arms() -> Csg {
    twin_rod(J0, J1, 0.0042, 0.016)
        .union(pin(J1, 0.012, 0.026), round(0.002))
        .union(twin_rod(J1, J2, 0.0042, 0.016), round(0.002))
        .union(pin(J2, 0.011, 0.024), round(0.002))
}

fn shade_xform() -> Xform {
    // Tilted down and toward +x, then turned a little toward the camera (+z).
    let x = Xform::default().rotated([-25.0, 0.0, SHADE_TILT]);
    let c = J2 - x.rotation() * Vec3::new(0.0, SOCKET_TOP, 0.0);
    Xform {
        translation: c.to_array(),
        ..x
    }
}

fn shade() -> Csg {
    let h = SHADE_H;
    let cone = Csg::prim(
        Primitive::Cone {
            radius: 0.075,
            height: h,
            top_radius: 0.028,
        },
        Xform::default(),
    );
    let cut = Csg::prim(
        Primitive::Box {
            size: [0.3, 0.012, 0.3],
        },
        Xform::at([0.0, -h * 0.5, 0.0]),
    );
    let rim = Csg::prim(
        Primitive::Torus {
            major: 0.0735,
            minor: 0.0032,
        },
        Xform::at([0.0, -h * 0.5 + 0.0055, 0.0]),
    );
    let socket = cyl(0.026, 0.032, 0.005, Xform::at([0.0, h * 0.5 + 0.011, 0.0]));
    cone.shell(0.003)
        .subtract(cut, Blend::Sharp)
        .union(rim, round(0.0015))
        .union(socket, round(0.004))
        .transformed(shade_xform())
}

fn bulb() -> Csg {
    Csg::prim(
        Primitive::Sphere { radius: 0.022 },
        Xform::at([0.0, -0.004, 0.0]),
    )
    .transformed(shade_xform())
}

fn switch() -> Csg {
    Csg::prim(
        Primitive::RoundedBox {
            size: [0.012, 0.008, 0.022],
            radius: 0.003,
        },
        Xform::at([0.0, 0.03, 0.058]),
    )
}

fn desk() -> Csg {
    // Top 1 mm below the feet: coplanar contact is ill-posed for every renderer.
    let size = [1.4, 0.06, 1.0];
    Csg::prim(
        Primitive::RoundedBox {
            size,
            radius: 0.008,
        },
        Xform::at([0.08, -0.031, 0.0]),
    )
}

fn part(name: &str, csg: Csg, cell: f32, material: Material) -> Part {
    Part {
        name: name.to_owned(),
        csg,
        cell,
        material,
    }
}

/// The lamp parts and a camera that frames them.
pub fn desk_lamp() -> (Vec<Part>, Camera) {
    let graphite =
        Material::principled("anodized_graphite", Vec3::new(0.05, 0.05, 0.055), 1.0, 0.35);
    let steel = Material::principled("brushed_steel", Vec3::new(0.9, 0.9, 0.92), 1.0, 0.22);
    let paint = Material::principled("shade_teal_paint", Vec3::new(0.06, 0.3, 0.28), 0.0, 0.3);
    let red = Material::principled("switch_red", Vec3::new(0.6, 0.05, 0.03), 0.0, 0.35);
    let wood = Material::principled("desk_walnut", Vec3::new(0.22, 0.12, 0.06), 0.0, 0.5);
    let mut bulb_m = Material::principled("bulb_warm", Vec3::ONE, 0.0, 0.5);
    bulb_m.emission = Vec3::new(1.0, 0.78, 0.52) * 40.0;
    let parts = vec![
        part("lamp_base", base(), 0.0012, graphite),
        part("lamp_arms", arms(), 0.0008, steel),
        part("lamp_shade", shade(), 0.0011, paint),
        part("lamp_bulb", bulb(), 0.0012, bulb_m),
        part("lamp_switch", switch(), 0.0008, red),
        part("desk", desk(), 0.015, wood),
    ];
    let camera = Camera {
        position: Vec3::new(0.47, 0.31, 0.6),
        target: Vec3::new(0.14, 0.165, 0.0),
        up: Vec3::Y,
        vfov_deg: 32.0,
    };
    (parts, camera)
}
