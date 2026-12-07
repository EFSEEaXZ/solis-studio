//! Built-in Cornell box: diffuse walls, mirror block, glass sphere (IOR 1.5),
//! one-sided area light. Box spans x,z in [-1, 1], y in [0, 2]; open at +z.

use glam::Vec3;

use crate::primitives::{oriented_box, quad, uv_sphere, BoxSpec};
use crate::scene::{Camera, Material, Scene};

pub const LIGHT_Y: f32 = 1.99;
pub const LIGHT_HALF: f32 = 0.25;
pub const LIGHT_RADIANCE: Vec3 = Vec3::new(12.0, 9.5, 5.0);

pub const MAT_WHITE: u32 = 0;
pub const MAT_RED: u32 = 1;
pub const MAT_GREEN: u32 = 2;
pub const MAT_LIGHT: u32 = 3;
pub const MAT_MIRROR: u32 = 4;
pub const MAT_GLASS: u32 = 5;

pub fn cornell_box() -> Scene {
    let v = Vec3::new;
    let l = LIGHT_HALF;
    let y = LIGHT_Y;
    let materials = vec![
        Material::diffuse("white", v(0.73, 0.73, 0.73)),
        Material::diffuse("red", v(0.63, 0.065, 0.05)),
        Material::diffuse("green", v(0.14, 0.45, 0.091)),
        Material::emitter("light", LIGHT_RADIANCE),
        Material::mirror("mirror", Vec3::splat(0.9)),
        Material::glass("glass", Vec3::ONE, 1.5),
    ];
    let block = BoxSpec {
        center: v(-0.38, 0.6, -0.3),
        half: v(0.28, 0.6, 0.28),
        yaw_deg: 22.0,
        open_bottom: true,
    };
    let meshes = vec![
        quad(
            "floor",
            [
                v(-1., 0., 1.),
                v(1., 0., 1.),
                v(1., 0., -1.),
                v(-1., 0., -1.),
            ],
            MAT_WHITE,
        ),
        quad(
            "ceiling",
            [
                v(-1., 2., -1.),
                v(1., 2., -1.),
                v(1., 2., 1.),
                v(-1., 2., 1.),
            ],
            MAT_WHITE,
        ),
        quad(
            "back",
            [
                v(-1., 0., -1.),
                v(1., 0., -1.),
                v(1., 2., -1.),
                v(-1., 2., -1.),
            ],
            MAT_WHITE,
        ),
        quad(
            "left",
            [
                v(-1., 0., 1.),
                v(-1., 0., -1.),
                v(-1., 2., -1.),
                v(-1., 2., 1.),
            ],
            MAT_RED,
        ),
        quad(
            "right",
            [v(1., 0., -1.), v(1., 0., 1.), v(1., 2., 1.), v(1., 2., -1.)],
            MAT_GREEN,
        ),
        quad(
            "light",
            [v(-l, y, -l), v(l, y, -l), v(l, y, l), v(-l, y, l)],
            MAT_LIGHT,
        ),
        oriented_box("mirror_block", &block, MAT_MIRROR),
        uv_sphere("glass_sphere", v(0.42, 0.38, 0.3), 0.38, 64, 32, MAT_GLASS),
    ];
    Scene {
        meshes,
        materials,
        camera: Camera {
            position: v(0.0, 1.0, 3.85),
            target: v(0.0, 1.0, 0.0),
            up: Vec3::Y,
            vfov_deg: 40.0,
        },
        environment: Vec3::ZERO,
        textures: Vec::new(),
    }
}
