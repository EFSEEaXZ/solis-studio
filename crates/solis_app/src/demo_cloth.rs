//! `--scene cloth`: a 72 x 72 vertex velvet cloth drops onto a sphere and a box on a studio
//! floor and drapes over them, while a soft red rubber ball (pressure soft body) falls and
//! squashes on the floor. Light wind, studio area lights. `--sim-time T` pre-simulates.

use solis_core::glam::{Vec2, Vec3};
use solis_core::graph::SceneGraph;
use solis_core::physics_props::{BodyKind, ColliderKind, DeformProps, PhysicsProps, PinPreset};
use solis_core::primitives::{oriented_box, quad, BoxSpec};
use solis_core::scene::{Camera, Material, Mesh, Scene};
use solis_phys::icosphere;
use solis_phys::xpbd::grid_mesh;

pub const NAME: &str = "cloth";
const CLOTH_RES: u32 = 72;
const CLOTH_SIZE: f32 = 1.15;
const CLOTH_Y: f32 = 0.62;
const SPHERE: (Vec3, f32) = (Vec3::new(-0.2, 0.21, -0.04), 0.21);
const BOX_C: Vec3 = Vec3::new(0.2, 0.17, 0.06);
const BOX_H: Vec3 = Vec3::new(0.16, 0.17, 0.16);
const BALL: (Vec3, f32) = (Vec3::new(0.58, 0.5, 0.5), 0.11);

/// Grid cloth mesh (smooth +Y normals, UVs) centred at `centre`.
pub fn cloth_mesh(name: &str, res: u32, size: f32, centre: Vec3, material: u32) -> Mesh {
    let g = grid_mesh(res, res, size, size);
    let positions: Vec<Vec3> = g.positions.iter().map(|p| *p + centre).collect();
    let uvs = g
        .positions
        .iter()
        .map(|p| Vec2::new(p.x / size + 0.5, p.z / size + 0.5))
        .collect();
    let n = positions.len();
    let mut m = Mesh::new(name, positions, Some(vec![Vec3::Y; n]), g.indices, material);
    m.uvs = Some(uvs);
    m
}

/// Smooth icosphere mesh.
pub fn ball_mesh(name: &str, centre: Vec3, radius: f32, subdiv: u32, material: u32) -> Mesh {
    let s = icosphere(radius, subdiv);
    let normals = s
        .positions
        .iter()
        .map(|p| p.normalize_or(Vec3::Y))
        .collect();
    let positions = s.positions.iter().map(|p| *p + centre).collect();
    Mesh::new(name, positions, Some(normals), s.indices, material)
}

fn light(name: &str, centre: Vec3, size: f32, material: u32) -> Mesh {
    let n = (Vec3::new(0.0, 0.3, 0.0) - centre).normalize_or(Vec3::NEG_Y);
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
        Material::principled("Floor", Vec3::new(0.32, 0.32, 0.33), 0.0, 0.8),
        Material::principled("Velvet", Vec3::new(0.09, 0.25, 0.27), 0.0, 0.8),
        Material::principled("Plaster", Vec3::new(0.70, 0.68, 0.64), 0.0, 0.7),
        Material::principled("Rubber", Vec3::new(0.62, 0.05, 0.04), 0.0, 0.35),
        emitter("StudioLight.Key", 9.0),
        emitter("StudioLight.Rim", 12.0),
        emitter("StudioLight.Top", 2.5),
    ];
    let f = 6.0;
    let floor = [
        Vec3::new(-f, 0.0, -f),
        Vec3::new(-f, 0.0, f),
        Vec3::new(f, 0.0, f),
        Vec3::new(f, 0.0, -f),
    ];
    let block = BoxSpec {
        center: BOX_C,
        half: BOX_H,
        yaw_deg: 0.0,
        open_bottom: true,
    };
    let meshes = vec![
        quad("Floor", floor, 0),
        ball_mesh("Sphere", SPHERE.0, SPHERE.1, 4, 2),
        oriented_box("Block", &block, 2),
        cloth_mesh(
            "Cloth",
            CLOTH_RES,
            CLOTH_SIZE,
            Vec3::new(0.0, CLOTH_Y, 0.0),
            1,
        ),
        ball_mesh("RubberBall", BALL.0, BALL.1, 3, 3),
        light("StudioLight.Key", Vec3::new(-1.6, 2.2, 1.4), 1.3, 4),
        light("StudioLight.Rim", Vec3::new(1.5, 1.6, -1.8), 0.9, 5),
        light("StudioLight.Top", Vec3::new(0.0, 3.0, 0.2), 2.0, 6),
    ];
    Scene {
        meshes,
        materials,
        camera: Camera {
            position: Vec3::new(1.2, 0.95, 1.55),
            target: Vec3::new(0.05, 0.2, 0.08),
            up: Vec3::Y,
            vfov_deg: 38.0,
        },
        environment: Vec3::splat(0.06),
        textures: Vec::new(),
    }
}

/// Cloth settings used by the demo and `add_cloth`.
pub fn cloth_props(pin: PinPreset) -> PhysicsProps {
    PhysicsProps {
        body: BodyKind::Cloth,
        mass: 0.0,
        friction: 0.7,
        deform: DeformProps {
            thickness: 0.006,
            bend_compliance: 1500.0,
            compression_compliance: 5e-4,
            damping: 0.5,
            pin,
            ..DeformProps::default()
        },
        ..PhysicsProps::default()
    }
}

/// Soft rubber ball settings used by the demo and `add_soft_body`.
pub fn soft_props() -> PhysicsProps {
    PhysicsProps {
        body: BodyKind::Soft,
        mass: 0.35,
        friction: 0.8,
        deform: DeformProps {
            stretch_compliance: 2e-5,
            bend_compliance: 50.0,
            pressure: 1.0,
            thickness: 0.004,
            damping: 0.4,
            ..DeformProps::default()
        },
        ..PhysicsProps::default()
    }
}

/// Physics settings of the demo nodes (by name).
pub fn apply_physics(g: &mut SceneGraph) {
    for n in &mut g.nodes {
        let stat = |collider| PhysicsProps {
            body: BodyKind::Static,
            collider,
            friction: 0.7,
            ..PhysicsProps::default()
        };
        match n.name.as_str() {
            "Floor" => n.physics = stat(ColliderKind::Plane),
            "Sphere" => n.physics = stat(ColliderKind::Sphere),
            "Block" => {
                n.transform.rotation_deg.y = 28.0;
                n.physics = stat(ColliderKind::Box);
            }
            "Cloth" => n.physics = cloth_props(PinPreset::None),
            "RubberBall" => n.physics = soft_props(),
            _ => {}
        }
    }
}

/// Applies the demo physics when `scene` names a physics demo.
pub fn apply_demo(scene: &str, g: &mut SceneGraph) {
    if scene == crate::demo_fracture::NAME {
        crate::demo_fracture::apply_physics(g);
    } else if scene == NAME {
        apply_physics(g);
    } else if scene == crate::demo_fluid::NAME {
        crate::demo_fluid::apply_physics(g);
    }
}
