//! Scene graph, ray pick and undo/redo for the Solis Studio editor.

use solis_core::cornell::cornell_box;
use solis_core::glam::{Quat, Vec3};
use solis_core::graph::{SceneGraph, Transform, MIN_SCALE};
use solis_core::history::History;
use solis_core::pick::{camera_ray, project, PickIndex};
use solis_core::primitives::{oriented_box, quad, BoxSpec};
use solis_core::scene::{Camera, Material, Scene};

const W: f32 = 640.0;
const H: f32 = 360.0;

fn close(a: Vec3, b: Vec3) -> bool {
    (a - b).length() < 1e-4
}

fn cube(name: &str, center: Vec3, material: u32) -> solis_core::scene::Mesh {
    let spec = BoxSpec {
        center,
        half: Vec3::splat(0.5),
        yaw_deg: 0.0,
        open_bottom: false,
    };
    oriented_box(name, &spec, material)
}

/// Two unit cubes at x = -1 and x = +1, camera on +z looking at the origin.
fn two_cubes() -> SceneGraph {
    SceneGraph::from_scene(Scene {
        meshes: vec![
            cube("left", Vec3::new(-1.0, 0.0, 0.0), 0),
            cube("right", Vec3::new(1.0, 0.0, 0.0), 1),
        ],
        materials: vec![
            Material::diffuse("a", Vec3::splat(0.5)),
            Material::principled("b", Vec3::ONE, 1.0, 0.2),
        ],
        camera: Camera {
            position: Vec3::new(0.0, 0.0, 6.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            vfov_deg: 40.0,
        },
        environment: Vec3::ZERO,
        textures: Vec::new(),
    })
}

fn pick_at(g: &SceneGraph, p: Vec3) -> Option<usize> {
    let px = project(&g.camera, W, H, p)?;
    let (ro, rd) = camera_ray(&g.camera, W, H, px.x, px.y);
    PickIndex::build(g).pick(ro, rd).map(|h| h.node)
}

fn rot(x: f32, y: f32, z: f32) -> Transform {
    Transform {
        rotation_deg: Vec3::new(x, y, z),
        ..Transform::default()
    }
}

#[test]
fn rotation_is_blender_xyz_euler() {
    assert!(close(rot(90.0, 0.0, 0.0).rotation() * Vec3::Y, Vec3::Z));
    assert!(close(rot(0.0, 0.0, 90.0).rotation() * Vec3::X, Vec3::Y));
    // X first, then Z: +Y -> +Z (Rx) -> +Z (Rz); +X -> +X (Rx) -> +Y (Rz).
    let t = rot(90.0, 0.0, 90.0);
    assert!(close(t.rotation() * Vec3::Y, Vec3::Z));
    assert!(close(t.rotation() * Vec3::X, Vec3::Y));
}

#[test]
fn euler_roundtrip_and_scale_clamp() {
    let mut t = Transform::default();
    let q = Quat::from_rotation_y(0.4) * Quat::from_rotation_x(-1.1);
    t.set_rotation(q);
    assert!(t.rotation().dot(q).abs() > 0.99999);
    t.scale = Vec3::new(-2.0, 0.0, 3.0);
    assert_eq!(t.clamped_scale(), Vec3::new(MIN_SCALE, MIN_SCALE, 3.0));
    assert!(t.matrix().determinant() > 0.0);
}

#[test]
fn from_scene_recentres_and_bakes_identically() {
    let scene = cornell_box();
    let before = scene.triangles().unwrap_or_default();
    let graph = SceneGraph::from_scene(scene);
    for (i, n) in graph.nodes.iter().enumerate() {
        let b = graph.local_bounds(i);
        let c = b.map(|b| (b.min + b.max) * 0.5).unwrap_or(Vec3::ONE);
        assert!(c.length() < 1e-5, "node {} not centred", n.name);
    }
    let after = graph.bake().triangles().unwrap_or_default();
    assert_eq!(before.len(), after.len());
    assert!(!before.is_empty());
    for (a, b) in before.iter().zip(&after) {
        for k in 0..3 {
            assert!((a.v[k] - b.v[k]).length() < 1e-5);
            assert!((a.n[k] - b.n[k]).length() < 1e-4);
        }
    }
}

#[test]
fn transform_moves_baked_geometry_and_normals() {
    let mut g = SceneGraph::from_scene(Scene {
        meshes: vec![quad(
            "floor",
            [
                Vec3::new(-1.0, 0.0, 1.0),
                Vec3::new(1.0, 0.0, 1.0),
                Vec3::new(1.0, 0.0, -1.0),
                Vec3::new(-1.0, 0.0, -1.0),
            ],
            0,
        )],
        materials: vec![Material::diffuse("m", Vec3::ONE)],
        ..two_cubes().bake()
    });
    g.nodes[0].transform.position = Vec3::new(0.0, 2.0, 0.0);
    g.nodes[0].transform.rotation_deg = Vec3::new(90.0, 0.0, 0.0);
    g.nodes[0].transform.scale = Vec3::new(2.0, 1.0, 1.0);
    let tris = g.bake().triangles().unwrap_or_default();
    assert_eq!(tris.len(), 2);
    for t in &tris {
        assert!(close(t.face_normal().normalize(), Vec3::Z));
        assert!(t
            .v
            .iter()
            .all(|v| (v.z).abs() < 1e-5 && v.x.abs() <= 2.0 + 1e-5));
    }
    let corners = g.box_corners(0).unwrap_or([Vec3::ZERO; 8]);
    let max_x = corners.iter().map(|c| c.x).fold(f32::MIN, f32::max);
    let max_y = corners.iter().map(|c| c.y).fold(f32::MIN, f32::max);
    assert!((max_x - 2.0).abs() < 1e-5 && (max_y - 3.0).abs() < 1e-5);
}

#[test]
fn hidden_nodes_are_not_baked() {
    let mut g = two_cubes();
    g.nodes[1].visible = false;
    let s = g.bake();
    assert_eq!(s.meshes.len(), 1);
    assert_eq!(s.meshes[0].name, "left");
    g.nodes[0].visible = false;
    assert!(g.bake_geometry().flatten_geometry().is_ok());
    assert!(g.bake().triangles().is_err());
}

#[test]
fn project_and_camera_ray_are_inverse() {
    let cam = two_cubes().camera;
    let p = Vec3::new(0.7, -0.4, 0.3);
    let px = project(&cam, W, H, p).unwrap_or_default();
    let (ro, rd) = camera_ray(&cam, W, H, px.x, px.y);
    let back = ro + rd * (p - ro).length();
    assert!((back - p).length() < 1e-4);
    assert!(project(&cam, W, H, Vec3::new(0.0, 0.0, 7.0)).is_none());
}

#[test]
fn ray_pick_selects_the_clicked_node() {
    let mut g = two_cubes();
    assert_eq!(pick_at(&g, Vec3::new(-1.0, 0.0, 0.5)), Some(0));
    assert_eq!(pick_at(&g, Vec3::new(1.0, 0.0, 0.5)), Some(1));
    assert_eq!(pick_at(&g, Vec3::new(0.0, 1.5, 0.0)), None);
    // Hidden objects are not pickable.
    g.nodes[1].visible = false;
    assert_eq!(pick_at(&g, Vec3::new(1.0, 0.0, 0.5)), None);
    // After a move the pick follows the new position.
    g.nodes[1].visible = true;
    g.nodes[0].transform.position = Vec3::new(0.0, 1.5, 0.0);
    assert_eq!(pick_at(&g, Vec3::new(0.0, 1.5, 0.5)), Some(0));
    // The nearer of two overlapping objects wins.
    g.nodes[0].transform.position = Vec3::new(1.0, 0.0, 2.0);
    assert_eq!(pick_at(&g, Vec3::new(1.0, 0.0, 2.5)), Some(0));
}

#[test]
fn undo_redo_restores_nodes_and_materials() {
    let mut g = two_cubes();
    let original = g.edit_state();
    let mut h = History::default();
    h.record(g.edit_state(), 1);
    g.nodes[0].transform.position.x += 0.5;
    h.record(g.edit_state(), 2);
    g.materials[1].roughness = 0.8;
    assert_eq!(h.undo_len(), 2);
    assert!(h.undo(&mut g));
    assert_eq!(g.materials[1].roughness, 0.2);
    assert!((g.nodes[0].transform.position.x + 0.5).abs() < 1e-6);
    assert!(h.undo(&mut g));
    assert_eq!(g.edit_state(), original);
    assert!(!h.undo(&mut g));
    assert!(h.redo(&mut g));
    assert!(h.redo(&mut g));
    assert_eq!(g.materials[1].roughness, 0.8);
    assert!(!h.redo(&mut g));
}

#[test]
fn one_gesture_is_one_undo_step_and_new_edits_clear_redo() {
    let mut g = two_cubes();
    let mut h = History::default();
    for _ in 0..10 {
        h.record(g.edit_state(), 7);
        g.nodes[1].transform.rotation_deg.y += 5.0;
    }
    assert_eq!(h.undo_len(), 1);
    assert!(h.undo(&mut g));
    assert_eq!(g.nodes[1].transform.rotation_deg.y, 0.0);
    assert_eq!(h.redo_len(), 1);
    h.record(g.edit_state(), 8);
    g.nodes[1].visible = false;
    assert_eq!(h.redo_len(), 0);
    let mut small = History::new(3);
    for i in 0..10 {
        small.record(g.edit_state(), 100 + i);
    }
    assert_eq!(small.undo_len(), 3);
}
