use super::*;
use solis_core::glam::Vec2;
use solis_core::primitives::{oriented_box, BoxSpec};
use solis_core::scene::{Camera, Material, Scene};

fn editor() -> Editor {
    let cube = |name: &str, x: f32| {
        let spec = BoxSpec {
            center: Vec3::new(x, 0.0, 0.0),
            half: Vec3::splat(0.5),
            yaw_deg: 0.0,
            open_bottom: false,
        };
        oriented_box(name, &spec, 0)
    };
    Editor::new(Scene {
        meshes: vec![cube("left", -1.0), cube("right", 1.0)],
        materials: vec![Material::diffuse("m", Vec3::splat(0.5))],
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

#[test]
fn duplicate_adds_unique_copy_and_undoes() {
    let mut ed = editor();
    ed.selected = Some(1);
    let d = ed.duplicate_selected().unwrap();
    assert_eq!(ed.graph.nodes.len(), 3);
    assert_eq!(ed.selected, Some(d));
    assert_eq!(ed.graph.nodes[d].name, "right.001");
    assert_eq!(ed.graph.nodes[d].transform, ed.graph.nodes[1].transform);
    assert_eq!(ed.graph.nodes[d].mesh, ed.graph.nodes[1].mesh);
    assert_eq!(ed.graph.nodes[d].material, ed.graph.nodes[1].material);
    let d2 = ed.duplicate_selected().unwrap();
    assert_eq!(ed.graph.nodes[d2].name, "right.002");
    assert_eq!(ed.history.undo_len(), 2);
    assert!(ed.undo() && ed.undo());
    assert_eq!(ed.graph.nodes.len(), 2);
    assert_eq!(ed.selected, None);
}

#[test]
fn duplicate_without_selection_does_nothing() {
    let mut ed = editor();
    assert_eq!(ed.duplicate_selected(), None);
    assert_eq!(ed.history.undo_len(), 0);
}

#[test]
fn delete_removes_clears_selection_and_undoes() {
    let mut ed = editor();
    ed.selected = Some(0);
    assert!(ed.delete_selected());
    assert_eq!(ed.graph.nodes.len(), 1);
    assert_eq!(ed.graph.nodes[0].name, "right");
    assert_eq!(ed.selected, None);
    assert!(!ed.delete_selected());
    assert!(ed.undo());
    assert_eq!(ed.graph.nodes.len(), 2);
    assert_eq!(ed.graph.nodes[0].name, "left");
    assert!(ed.redo());
    assert_eq!(ed.graph.nodes.len(), 1);
}

#[test]
fn base_name_strips_blender_suffix() {
    assert_eq!(base_name("Cube.004"), "Cube");
    assert_eq!(base_name("Cube"), "Cube");
    assert_eq!(base_name("v1.5"), "v1.5");
    assert_eq!(base_name(".001"), ".001");
}

#[test]
fn snap_value_rounds_to_step() {
    assert!((snap_value(0.34, 0.1) - 0.3).abs() < 1e-6);
    assert!((snap_value(-0.26, 0.25) + 0.25).abs() < 1e-6);
    assert!((snap_value(22.0, 15.0) - 15.0).abs() < 1e-6);
    assert_eq!(snap_value(0.37, 0.0), 0.37);
}

fn drag(mode: Mode, axis: usize) -> Drag {
    Drag {
        mode,
        axis,
        start: Transform::default(),
        start_cursor: Vec2::ZERO,
    }
}

#[test]
fn snap_transform_move_and_scale() {
    let mut t = Transform::at(Vec3::new(0.0, 0.47, 0.0));
    t.scale.y = 1.234;
    let m = snap_transform(&drag(Mode::Move, 1), t);
    assert!((m.position.y - 0.5).abs() < 1e-6);
    let s = snap_transform(&drag(Mode::Scale, 1), t);
    assert!((s.scale.y - 1.2).abs() < 1e-6);
    t.scale.y = 0.01;
    assert!((snap_transform(&drag(Mode::Scale, 1), t).scale.y - 0.1).abs() < 1e-6);
}

#[test]
fn snap_transform_rotate_to_15_degrees() {
    for (raw, want) in [(22.0_f32, 15.0_f32), (-38.0, -45.0), (7.0, 0.0)] {
        let mut t = Transform::default();
        t.set_rotation(Quat::from_rotation_z(raw.to_radians()));
        let r = snap_transform(&drag(Mode::Rotate, 2), t);
        assert!(
            (r.rotation_deg.z - want).abs() < 1e-3,
            "{raw}: {:?}",
            r.rotation_deg
        );
    }
}

#[test]
fn join_separate_and_set_origin_roundtrip_with_undo() {
    let mut ed = editor();
    ed.select_node(0, false);
    ed.select_node(1, true);
    assert_eq!(ed.selected_nodes(), vec![0, 1]);

    // Join left + right into one node.
    let joined = ed.join_selected().unwrap();
    assert_eq!(ed.graph.nodes.len(), 1);
    assert_eq!(joined, 0);
    assert_eq!(ed.graph.meshes[ed.graph.nodes[0].mesh].indices.len(), 72);

    // Move origin to bottom center without shifting world-space bounds.
    let world_min_before = ed
        .graph
        .world_triangles(0)
        .iter()
        .flat_map(|t| t.v)
        .fold(Vec3::splat(f32::MAX), Vec3::min);
    let pos = ed.set_origin(0, OriginMode::BottomCenter).unwrap();
    assert!(
        (pos.y + 0.5).abs() < 1e-4,
        "bottom y should be -0.5, got {}",
        pos.y
    );
    let world_min_after = ed
        .graph
        .world_triangles(0)
        .iter()
        .flat_map(|t| t.v)
        .fold(Vec3::splat(f32::MAX), Vec3::min);
    assert!((world_min_before - world_min_after).length() < 1e-4);

    // Separate loose parts back into 2 independent nodes.
    let extra = ed.separate_loose_parts(0).unwrap();
    assert_eq!(extra.len(), 1);
    assert_eq!(ed.graph.nodes.len(), 2);

    // Undo separate -> back to 1 joined node; undo origin -> undo join -> back to original 2.
    assert!(ed.undo());
    assert_eq!(ed.graph.nodes.len(), 1);
    assert!(ed.undo());
    assert!(ed.undo());
    assert_eq!(ed.graph.nodes.len(), 2);
}
