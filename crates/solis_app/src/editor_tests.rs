use super::*;
use solis_core::glam::Vec3;
use solis_core::primitives::{oriented_box, BoxSpec};
use solis_core::scene::{Camera, Material};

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

fn view(ed: &Editor) -> View {
    View {
        cam: ed.graph.camera,
        width: 800.0,
        height: 600.0,
        ortho_half_h: 0.0,
    }
}

fn screen(ed: &Editor, p: Vec3) -> Vec2 {
    view(ed).project(p).unwrap_or_default()
}

#[test]
fn click_selects_and_empty_click_clears() {
    let mut ed = editor();
    let v = view(&ed);
    assert_eq!(ed.click(&v, screen(&ed, Vec3::new(1.0, 0.0, 0.5))), Some(1));
    assert_eq!(ed.click(&v, screen(&ed, Vec3::new(0.0, 2.0, 0.0))), None);
    assert_eq!(ed.selected, None);
}

#[test]
fn gizmo_drag_moves_object_and_is_one_undo_step() {
    let mut ed = editor();
    let v = view(&ed);
    ed.click(&v, screen(&ed, Vec3::new(-1.0, 0.0, 0.5)));
    let c = screen(&ed, Vec3::new(-1.0, 0.0, 0.0));
    let grab = c + Vec2::new(60.0, 0.0);
    assert!(ed.press(&v, grab));
    for k in 1..=10 {
        assert!(ed.drag_to(&v, grab + Vec2::new(k as f32 * 9.6, 0.0)));
    }
    assert!(ed.release());
    let moved = ed.graph.nodes[0].transform.position;
    let l = v.handle_len(Vec3::new(-1.0, 0.0, 0.0));
    assert!((moved - Vec3::new(-1.0 + l, 0.0, 0.0)).length() < 1e-3);
    assert_eq!(ed.history.undo_len(), 1);
    assert!(ed.undo());
    assert!((ed.graph.nodes[0].transform.position.x + 1.0).abs() < 1e-6);
    assert!(ed.redo());
    assert!((ed.graph.nodes[0].transform.position - moved).length() < 1e-6);
}

#[test]
fn cancelled_drag_restores_and_records_nothing() {
    let mut ed = editor();
    let v = view(&ed);
    ed.click(&v, screen(&ed, Vec3::new(1.0, 0.0, 0.5)));
    ed.mode = Mode::Scale;
    let c = screen(&ed, Vec3::new(1.0, 0.0, 0.0));
    assert!(ed.press(&v, c + Vec2::new(50.0, 0.0)));
    ed.drag_to(&v, c + Vec2::new(150.0, 0.0));
    assert!(ed.graph.nodes[1].transform.scale.x > 1.5);
    assert!(ed.cancel_drag());
    assert_eq!(ed.graph.nodes[1].transform.scale, Vec3::ONE);
    assert_eq!(ed.history.undo_len(), 0);
}

#[test]
fn inspector_edits_coalesce_per_gesture() {
    let mut ed = editor();
    for _ in 0..5 {
        let before = ed.graph.edit_state();
        ed.graph.materials[0].roughness -= 0.1;
        ed.commit(before);
    }
    ed.end_gesture();
    let before = ed.graph.edit_state();
    ed.graph.nodes[1].visible = false;
    ed.commit(before);
    assert_eq!(ed.history.undo_len(), 2);
    assert!(ed.undo());
    assert!(ed.graph.nodes[1].visible);
    assert!(ed.undo());
    assert_eq!(ed.graph.materials[0].roughness, 1.0);
}

#[test]
fn add_primitive_and_boolean_are_undoable() {
    use crate::editor::model::BoolOp;
    use solis_model::{is_watertight, volume, Blend, Primitive};
    let mut ed = editor();
    let at = Vec3::new(0.0, 1.0, 0.0);
    let a = ed
        .add_primitive("Box", Primitive::Box { size: [0.2; 3] }, at)
        .unwrap();
    let b = ed
        .add_primitive(
            "Sphere",
            Primitive::Sphere { radius: 0.08 },
            at + Vec3::splat(0.1),
        )
        .unwrap();
    assert_eq!(ed.graph.nodes.len(), 4);
    assert_eq!(ed.graph.nodes[a].name, "Box.001");
    assert_eq!(ed.graph.materials.len(), 3);
    let names: Vec<&str> = ed.graph.materials.iter().map(|m| m.name.as_str()).collect();
    assert!(
        names[1] != names[2],
        "material names must be unique: {names:?}"
    );
    let mesh_a = ed.graph.nodes[a].mesh;
    let v0 = volume(&ed.graph.meshes[mesh_a]);
    let blend = Blend::Sharp;
    ed.boolean(a, b, BoolOp::Subtract, blend).unwrap();
    let m = &ed.graph.meshes[ed.graph.nodes[a].mesh];
    assert!(is_watertight(&m.indices));
    // The sphere centre sits on a box corner: one eighth of the sphere is removed.
    let removed = v0 - volume(m);
    let eighth = std::f32::consts::PI * 4.0 / 3.0 * 0.08f32.powi(3) / 8.0;
    assert!(
        (removed - eighth).abs() < 0.15 * eighth,
        "{removed} vs {eighth}"
    );
    assert!(!ed.graph.nodes[b].visible);
    assert!(ed.undo());
    assert!(ed.graph.nodes[b].visible);
    assert_eq!(ed.graph.nodes[a].mesh, mesh_a);
    assert!(ed.undo() && ed.undo());
    assert_eq!(ed.graph.nodes.len(), 2);
    assert_eq!(ed.graph.materials.len(), 1);
    // Imported meshes have no CSG.
    assert!(ed.boolean(0, 1, BoolOp::Union, Blend::Sharp).is_err());
}

#[test]
fn scene_csg_moves_into_node_space_for_booleans() {
    use crate::editor::model::BoolOp;
    use solis_model::{is_watertight, parts_to_scene, volume, Blend, Csg, Part, Primitive, Xform};
    let part = |name: &str, shape, at: [f32; 3]| Part {
        name: name.to_owned(),
        csg: Csg::prim(shape, Xform::at(at)),
        cell: 0.01,
        material: Material::diffuse(name, Vec3::ONE),
    };
    let parts = vec![
        part(
            "slab",
            Primitive::Box {
                size: [0.4, 0.2, 0.4],
            },
            [1.0, 0.5, 0.0],
        ),
        part(
            "drill",
            Primitive::Cylinder {
                radius: 0.05,
                height: 0.6,
                bevel: 0.0,
            },
            [1.0, 0.5, 0.0],
        ),
    ];
    let cam = editor().graph.camera;
    let scene = parts_to_scene(&parts, cam).unwrap();
    let csg: Vec<Option<Csg>> = parts.into_iter().map(|p| Some(p.csg)).collect();
    let mut ed = Editor::with_csg(scene, &csg);
    ed.boolean(0, 1, BoolOp::Subtract, Blend::Sharp).unwrap();
    let m = &ed.graph.meshes[ed.graph.nodes[0].mesh];
    assert!(is_watertight(&m.indices));
    // A through hole: 0.4 x 0.2 x 0.4 minus a 0.05 radius, 0.2 tall cylinder.
    let expected = 0.032 - std::f32::consts::PI * 0.0025 * 0.2;
    assert!(
        (volume(m) - expected).abs() < 0.03 * expected,
        "{}",
        volume(m)
    );
}
