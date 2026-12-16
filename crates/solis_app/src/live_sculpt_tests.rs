//! Live sculpt tools through the editor: convert, strokes with symmetry and invert, per-stroke
//! undo / redo, remesh, errors, `.solis` v5 round trip of the volume and .glb export.

use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_core::scene::{Camera, Scene};
use solis_model::volume;

use crate::editor::Editor;
use crate::live::editor_tool;
use crate::orbit::Orbit;
use crate::project::{from_json, to_json, Environment, Project, Render};

fn editor() -> Editor {
    Editor::new(Scene {
        meshes: Vec::new(),
        materials: Vec::new(),
        camera: Camera {
            position: Vec3::new(0.0, 1.0, 1.0),
            target: Vec3::new(0.0, 1.0, 0.0),
            up: Vec3::Y,
            vfov_deg: 40.0,
        },
        environment: Vec3::splat(0.05),
        textures: Vec::new(),
    })
}

fn call(ed: &mut Editor, tool: &str, args: Value) -> Result<Value, String> {
    match editor_tool(ed, tool, &args, Vec3::ZERO) {
        Some(r) => r.map_err(|e| format!("{e:#}")),
        None => Err(format!("unknown tool {tool}")),
    }
}

fn ball_volume(ed: &Editor) -> f32 {
    let n = &ed.graph.nodes[0];
    volume(&ed.graph.meshes[n.mesh])
}

fn sculpted_ball() -> Editor {
    let mut ed = editor();
    let add = json!({"kind": "Sphere", "size": 0.2, "position": [0.0, 1.0, 0.0], "name": "Ball"});
    assert!(call(&mut ed, "add_primitive", add).is_ok());
    let r = call(
        &mut ed,
        "sculpt_convert",
        json!({"node": "Ball", "voxel_size": 0.004}),
    );
    assert!(r.is_ok_and(|v| v["triangles"].as_u64().unwrap_or(0) > 1000));
    ed
}

#[test]
fn sculpt_tools_stroke_undo_redo_and_remesh() {
    let mut ed = sculpted_ball();
    assert!(ed.is_sculptable(0));
    let v0 = ball_volume(&ed);
    let stroke = json!({"node": "Ball", "brush": "draw", "radius": 0.03, "strength": 0.9,
        "points": [[0.04, 1.0, 0.092], [0.05, 1.03, 0.085]], "symmetry": "x"});
    let r = call(&mut ed, "sculpt_stroke", stroke).unwrap();
    assert!(r["dabs"].as_u64().unwrap() >= 2, "{r}");
    assert_eq!(r["sculpt_undo_steps"], 1);
    assert!(ed.sculpt.active);
    let v1 = ball_volume(&ed);
    assert!(v1 > v0, "draw {v0} -> {v1}");
    let after_draw = ed.graph.meshes[ed.graph.nodes[0].mesh].clone();
    let carve = json!({"node": 0, "brush": "clay_strips", "invert": true, "radius": 0.03,
        "strength": 1.0, "points": [[0.0, 1.1, 0.0]]});
    call(&mut ed, "sculpt_stroke", carve).unwrap();
    let v2 = ball_volume(&ed);
    assert!(v2 < v1, "ctrl clay strips {v1} -> {v2}");
    assert_eq!(call(&mut ed, "undo", json!({})).unwrap()["undone"], true);
    let undone = &ed.graph.meshes[ed.graph.nodes[0].mesh];
    assert_eq!(undone.indices, after_draw.indices);
    assert_eq!(undone.positions, after_draw.positions);
    assert_eq!(call(&mut ed, "redo", json!({})).unwrap()["redone"], true);
    assert!((ball_volume(&ed) - v2).abs() < 1e-9);
    let r = call(
        &mut ed,
        "sculpt_remesh",
        json!({"node": "Ball", "voxel_size": 0.006}),
    )
    .unwrap();
    assert!((r["voxel_size"].as_f64().unwrap() - 0.006).abs() < 1e-6);
    assert!((ball_volume(&ed) / v2 - 1.0).abs() < 0.05);
}

#[test]
fn sculpt_tool_errors_are_reported() {
    let mut ed = sculpted_ball();
    let add = json!({"kind": "Box", "size": 0.1, "name": "Plain"});
    call(&mut ed, "add_primitive", add).unwrap();
    let p = json!([[0.0, 1.0, 0.1]]);
    let e = call(
        &mut ed,
        "sculpt_stroke",
        json!({"node": "Plain", "points": p}),
    )
    .unwrap_err();
    assert!(e.contains("sculpt_convert"), "{e}");
    let e = call(
        &mut ed,
        "sculpt_stroke",
        json!({"node": "Ball", "brush": "paint", "points": p}),
    );
    assert!(e.unwrap_err().contains("unknown brush"));
    let e = call(&mut ed, "sculpt_stroke", json!({"node": "Ball"})).unwrap_err();
    assert!(e.contains("points"), "{e}");
    assert!(call(&mut ed, "sculpt_remesh", json!({"node": "Ball"})).is_err());
}

#[test]
fn solis_v5_keeps_the_sculpt_volume_and_glb_exports() {
    let mut ed = sculpted_ball();
    let stroke =
        json!({"node": "Ball", "brush": "inflate", "radius": 0.04, "points": [[0.0, 1.0, 0.1]]});
    call(&mut ed, "sculpt_stroke", stroke).unwrap();
    let dir = std::env::temp_dir().join(format!("solis_sculpt_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("bust.solis");
    let p = Project {
        graph: ed.graph.clone(),
        mesh_csg: ed.mesh_csg(),
        mesh_sculpt: ed.sculpt_volumes(),
        orbit: Orbit::from_camera(&ed.graph.camera),
        env: Environment {
            hdri: None,
            strength: 1.0,
            rotation_deg: 0.0,
            color: [0.05; 3],
        },
        render: Render {
            exposure: 0.0,
            tonemap: "standard".to_owned(),
            denoise: false,
            denoise_iterations: 4,
        },
        extras: Default::default(),
    };
    let text = to_json(&p, &file).unwrap();
    assert!(
        text.contains(&format!("\"version\": {}", crate::project::VERSION))
            && text.contains("\"sculpt\"")
    );
    let back = from_json(&text, &file).unwrap();
    let slot = ed.graph.nodes[0].mesh;
    let (a, b) = (&p.mesh_sculpt[slot], &back.mesh_sculpt[slot]);
    assert_eq!(
        a.as_ref().map(|v| v.to_bytes()),
        b.as_ref().map(|v| v.to_bytes())
    );
    assert_eq!(back.graph.meshes[slot], ed.graph.meshes[slot]);
    assert_eq!(back.mesh_sculpt.iter().filter(|v| v.is_some()).count(), 1);
    let mut ed2 = Editor::from_graph(back.graph, back.mesh_csg);
    ed2.set_sculpt_volumes(back.mesh_sculpt);
    assert!(ed2.is_sculptable(0));
    let stroke = json!({"node": 0, "brush": "smooth", "radius": 0.04, "points": [[0.0, 1.0, 0.1]]});
    assert!(call(&mut ed2, "sculpt_stroke", stroke).is_ok());
    let glb = dir.join("bust.glb");
    assert!(ed2.export_glb(&glb, 1.5).unwrap() > 10_000);
    let _ = std::fs::remove_dir_all(&dir);
}
