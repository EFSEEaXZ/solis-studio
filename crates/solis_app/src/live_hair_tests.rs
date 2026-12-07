//! Live hair tools through the editor: grow on a primitive, editor undo of the groom,
//! styling with per-groom undo, shading and argument errors.

use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_core::scene::{Camera, MaterialKind, Scene};

use crate::editor::Editor;
use crate::live::editor_tool;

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

fn head() -> Editor {
    let mut ed = editor();
    let add = json!({"kind": "Sphere", "size": 0.2, "position": [0.0, 1.0, 0.0], "name": "Head"});
    assert!(call(&mut ed, "add_primitive", add).is_ok());
    ed
}

fn grow(ed: &mut Editor) -> Value {
    let args = json!({"node": "Head", "preset": "custom", "guides": 60, "children": 3,
        "length": 0.08, "segments": 6, "droop": 0.5});
    call(ed, "hair_generate", args).unwrap_or_else(|e| panic!("{e}"))
}

fn tip_heights(ed: &Editor, hair: usize) -> f32 {
    let sys = ed.hair_system(hair).map(|s| &s.groom);
    sys.map_or(0.0, |g| {
        g.guides
            .iter()
            .filter_map(|x| x.points.last())
            .map(|p| p.y)
            .sum()
    })
}

#[test]
fn generate_creates_hair_node_and_undo_removes_it() {
    let mut ed = head();
    let nodes = ed.graph.nodes.len();
    let v = grow(&mut ed);
    assert_eq!(v["guides"], 60);
    assert_eq!(v["strands"], 240);
    assert!(v["triangles"].as_u64().unwrap_or(0) > 1000);
    assert_eq!(ed.graph.nodes.len(), nodes + 1);
    let hair = nodes;
    let mat = ed.graph.nodes[hair].material as usize;
    assert_eq!(ed.graph.materials[mat].kind, MaterialKind::Hair);
    assert_eq!(ed.resolve_hair(0), Some(hair));
    // Roots stay off the face (auto scalp mask: hairline high at the front, +Z).
    let g = &ed
        .hair_system(hair)
        .map(|s| s.groom.clone())
        .unwrap_or_else(|| panic!("groom"));
    assert!(g
        .guides
        .iter()
        .all(|x| x.points[0].z <= 0.05 || x.points[0].y > 0.02));
    assert!(call(&mut ed, "undo", json!({})).is_ok());
    assert_eq!(ed.graph.nodes.len(), nodes);
    assert_eq!(ed.resolve_hair(0), None);
}

#[test]
fn regrow_reuses_the_hair_node() {
    let mut ed = head();
    grow(&mut ed);
    let n = ed.graph.nodes.len();
    let v = call(
        &mut ed,
        "hair_generate",
        json!({"node": "Head", "preset": "short_spiky", "guides": 40, "children": 0}),
    );
    assert!(v.is_ok_and(|v| v["preset"] == "short_spiky" && v["strands"] == 40));
    assert_eq!(ed.graph.nodes.len(), n);
}

#[test]
fn style_and_hair_undo() {
    let mut ed = head();
    grow(&mut ed);
    let hair = ed.resolve_hair(0).unwrap_or_else(|| panic!("hair"));
    let before = tip_heights(&ed, hair);
    let v = call(
        &mut ed,
        "hair_style",
        json!({"node": "Head", "brush": "comb", "radius": 0.3, "strength": 1.0,
            "points": [[0.0, 1.15, 0.0], [0.0, 1.0, 0.0], [0.0, 0.85, 0.0]]}),
    );
    assert!(v.is_ok_and(|v| v["guides_changed"].as_u64().unwrap_or(0) > 0));
    let combed = tip_heights(&ed, hair);
    assert!(
        combed < before,
        "comb down lowers the tips: {combed} vs {before}"
    );
    assert_eq!(ed.hair_undo_len(hair), 1);
    let v = call(&mut ed, "hair_undo", json!({"node": hair}));
    assert!(v.is_ok_and(|v| v["undone"] == true));
    assert!((tip_heights(&ed, hair) - before).abs() < 1e-5);
}

#[test]
fn shading_updates_the_material() {
    let mut ed = head();
    grow(&mut ed);
    let dark = call(
        &mut ed,
        "hair_shading",
        json!({"node": "Head", "melanin": 0.95}),
    );
    let light = call(
        &mut ed,
        "hair_shading",
        json!({"node": "Head", "melanin": 0.1, "redness": 0.2}),
    );
    let lum = |v: &Value| -> f64 {
        v["display_color"]
            .as_array()
            .map_or(0.0, |a| a.iter().filter_map(Value::as_f64).sum())
    };
    match (dark, light) {
        (Ok(d), Ok(l)) => assert!(lum(&l) > lum(&d)),
        other => panic!("{other:?}"),
    }
}

#[test]
fn hair_tool_errors() {
    let mut ed = head();
    let e = call(
        &mut ed,
        "hair_style",
        json!({"node": "Head", "points": [[0.0, 1.0, 0.0]]}),
    );
    assert!(e.is_err_and(|e| e.contains("no hair")));
    let e = call(
        &mut ed,
        "hair_generate",
        json!({"node": "Head", "preset": "afro"}),
    );
    assert!(e.is_err_and(|e| e.contains("unknown preset")));
    grow(&mut ed);
    let e = call(
        &mut ed,
        "hair_style",
        json!({"node": "Head", "brush": "curl", "points": [[0.0, 1.0, 0.0]]}),
    );
    assert!(e.is_err_and(|e| e.contains("unknown brush")));
    let e = call(&mut ed, "hair_style", json!({"node": "Head"}));
    assert!(e.is_err_and(|e| e.contains("points")));
}
