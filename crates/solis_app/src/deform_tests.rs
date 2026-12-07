use serde_json::json;
use solis_core::glam::Vec3;
use solis_core::graph::SceneGraph;
use solis_core::physics_props::{BodyKind, PinPreset};

use super::pinned_vertices;
use crate::demo_cloth;
use crate::editor::Editor;
use crate::live::editor_tool;
use crate::physics_sim::PhysicsSim;

fn demo_graph() -> SceneGraph {
    let mut g = SceneGraph::from_scene(demo_cloth::scene());
    demo_cloth::apply_physics(&mut g);
    g
}

fn node(g: &SceneGraph, name: &str) -> usize {
    g.nodes.iter().position(|n| n.name == name).unwrap()
}

fn world_positions(g: &SceneGraph, name: &str) -> Vec<Vec3> {
    g.world_mesh(node(g, name)).unwrap().positions
}

#[test]
fn demo_cloth_drapes_without_penetration_and_ball_keeps_volume() {
    let mut g = demo_graph();
    let ball0 = g.world_mesh(node(&g, "RubberBall")).unwrap();
    let v0 =
        solis_phys::TriMesh::new(ball0.positions.clone(), ball0.indices.clone()).signed_volume();
    let mut sim = PhysicsSim::default();
    sim.step(&mut g, 180);
    assert_eq!(sim.stats.particles, 72 * 72 + 642);
    let sphere = g.world_mesh(node(&g, "Sphere")).unwrap();
    let (lo, hi) = sphere
        .positions
        .iter()
        .fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
    let (c, r) = ((lo + hi) * 0.5, ((hi - lo) * 0.5).max_element());
    let cloth = world_positions(&g, "Cloth");
    assert!(cloth
        .iter()
        .all(|p| p.is_finite() && p.y > 0.0 && p.y < 0.8));
    let min_d = cloth.iter().map(|p| p.distance(c)).fold(f32::MAX, f32::min);
    assert!(min_d > r, "cloth inside the sphere: {min_d} < {r}");
    let ball = g.world_mesh(node(&g, "RubberBall")).unwrap();
    let v = solis_phys::TriMesh::new(ball.positions, ball.indices).signed_volume();
    assert!((v / v0 - 1.0).abs() < 0.08, "ball volume ratio {}", v / v0);
    let n = ball0.normals.as_ref().map_or(0, Vec::len);
    assert_eq!(
        g.world_mesh(node(&g, "Cloth"))
            .unwrap()
            .normals
            .map(|x| x.len()),
        Some(72 * 72)
    );
    assert_eq!(n, ball0.positions.len());
}

#[test]
fn reset_restores_cloth_and_replay_appends_no_meshes() {
    let mut ed = Editor::new(demo_cloth::scene());
    demo_cloth::apply_physics(&mut ed.graph);
    let before = ed.graph.nodes.clone();
    let cloth0 = world_positions(&ed.graph, "Cloth");
    ed.phys_step(30);
    let meshes = ed.graph.meshes.len();
    assert_ne!(
        world_positions(&ed.graph, "Cloth"),
        cloth0,
        "cloth must fall"
    );
    assert!(ed.phys_reset());
    assert_eq!(ed.graph.nodes, before);
    assert_eq!(world_positions(&ed.graph, "Cloth"), cloth0);
    ed.phys_step(5);
    assert!(ed.phys_reset());
    assert_eq!(
        ed.graph.meshes.len(),
        meshes,
        "replay reuses the deforming copies"
    );
}

#[test]
fn gpu_layout_matches_flattened_triangles() {
    let mut g = demo_graph();
    let mut sim = PhysicsSim::default();
    sim.step(&mut g, 20);
    let (maps, count) = sim.deform.gpu_layout(&g);
    let verts = sim.deform.vertices(&g);
    assert_eq!(verts.len(), count);
    let tris = 2 * 71 * 71 + 1280;
    assert_eq!(maps.len(), tris);
    let (flat, _) = g.bake_geometry().flatten_geometry().unwrap();
    for m in maps.iter().step_by(97) {
        let t = flat[m[0] as usize];
        for (k, &vi) in m[1..].iter().enumerate() {
            let v = verts[vi as usize];
            assert_eq!(t.v[k], Vec3::new(v[0], v[1], v[2]));
        }
    }
}

#[test]
fn pin_presets_pick_grid_corners_and_edges() {
    let m = demo_cloth::cloth_mesh("c", 5, 1.0, Vec3::ZERO, 0);
    let count = |p| {
        pinned_vertices(&m.positions, p)
            .iter()
            .filter(|&&b| b)
            .count()
    };
    assert_eq!(count(PinPreset::None), 0);
    assert_eq!(count(PinPreset::Corners), 4);
    assert_eq!(count(PinPreset::TopCorners), 2);
    assert_eq!(count(PinPreset::TopEdge), 5);
}

#[test]
fn mcp_add_cloth_creates_a_pinned_grid_that_hangs() {
    let mut ed = Editor::new(demo_cloth::scene());
    let undo = ed.history.undo_len();
    let r = editor_tool(
        &mut ed,
        "add_cloth",
        &json!({"size": 0.6, "res": 16, "position": [0.0, 1.5, 0.0], "pinned": "top_edge", "stiffness": 0.5}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(r["created"], true);
    assert_eq!(r["pin"], "top_edge");
    assert_eq!(r["vertices"], 256);
    assert_eq!(ed.history.undo_len(), undo + 1, "one undo step");
    let name = r["node"].as_str().unwrap().to_owned();
    let i = node(&ed.graph, &name);
    assert_eq!(ed.graph.nodes[i].physics.body, BodyKind::Cloth);
    let st = editor_tool(&mut ed, "step_physics", &json!({"n": 120}), Vec3::ZERO)
        .unwrap()
        .unwrap();
    assert!(st["particles"].as_u64().unwrap() >= 256);
    let p = world_positions(&ed.graph, &name);
    let top = p.iter().map(|q| q.y).fold(f32::MIN, f32::max);
    let low = p.iter().map(|q| q.y).fold(f32::MAX, f32::min);
    assert!((top - 1.5).abs() < 1e-4, "pinned edge stays: {top}");
    assert!(low < 1.1, "free edge hangs down: {low}");
    let err = editor_tool(&mut ed, "add_cloth", &json!({}), Vec3::ZERO).unwrap();
    assert!(err.is_err(), "adding while simulating needs a reset");
    let rs = editor_tool(&mut ed, "reset_physics", &json!({}), Vec3::ZERO)
        .unwrap()
        .unwrap();
    assert_eq!(rs["reset"], true);
    let soft = editor_tool(
        &mut ed,
        "add_soft_body",
        &json!({"radius": 0.1, "position": [0.5, 1.0, 0.0]}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(soft["type"], "soft");
}
