use serde_json::json;
use solis_core::glam::Vec3;
use solis_core::graph::{Node, SceneGraph};
use solis_phys::ConvexHull;

use super::*;
use crate::demo_fracture;
use crate::editor::Editor;
use crate::live::editor_tool;

fn demo_graph() -> SceneGraph {
    let mut g = SceneGraph::from_scene(demo_fracture::scene());
    demo_fracture::apply_physics(&mut g);
    g
}

fn demo_editor() -> Editor {
    let mut ed = Editor::new(demo_fracture::scene());
    demo_fracture::apply_physics(&mut ed.graph);
    ed
}

fn find(g: &SceneGraph, name: &str) -> usize {
    g.nodes.iter().position(|n| n.name == name).unwrap()
}

fn shards(nodes: &[Node]) -> usize {
    nodes
        .iter()
        .filter(|n| n.name.contains(".shard.") && !n.name.ends_with(".cut"))
        .count()
}

#[test]
fn demo_jar_shatters_on_the_plinth_and_settles_sensibly() {
    let mut g = demo_graph();
    let mut sim = PhysicsSim::default();
    sim.step(&mut g, 40);
    assert_eq!(sim.stats.fractures, 0, "still falling after 0.33 s");
    sim.step(&mut g, 260);
    assert_eq!(sim.stats.fractures, 1, "jar must break on impact");
    let n = shards(&g.nodes);
    assert!((20..=24).contains(&n), "{n} shards");
    let vase = find(&g, "Vase");
    assert!(!g.nodes[vase].visible, "intact jar hidden after the break");
    for node in g.nodes.iter().filter(|n| n.name.contains(".shard.")) {
        let p = node.transform.position;
        assert!(p.is_finite(), "{} not finite", node.name);
        assert!(p.y > -0.02, "{} fell through the floor: {p}", node.name);
        assert!(p.y < 1.0, "{} flying away: {p}", node.name);
        assert!(
            p.x.abs() < 3.0 && p.z.abs() < 3.0,
            "{} exploded: {p}",
            node.name
        );
    }
}

#[test]
fn reset_restores_exact_transforms_and_removes_shards() {
    let mut ed = demo_editor();
    let initial = ed.graph.nodes.clone();
    let undo0 = ed.history.undo_len();
    ed.phys_play(true);
    ed.phys_step(150);
    ed.phys_step(150);
    assert!(shards(&ed.graph.nodes) > 0);
    assert_eq!(
        ed.history.undo_len(),
        undo0 + 1,
        "one undo step for the whole run"
    );
    assert!(ed.phys_reset());
    assert_eq!(ed.graph.nodes, initial, "bit-identical pre-play nodes");
    assert_eq!(shards(&ed.graph.nodes), 0);
    assert!(!ed.phys.is_active());
    // A second run after reset reuses the cached shard meshes.
    let meshes = ed.graph.meshes.len();
    ed.phys_step(300);
    assert_eq!(ed.graph.meshes.len(), meshes);
    assert!(ed.phys_reset());
    assert_eq!(ed.graph.nodes, initial);
}

#[test]
fn demo_is_deterministic() {
    let run = || {
        let mut g = demo_graph();
        let mut sim = PhysicsSim::default();
        sim.step(&mut g, 260);
        g.nodes
            .iter()
            .map(|n| (n.name.clone(), n.transform))
            .collect::<Vec<_>>()
    };
    let (a, b) = (run(), run());
    assert!(a.len() > 20);
    assert_eq!(a, b);
    for ((_, ta), (_, tb)) in a.iter().zip(&b) {
        assert_eq!(
            ta.position.to_array().map(f32::to_bits),
            tb.position.to_array().map(f32::to_bits)
        );
    }
}

#[test]
fn fracture_node_conserves_volume_and_is_undoable() {
    let mut ed = demo_editor();
    let vase = find(&ed.graph, "Vase");
    let reference = crate::physics_build::scaled_mesh(&ed.graph, vase)
        .and_then(|m| ConvexHull::from_points(&m.positions))
        .map(|h| h.volume())
        .unwrap();
    let before = ed.graph.nodes.clone();
    let out = ed.fracture_node(vase, 12, 3).unwrap();
    assert_eq!(out.len(), 12);
    let mut total = 0.0;
    for &i in &out {
        let m = &ed.graph.meshes[ed.graph.nodes[i].mesh];
        let cut = &ed.graph.meshes[ed.graph.nodes[i + 1].mesh];
        assert_eq!(
            ed.graph.nodes[i + 1].physics.follow.as_deref(),
            Some(ed.graph.nodes[i].name.as_str())
        );
        let mut idx = m.indices.clone();
        let mut pos = m.positions.clone();
        let base = pos.len() as u32;
        pos.extend_from_slice(&cut.positions);
        idx.extend(cut.indices.iter().map(|k| k + base));
        total += solis_phys::TriMesh::new(pos, idx).signed_volume();
    }
    let rel = (total - reference).abs() / reference;
    assert!(rel < 1e-3, "volume {total} vs {reference}");
    assert!(ed.graph.nodes.iter().all(|n| n.name != "Vase"));
    assert!(ed.undo());
    assert_eq!(ed.graph.nodes, before);
    assert!(ed.redo());
    assert_eq!(shards(&ed.graph.nodes), 12);
}

#[test]
fn refit_bvh_hits_match_full_rebuild_after_simulation() {
    let mut g = demo_graph();
    let tris0 = g.bake_geometry().flatten_geometry().unwrap().0;
    let mut bvh = solis_core::bvh::Bvh::build(&tris0);
    let mut sim = PhysicsSim::default();
    sim.step(&mut g, 30);
    let tris = g.bake_geometry().flatten_geometry().unwrap().0;
    assert!(bvh.refit(&tris));
    let full = solis_core::bvh::Bvh::build(&tris);
    let cam = g.camera.position;
    for i in 0..400 {
        let a = i as f32 * 0.0157;
        let target = Vec3::new(0.4 * a.cos(), 0.2 + (i % 40) as f32 * 0.04, 0.4 * a.sin());
        let rd = (target - cam).normalize();
        let x = bvh.intersect(&tris, cam, rd, f32::INFINITY).map(|h| h.1);
        let y = full.intersect(&tris, cam, rd, f32::INFINITY).map(|h| h.1);
        assert_eq!(x, y);
    }
}

#[test]
fn live_physics_tools() {
    let mut ed = demo_editor();
    let mut call = |t: &str, a: serde_json::Value| editor_tool(&mut ed, t, &a, Vec3::ZERO).unwrap();
    let r = call(
        "add_physics_body",
        json!({"node": "Plinth", "type": "static", "collider": "box", "friction": 0.9}),
    )
    .unwrap();
    assert_eq!(r["collider"], "box");
    assert!(call(
        "add_physics_body",
        json!({"node": "Plinth", "type": "wobbly"})
    )
    .is_err());
    let r = call("step_physics", json!({"n": 30})).unwrap();
    assert_eq!(r["state"], "paused");
    assert_eq!(r["steps"], 30);
    let r = call("play_physics", json!({"play": true})).unwrap();
    assert_eq!(r["state"], "playing");
    let r = call("play_physics", json!({"play": false})).unwrap();
    assert_eq!(r["state"], "paused");
    assert!(
        call("fracture_node", json!({"node": "Vase"})).is_err(),
        "busy while simulating"
    );
    let r = call("reset_physics", json!({})).unwrap();
    assert_eq!(r["reset"], true);
    assert_eq!(r["status"]["state"], "stopped");
    let r = call(
        "fracture_node",
        json!({"node": "Vase", "count": 8, "seed": 5}),
    )
    .unwrap();
    assert_eq!(r["shards"], 8);
    assert_eq!(call("undo", json!({})).unwrap()["undone"], true);
    drop(call);
    assert!(ed.graph.nodes.iter().any(|n| n.name == "Vase"));
    for t in crate::live_physics::PHYSICS_TOOLS {
        assert!(crate::mcp_live::is_live_tool(t));
        assert!(crate::mcp_live::live_tools().iter().any(|s| s["name"] == t));
    }
}
