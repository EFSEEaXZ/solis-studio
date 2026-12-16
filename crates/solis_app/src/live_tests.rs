use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::time::Duration;

use serde_json::json;
use solis_core::glam::{Vec2, Vec3};
use solis_core::primitives::{oriented_box, BoxSpec};
use solis_core::scene::{Camera, Material, Scene};

use super::*;
use crate::gizmo::View;
use crate::mcp::Server;
use crate::mcp_live::LiveClient;

fn editor() -> Editor {
    let spec = BoxSpec {
        center: Vec3::new(-1.0, 0.0, 0.0),
        half: Vec3::splat(0.5),
        yaw_deg: 0.0,
        open_bottom: false,
    };
    Editor::new(Scene {
        meshes: vec![oriented_box("crate", &spec, 0)],
        materials: vec![Material::diffuse("m", Vec3::splat(0.5))],
        camera: Camera {
            position: Vec3::new(0.0, 0.5, 6.0),
            target: Vec3::new(0.0, 0.5, 0.0),
            up: Vec3::Y,
            vfov_deg: 40.0,
        },
        environment: Vec3::ZERO,
        textures: Vec::new(),
    })
}

/// Plays the window: answers editor tools until `done`.
fn window_loop(rx: &Receiver<Request>, ed: &mut Editor, done: &AtomicBool) {
    while !done.load(Ordering::SeqCst) {
        if let Ok(req) = rx.recv_timeout(Duration::from_millis(5)) {
            let r = editor_tool(ed, &req.tool, &req.args, Vec3::ZERO)
                .unwrap_or_else(|| Err(anyhow!("viewer tool '{}' in a test", req.tool)));
            req.answer(r);
        }
    }
}

#[test]
fn tcp_bridge_builds_and_edits_an_object() {
    let (rx, port) = spawn_listener(0).unwrap();
    let mut ed = editor();
    let done = AtomicBool::new(false);
    let glb = std::env::temp_dir().join(format!("solis_live_{}.glb", std::process::id()));
    let glb_str = glb.display().to_string();
    std::thread::scope(|s| {
        let client = s.spawn(|| {
            let mut c = LiveClient::new(port);
            let mut call = |t: &str, a: Value| c.call(t, &a);
            let scene = call("get_scene", json!({})).unwrap();
            assert_eq!(scene["nodes"].as_array().map(Vec::len), Some(1));
            let body = call(
                "add_primitive",
                json!({"kind": "RoundedBox", "size": 0.2,
                "position": [0.0, 1.0, 0.0], "name": "body",
                "material": {"base_color": [0.8, 0.1, 0.1], "metallic": 1.0, "roughness": 0.2}}),
            )
            .unwrap();
            assert_eq!(body["name"], "body");
            assert_eq!(body["material"]["metallic"], 1.0);
            call(
                "add_primitive",
                json!({"kind": "Drill", "name": "drill", "position": [0.0, 1.0, 0.0],
                "shape": {"type": "cylinder", "radius": 0.04, "height": 0.4}}),
            )
            .unwrap();
            let cut = call(
                "csg_op",
                json!({"target": "body", "tool": "drill", "op": "subtract",
                "blend": {"kind": "chamfer", "radius": 0.005}}),
            )
            .unwrap();
            assert!(cut["triangles"].as_u64().unwrap_or(0) > 1000);
            let moved = call(
                "set_transform",
                json!({"node": "body", "position": [0.5, 1.0, 0.0],
                "rotation_deg": [0.0, 45.0, 0.0]}),
            )
            .unwrap();
            assert_eq!(moved["position"], json!([0.5, 1.0, 0.0]));
            let glass = call(
                "set_material",
                json!({"node": "body", "kind": "glass", "ior": 1.5, "roughness": 2.0}),
            )
            .unwrap();
            assert_eq!(glass["material"]["kind"], "glass");
            assert_eq!(glass["material"]["roughness"], 1.0, "clamped to [0, 1]");
            let scene = call("get_scene", json!({})).unwrap();
            let drill = &scene["nodes"][2];
            assert_eq!(
                (drill["name"].as_str(), drill["visible"].as_bool()),
                (Some("drill"), Some(false))
            );
            let out = call("export_glb", json!({"path": glb_str})).unwrap();
            assert!(out["bytes"].as_u64().unwrap_or(0) > 10_000);
            let err = call(
                "csg_op",
                json!({"target": "nope", "tool": "body", "op": "union"}),
            );
            assert!(err.is_err_and(|e| e.to_string().contains("no node named 'nope'")));
            assert_eq!(call("undo", json!({})).unwrap()["undone"], true);
            assert_eq!(call("undo", json!({})).unwrap()["undone"], true);
            assert_eq!(call("redo", json!({})).unwrap()["redone"], true);
            let sel = call("select", json!({"node": "body"})).unwrap();
            assert_eq!(sel["index"], 1);
        });
        let watcher = s.spawn(|| {
            let r = client.join();
            done.store(true, Ordering::SeqCst);
            r
        });
        window_loop(&rx, &mut ed, &done);
        assert!(
            watcher.join().is_ok_and(|r| r.is_ok()),
            "client thread failed"
        );
    });
    let back = solis_core::gltf_load::load_gltf(&glb).unwrap();
    let _ = std::fs::remove_file(&glb);
    assert_eq!(back.meshes.len(), 2, "crate + body (drill hidden)");
    // Undo x2 reverted the material and the transform, redo re-applied the transform;
    // the boolean stays and the body is selected.
    let body = &ed.graph.nodes[1];
    assert!((body.transform.position - Vec3::new(0.5, 1.0, 0.0)).length() < 1e-6);
    assert_ne!(
        ed.graph.materials[body.material as usize].kind.name(),
        "glass"
    );
    assert_eq!(ed.selected, Some(1));
}

#[test]
fn get_scene_reports_gizmo_moves_made_by_the_user() {
    let mut ed = editor();
    let view = View {
        cam: ed.graph.camera,
        width: 800.0,
        height: 600.0,
        ortho_half_h: 0.0,
    };
    let c = view.project(Vec3::new(-1.0, 0.0, 0.0)).unwrap_or_default();
    ed.click(&view, c);
    assert!(ed.press(&view, c + Vec2::new(50.0, 0.0)));
    ed.drag_to(&view, c + Vec2::new(50.0 + crate::gizmo::HANDLE_PX, 0.0));
    assert!(ed.release());
    let x = editor_tool(&mut ed, "get_scene", &json!({}), Vec3::ZERO)
        .and_then(Result::ok)
        .and_then(|s| s["nodes"][0]["position"][0].as_f64())
        .unwrap_or(0.0);
    let expected = -1.0 + view.handle_len(Vec3::new(-1.0, 0.0, 0.0));
    assert!((x as f32 - expected).abs() < 1e-3, "{x} vs {expected}");
}

#[test]
fn stdio_mcp_server_forwards_live_tools() {
    let (rx, port) = spawn_listener(0).unwrap();
    let mut ed = editor();
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        let client = s.spawn(|| {
            let mut server = Server::with_live(Some(port));
            let list = server
                .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
                .unwrap_or_default();
            for t in ["add_primitive", "csg_op", "render_preview", "get_scene", "render"] {
                assert!(list.contains(&format!("\"{t}\"")), "missing {t}");
            }
            let call = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"add_primitive","arguments":{"kind":"Torus","size":0.3}}}"#;
            let reply: Value = serde_json::from_str(&server.handle_line(call).unwrap_or_default()).unwrap();
            assert_eq!(reply["result"]["isError"], false);
            assert_eq!(reply["result"]["structuredContent"]["name"], "Torus.001");
            let bad = r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"set_transform","arguments":{"node":99}}}"#;
            let reply: Value = serde_json::from_str(&server.handle_line(bad).unwrap_or_default()).unwrap();
            assert_eq!(reply["result"]["isError"], true);
        });
        let watcher = s.spawn(|| {
            let r = client.join();
            done.store(true, Ordering::SeqCst);
            r
        });
        window_loop(&rx, &mut ed, &done);
        assert!(
            watcher.join().is_ok_and(|r| r.is_ok()),
            "client thread failed"
        );
    });
    assert_eq!(ed.graph.nodes.len(), 2);
    // Without --live the same call is a tool error, not a crash.
    let mut plain = Server::default();
    let call = r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"get_scene","arguments":{}}}"#;
    assert!(plain
        .handle_line(call)
        .unwrap_or_default()
        .contains("\"isError\":true"));
}

#[test]
fn new_live_tools_duplicate_delete_presets_and_remap() {
    let mut ed = editor();
    let dup = editor_tool(
        &mut ed,
        "duplicate_node",
        &json!({"node": "crate", "position": [2.0, 0.0, 0.0], "name": "crate_copy"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(dup["name"], "crate_copy");
    assert_eq!(ed.graph.nodes.len(), 2);

    // Attach a Smart Material stack to node 1, then delete node 0 and verify remap to index 0.
    ed.apply_smart_material(1, solis_gamedev::SmartPreset::WornSteel, 1.0, 1.0, 1.0)
        .unwrap();
    let del = editor_tool(
        &mut ed,
        "delete_node",
        &json!({"node": "crate"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(del["deleted"], true);
    assert_eq!(ed.graph.nodes.len(), 1);
    assert!(ed.smart_tex.stacks.contains_key(&0));
    assert!(!ed.smart_tex.stacks.contains_key(&1));

    let mat = editor_tool(
        &mut ed,
        "apply_material_preset",
        &json!({"node": 0, "preset": "Chrome"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(mat["material"]["metallic"], 1.0);

    let bg_before = ed.graph.environment;
    let lp = editor_tool(
        &mut ed,
        "apply_light_preset",
        &json!({"preset": "Product Bright"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(lp["lights"], 4);
    assert_ne!(ed.graph.environment, bg_before);
    assert!(ed.undo());
    assert_eq!(ed.graph.environment, bg_before);

    let pw = editor_tool(
        &mut ed,
        "set_physics_world",
        &json!({"gravity": [0.0, -1.62, 0.0], "substeps": 4, "wind_strength": 3.0}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(pw["substeps"], 4);
    assert!((ed.phys.gravity.y + 1.62).abs() < 1e-4);
}

#[test]
fn poly_edit_live_tools_roundtrip_with_undo() {
    let mut ed = editor();
    let added = editor_tool(
        &mut ed,
        "add_poly_mesh",
        &json!({"kind": "cube", "size": 0.4, "name": "box_poly"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    let idx = added["index"].as_u64().unwrap() as usize;
    assert_eq!(added["faces"], 6);

    let ext = editor_tool(
        &mut ed,
        "poly_extrude",
        &json!({"node": idx, "faces": [0], "distance": 0.2}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(ext["faces"], 10);

    let ins = editor_tool(
        &mut ed,
        "poly_inset",
        &json!({"node": idx, "faces": [0], "amount": 0.25, "depth": 0.05}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(ins["faces"], 14);

    let cut = editor_tool(
        &mut ed,
        "poly_loop_cut",
        &json!({"node": idx, "axis": "y", "cuts": 1}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(cut["faces"].as_u64().unwrap() > 14);

    let bev = editor_tool(
        &mut ed,
        "poly_bevel",
        &json!({"node": idx, "edges": [[0, 1]], "width": 0.02, "segments": 1}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    let faces_after_bevel = bev["faces"].as_u64().unwrap();
    assert!(faces_after_bevel >= cut["faces"].as_u64().unwrap());

    let sub = editor_tool(
        &mut ed,
        "poly_subdivide",
        &json!({"node": idx, "levels": 1}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(sub["faces"].as_u64().unwrap() > faces_after_bevel);

    // Undo back to pre-subdivide mesh slot and verify mesh restores cleanly.
    let slot_sub = ed.graph.nodes[idx].mesh;
    assert!(ed.undo());
    assert_ne!(ed.graph.nodes[idx].mesh, slot_sub);
    assert!(ed.redo());
    assert_eq!(ed.graph.nodes[idx].mesh, slot_sub);
}

#[test]
fn modeling_2_0_quad_modifiers_knife_seams_uv_roundtrip() {
    let mut ed = editor();

    // 1. Direct quad Lathe, Extrude and 3D Curve Sweep.
    let vase = editor_tool(
        &mut ed,
        "add_quad_profile",
        &json!({"mode": "lathe", "preset": "Vase", "size": 0.35, "segments": 20, "smooth_subdiv": 1, "name": "q_vase"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(vase["faces"].as_u64().unwrap() > 100);

    let gear = editor_tool(
        &mut ed,
        "add_quad_profile",
        &json!({"mode": "extrude", "preset": "Gear", "size": 0.3, "depth": 0.08, "bevel": 0.01, "name": "q_gear"}),
        Vec3::new(0.4, 0.0, 0.0),
    )
    .unwrap()
    .unwrap();
    assert!(gear["faces"].as_u64().unwrap() > 80);

    let tube = editor_tool(
        &mut ed,
        "add_curve_sweep",
        &json!({"preset": "ArchTube", "size": 0.35, "radial_segs": 12, "curve_steps": 4, "name": "q_arch"}),
        Vec3::new(-0.4, 0.0, 0.0),
    )
    .unwrap()
    .unwrap();
    assert!(tube["faces"].as_u64().unwrap() > 100);

    // 2. Non-destructive PolyModifier stack (Mirror + Subsurf -> Apply + Undo/Redo).
    let cube = editor_tool(
        &mut ed,
        "add_poly_mesh",
        &json!({"kind": "PolyCube", "size": 0.24, "name": "sym_cage"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    let idx = cube["index"].as_u64().unwrap() as usize;
    // Offset base cage slightly in +X so Mirror creates a distinct twin half.
    editor_tool(
        &mut ed,
        "poly_transform_verts",
        &json!({"node": idx, "vertices": [0,1,2,3,4,5,6,7], "delta": [0.12, 0.0, 0.0]}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    let mirrored = editor_tool(
        &mut ed,
        "poly_modifier",
        &json!({"node": idx, "action": "add", "modifier": {"kind": "mirror", "axis": 0, "merge_dist": 0.005, "clip": true}}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    // Base control cage still has 6 faces, while evaluated render mesh doubled!
    assert_eq!(mirrored["faces"], 6);
    assert_eq!(mirrored["modifiers"], 1);
    assert!(mirrored["triangles"].as_u64().unwrap() >= 20);

    let sub = editor_tool(
        &mut ed,
        "poly_modifier",
        &json!({"node": idx, "action": "add", "modifier": {"kind": "subsurf", "levels": 1}}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(sub["faces"], 6);
    assert_eq!(sub["modifiers"], 2);
    assert!(sub["triangles"].as_u64().unwrap() >= 80);

    let applied = editor_tool(
        &mut ed,
        "poly_modifier",
        &json!({"node": idx, "action": "apply"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(applied["modifiers"], 0);
    assert!(applied["faces"].as_u64().unwrap() >= 40);

    // Undo restores the 2-modifier non-destructive stack & light 6-face cage!
    assert!(ed.undo());
    assert_eq!(ed.poly_modifiers(idx).len(), 2);
    assert_eq!(ed.poly_mesh(idx).unwrap().faces.len(), 6);
    assert!(ed.redo());
    assert_eq!(ed.poly_modifiers(idx).len(), 0);

    // 3. Knife plane cut + Edge Loop + Seam Mark + Seam-Aware UV Unwrap + Island Transform.
    let plane = editor_tool(
        &mut ed,
        "add_poly_mesh",
        &json!({"kind": "PolyPlane", "size": 0.6, "name": "cut_plane"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    let pidx = plane["index"].as_u64().unwrap() as usize;
    let knife = editor_tool(
        &mut ed,
        "poly_knife",
        &json!({"node": pidx, "point": [0.03, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(knife["split_faces"].as_u64().unwrap() >= 4);

    // Mark a vertical seam down x = 0.03 (the newly inserted knife edges) and unwrap strictly along seams.
    let pm = ed.poly_mesh(pidx).unwrap().clone();
    let seam_edges: Vec<[u32; 2]> = pm
        .edges()
        .into_iter()
        .filter(|&[a, b]| {
            (pm.vertices[a as usize].x - 0.03).abs() < 1e-3
                && (pm.vertices[b as usize].x - 0.03).abs() < 1e-3
        })
        .collect();
    assert!(!seam_edges.is_empty());
    let seam_res = editor_tool(
        &mut ed,
        "poly_mark_seam",
        &json!({"node": pidx, "edges": seam_edges, "marked": true}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        seam_res["seams"].as_u64().unwrap() as usize,
        seam_edges.len()
    );

    let uv = editor_tool(
        &mut ed,
        "unwrap_uv_seams",
        &json!({"node": pidx, "texture_size": 512, "margin_px": 4, "seams_only": true}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(uv["islands"], 2);

    let xform_isl = editor_tool(
        &mut ed,
        "transform_uv_island",
        &json!({"node": pidx, "island": 0, "delta": [0.05, 0.0], "rotation_deg": 90.0, "scale": 0.9}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(xform_isl["uv_verts"].as_u64().unwrap() > 0);
}
