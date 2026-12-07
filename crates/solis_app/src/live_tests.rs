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
