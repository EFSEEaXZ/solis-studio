//! Tests for the MCP server.

use super::*;

fn call(server: &mut Server, msg: Value) -> Value {
    serde_json::from_str(&server.handle_line(&msg.to_string()).unwrap()).unwrap()
}

#[test]
fn handshake_and_tool_list() {
    let mut s = Server::default();
    let r = call(
        &mut s,
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-03-26", "capabilities": {}}}),
    );
    assert_eq!(r["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(r["result"]["serverInfo"]["name"], "solis-studio");
    assert!(s
        .handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
        .is_none());
    let r = call(
        &mut s,
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
    );
    let names: Vec<&str> = r["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["render", "scene_info", "diff"]);
    let r = call(
        &mut s,
        json!({"jsonrpc": "2.0", "id": 3, "method": "bogus"}),
    );
    assert_eq!(r["error"]["code"], -32601);
    let r = s.handle_line("{not json").unwrap();
    assert!(r.contains("-32700"));
}

#[test]
fn tool_errors_and_scene_info() {
    let mut s = Server::default();
    let r = call(
        &mut s,
        json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "render", "arguments": {"output": "x.png"}}}),
    );
    assert_eq!(r["result"]["isError"], true);
    let r = call(
        &mut s,
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "scene_info", "arguments": {"scene": "cornell"}}}),
    );
    assert_eq!(r["result"]["isError"], false);
    assert!(
        r["result"]["structuredContent"]["triangles"]
            .as_u64()
            .unwrap()
            > 1000
    );
}

#[test]
fn render_args_map_to_options() {
    let (o, h) = render_opts(&json!({"scene": "a.glb", "output": "o.png", "samples": 64,
        "hdri": "s.hdr", "env_rotation_deg": 90, "tonemap": "agx",
        "camera": {"position": [1, 2, 3], "target": [0, 0, 0], "fov_deg": 35}}))
    .unwrap();
    assert_eq!(h.samples, 64);
    assert_eq!(o.camera_pos, Some([1.0, 2.0, 3.0]));
    assert_eq!(o.fov_deg, Some(35.0));
    assert_eq!(o.tonemap, ToneMap::Agx);
    assert!(
        render_opts(&json!({"scene": "a", "output": "o", "camera": {"position": [1]}})).is_err()
    );
}

#[test]
fn base64_matches_rfc4648() {
    assert_eq!(base64(b""), "");
    assert_eq!(base64(b"f"), "Zg==");
    assert_eq!(base64(b"fo"), "Zm8=");
    assert_eq!(base64(b"foobar"), "Zm9vYmFy");
}

#[test]
fn all_112_mcp_tools_have_complete_boolean_annotations() {
    let mut all = tools().as_array().unwrap().clone();
    all.extend(live_tools());
    assert_eq!(all.len(), 112, "expected 3 offline + 109 live MCP tools");

    let mut by_name = std::collections::BTreeMap::new();
    for t in &all {
        let name = t["name"].as_str().expect("tool name");
        assert!(
            by_name.insert(name.to_owned(), t).is_none(),
            "duplicate tool '{name}'"
        );
        assert!(
            !t["description"].as_str().unwrap_or("").trim().is_empty(),
            "empty description on '{name}'"
        );
        assert_eq!(
            t["inputSchema"]["type"], "object",
            "invalid inputSchema on '{name}'"
        );
        let ann = t
            .get("annotations")
            .and_then(Value::as_object)
            .unwrap_or_else(|| panic!("tool '{name}' missing annotations object"));
        for hint in [
            "readOnlyHint",
            "destructiveHint",
            "idempotentHint",
            "openWorldHint",
        ] {
            assert!(
                ann.get(hint).and_then(Value::as_bool).is_some(),
                "tool '{name}' missing boolean '{hint}'"
            );
        }
        assert_eq!(
            ann["openWorldHint"].as_bool(),
            Some(false),
            "local Solis tool '{name}' must set openWorldHint = false"
        );
    }

    // Read-only tools must never be marked destructive.
    for ro in ["scene_info", "diff", "get_scene", "paint_sample"] {
        let ann = &by_name[ro]["annotations"];
        assert_eq!(ann["readOnlyHint"], true, "{ro} must be readOnlyHint=true");
        assert_eq!(
            ann["destructiveHint"], false,
            "{ro} must be non-destructive"
        );
    }

    // Destructive tools must be explicitly flagged destructiveHint=true.
    for dest in [
        "delete_node",
        "open_project",
        "csg_op",
        "join_nodes",
        "clear_lights",
        "paint_clear_canvas",
        "reset_physics",
        "fracture_node",
        "sculpt_remesh",
        "decimate_mesh",
        "run_asset_pipeline",
        "move_rig_joint",
        "edit_bone",
        "delete_keyframe",
        "detach_rig_socket",
        "poly_knife",
        "poly_merge",
    ] {
        let ann = &by_name[dest]["annotations"];
        assert_eq!(
            ann["destructiveHint"], true,
            "{dest} must be destructiveHint=true"
        );
        assert_eq!(ann["readOnlyHint"], false, "{dest} must not be read-only");
    }

    // Verify all remaining viewer/editor/render/modeling tools are registered and non-destructive.
    for non_dest in [
        "render",
        "render_preview",
        "render_turntable",
        "add_profile",
        "csg_modifier",
        "separate_loose",
        "set_origin",
        "set_hdri",
        "set_camera",
        "set_camera_lens",
        "set_view_mode",
        "set_sky",
        "add_light",
        "edit_light",
        "set_post_process",
        "save_project",
        "export_glb",
        "export_texture_pack",
        "bake_smart_textures",
        "set_rig_ui",
        "poly_select_loop",
    ] {
        let ann = &by_name[non_dest]["annotations"];
        assert_eq!(ann["destructiveHint"], false, "{non_dest} non-destructive");
    }
}

#[test]
fn server_enforces_bearer_auth_and_rate_limit() {
    let mut s = Server {
        gpu: None,
        live: None,
        auth: ApiKeyAuth::with_api_key("unit-test-token"),
        rate_limiter: RateLimiter::new(1.0, 2.0),
    };
    // Missing token -> -32001 unauthorized
    let unauth = call(
        &mut s,
        json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "scene_info", "arguments": {"scene": "cornell"}}}),
    );
    assert_eq!(unauth["error"]["code"], -32001);

    // Valid Authorization Bearer / X-API-Key works up to burst (2), then 3rd call hits -32029 rate limit.
    let ok_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "scene_info",
            "arguments": {"scene": "cornell"},
            "_meta": {"Authorization": "Bearer unit-test-token"}
        }
    });
    assert_eq!(call(&mut s, ok_req.clone())["result"]["isError"], false);
    assert_eq!(call(&mut s, ok_req.clone())["result"]["isError"], false);
    let limited = call(&mut s, ok_req);
    assert_eq!(limited["error"]["code"], -32029);
}
