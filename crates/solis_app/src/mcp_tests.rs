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
