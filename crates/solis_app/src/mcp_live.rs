//! `solis mcp --live`: the stdio MCP server forwards the Studio tools to an open window
//! (`solis --live-mcp`) over 127.0.0.1, one JSON line per request and reply.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};

use crate::mcp::tool_text;

const LIVE_TOOLS: [&str; 12] = [
    "get_scene",
    "add_primitive",
    "csg_op",
    "set_transform",
    "set_material",
    "set_hdri",
    "set_camera",
    "render_preview",
    "export_glb",
    "select",
    "undo",
    "redo",
];

pub fn is_live_tool(name: &str) -> bool {
    LIVE_TOOLS.contains(&name)
        || crate::live_physics::PHYSICS_TOOLS.contains(&name)
        || crate::live_sculpt::SCULPT_TOOLS.contains(&name)
        || crate::live_hair::HAIR_TOOLS.contains(&name)
        || crate::live_gamedev::GAMEDEV_TOOLS.contains(&name)
        || crate::live_smart_tex::SMART_TEX_TOOLS.contains(&name)
        || crate::live_rig::RIG_TOOLS.contains(&name)
        || crate::live_morph::MORPH_TOOLS.contains(&name)
        || crate::live_prefab::PREFAB_TOOLS.contains(&name)
        || crate::live_world::WORLD_TOOLS.contains(&name)
}

pub struct LiveClient {
    port: u16,
    conn: Option<(BufReader<TcpStream>, TcpStream)>,
}

impl LiveClient {
    pub fn new(port: u16) -> Self {
        Self { port, conn: None }
    }

    fn connect(&mut self) -> Result<&mut (BufReader<TcpStream>, TcpStream)> {
        if self.conn.is_none() {
            let s = TcpStream::connect(("127.0.0.1", self.port)).with_context(|| {
                format!(
                    "no Solis Studio window on 127.0.0.1:{} (start `solis --live-mcp`)",
                    self.port
                )
            })?;
            s.set_read_timeout(Some(Duration::from_secs(600)))?;
            self.conn = Some((BufReader::new(s.try_clone()?), s));
        }
        self.conn.as_mut().context("live connection unavailable")
    }

    fn round_trip(&mut self, line: &str) -> Result<String> {
        let (reader, writer) = self.connect()?;
        writeln!(writer, "{line}")?;
        writer.flush()?;
        let mut reply = String::new();
        if reader.read_line(&mut reply)? == 0 {
            return Err(anyhow!("Studio window closed the connection"));
        }
        Ok(reply)
    }

    /// Sends one tool call to the window; reconnects once if the socket went stale.
    pub fn call(&mut self, tool: &str, args: &Value) -> Result<Value> {
        let line = json!({"tool": tool, "args": args}).to_string();
        let reply = match self.round_trip(&line) {
            Ok(r) => r,
            Err(_) => {
                self.conn = None;
                self.round_trip(&line)?
            }
        };
        let v: Value = serde_json::from_str(&reply).context("bad reply from Studio")?;
        if v.get("ok").and_then(Value::as_bool) == Some(true) {
            Ok(v.get("result").cloned().unwrap_or(Value::Null))
        } else {
            let msg = v
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("unknown error");
            Err(anyhow!("{msg}"))
        }
    }
}

/// MCP tool result; a render preview also becomes an image content block.
pub fn live_reply(tool: &str, mut v: Value) -> Value {
    let png = v
        .as_object_mut()
        .and_then(|o| o.remove("preview_png_base64"));
    let mut reply = tool_text(&v, false);
    if let ("render_preview", Some(Value::String(data))) = (tool, png) {
        if let Some(c) = reply.get_mut("content").and_then(Value::as_array_mut) {
            c.push(json!({"type": "image", "mimeType": "image/png", "data": data}));
        }
    }
    reply
}

fn tool(name: &str, description: &str, required: &[&str], props: Value) -> Value {
    json!({"name": name, "description": description,
        "inputSchema": {"type": "object", "required": required, "properties": props}})
}

/// Schemas of the live Studio tools.
pub fn live_tools() -> Vec<Value> {
    let v3 = json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3});
    let node =
        json!({"type": ["string", "integer"], "description": "Node name or index (see get_scene)"});
    let blend = json!({"type": "object", "properties": {
        "kind": {"type": "string", "enum": ["sharp", "round", "chamfer"]}, "radius": {"type": "number"}}});
    let material = json!({"type": "object", "properties": {
        "kind": {"type": "string", "enum": ["principled", "diffuse", "mirror", "glass"]},
        "base_color": v3, "metallic": {"type": "number"}, "roughness": {"type": "number"},
        "transmission": {"type": "number"}, "ior": {"type": "number"},
        "emission": v3, "emission_strength": {"type": "number"}}});
    let mut set_mat_props = material["properties"].clone();
    set_mat_props["node"] = node.clone();
    let physics = crate::live_physics::physics_schemas(&node);
    let mut out = vec![
        tool("get_scene", "Live scene of the open Studio window: nodes with transform, material and visibility, selection, camera. Reflects edits made with the mouse.", &[], json!({})),
        tool("add_primitive", "Add a modelled object at a position (metres, Y-up). kind: Box, RoundedBox, Cylinder, Sphere, Capsule, Torus, Cone with overall `size`; or `shape` (solis_model Primitive JSON, e.g. {\"type\":\"cylinder\",\"radius\":0.05,\"height\":0.2,\"bevel\":0.005}); or a full `csg` tree.", &["kind"], json!({
            "kind": {"type": "string"}, "size": {"type": "number", "default": 0.1}, "position": v3,
            "name": {"type": "string"}, "shape": {"type": "object"}, "csg": {"type": "object"}, "material": material})),
        tool("csg_op", "Boolean between two modelled objects in the target's local space; the tool object is hidden. One undo step.", &["target", "tool", "op"], json!({
            "target": node, "tool": node, "op": {"type": "string", "enum": ["union", "subtract", "intersect"]}, "blend": blend})),
        tool("set_transform", "Set position, rotation (Blender XYZ Euler, degrees), scale (number or [x,y,z]) and/or visibility of a node.", &["node"], json!({
            "node": node, "position": v3, "rotation_deg": v3, "scale": {"type": ["number", "array"]}, "visible": {"type": "boolean"}})),
        tool("set_material", "Edit the material of a node (shared materials change every user).", &["node"], set_mat_props),
        tool("set_hdri", "Load an equirectangular .hdr and/or set its strength and rotation.", &[], json!({
            "path": {"type": "string"}, "strength": {"type": "number"}, "rotation_deg": {"type": "number"}})),
        tool("set_camera", "Move the viewport camera.", &[], json!({"position": v3, "target": v3, "fov_deg": {"type": "number"}})),
        tool("render_preview", "Wait until the live viewport has `samples` spp, save it as PNG and return a small preview image.", &[], json!({
            "samples": {"type": "integer", "default": 64}, "path": {"type": "string"}})),
        tool("export_glb", "Write the visible scene as binary glTF.", &["path"], json!({"path": {"type": "string"}})),
        tool("select", "Select a node (shows the gizmo on it).", &["node"], json!({"node": node})),
        tool("undo", "Undo the last edit (mouse or agent).", &[], json!({})),
        tool("redo", "Redo.", &[], json!({})),
    ];
    out.extend(physics);
    out.extend(crate::live_sculpt::sculpt_schemas(&node));
    out.extend(crate::live_hair::hair_schemas(&node));
    out.extend(crate::live_gamedev::gamedev_schemas(&node));
    out.extend(crate::live_smart_tex::smart_tex_schemas(&node));
    out.extend(crate::live_rig::rig_schemas(&node));
    out.extend(crate::live_morph::morph_schemas(&node));
    out.extend(crate::live_prefab::prefab_schemas(&node));
    out.extend(crate::live_world::world_schemas(&node));
    out
}
