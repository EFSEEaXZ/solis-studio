//! `solis mcp --live`: the stdio MCP server forwards the Studio tools to an open window
//! (`solis --live-mcp`) over 127.0.0.1, one JSON line per request and reply.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};

use crate::mcp::{obj_schema, tool_text};
use crate::mcp_security::ApiKeyAuth;

const LIVE_TOOLS: [&str; 24] = [
    "get_scene",
    "add_primitive",
    "add_profile",
    "csg_op",
    "csg_modifier",
    "set_transform",
    "set_material",
    "delete_node",
    "duplicate_node",
    "join_nodes",
    "separate_loose",
    "set_origin",
    "apply_material_preset",
    "apply_light_preset",
    "set_hdri",
    "set_camera",
    "set_view_mode",
    "render_preview",
    "export_glb",
    "save_project",
    "open_project",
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
        || crate::live_poly::POLY_TOOLS.contains(&name)
        || crate::live_render::RENDER_TOOLS.contains(&name)
}

pub struct LiveClient {
    port: u16,
    auth: ApiKeyAuth,
    conn: Option<(BufReader<TcpStream>, TcpStream)>,
}

impl LiveClient {
    pub fn new(port: u16) -> Self {
        Self {
            port,
            auth: ApiKeyAuth::from_env_vars(&["SOLIS_API_KEY", "SOLIS_LIVE_TOKEN"]),
            conn: None,
        }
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
        let mut req = json!({"tool": tool, "args": args});
        if let Some(hdr) = self.auth.bearer_header() {
            req["Authorization"] = Value::String(hdr);
        }
        if let Some(key) = self.auth.api_key() {
            req["X-API-Key"] = Value::String(key.to_owned());
        }
        let line = req.to_string();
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
        json!({"name": "get_scene",
            "description": "Live scene of the open Studio window: nodes with transform, material and visibility, selection, camera. Reflects edits made with the mouse.",
            "annotations": {"readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({}))}),
        json!({"name": "add_primitive",
            "description": "Add a modelled object at a position (metres, Y-up). kind: Box, RoundedBox, Cylinder, Sphere, Capsule, Torus, Cone with overall `size`; or `shape` (solis_model Primitive JSON, e.g. {\"type\":\"cylinder\",\"radius\":0.05,\"height\":0.2,\"bevel\":0.005}); or a full `csg` tree.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["kind"], json!({
                "kind": {"type": "string"}, "size": {"type": "number", "default": 0.1}, "position": v3,
                "name": {"type": "string"}, "shape": {"type": "object"}, "csg": {"type": "object"}, "material": material.clone()}))}),
        json!({"name": "add_profile",
            "description": "Add a 2D-profile Lathe (revolved around Y) or Extrude (along Z) CSG object from a built-in preset (Lathe: Vase, Goblet, Column, WheelRim, Pawn; Extrude: HexNut, Gear, Star, Arch, BracketL) or custom `profile` [[x,y],...]. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "mode": {"type": "string", "enum": ["lathe", "extrude"], "default": "lathe"},
                "preset": {"type": "string"}, "size": {"type": "number", "default": 0.25},
                "height": {"type": "number"}, "bevel": {"type": "number", "default": 0.003},
                "profile": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "position": v3, "name": {"type": "string"}, "material": material}))}),
        json!({"name": "csg_op",
            "description": "Boolean between two modelled objects in the target's local space; the tool object is hidden. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["target", "tool", "op"], json!({
                "target": node, "tool": node, "op": {"type": "string", "enum": ["union", "subtract", "intersect"]}, "blend": blend}))}),
        json!({"name": "csg_modifier",
            "description": "Wrap a CSG object in Mirror, Array, Radial, Round or Shell, or Pop its outermost modifier. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "modifier"], json!({
                "node": node, "modifier": {"type": "string", "enum": ["mirror", "array", "radial", "round", "shell", "pop"]},
                "axis": {"type": ["string", "integer"]}, "count": {"type": "integer"},
                "offset": v3, "radius": {"type": "number"}, "thickness": {"type": "number"}}))}),
        json!({"name": "set_transform",
            "description": "Set position, rotation (Blender XYZ Euler, degrees), scale (number or [x,y,z]) and/or visibility of a node.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node, "position": v3, "rotation_deg": v3, "scale": {"type": ["number", "array"]}, "visible": {"type": "boolean"}}))}),
        json!({"name": "set_material",
            "description": "Edit the material of a node (shared materials change every user).",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], set_mat_props)}),
        json!({"name": "delete_node",
            "description": "Delete a node from the scene (remaps indices cleanly). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({"node": node}))}),
        json!({"name": "duplicate_node",
            "description": "Duplicate a node (clones sculpt volumes so copies stay independent). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({"node": node, "position": v3, "name": {"type": "string"}}))}),
        json!({"name": "join_nodes",
            "description": "Merge multiple nodes into the first node's local space (or currently Shift-selected nodes). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({"nodes": {"type": "array", "items": node}}))}),
        json!({"name": "separate_loose",
            "description": "Split disconnected mesh islands of a node into separate sibling nodes. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({"node": node}))}),
        json!({"name": "set_origin",
            "description": "Move a node's local pivot to geometry center, bottom center or world origin without moving its geometry. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "mode"], json!({
                "node": node, "mode": {"type": "string", "enum": ["geometry", "bottom", "world"]}}))}),
        json!({"name": "apply_material_preset",
            "description": "Apply a Principled material preset (Matte Plastic, Brushed Metal, Chrome, Clear Glass, Ceramic, Warm Wood). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "preset"], json!({"node": node, "preset": {"type": "string"}}))}),
        json!({"name": "apply_light_preset",
            "description": "Replace studio area lights and environment with a preset (Studio Soft, Studio Key+Rim, Product Bright). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["preset"], json!({
                "preset": {"type": "string", "enum": ["Studio Soft", "Studio Key+Rim", "Product Bright"]}}))}),
        json!({"name": "set_hdri",
            "description": "Load an equirectangular .hdr and/or set its strength and rotation.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "path": {"type": "string"}, "strength": {"type": "number"}, "rotation_deg": {"type": "number"}}))}),
        json!({"name": "set_camera",
            "description": "Move the viewport camera or jump to an orthographic/axis view.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "position": v3, "target": v3, "fov_deg": {"type": "number"},
                "ortho": {"type": "boolean"}, "axis_view": {"type": "string", "enum": ["front", "back", "right", "left", "top", "bottom"]}}))}),
        json!({"name": "set_view_mode",
            "description": "Switch viewport shading mode (path_traced, clay, normals, uv_checker, base_color, roughness, metallic, ao, normal_map), wireframe, ground grid, orthographic projection or axis view.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "mode": {"type": "string", "enum": ["path_traced", "clay", "normals", "uv_checker", "base_color", "roughness", "metallic", "ao", "normal_map"]},
                "wireframe": {"type": "boolean"}, "grid": {"type": "boolean"},
                "ortho": {"type": "boolean"}, "axis_view": {"type": "string", "enum": ["front", "back", "right", "left", "top", "bottom"]}}))}),
        json!({"name": "render_preview",
            "description": "Wait until the live viewport has `samples` spp, save it as PNG and return a small preview image.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({"samples": {"type": "integer", "default": 64}, "path": {"type": "string"}}))}),
        json!({"name": "export_glb",
            "description": "Write the visible scene as binary glTF.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["path"], json!({"path": {"type": "string"}}))}),
        json!({"name": "save_project",
            "description": "Save the full Studio project (.solis v6) including rigs, hair, Smart PBR, colliders and world data.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["path"], json!({"path": {"type": "string"}}))}),
        json!({"name": "open_project",
            "description": "Open a .solis project file in the live Studio window.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["path"], json!({"path": {"type": "string"}}))}),
        json!({"name": "select",
            "description": "Select a node (shows the gizmo on it).",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({"node": node}))}),
        json!({"name": "undo",
            "description": "Undo the last edit (mouse or agent).",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({}))}),
        json!({"name": "redo",
            "description": "Redo.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({}))}),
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
    out.extend(crate::live_poly::poly_schemas(&node));
    out.extend(crate::live_render::render_schemas());
    out
}
