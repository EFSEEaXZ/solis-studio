//! Live MCP tools for Polygonal Edit Mode 2.0: direct quad primitives / lathe / extrude /
//! 3D curve sweep, non-destructive `PolyModifier` stack, Extrude, Inset, Bevel, Loop Cut,
//! Knife, Edge Loop/Ring, Subdivide, Merge, UV Seams, Seam-Aware Unwrap and UV Island editing.

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use solis_core::glam::{EulerRot, Quat, Vec2, Vec3};
use solis_gamedev::UvConfig;
use solis_model::{PolyModifier, CURVE_PRESETS, EXTRUDE_PRESETS, LATHE_PRESETS};

use crate::editor::Editor;
use crate::live::node_arg;

pub const POLY_TOOLS: [&str; 16] = [
    "add_poly_mesh",
    "add_quad_profile",
    "add_curve_sweep",
    "poly_modifier",
    "poly_extrude",
    "poly_inset",
    "poly_bevel",
    "poly_loop_cut",
    "poly_knife",
    "poly_select_loop",
    "poly_mark_seam",
    "poly_subdivide",
    "poly_merge",
    "poly_transform_verts",
    "unwrap_uv_seams",
    "transform_uv_island",
];

fn opt_f32(args: &Value, key: &str) -> Option<f32> {
    args.get(key)
        .and_then(Value::as_f64)
        .map(|x| x as f32)
        .filter(|x| x.is_finite())
}

fn opt_vec2(args: &Value, key: &str) -> Option<Vec2> {
    let a: Vec<f32> = args
        .get(key)?
        .as_array()?
        .iter()
        .filter_map(Value::as_f64)
        .map(|x| x as f32)
        .collect();
    <[f32; 2]>::try_from(a).ok().map(Vec2::from)
}

fn opt_vec3(args: &Value, key: &str) -> Option<Vec3> {
    let a: Vec<f32> = args
        .get(key)?
        .as_array()?
        .iter()
        .filter_map(Value::as_f64)
        .map(|x| x as f32)
        .collect();
    <[f32; 3]>::try_from(a).ok().map(Vec3::from)
}

fn opt_vec3_list(args: &Value, key: &str) -> Option<Vec<Vec3>> {
    let arr = args.get(key)?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let p: Vec<f32> = item
            .as_array()?
            .iter()
            .filter_map(Value::as_f64)
            .map(|x| x as f32)
            .collect();
        if let Ok(a) = <[f32; 3]>::try_from(p) {
            out.push(Vec3::from(a));
        }
    }
    Some(out)
}

fn opt_usize_list(args: &Value, key: &str) -> Option<Vec<usize>> {
    args.get(key)?.as_array().map(|arr| {
        arr.iter()
            .filter_map(Value::as_u64)
            .map(|x| x as usize)
            .collect()
    })
}

fn opt_edge_list(args: &Value, key: &str) -> Option<Vec<[u32; 2]>> {
    let arr = args.get(key)?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item.as_array()?;
        if pair.len() == 2 {
            if let (Some(a), Some(b)) = (pair[0].as_u64(), pair[1].as_u64()) {
                out.push([a as u32, b as u32]);
            }
        }
    }
    Some(out)
}

fn poly_summary(ed: &Editor, node: usize) -> Value {
    let n = &ed.graph.nodes[node];
    let pm = ed.poly_mesh(node);
    json!({
        "node": n.name,
        "index": node,
        "vertices": pm.map_or(0, |p| p.vertices.len()),
        "edges": pm.map_or(0, |p| p.edges().len()),
        "faces": pm.map_or(0, |p| p.faces.len()),
        "seams": pm.map_or(0, |p| p.seams.len()),
        "modifiers": ed.poly_modifiers(node).len(),
        "triangles": ed.graph.meshes.get(n.mesh).map_or(0, |m| m.indices.len() / 3),
    })
}

fn run_poly_tool(ed: &mut Editor, tool: &str, args: &Value, at: Vec3) -> Result<Value> {
    match tool {
        "add_poly_mesh" => {
            let kind = args
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("PolyCube");
            let size = opt_f32(args, "size").unwrap_or(0.25);
            let pos = opt_vec3(args, "position").unwrap_or(at);
            let i = ed
                .add_poly_primitive(kind, size, pos)
                .map_err(|e| anyhow!(e))?;
            if let Some(name) = args.get("name").and_then(Value::as_str) {
                ed.graph.nodes[i].name = name.to_owned();
            }
            Ok(poly_summary(ed, i))
        }
        "add_quad_profile" => {
            let mode = args.get("mode").and_then(Value::as_str).unwrap_or("lathe");
            let preset = args.get("preset").and_then(Value::as_str).unwrap_or(
                if mode.eq_ignore_ascii_case("extrude") {
                    "Gear"
                } else {
                    "Vase"
                },
            );
            let size = opt_f32(args, "size").unwrap_or(0.32);
            let pos = opt_vec3(args, "position").unwrap_or(at);
            let i = match mode.trim().to_ascii_lowercase().as_str() {
                "lathe" | "revolve" => {
                    let segs = args.get("segments").and_then(Value::as_u64).unwrap_or(28) as u32;
                    let smooth = args
                        .get("smooth_subdiv")
                        .and_then(Value::as_u64)
                        .unwrap_or(1) as u32;
                    ed.add_poly_lathe(preset, size, segs, smooth, pos)
                        .map_err(|e| anyhow!(e))?
                }
                "extrude" | "extrude_2d" => {
                    let depth = opt_f32(args, "depth").unwrap_or(size * 0.28);
                    let bevel = opt_f32(args, "bevel").unwrap_or(depth * 0.14);
                    let bsegs = args.get("bevel_segs").and_then(Value::as_u64).unwrap_or(2) as u32;
                    ed.add_poly_extrude_profile(preset, size, depth, bevel, bsegs, pos)
                        .map_err(|e| anyhow!(e))?
                }
                other => return Err(anyhow!("unknown quad profile mode '{other}'")),
            };
            if let Some(name) = args.get("name").and_then(Value::as_str) {
                ed.graph.nodes[i].name = name.to_owned();
            }
            Ok(poly_summary(ed, i))
        }
        "add_curve_sweep" => {
            let pos = opt_vec3(args, "position").unwrap_or(at);
            let radial = args
                .get("radial_segs")
                .and_then(Value::as_u64)
                .unwrap_or(16) as u32;
            let steps = args.get("curve_steps").and_then(Value::as_u64).unwrap_or(6) as u32;
            let i = if let Some(pts) = opt_vec3_list(args, "points") {
                let rad = opt_f32(args, "radius").unwrap_or(0.025);
                let closed = args.get("closed").and_then(Value::as_bool).unwrap_or(false);
                let name = args
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("CurveTube");
                ed.add_poly_custom_curve(name, &pts, rad, radial, steps, closed, pos)
                    .map_err(|e| anyhow!(e))?
            } else {
                let preset = args
                    .get("preset")
                    .and_then(Value::as_str)
                    .unwrap_or("ArchTube");
                let size = opt_f32(args, "size").unwrap_or(0.35);
                ed.add_poly_curve_sweep(preset, size, radial, steps, pos)
                    .map_err(|e| anyhow!(e))?
            };
            if let Some(name) = args.get("name").and_then(Value::as_str) {
                ed.graph.nodes[i].name = name.to_owned();
            }
            Ok(poly_summary(ed, i))
        }
        "poly_modifier" => {
            let i = node_arg(ed, args, "node")?;
            let action = args.get("action").and_then(Value::as_str).unwrap_or("add");
            match action.trim().to_ascii_lowercase().as_str() {
                "add" => {
                    let mv = args
                        .get("modifier")
                        .ok_or_else(|| anyhow!("missing 'modifier' object"))?;
                    let m: PolyModifier =
                        serde_json::from_value(mv.clone()).context("invalid PolyModifier JSON")?;
                    ed.poly_add_modifier(i, m).map_err(|e| anyhow!(e))?;
                }
                "remove" => {
                    let idx = args.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    ed.poly_remove_modifier(i, idx).map_err(|e| anyhow!(e))?;
                }
                "apply" => {
                    ed.poly_apply_modifiers(i).map_err(|e| anyhow!(e))?;
                }
                "clear" => {
                    let pm = ed.ensure_poly_mesh(i).map_err(|e| anyhow!(e))?;
                    ed.commit_poly_mesh_with_mods(i, pm, Vec::new())
                        .map_err(|e| anyhow!(e))?;
                }
                other => return Err(anyhow!("unknown modifier action '{other}'")),
            }
            Ok(poly_summary(ed, i))
        }
        "poly_extrude" => {
            let i = node_arg(ed, args, "node")?;
            let faces = opt_usize_list(args, "faces");
            let dist = opt_f32(args, "distance").unwrap_or(0.1);
            ed.poly_extrude(i, faces.as_deref(), dist)
                .map_err(|e| anyhow!(e))?;
            Ok(poly_summary(ed, i))
        }
        "poly_inset" => {
            let i = node_arg(ed, args, "node")?;
            let faces = opt_usize_list(args, "faces");
            let amount = opt_f32(args, "amount").unwrap_or(0.25);
            let depth = opt_f32(args, "depth").unwrap_or(0.0);
            ed.poly_inset(i, faces.as_deref(), amount, depth)
                .map_err(|e| anyhow!(e))?;
            Ok(poly_summary(ed, i))
        }
        "poly_bevel" => {
            let i = node_arg(ed, args, "node")?;
            let edges = opt_edge_list(args, "edges");
            let width = opt_f32(args, "width").unwrap_or(0.025);
            let segs = args.get("segments").and_then(Value::as_u64).unwrap_or(2) as u32;
            ed.poly_bevel(i, edges.as_deref(), width, segs)
                .map_err(|e| anyhow!(e))?;
            Ok(poly_summary(ed, i))
        }
        "poly_loop_cut" => {
            let i = node_arg(ed, args, "node")?;
            let edge = opt_edge_list(args, "edges")
                .and_then(|v| v.first().copied())
                .or_else(|| {
                    let a = args.get("edge")?.as_array()?;
                    Some([a.first()?.as_u64()? as u32, a.get(1)?.as_u64()? as u32])
                });
            let cuts = args.get("cuts").and_then(Value::as_u64).unwrap_or(1) as u32;
            let slide = opt_f32(args, "slide").unwrap_or(0.0);
            ed.poly_loop_cut(i, edge, cuts, slide)
                .map_err(|e| anyhow!(e))?;
            Ok(poly_summary(ed, i))
        }
        "poly_knife" => {
            let i = node_arg(ed, args, "node")?;
            let pt = opt_vec3(args, "point").unwrap_or(Vec3::ZERO);
            let n = opt_vec3(args, "normal").unwrap_or(Vec3::Y);
            let faces = opt_usize_list(args, "faces");
            let cuts = ed
                .poly_knife_plane(i, pt, n, faces.as_deref())
                .map_err(|e| anyhow!(e))?;
            let mut v = poly_summary(ed, i);
            v["split_faces"] = json!(cuts);
            Ok(v)
        }
        "poly_select_loop" => {
            let i = node_arg(ed, args, "node")?;
            let edge = args
                .get("edge")
                .and_then(Value::as_array)
                .and_then(|a| Some([a.first()?.as_u64()? as u32, a.get(1)?.as_u64()? as u32]));
            let ring = args.get("ring").and_then(Value::as_bool).unwrap_or(false);
            let count = ed.poly_select_loop(i, edge, ring).map_err(|e| anyhow!(e))?;
            let mut v = poly_summary(ed, i);
            v["selected_edges"] = json!(count);
            Ok(v)
        }
        "poly_mark_seam" => {
            let i = node_arg(ed, args, "node")?;
            let edges = opt_edge_list(args, "edges");
            let marked = args.get("marked").and_then(Value::as_bool).unwrap_or(true);
            let total = ed
                .poly_mark_seams(i, edges.as_deref(), marked)
                .map_err(|e| anyhow!(e))?;
            let mut v = poly_summary(ed, i);
            v["seams"] = json!(total);
            Ok(v)
        }
        "poly_subdivide" => {
            let i = node_arg(ed, args, "node")?;
            let levels = args.get("levels").and_then(Value::as_u64).unwrap_or(1) as u32;
            ed.poly_subdivide(i, levels).map_err(|e| anyhow!(e))?;
            Ok(poly_summary(ed, i))
        }
        "poly_merge" => {
            let i = node_arg(ed, args, "node")?;
            let dist = opt_f32(args, "distance").unwrap_or(0.005);
            let merged = ed.poly_merge(i, dist).map_err(|e| anyhow!(e))?;
            let mut v = poly_summary(ed, i);
            v["merged"] = json!(merged);
            Ok(v)
        }
        "poly_transform_verts" => {
            let i = node_arg(ed, args, "node")?;
            let verts = opt_usize_list(args, "vertices");
            let delta = opt_vec3(args, "delta").unwrap_or(Vec3::ZERO);
            let rot = opt_vec3(args, "rotation_deg").map_or(Quat::IDENTITY, |d| {
                let r = d * (std::f32::consts::PI / 180.0);
                Quat::from_euler(EulerRot::ZYX, r.z, r.y, r.x)
            });
            let scale = opt_vec3(args, "scale").unwrap_or(Vec3::ONE);
            let count = ed
                .poly_transform_selection(i, verts.as_deref(), delta, rot, scale)
                .map_err(|e| anyhow!(e))
                .context("transform failed")?;
            let mut v = poly_summary(ed, i);
            v["transformed"] = json!(count);
            Ok(v)
        }
        "unwrap_uv_seams" => {
            let i = node_arg(ed, args, "node")?;
            let cfg = UvConfig {
                texture_size: args
                    .get("texture_size")
                    .and_then(Value::as_u64)
                    .unwrap_or(1024) as u32,
                margin_px: args.get("margin_px").and_then(Value::as_u64).unwrap_or(4) as u32,
                angle_limit_deg: opt_f32(args, "angle_limit_deg").unwrap_or(52.0),
            };
            let seams_only = args
                .get("seams_only")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let st = ed
                .unwrap_node_uv_with_seams(i, &cfg, seams_only)
                .map_err(|e| anyhow!(e))?;
            Ok(json!({
                "node": ed.graph.nodes[i].name,
                "islands": st.islands,
                "coverage": st.coverage,
                "output_verts": st.output_verts,
                "output_tris": st.output_tris,
                "elapsed_ms": st.elapsed_ms,
            }))
        }
        "transform_uv_island" => {
            let i = node_arg(ed, args, "node")?;
            let island = args.get("island").and_then(Value::as_u64).unwrap_or(0) as usize;
            let delta = opt_vec2(args, "delta").unwrap_or(Vec2::ZERO);
            let rot = opt_f32(args, "rotation_deg").unwrap_or(0.0).to_radians();
            let scale = opt_f32(args, "scale").unwrap_or(1.0);
            let verts = ed
                .transform_node_uv_island(i, island, delta, rot, scale)
                .map_err(|e| anyhow!(e))?;
            Ok(json!({"node": ed.graph.nodes[i].name, "island": island, "uv_verts": verts}))
        }
        other => Err(anyhow!("unknown poly tool '{other}'")),
    }
}

pub fn poly_tool(ed: &mut Editor, tool: &str, args: &Value, at: Vec3) -> Option<Result<Value>> {
    POLY_TOOLS
        .contains(&tool)
        .then(|| run_poly_tool(ed, tool, args, at))
}

pub fn poly_schemas(node: &Value) -> Vec<Value> {
    use crate::mcp::obj_schema;
    let v2 = json!({"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2});
    let v3 = json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3});
    vec![
        json!({"name": "add_poly_mesh",
            "description": "Add a clean quad-topology polygonal primitive (PolyCube, PolyPlane, PolyCylinder, PolySphere) ready for Edit Mode. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "kind": {"type": "string", "enum": ["PolyCube", "PolyPlane", "PolyCylinder", "PolySphere"], "default": "PolyCube"},
                "size": {"type": "number", "default": 0.25}, "position": v3, "name": {"type": "string"}}))}),
        json!({"name": "add_quad_profile",
            "description": "Create a direct clean-quad Lathe or beveled 2D Extrude mesh (no SDF voxelization). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "mode": {"type": "string", "enum": ["lathe", "extrude"], "default": "lathe"},
                "preset": {"type": "string", "description": format!("Lathe: {:?}; Extrude: {:?}", LATHE_PRESETS, EXTRUDE_PRESETS)},
                "size": {"type": "number", "default": 0.32}, "segments": {"type": "integer", "default": 28},
                "smooth_subdiv": {"type": "integer", "default": 1}, "depth": {"type": "number"},
                "bevel": {"type": "number"}, "bevel_segs": {"type": "integer", "default": 2},
                "position": v3, "name": {"type": "string"}}))}),
        json!({"name": "add_curve_sweep",
            "description": "Sweep a twist-free quad tube along a 3D Catmull-Rom curve preset or custom control points. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "preset": {"type": "string", "enum": CURVE_PRESETS, "default": "ArchTube"},
                "points": {"type": "array", "items": v3}, "size": {"type": "number", "default": 0.35},
                "radius": {"type": "number", "default": 0.025}, "radial_segs": {"type": "integer", "default": 16},
                "curve_steps": {"type": "integer", "default": 6}, "closed": {"type": "boolean", "default": false},
                "position": v3, "name": {"type": "string"}}))}),
        json!({"name": "poly_modifier",
            "description": "Add, remove, clear or apply a non-destructive PolyModifier (mirror, subsurf, solidify, array, bevel_edges) on a mesh. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node, "action": {"type": "string", "enum": ["add", "remove", "apply", "clear"], "default": "add"},
                "modifier": {"type": "object", "description": "Tagged JSON e.g. {\"kind\":\"mirror\",\"axis\":0,\"merge_dist\":0.001,\"clip\":true} or {\"kind\":\"subsurf\",\"levels\":2}"},
                "index": {"type": "integer", "default": 0}}))}),
        json!({"name": "poly_extrude",
            "description": "Extrude faces of a mesh along their normals by `distance`. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node, "faces": {"type": "array", "items": {"type": "integer"}}, "distance": {"type": "number", "default": 0.1}}))}),
        json!({"name": "poly_inset",
            "description": "Inset faces toward their centroids by `amount` (0.02..0.95) with optional `depth`. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node, "faces": {"type": "array", "items": {"type": "integer"}},
                "amount": {"type": "number", "default": 0.25}, "depth": {"type": "number", "default": 0.0}}))}),
        json!({"name": "poly_bevel",
            "description": "Bevel selected (or all) edges of a mesh by `width` with `segments` (1..8). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node, "edges": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
                "width": {"type": "number", "default": 0.025}, "segments": {"type": "integer", "default": 2}}))}),
        json!({"name": "poly_loop_cut",
            "description": "Insert `cuts` edge loops across the quad ring of `edge` [a, b] with optional `slide` (-0.9..0.9). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node, "edge": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                "cuts": {"type": "integer", "default": 1}, "slide": {"type": "number", "default": 0.0}}))}),
        json!({"name": "poly_knife",
            "description": "Bisect mesh faces with a local-space cutting plane (`point`, `normal`). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node, "point": v3, "normal": v3, "faces": {"type": "array", "items": {"type": "integer"}}}))}),
        json!({"name": "poly_select_loop",
            "description": "Select an edge loop (or quad edge ring when `ring` is true) from seed `edge` [a, b].",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node, "edge": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                "ring": {"type": "boolean", "default": false}}))}),
        json!({"name": "poly_mark_seam",
            "description": "Mark or clear UV seam edges on a PolyMesh (drawn red in Edit Mode and respected by unwrap). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node, "edges": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
                "marked": {"type": "boolean", "default": true}}))}),
        json!({"name": "poly_subdivide",
            "description": "Apply Catmull-Clark smooth subdivision (`levels` 1..4) to a mesh. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({"node": node, "levels": {"type": "integer", "default": 1}}))}),
        json!({"name": "poly_merge",
            "description": "Weld vertices within `distance` and drop degenerate faces. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({"node": node, "distance": {"type": "number", "default": 0.005}}))}),
        json!({"name": "poly_transform_verts",
            "description": "Move/rotate/scale selected or specified vertices around their centroid. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node, "vertices": {"type": "array", "items": {"type": "integer"}},
                "delta": v3, "rotation_deg": v3, "scale": v3}))}),
        json!({"name": "unwrap_uv_seams",
            "description": "Seam-aware UV unwrap respecting marked 3D UV seams and recomputing MikkTSpace tangents. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node, "texture_size": {"type": "integer", "default": 1024},
                "margin_px": {"type": "integer", "default": 4}, "angle_limit_deg": {"type": "number", "default": 52.0},
                "seams_only": {"type": "boolean", "default": true}}))}),
        json!({"name": "transform_uv_island",
            "description": "Translate, rotate (`rotation_deg`) and scale a UV island by index, updating MikkTSpace tangents. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node, "island": {"type": "integer", "default": 0}, "delta": v2,
                "rotation_deg": {"type": "number", "default": 0.0}, "scale": {"type": "number", "default": 1.0}}))}),
    ]
}
