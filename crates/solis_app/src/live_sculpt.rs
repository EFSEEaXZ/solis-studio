//! Live MCP sculpt tools: sculpt_convert, sculpt_stroke, sculpt_remesh. They run on the UI
//! thread like the other editor tools; a stroke is one sculpt undo step (`undo` reverts it
//! while the node is in sculpt mode, which these tools enter).

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_sculpt::{Brush, BrushKind, Falloff};

use crate::editor::Editor;
use crate::live::node_arg;

pub const SCULPT_TOOLS: [&str; 3] = ["sculpt_convert", "sculpt_stroke", "sculpt_remesh"];

fn f32_arg(args: &Value, key: &str) -> Option<f32> {
    args.get(key).and_then(Value::as_f64).map(|x| x as f32)
}

fn status(ed: &Editor, node: usize) -> Value {
    let t = &ed.sculpt.times;
    let s = ed.sculpt_session(node);
    let tris = ed
        .graph
        .nodes
        .get(node)
        .and_then(|n| ed.graph.meshes.get(n.mesh))
        .map_or(0, |m| m.indices.len() / 3);
    json!({
        "node": ed.graph.nodes.get(node).map(|n| n.name.as_str()),
        "voxel_size": s.map(|s| s.voxel()), "bricks": s.map(|s| s.vol.brick_count()),
        "sculpt_undo_steps": s.map(|s| s.undo_len()), "triangles": tris,
        "dabs_total": t.dabs, "brush_ms": t.brush_ms, "last_dab_ms": t.last_dab_ms,
        "remesh_ms": t.remesh_ms, "chunks_remeshed": t.chunks, "assemble_ms": t.assemble_ms,
        "last_bvh_ms": ed.bvh_ms, "last_gpu_update_ms": ed.update_ms,
    })
}

/// `[true, false, false]`, `"x"`, `"xz"` ...
fn symmetry(v: Option<&Value>) -> Result<[bool; 3]> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok([false; 3]);
    };
    if let Some(s) = v.as_str() {
        let s = s.to_ascii_lowercase();
        return Ok(["x", "y", "z"].map(|a| s.contains(a)));
    }
    let a: Vec<bool> = v
        .as_array()
        .context("'symmetry' must be [x, y, z] booleans or a string like \"x\"")?
        .iter()
        .map(|b| b.as_bool().unwrap_or(false))
        .collect();
    a.try_into()
        .map_err(|_| anyhow!("'symmetry' must have 3 entries"))
}

fn points(args: &Value) -> Result<Vec<Vec3>> {
    let pts = args
        .get("points")
        .and_then(Value::as_array)
        .context("missing 'points' [[x, y, z], ...] (world space)")?;
    let out: Vec<Vec3> = pts
        .iter()
        .map(|p| {
            let a: Vec<f32> = p
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_f64)
                        .map(|x| x as f32)
                        .collect()
                })
                .unwrap_or_default();
            let a: [f32; 3] = a
                .try_into()
                .map_err(|_| anyhow!("points must be [x, y, z]"))?;
            Ok(Vec3::from(a))
        })
        .collect::<Result<_>>()?;
    if out.is_empty() || out.iter().any(|p| !p.is_finite()) {
        bail!("'points' must hold at least one finite [x, y, z]");
    }
    Ok(out)
}

fn stroke(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let name = args.get("brush").and_then(Value::as_str).unwrap_or("draw");
    let kind = BrushKind::parse(name).with_context(|| {
        format!("unknown brush '{name}' (draw, carve, clay_strips, smooth, inflate, grab, crease, flatten)")
    })?;
    let falloff = match args.get("falloff").and_then(Value::as_str) {
        Some(f) => Falloff::parse(f).with_context(|| format!("unknown falloff '{f}'"))?,
        None => Falloff::Smooth,
    };
    let brush = Brush {
        kind,
        radius: f32_arg(args, "radius")
            .unwrap_or(ed.sculpt.brush.radius)
            .max(1e-5),
        strength: f32_arg(args, "strength").unwrap_or(0.5).clamp(0.0, 1.0),
        falloff,
        invert: args.get("invert").and_then(Value::as_bool).unwrap_or(false),
        symmetry: symmetry(args.get("symmetry"))?,
    };
    let pts = points(args)?;
    let dabs = ed.sculpt_stroke(i, brush, &pts).map_err(|e| anyhow!(e))?;
    ed.selected = Some(i);
    ed.sculpt.active = true;
    ed.sculpt_flush();
    let mut v = status(ed, i);
    v["dabs"] = json!(dabs);
    Ok(v)
}

fn convert(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let voxel = f32_arg(args, "voxel_size");
    ed.convert_to_sculpt(i, voxel).map_err(|e| anyhow!(e))?;
    Ok(status(ed, i))
}

fn remesh(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let voxel = f32_arg(args, "voxel_size").context("missing 'voxel_size'")?;
    ed.sculpt_remesh(i, voxel).map_err(|e| anyhow!(e))?;
    Ok(status(ed, i))
}

/// `None` when `tool` is not a sculpt tool.
pub fn sculpt_tool(ed: &mut Editor, tool: &str, args: &Value) -> Option<Result<Value>> {
    Some(match tool {
        "sculpt_convert" => convert(ed, args),
        "sculpt_stroke" => stroke(ed, args),
        "sculpt_remesh" => remesh(ed, args),
        _ => return None,
    })
}

/// Schemas of the live sculpt tools.
pub fn sculpt_schemas(node: &Value) -> Vec<Value> {
    use crate::mcp::obj_schema;
    let v3 = json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3});
    vec![
        json!({"name": "sculpt_convert",
            "description": "Convert a node (primitive / boolean: exact CSG; any closed mesh: narrow-band mesh SDF) into a sparse voxel sculpt on a new mesh slot. One undo step. voxel_size in local units (default: largest extent / 128).",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({"node": node, "voxel_size": {"type": "number"}}))}),
        json!({"name": "sculpt_stroke",
            "description": "One sculpt stroke (one sculpt undo step) through world-space points, dabs every radius/4. brush: draw | carve | clay_strips | smooth | inflate | grab | crease | flatten; invert = Ctrl (subtract); symmetry mirrors about the node's local origin. Enters sculpt mode on the node.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "points"], json!({
                "node": node, "brush": {"type": "string"}, "points": {"type": "array", "items": v3},
                "radius": {"type": "number", "description": "world units"}, "strength": {"type": "number", "default": 0.5},
                "falloff": {"type": "string", "enum": ["smooth", "sphere", "sharp"]}, "invert": {"type": "boolean"},
                "symmetry": {"type": ["array", "string"], "description": "[x, y, z] booleans or e.g. \"x\""}}))}),
        json!({"name": "sculpt_remesh",
            "description": "Resample a sculpt at a new voxel size (clears its stroke history).",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "voxel_size"], json!({"node": node, "voxel_size": {"type": "number"}}))}),
    ]
}

#[cfg(test)]
#[path = "live_sculpt_tests.rs"]
mod tests;
