//! Live MCP hair tools: hair_generate, hair_style, hair_shading, hair_undo. They run on the
//! UI thread like the other editor tools. Growing is one editor undo step (`undo` removes
//! the groom); styling keeps its own per-groom history (`hair_undo`).

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_core::material::HairShading;
use solis_hair::{BrushOp, Mask, Preset, StyleKind};

use crate::editor::Editor;
use crate::hair_build::auto_mask;
use crate::live::node_arg;

pub const HAIR_TOOLS: [&str; 4] = ["hair_generate", "hair_style", "hair_shading", "hair_undo"];

fn f32_arg(args: &Value, key: &str) -> Option<f32> {
    args.get(key).and_then(Value::as_f64).map(|x| x as f32)
}

fn u32_arg(args: &Value, key: &str) -> Option<u32> {
    args.get(key)
        .and_then(Value::as_u64)
        .map(|x| x.min(u64::from(u32::MAX)) as u32)
}

fn vec3_arg(args: &Value, key: &str) -> Result<Option<Vec3>> {
    let Some(v) = args.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let a: Vec<f32> = v
        .as_array()
        .with_context(|| format!("'{key}' must be [x, y, z]"))?
        .iter()
        .filter_map(Value::as_f64)
        .map(|x| x as f32)
        .collect();
    let a: [f32; 3] = a
        .try_into()
        .map_err(|_| anyhow!("'{key}' must be [x, y, z]"))?;
    let v = Vec3::from(a);
    if !v.is_finite() {
        bail!("'{key}' must be finite");
    }
    Ok(Some(v))
}

fn points(args: &Value) -> Result<Vec<Vec3>> {
    let pts = args
        .get("points")
        .and_then(Value::as_array)
        .context("missing 'points' [[x, y, z], ...] (world space)")?;
    let out = pts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            vec3_arg(&json!({ "p": p }), "p")?.with_context(|| format!("points[{i}] is empty"))
        })
        .collect::<Result<Vec<_>>>()?;
    if out.is_empty() {
        bail!("'points' must hold at least one [x, y, z]");
    }
    Ok(out)
}

fn hair_node(ed: &Editor, args: &Value) -> Result<usize> {
    let i = node_arg(ed, args, "node")?;
    ed.resolve_hair(i)
        .with_context(|| format!("node {i} has no hair (run hair_generate on it first)"))
}

fn status(ed: &Editor, hair: usize) -> Value {
    let n = &ed.graph.nodes[hair];
    let st = ed.hair.stats;
    let sys = ed.hair_system(hair);
    let p = sys.map(|s| s.groom.params);
    json!({
        "hair_node": n.name, "hair_index": hair,
        "emitter": sys.and_then(|s| ed.graph.nodes.get(s.emitter)).map(|e| e.name.as_str()),
        "preset": p.map(|p| p.preset.id()), "guides": st.guides, "strands": st.strands,
        "triangles": st.triangles, "grow_ms": st.grow_ms, "tessellate_ms": st.tessellate_ms,
        "length": p.map(|p| p.length), "head_radius": sys.map(|s| s.groom.collider.1),
        "style_undo_steps": ed.hair_undo_len(hair),
    })
}

fn mask(ed: &Editor, emitter: usize, args: &Value) -> Result<Mask> {
    let n = ed.graph.nodes.get(emitter).context("no such node")?;
    let mesh = ed.graph.meshes.get(n.mesh).context("node has no mesh")?;
    let mut m = auto_mask(&mesh.positions);
    let Some(a) = args.get("mask").filter(|v| v.is_object()) else {
        return Ok(m);
    };
    let inv = n.transform.matrix().inverse();
    if let Some(c) = vec3_arg(a, "center")? {
        m.center = inv.transform_point3(c);
    }
    if let Some(u) = vec3_arg(a, "up")? {
        m.up = inv.transform_vector3(u).normalize_or(Vec3::Y);
    }
    m.radius = f32_arg(a, "radius").unwrap_or(m.radius);
    m.min_dot = f32_arg(a, "min_dot").unwrap_or(m.min_dot);
    m.min_height = f32_arg(a, "min_height").unwrap_or(m.min_height);
    Ok(m)
}

fn generate(ed: &mut Editor, args: &Value) -> Result<Value> {
    let emitter = node_arg(ed, args, "node")?;
    let mut p = ed.hair.params;
    if let Some(s) = args.get("preset").and_then(Value::as_str) {
        p.preset = Preset::parse(s).with_context(|| {
            format!("unknown preset '{s}' (custom, bangs, ponytail, short_spiky, long_straight)")
        })?;
    }
    p.guides = u32_arg(args, "guides").unwrap_or(p.guides).clamp(1, 20_000);
    p.children = u32_arg(args, "children").unwrap_or(p.children).min(256);
    p.segments = u32_arg(args, "segments").unwrap_or(p.segments).clamp(2, 64);
    p.seed = u32_arg(args, "seed").unwrap_or(p.seed);
    for (key, field) in [
        ("length", &mut p.length),
        ("droop", &mut p.droop),
        ("curl", &mut p.curl),
        ("curl_turns", &mut p.curl_turns),
        ("frizz", &mut p.frizz),
        ("clump", &mut p.clump),
        ("clump_shape", &mut p.clump_shape),
        ("root_radius", &mut p.root_radius),
        ("tip_radius", &mut p.tip_radius),
    ] {
        if let Some(v) = f32_arg(args, key).filter(|v| v.is_finite()) {
            *field = v.max(0.0);
        }
    }
    p.mask = mask(ed, emitter, args)?;
    if p.guides as u64 * (1 + p.children as u64) > 200_000 {
        bail!("guides x (1 + children) is limited to 200000 strands");
    }
    ed.hair.params = p;
    let hair = ed.hair_generate(emitter, &p).map_err(|e| anyhow!(e))?;
    if let Some(sh) = args.get("shading").filter(|v| v.is_object()) {
        let s = shading(ed.hair.shading, sh)?;
        ed.hair_apply_shading(hair, s).map_err(|e| anyhow!(e))?;
    }
    Ok(status(ed, hair))
}

fn shading(mut s: HairShading, args: &Value) -> Result<HairShading> {
    for (key, field, lo, hi) in [
        ("melanin", &mut s.melanin, 0.0, 1.0),
        ("redness", &mut s.redness, 0.0, 1.0),
        ("roughness", &mut s.roughness, 0.0, 1.0),
        ("radial_roughness", &mut s.radial_roughness, 0.0, 1.0),
        ("coat", &mut s.coat, 0.0, 1.0),
        ("offset_deg", &mut s.offset_deg, -10.0, 10.0),
    ] {
        if let Some(v) = f32_arg(args, key).filter(|v| v.is_finite()) {
            *field = v.clamp(lo, hi);
        }
    }
    if let Some(t) = vec3_arg(args, "tint")? {
        s.tint = t.clamp(Vec3::ZERO, Vec3::ONE);
    }
    Ok(s)
}

fn set_shading(ed: &mut Editor, args: &Value) -> Result<Value> {
    let hair = hair_node(ed, args)?;
    let mi = ed.graph.nodes[hair].material as usize;
    let current = ed
        .graph
        .materials
        .get(mi)
        .map_or(ed.hair.shading, |m| m.hair);
    let s = shading(current, args)?;
    ed.hair_set_shading(hair, s).map_err(|e| anyhow!(e))?;
    let m = &ed.graph.materials[mi];
    let mut v = status(ed, hair);
    v["display_color"] = json!(m.albedo.to_array());
    Ok(v)
}

fn style(ed: &mut Editor, args: &Value) -> Result<Value> {
    let hair = hair_node(ed, args)?;
    let name = args.get("brush").and_then(Value::as_str).unwrap_or("comb");
    let kind = StyleKind::parse(name)
        .with_context(|| format!("unknown brush '{name}' (comb, cut, puff, smooth, length)"))?;
    let pts = points(args)?;
    let radius = f32_arg(args, "radius")
        .filter(|r| r.is_finite() && *r > 0.0)
        .unwrap_or(ed.hair.brush.radius);
    let op = BrushOp {
        kind,
        center: pts[0],
        radius,
        strength: f32_arg(args, "strength").unwrap_or(0.5).clamp(0.0, 1.0),
        drag: Vec3::ZERO,
        symmetry_x: args
            .get("symmetry_x")
            .and_then(Value::as_bool)
            .unwrap_or(true),
    };
    let changed = ed.hair_stroke(hair, op, &pts).map_err(|e| anyhow!(e))?;
    ed.selected = Some(hair);
    let mut v = status(ed, hair);
    v["guides_changed"] = json!(changed);
    Ok(v)
}

fn undo(ed: &mut Editor, args: &Value) -> Result<Value> {
    let hair = hair_node(ed, args)?;
    let undone = ed.hair_undo(hair).map_err(|e| anyhow!(e))?;
    let mut v = status(ed, hair);
    v["undone"] = json!(undone);
    Ok(v)
}

/// `None` when `tool` is not a hair tool.
pub fn hair_tool(ed: &mut Editor, tool: &str, args: &Value) -> Option<Result<Value>> {
    Some(match tool {
        "hair_generate" => generate(ed, args),
        "hair_style" => style(ed, args),
        "hair_shading" => set_shading(ed, args),
        "hair_undo" => undo(ed, args),
        _ => return None,
    })
}

/// Schemas of the live hair tools.
pub fn hair_schemas(node: &Value) -> Vec<Value> {
    use crate::mcp::obj_schema;
    let v3 = json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3});
    let shading = json!({
        "melanin": {"type": "number", "description": "0 blond .. 1 black"},
        "redness": {"type": "number", "description": "pheomelanin share 0..1"},
        "tint": v3, "roughness": {"type": "number"}, "radial_roughness": {"type": "number"},
        "coat": {"type": "number"}, "offset_deg": {"type": "number"}});
    let mask = json!({"type": "object", "description": "Scalp region (world space). Default: fitted to the top of the mesh, hairline higher at the front (+Z).", "properties": {
        "center": v3, "radius": {"type": "number"}, "up": v3,
        "min_dot": {"type": "number"}, "min_height": {"type": "number"}}});
    let mut generate = json!({
        "node": node, "preset": {"type": "string", "enum": ["custom", "bangs", "ponytail", "short_spiky", "long_straight"]},
        "guides": {"type": "integer"}, "children": {"type": "integer", "description": "interpolated strands per guide"},
        "length": {"type": "number", "description": "local units (custom preset)"}, "segments": {"type": "integer"},
        "droop": {"type": "number"}, "curl": {"type": "number"}, "curl_turns": {"type": "number"},
        "frizz": {"type": "number"}, "clump": {"type": "number"}, "clump_shape": {"type": "number"},
        "root_radius": {"type": "number"}, "tip_radius": {"type": "number"}, "seed": {"type": "integer"},
        "mask": mask});
    generate["shading"] = json!({"type": "object", "properties": shading.clone()});
    let mut shade = shading;
    shade["node"] = node.clone();
    vec![
        json!({"name": "hair_generate",
            "description": "Grow a hair groom on a mesh node (head: +Y up, face toward +Z): guides rooted in the scalp mask, interpolated children, preset styling, rendered with the Chiang hair BSDF. Regrowing replaces the node's existing groom. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], generate)}),
        json!({"name": "hair_style",
            "description": "One grooming stroke through world-space points. brush: comb (drags strands along the stroke) | cut (trims inside the brush) | puff (lifts roots) | smooth | length (grows inside the brush). Mirrored at the emitter's x = 0 unless symmetry_x is false. node: the hair node or its emitter.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "points"], json!({
                "node": node, "brush": {"type": "string"}, "points": {"type": "array", "items": v3},
                "radius": {"type": "number", "description": "world units"}, "strength": {"type": "number", "default": 0.5},
                "symmetry_x": {"type": "boolean", "default": true}}))}),
        json!({"name": "hair_shading",
            "description": "Set the Principled Hair (Chiang, melanin) inputs of a groom's material.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], shade)}),
        json!({"name": "hair_undo",
            "description": "Undo the last hair_style stroke of a groom.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({"node": node}))}),
    ]
}

#[cfg(test)]
#[path = "live_hair_tests.rs"]
mod tests;
