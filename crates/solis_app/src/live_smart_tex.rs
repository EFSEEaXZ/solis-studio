//! Live MCP tools for Smart Materials & GPU Procedural PBR Texturing:
//! `apply_smart_material`, `set_material_layers`, `bake_smart_textures`, `export_textured_glb`.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use solis_core::glam::{Vec2, Vec3};
use solis_gamedev::{
    EngineTarget, MaterialStack, PaintBlend, PaintBrush, SmartPreset, SmartTexConfig, StampKind,
};
use solis_gpu::GpuContext;

use crate::editor::Editor;
use crate::live::node_arg;

pub const SMART_TEX_TOOLS: [&str; 9] = [
    "apply_smart_material",
    "set_material_layers",
    "bake_smart_textures",
    "export_textured_glb",
    "export_texture_pack",
    "paint_pbr_dab",
    "paint_fill_island",
    "paint_sample",
    "paint_clear_canvas",
];

fn opt_u32(args: &Value, key: &str, lo: u32, hi: u32) -> Result<Option<u32>> {
    let Some(v) = args.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let n = v
        .as_u64()
        .and_then(|x| u32::try_from(x).ok())
        .with_context(|| format!("'{key}' must be an integer in {lo}..={hi}"))?;
    if !(lo..=hi).contains(&n) {
        bail!("'{key}' must be in {lo}..={hi}, got {n}");
    }
    Ok(Some(n))
}

fn opt_f32(args: &Value, key: &str) -> Result<Option<f32>> {
    let Some(v) = args.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let x = v
        .as_f64()
        .map(|f| f as f32)
        .filter(|f| f.is_finite())
        .with_context(|| format!("'{key}' must be a finite number"))?;
    Ok(Some(x))
}

fn apply_smart_material(ed: &mut Editor, args: &Value) -> Result<Value> {
    let node = node_arg(ed, args, "node")?;
    let preset_str = args.get("preset").and_then(Value::as_str).context(
        "missing 'preset' (worn_steel|mossy_stone|painted_armor|stylized_wood|organic_leather)",
    )?;
    let preset = SmartPreset::parse(preset_str)
        .with_context(|| format!("unknown smart material preset '{preset_str}'"))?;
    let edge_wear = opt_f32(args, "edge_wear")?.unwrap_or(1.0).clamp(0.0, 2.0);
    let dirt = opt_f32(args, "dirt")?.unwrap_or(1.0).clamp(0.0, 2.0);
    let grunge = opt_f32(args, "grunge")?.unwrap_or(1.0).clamp(0.0, 2.0);
    let stack = ed
        .apply_smart_material(node, preset, edge_wear, dirt, grunge)
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[node].name,
        "preset": preset.name(),
        "layers": stack.layers.len(),
        "edge_wear": edge_wear,
        "dirt": dirt,
        "grunge": grunge,
    }))
}

fn set_material_layers(ed: &mut Editor, args: &Value) -> Result<Value> {
    let node = node_arg(ed, args, "node")?;
    let stack: MaterialStack = if let Some(sv) = args.get("stack").filter(|v| !v.is_null()) {
        serde_json::from_value(sv.clone()).context("invalid 'stack' JSON")?
    } else if let Some(lv) = args.get("layers").filter(|v| !v.is_null()) {
        let mut s = ed.smart_tex.stacks.get(&node).cloned().unwrap_or_default();
        s.layers = serde_json::from_value(lv.clone()).context("invalid 'layers' JSON")?;
        if let Some(name) = args.get("name").and_then(Value::as_str) {
            s.name = name.to_owned();
        }
        if let Some(seed) = opt_u32(args, "seed", 0, u32::MAX)? {
            s.seed = seed;
        }
        if let Some(ms) = opt_f32(args, "micro_normal_strength")? {
            s.micro_normal_strength = ms.clamp(0.0, 4.0);
        }
        if let Some(ao) = opt_f32(args, "ao_cavity_darken")? {
            s.ao_cavity_darken = ao.clamp(0.0, 1.0);
        }
        s
    } else {
        bail!("provide either 'stack' or 'layers'");
    };
    let count = stack.layers.len();
    let name = stack.name.clone();
    ed.set_smart_material_layers(node, stack)
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[node].name,
        "stack_name": name,
        "layers": count,
    }))
}

/// GPU Smart PBR baking tool (called from `viewer_live` with the live `GpuContext`).
pub fn bake_smart_textures_tool(ed: &mut Editor, ctx: &GpuContext, args: &Value) -> Result<Value> {
    let node = node_arg(ed, args, "node")?;
    if let Some(preset_str) = args.get("preset").and_then(Value::as_str) {
        let preset = SmartPreset::parse(preset_str)
            .with_context(|| format!("unknown smart material preset '{preset_str}'"))?;
        let ew = opt_f32(args, "edge_wear")?.unwrap_or(ed.smart_tex.edge_wear);
        let dt = opt_f32(args, "dirt")?.unwrap_or(ed.smart_tex.dirt);
        let gr = opt_f32(args, "grunge")?.unwrap_or(ed.smart_tex.grunge);
        ed.apply_smart_material(node, preset, ew, dt, gr)
            .map_err(|e| anyhow!(e))?;
    }
    let res = opt_u32(args, "resolution", 32, 4096)?.unwrap_or(1024);
    let cfg = SmartTexConfig {
        width: opt_u32(args, "width", 32, 4096)?.unwrap_or(res),
        height: opt_u32(args, "height", 32, 4096)?.unwrap_or(res),
        margin_px: opt_u32(args, "margin_px", 1, 64)?.unwrap_or(4),
    };
    let apply = args
        .get("apply_to_viewport")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let stats = ed
        .bake_smart_textures_node(ctx, node, &cfg, apply)
        .map_err(|e| anyhow!(e))?;

    let mut saved_dir = None;
    if let Some(dir) = args.get("save_dir").and_then(Value::as_str) {
        if let Some(pbr) = ed.smart_tex.latest_pbr.get(&node) {
            pbr.save_pngs(Path::new(dir))?;
            saved_dir = Some(dir.to_owned());
        }
    }

    Ok(json!({
        "node": ed.graph.nodes[node].name,
        "width": stats.width,
        "height": stats.height,
        "layers": stats.layers,
        "covered_texels": stats.covered_texels,
        "dilation_passes": stats.dilation_passes,
        "elapsed_ms": stats.elapsed_ms,
        "applied_to_viewport": apply,
        "saved_dir": saved_dir,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn export_textured_glb(ed: &Editor, args: &Value) -> Result<Value> {
    let node = node_arg(ed, args, "node")?;
    let path = args
        .get("path")
        .and_then(Value::as_str)
        .context("missing 'path' (.glb output path)")?;
    let save_maps_dir = args.get("save_maps_dir").and_then(Value::as_str);
    let aspect = opt_f32(args, "aspect")?.unwrap_or(16.0 / 9.0).max(0.1);
    let (bytes, animated) = ed
        .export_textured_glb_node(node, Path::new(path), save_maps_dir.map(Path::new), aspect)
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[node].name,
        "path": path,
        "bytes": bytes,
        "animated": animated,
    }))
}

fn export_texture_pack(ed: &Editor, args: &Value) -> Result<Value> {
    let node = node_arg(ed, args, "node")?;
    let dir = args
        .get("dir")
        .and_then(Value::as_str)
        .context("missing 'dir' output directory")?;
    let eng_str = args
        .get("engine")
        .and_then(Value::as_str)
        .unwrap_or("godot");
    let target = EngineTarget::parse(eng_str)
        .with_context(|| format!("unknown engine '{eng_str}' (godot|unity|unreal)"))?;
    let files = ed
        .export_engine_pack_node(node, target, Path::new(dir))
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[node].name,
        "engine": target.name(),
        "files": files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
    }))
}

fn opt_vec3(args: &Value, key: &str) -> Result<Option<Vec3>> {
    let Some(v) = args.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let a = v
        .as_array()
        .filter(|a| a.len() == 3)
        .with_context(|| format!("'{key}' must be [x, y, z]"))?;
    let mut f = [0.0f32; 3];
    for (i, item) in a.iter().enumerate() {
        let x = item
            .as_f64()
            .map(|x| x as f32)
            .filter(|x| x.is_finite())
            .with_context(|| format!("'{key}[{i}]' must be finite"))?;
        f[i] = x;
    }
    Ok(Some(Vec3::from(f)))
}

fn parse_paint_brush(args: &Value, default_brush: PaintBrush) -> Result<PaintBrush> {
    let mut b = default_brush;
    if let Some(c) = opt_vec3(args, "color")? {
        b.color = c.clamp(Vec3::ZERO, Vec3::ONE).to_array();
    }
    if let Some(v) = opt_f32(args, "metallic")? {
        b.metallic = v.clamp(0.0, 1.0);
    }
    if let Some(v) = opt_f32(args, "roughness")? {
        b.roughness = v.clamp(0.04, 1.0);
    }
    if let Some(v) = opt_f32(args, "height")? {
        b.height = v.clamp(0.0, 1.0);
    }
    if let Some(v) = args.get("paint_color").and_then(Value::as_bool) {
        b.paint_color = v;
    }
    if let Some(v) = args.get("paint_metallic").and_then(Value::as_bool) {
        b.paint_metallic = v;
    }
    if let Some(v) = args.get("paint_roughness").and_then(Value::as_bool) {
        b.paint_roughness = v;
    }
    if let Some(v) = args.get("paint_height").and_then(Value::as_bool) {
        b.paint_height = v;
    }
    if let Some(v) = opt_f32(args, "radius")? {
        b.radius = v.clamp(0.002, 5.0);
    }
    if let Some(v) = opt_f32(args, "hardness")? {
        b.hardness = v.clamp(0.0, 1.0);
    }
    if let Some(v) = opt_f32(args, "strength")? {
        b.strength = v.clamp(0.0, 1.0);
    }
    if let Some(s) = args.get("blend").and_then(Value::as_str) {
        b.blend = PaintBlend::parse(s)
            .with_context(|| format!("unknown blend '{s}' (normal|multiply|overlay|add|erase)"))?;
    }
    if let Some(s) = args.get("stamp").and_then(Value::as_str) {
        b.stamp = StampKind::parse(s).with_context(|| {
            format!("unknown stamp '{s}' (soft|hard|scratch|bolt|weld|crack|grunge)")
        })?;
    }
    if let Some(deg) = opt_f32(args, "angle_deg")? {
        b.angle_rad = deg.to_radians();
    }
    if let Some(sym) = args.get("sym_x").and_then(Value::as_bool) {
        b.sym_x = sym;
    }
    Ok(b)
}

fn paint_pbr_dab(ed: &mut Editor, args: &Value) -> Result<Value> {
    let node = node_arg(ed, args, "node")?;
    if let Some(res) = opt_u32(args, "resolution", 256, 2048)? {
        ed.tex_paint.resolution = res;
    }
    if let Some(hs) = opt_f32(args, "height_strength")? {
        ed.tex_paint.height_strength = hs.clamp(0.0, 12.0);
    }
    let pos = opt_vec3(args, "position")?.context("missing 'position' [x, y, z]")?;
    let is_local = args.get("local").and_then(Value::as_bool).unwrap_or(false);
    let inv = ed.graph.nodes[node].transform.matrix().inverse();
    let local_p = if is_local {
        pos
    } else {
        inv.transform_point3(pos)
    };
    let local_n = if let Some(n) = opt_vec3(args, "normal")? {
        if is_local {
            n.normalize_or(Vec3::Y)
        } else {
            inv.transform_vector3(n).normalize_or(Vec3::Y)
        }
    } else {
        local_p.normalize_or(Vec3::Y)
    };
    let brush = parse_paint_brush(args, ed.tex_paint.brush)?;
    let painted = ed
        .paint_pbr_dab_local(node, local_p, local_n, brush)
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[node].name,
        "painted_texels": painted,
        "stamp": brush.stamp.label(),
        "blend": brush.blend.label(),
        "sym_x": brush.sym_x,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn paint_fill_island(ed: &mut Editor, args: &Value) -> Result<Value> {
    let node = node_arg(ed, args, "node")?;
    if let Some(res) = opt_u32(args, "resolution", 256, 2048)? {
        ed.tex_paint.resolution = res;
    }
    if let Some(hs) = opt_f32(args, "height_strength")? {
        ed.tex_paint.height_strength = hs.clamp(0.0, 12.0);
    }
    let island = opt_u32(args, "island", 0, 100_000)?.map(|i| i as usize);
    let brush = parse_paint_brush(args, ed.tex_paint.brush)?;
    let filled = ed
        .paint_pbr_fill_island(node, island, brush)
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[node].name,
        "island": island,
        "filled_texels": filled,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn paint_sample(ed: &mut Editor, args: &Value) -> Result<Value> {
    let node = node_arg(ed, args, "node")?;
    let uv = args
        .get("uv")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 2)
        .context("missing 'uv' [u, v]")?;
    let u = uv[0].as_f64().context("'uv[0]' must be number")? as f32;
    let v = uv[1].as_f64().context("'uv[1]' must be number")? as f32;
    let s = ed
        .paint_pbr_sample_uv(node, Vec2::new(u, v))
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[node].name,
        "uv": [u, v],
        "color": s.color,
        "metallic": s.metallic,
        "roughness": s.roughness,
        "height": s.height,
    }))
}

fn paint_clear_canvas(ed: &mut Editor, args: &Value) -> Result<Value> {
    let node = node_arg(ed, args, "node")?;
    ed.paint_pbr_clear(node).map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[node].name,
        "cleared": true,
        "undo_steps": ed.history.undo_len(),
    }))
}

/// CPU-side smart texture tools; `bake_smart_textures` returns `None` for GPU dispatch in `viewer_live`.
pub fn smart_tex_tool(ed: &mut Editor, tool: &str, args: &Value) -> Option<Result<Value>> {
    Some(match tool {
        "apply_smart_material" => apply_smart_material(ed, args),
        "set_material_layers" => set_material_layers(ed, args),
        "export_textured_glb" => export_textured_glb(ed, args),
        "export_texture_pack" => export_texture_pack(ed, args),
        "paint_pbr_dab" => paint_pbr_dab(ed, args),
        "paint_fill_island" => paint_fill_island(ed, args),
        "paint_sample" => paint_sample(ed, args),
        "paint_clear_canvas" => paint_clear_canvas(ed, args),
        _ => return None,
    })
}

pub fn smart_tex_schemas(node: &Value) -> Vec<Value> {
    use crate::mcp::obj_schema;
    vec![
        json!({
            "name": "apply_smart_material",
            "description": "Assign a Smart Material preset (worn_steel, mossy_stone, painted_armor, stylized_wood, organic_leather) with optional edge_wear/dirt/grunge multipliers to a node.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "preset"], json!({
                "node": node,
                "preset": {"type": "string", "enum": ["worn_steel", "mossy_stone", "painted_armor", "stylized_wood", "organic_leather"]},
                "edge_wear": {"type": "number", "default": 1.0},
                "dirt": {"type": "number", "default": 1.0},
                "grunge": {"type": "number", "default": 1.0}
            }))
        }),
        json!({
            "name": "set_material_layers",
            "description": "Set a custom layered Smart Material stack (full MaterialStack in `stack` or layer array in `layers`) on a node.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "stack": {"type": "object", "description": "Full MaterialStack JSON"},
                "layers": {"type": "array", "items": {"type": "object"}, "description": "Array of MaterialLayer JSON objects"},
                "name": {"type": "string"},
                "seed": {"type": "integer"},
                "micro_normal_strength": {"type": "number"},
                "ao_cavity_darken": {"type": "number"}
            }))
        }),
        json!({
            "name": "bake_smart_textures",
            "description": "Generate GPU procedural PBR textures (BaseColor sRGB, MetallicRoughness G=R/B=M, RNM Normal, AO) with edge dilation and attach them to the viewport material. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "preset": {"type": "string", "description": "Optional preset override before baking"},
                "resolution": {"type": "integer", "default": 1024},
                "margin_px": {"type": "integer", "default": 4},
                "apply_to_viewport": {"type": "boolean", "default": true},
                "save_dir": {"type": "string", "description": "Optional directory to dump PNG maps and pbr_sheet_2x2.png"}
            }))
        }),
        json!({
            "name": "export_textured_glb",
            "description": "Export a textured game-ready .glb with embedded glTF 2.0 PBR maps (and skeleton + animations if rigged).",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "path"], json!({
                "node": node,
                "path": {"type": "string"},
                "save_maps_dir": {"type": "string"}
            }))
        }),
        json!({
            "name": "export_texture_pack",
            "description": "Export channel-packed PBR textures for Godot/glTF (ORM+Normal_GL), Unity URP (MaskMap+Normal_GL) or Unreal Engine (ORM+Normal_DX).",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "dir"], json!({
                "node": node,
                "dir": {"type": "string"},
                "engine": {"type": "string", "enum": ["godot", "unity", "unreal"], "default": "godot"}
            }))
        }),
        json!({
            "name": "paint_pbr_dab",
            "description": "Paint a 3D multi-channel PBR dab (Albedo, Metallic, Roughness, Height -> Normal) onto a UV-mapped mesh with procedural stamps (soft, hard, scratch, bolt, weld, crack, grunge), blend modes and X-symmetry. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "position"], json!({
                "node": node,
                "position": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "normal": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "local": {"type": "boolean", "default": false},
                "color": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "metallic": {"type": "number"},
                "roughness": {"type": "number"},
                "height": {"type": "number"},
                "height_strength": {"type": "number"},
                "paint_color": {"type": "boolean"},
                "paint_metallic": {"type": "boolean"},
                "paint_roughness": {"type": "boolean"},
                "paint_height": {"type": "boolean"},
                "radius": {"type": "number"},
                "hardness": {"type": "number"},
                "strength": {"type": "number"},
                "blend": {"type": "string", "enum": ["normal", "multiply", "overlay", "add", "erase"]},
                "stamp": {"type": "string", "enum": ["soft", "hard", "scratch", "bolt", "weld", "crack", "grunge"]},
                "angle_deg": {"type": "number"},
                "sym_x": {"type": "boolean"},
                "resolution": {"type": "integer", "default": 1024}
            }))
        }),
        json!({
            "name": "paint_fill_island",
            "description": "Flood-fill one UV island (or all islands if `island` omitted) of a mesh's 3D PBR paint canvas. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "island": {"type": "integer"},
                "color": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "metallic": {"type": "number"},
                "roughness": {"type": "number"},
                "height": {"type": "number"},
                "paint_color": {"type": "boolean"},
                "paint_metallic": {"type": "boolean"},
                "paint_roughness": {"type": "boolean"},
                "paint_height": {"type": "boolean"},
                "strength": {"type": "number"},
                "blend": {"type": "string", "enum": ["normal", "multiply", "overlay", "add", "erase"]},
                "resolution": {"type": "integer", "default": 1024}
            }))
        }),
        json!({
            "name": "paint_sample",
            "description": "Sample painted PBR channels (Albedo, Metallic, Roughness, Height) at a UV coordinate [u, v].",
            "annotations": {"readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "uv"], json!({
                "node": node,
                "uv": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
            }))
        }),
        json!({
            "name": "paint_clear_canvas",
            "description": "Reset a node's 3D PBR paint canvas back to its base material / Smart PBR maps. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({"node": node}))
        }),
    ]
}

#[cfg(test)]
#[path = "live_smart_tex_tests.rs"]
mod tests;
