//! Live MCP tools for Smart Materials & GPU Procedural PBR Texturing:
//! `apply_smart_material`, `set_material_layers`, `bake_smart_textures`, `export_textured_glb`.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use solis_gamedev::{EngineTarget, MaterialStack, SmartPreset, SmartTexConfig};
use solis_gpu::GpuContext;

use crate::editor::Editor;
use crate::live::node_arg;

pub const SMART_TEX_TOOLS: [&str; 5] = [
    "apply_smart_material",
    "set_material_layers",
    "bake_smart_textures",
    "export_textured_glb",
    "export_texture_pack",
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

/// CPU-side smart texture tools; `bake_smart_textures` returns `None` for GPU dispatch in `viewer_live`.
pub fn smart_tex_tool(ed: &mut Editor, tool: &str, args: &Value) -> Option<Result<Value>> {
    Some(match tool {
        "apply_smart_material" => apply_smart_material(ed, args),
        "set_material_layers" => set_material_layers(ed, args),
        "export_textured_glb" => export_textured_glb(ed, args),
        "export_texture_pack" => export_texture_pack(ed, args),
        _ => return None,
    })
}

fn tool(name: &str, description: &str, required: &[&str], props: Value) -> Value {
    json!({"name": name, "description": description,
        "inputSchema": {"type": "object", "required": required, "properties": props}})
}

pub fn smart_tex_schemas(node: &Value) -> Vec<Value> {
    vec![
        tool(
            "apply_smart_material",
            "Assign a Smart Material preset (worn_steel, mossy_stone, painted_armor, stylized_wood, organic_leather) with optional edge_wear/dirt/grunge multipliers to a node.",
            &["node", "preset"],
            json!({
                "node": node,
                "preset": {"type": "string", "enum": ["worn_steel", "mossy_stone", "painted_armor", "stylized_wood", "organic_leather"]},
                "edge_wear": {"type": "number", "default": 1.0},
                "dirt": {"type": "number", "default": 1.0},
                "grunge": {"type": "number", "default": 1.0}
            }),
        ),
        tool(
            "set_material_layers",
            "Set a custom layered Smart Material stack (full MaterialStack in `stack` or layer array in `layers`) on a node.",
            &["node"],
            json!({
                "node": node,
                "stack": {"type": "object", "description": "Full MaterialStack JSON"},
                "layers": {"type": "array", "items": {"type": "object"}, "description": "Array of MaterialLayer JSON objects"},
                "name": {"type": "string"},
                "seed": {"type": "integer"},
                "micro_normal_strength": {"type": "number"},
                "ao_cavity_darken": {"type": "number"}
            }),
        ),
        tool(
            "bake_smart_textures",
            "Generate GPU procedural PBR textures (BaseColor sRGB, MetallicRoughness G=R/B=M, RNM Normal, AO) with edge dilation and attach them to the viewport material. One undo step.",
            &["node"],
            json!({
                "node": node,
                "preset": {"type": "string", "description": "Optional preset override before baking"},
                "resolution": {"type": "integer", "default": 1024},
                "margin_px": {"type": "integer", "default": 4},
                "apply_to_viewport": {"type": "boolean", "default": true},
                "save_dir": {"type": "string", "description": "Optional directory to dump PNG maps and pbr_sheet_2x2.png"}
            }),
        ),
        tool(
            "export_textured_glb",
            "Export a textured game-ready .glb with embedded glTF 2.0 PBR maps (and skeleton + animations if rigged).",
            &["node", "path"],
            json!({
                "node": node,
                "path": {"type": "string"},
                "save_maps_dir": {"type": "string"}
            }),
        ),
        tool(
            "export_texture_pack",
            "Export channel-packed PBR textures for Godot/glTF (ORM+Normal_GL), Unity URP (MaskMap+Normal_GL) or Unreal Engine (ORM+Normal_DX).",
            &["node", "dir"],
            json!({
                "node": node,
                "dir": {"type": "string"},
                "engine": {"type": "string", "enum": ["godot", "unity", "unreal"], "default": "godot"}
            }),
        ),
    ]
}

#[cfg(test)]
#[path = "live_smart_tex_tests.rs"]
mod tests;
