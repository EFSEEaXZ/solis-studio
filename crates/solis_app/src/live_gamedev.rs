//! Live MCP tools for the Game-Ready Asset Pipeline:
//! `decimate_mesh`, `unwrap_uv`, `bake_maps`, `export_game_asset`.
//! All mutating steps go through the Editor's shared `Ctrl+Z` / `Ctrl+Y` history.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use solis_gamedev::{BakeConfig, DecimateConfig, EngineTarget, UvConfig};
use solis_gpu::GpuContext;

use crate::editor::gamedev::AssetProfile;
use crate::editor::Editor;
use crate::live::node_arg;

pub const GAMEDEV_TOOLS: [&str; 5] = [
    "decimate_mesh",
    "unwrap_uv",
    "bake_maps",
    "export_game_asset",
    "run_asset_pipeline",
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

fn decimate_mesh(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let mut cfg = DecimateConfig {
        target_tris: opt_u32(args, "target_tris", 4, 2_000_000)?.unwrap_or(3000) as usize,
        preserve_boundaries: args
            .get("preserve_boundaries")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        sharp_angle_deg: opt_f32(args, "sharp_angle_deg")?
            .unwrap_or(45.0)
            .clamp(1.0, 179.0),
        lock_boundaries: args
            .get("lock_boundaries")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        ..Default::default()
    };
    if let Some(bw) = opt_f32(args, "boundary_weight")? {
        cfg.boundary_weight = f64::from(bw.max(0.0));
    }
    let lods: Option<Vec<usize>> = match args.get("lods").filter(|v| !v.is_null()) {
        Some(v) => {
            let arr = v
                .as_array()
                .context("'lods' must be an array of positive integers")?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let n = item
                    .as_u64()
                    .filter(|&n| (4..=2_000_000).contains(&n))
                    .context("'lods' entries must be integers in 4..=2000000")?;
                out.push(n as usize);
            }
            Some(out)
        }
        None => None,
    };
    let (stats, lod_nodes) = ed
        .decimate_node(i, &cfg, lods.as_deref())
        .map_err(|e| anyhow!(e))?;
    let lod_info: Vec<Value> = lod_nodes
        .iter()
        .filter_map(|&li| {
            let n = ed.graph.nodes.get(li)?;
            let tris = ed
                .graph
                .meshes
                .get(n.mesh)
                .map_or(0, |m| m.indices.len() / 3);
            Some(json!({"index": li, "name": n.name, "triangles": tris}))
        })
        .collect();
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "input_tris": stats.input_tris,
        "output_tris": stats.output_tris,
        "input_verts": stats.input_verts,
        "output_verts": stats.output_verts,
        "collapses": stats.collapses,
        "max_quadric_error": stats.max_quadric_error,
        "elapsed_ms": stats.elapsed_ms,
        "lods": lod_info,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn unwrap_uv(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let tex_size = match opt_u32(args, "texture_size", 64, 4096)? {
        Some(v) => v,
        None => opt_u32(args, "resolution", 64, 4096)?.unwrap_or(1024),
    };
    let cfg = UvConfig {
        texture_size: tex_size,
        margin_px: opt_u32(args, "margin_px", 1, 64)?.unwrap_or(4),
        angle_limit_deg: opt_f32(args, "angle_limit_deg")?
            .unwrap_or(52.0)
            .clamp(15.0, 80.0),
    };
    let stats = ed.unwrap_node_uv(i, &cfg).map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "islands": stats.islands,
        "output_verts": stats.output_verts,
        "output_tris": stats.output_tris,
        "coverage": stats.coverage,
        "texture_size": stats.texture_size,
        "margin_px": stats.margin_px,
        "texel_density_ratio": stats.texel_density_ratio,
        "elapsed_ms": stats.elapsed_ms,
        "undo_steps": ed.history.undo_len(),
    }))
}

/// GPU map baking tool (called from `viewer_live` with the live `GpuContext`).
pub fn bake_maps_tool(ed: &mut Editor, ctx: &GpuContext, args: &Value) -> Result<Value> {
    let low = if args.get("low_node").is_some() {
        node_arg(ed, args, "low_node")?
    } else {
        node_arg(ed, args, "node")?
    };
    let high = if args.get("high_node").is_some_and(|v| !v.is_null()) {
        Some(node_arg(ed, args, "high_node")?)
    } else {
        None
    };
    let res = opt_u32(args, "resolution", 32, 4096)?.unwrap_or(1024);
    let mut cfg = BakeConfig {
        width: opt_u32(args, "width", 32, 4096)?.unwrap_or(res),
        height: opt_u32(args, "height", 32, 4096)?.unwrap_or(res),
        cage_offset: opt_f32(args, "cage_offset")?.filter(|&x| x > 0.0),
        max_ray_dist: opt_f32(args, "max_ray_dist")?.filter(|&x| x > 0.0),
        ao_samples: opt_u32(args, "ao_samples", 1, 256)?.unwrap_or(64),
        ao_radius: opt_f32(args, "ao_radius")?.filter(|&x| x > 0.0),
        curvature_radius: opt_f32(args, "curvature_radius")?.filter(|&x| x > 0.0),
        curvature_strength: opt_f32(args, "curvature_strength")?.filter(|&x| x > 0.0),
        supersample: opt_u32(args, "supersample", 1, 2)?.unwrap_or(2),
        margin_px: opt_u32(args, "margin_px", 1, 64)?.unwrap_or(4),
        seed: opt_u32(args, "seed", 0, u32::MAX)?.unwrap_or(0),
        ..Default::default()
    };
    if let Some(arr) = args.get("maps").and_then(Value::as_array) {
        for item in arr {
            if let Some(m) = item.as_str() {
                match m.trim().to_ascii_lowercase().replace('-', "_").as_str() {
                    "height" | "displacement" => cfg.bake_height = true,
                    "thickness" | "sss" => cfg.bake_thickness = true,
                    "bent_normal" | "bentnormal" => cfg.bake_bent_normal = true,
                    "position" | "pos" => cfg.bake_position = true,
                    "color_id" | "material_id" | "id" => cfg.bake_color_id = true,
                    _ => {}
                }
            }
        }
    }
    let stats = ed
        .bake_node_maps(ctx, low, high, &cfg)
        .map_err(|e| anyhow!(e))?;
    let mut saved_dir = None;
    if let Some(dir) = args.get("save_dir").and_then(Value::as_str) {
        let norm_slot = ed
            .graph
            .materials
            .get(ed.graph.nodes[low].material as usize)
            .and_then(|m| m.normal_tex);
        if let Some(baked) = norm_slot.and_then(|s| ed.gamedev.baked.get(&(low, s))) {
            baked.save_pngs(Path::new(dir))?;
            saved_dir = Some(dir.to_owned());
        }
    }
    Ok(json!({
        "node": ed.graph.nodes[low].name,
        "width": stats.width,
        "height": stats.height,
        "covered_texels": stats.covered_texels,
        "coverage": stats.coverage,
        "high_tris": stats.high_tris,
        "low_tris": stats.low_tris,
        "cage_offset": stats.cage_offset,
        "ao_samples": stats.ao_samples,
        "dilation_passes": stats.dilation_passes,
        "elapsed_ms": stats.elapsed_ms,
        "saved_dir": saved_dir,
        "undo_steps": ed.history.undo_len(),
    }))
}

/// 1-click end-to-end game asset pipeline (GPU tool dispatched from `viewer_live`).
pub fn run_asset_pipeline_tool(ed: &mut Editor, ctx: &GpuContext, args: &Value) -> Result<Value> {
    let node = node_arg(ed, args, "node")?;
    let p_str = args
        .get("profile")
        .and_then(Value::as_str)
        .unwrap_or("prop");
    let profile = AssetProfile::parse(p_str)
        .with_context(|| format!("unknown profile '{p_str}' (prop|hero|environment|mobile)"))?;
    let export_glb = args
        .get("export_glb")
        .and_then(Value::as_str)
        .map(Path::new);
    let pack_dir = args.get("pack_dir").and_then(Value::as_str).map(Path::new);
    let target = args
        .get("engine")
        .and_then(Value::as_str)
        .and_then(EngineTarget::parse)
        .unwrap_or(EngineTarget::GltfGodot);
    let aspect = opt_f32(args, "aspect")?.unwrap_or(16.0 / 9.0).max(0.1);
    let r = ed
        .run_asset_pipeline(ctx, node, profile, export_glb, pack_dir, target, aspect)
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[node].name,
        "profile": r.profile.name(),
        "output_tris": r.output_tris,
        "lod_count": r.lod_count,
        "uv_islands": r.uv_islands,
        "resolution": r.resolution,
        "hull_count": r.hull_count,
        "glb_bytes": r.glb_bytes,
        "pack_files": r.pack_files,
    }))
}

fn export_game_asset(ed: &Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let path = args
        .get("path")
        .and_then(Value::as_str)
        .context("missing 'path' (.glb output path)")?;
    let save_maps_dir = args.get("save_maps_dir").and_then(Value::as_str);
    let include_lods = args
        .get("include_lods")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let aspect = opt_f32(args, "aspect")?.unwrap_or(16.0 / 9.0).max(0.1);
    let (bytes, extras) = ed
        .export_game_asset(
            i,
            Path::new(path),
            save_maps_dir.map(Path::new),
            include_lods,
            aspect,
        )
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "path": path,
        "bytes": bytes,
        "extras": extras,
    }))
}

/// CPU-only gamedev tools; `bake_maps` returns `None` so `viewer_live` runs it on the GPU.
pub fn gamedev_tool(ed: &mut Editor, tool: &str, args: &Value) -> Option<Result<Value>> {
    Some(match tool {
        "decimate_mesh" => decimate_mesh(ed, args),
        "unwrap_uv" => unwrap_uv(ed, args),
        "export_game_asset" => export_game_asset(ed, args),
        _ => return None,
    })
}

/// JSON schemas of the live game-ready asset tools.
pub fn gamedev_schemas(node: &Value) -> Vec<Value> {
    use crate::mcp::obj_schema;
    vec![
        json!({
            "name": "decimate_mesh",
            "description": "QEM decimation of a mesh toward target_tris with boundary/sharp-edge preservation and optional LOD chain (e.g. [4000, 1500, 500]). Remembers the original high-poly mesh for subsequent bake_maps. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "target_tris": {"type": "integer", "default": 3000},
                "preserve_boundaries": {"type": "boolean", "default": true},
                "sharp_angle_deg": {"type": "number", "default": 45.0},
                "lock_boundaries": {"type": "boolean", "default": false},
                "lods": {"type": "array", "items": {"type": "integer"}, "description": "Optional LOD triangle targets, e.g. [4000, 1500, 500]"}
            }))
        }),
        json!({
            "name": "unwrap_uv",
            "description": "Auto-UV unwrap a mesh into [0, 1]^2 with LSCM charts, uniform texel density, honest pixel padding and MikkTSpace tangents. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "texture_size": {"type": "integer", "default": 1024},
                "margin_px": {"type": "integer", "default": 4},
                "angle_limit_deg": {"type": "number", "default": 52.0}
            }))
        }),
        json!({
            "name": "bake_maps",
            "description": "GPU-bake Tangent-Space Normal (MikkTSpace), Ambient Occlusion and Curvature maps from a high-poly mesh onto a UV-unwrapped low-poly node. Attaches Normal + AO textures to the node's Principled material. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "high_node": {"type": ["string", "integer", "null"], "description": "Optional explicit high-poly node; defaults to the pre-decimation mesh of `node`"},
                "resolution": {"type": "integer", "default": 1024},
                "cage_offset": {"type": "number", "description": "Optional cage ray offset in metres (auto if omitted)"},
                "ao_samples": {"type": "integer", "default": 64},
                "ao_radius": {"type": "number"},
                "curvature_radius": {"type": "number"},
                "curvature_strength": {"type": "number"},
                "supersample": {"type": "integer", "default": 2},
                "margin_px": {"type": "integer", "default": 4},
                "maps": {"type": "array", "items": {"type": "string", "enum": ["height", "thickness", "bent_normal", "position", "color_id"]}, "description": "Optional extra maps to bake in the same pass"},
                "save_dir": {"type": "string", "description": "Optional directory to also write baked PNGs and baked_sheet.png"}
            }))
        }),
        json!({
            "name": "run_asset_pipeline",
            "description": "1-click asset pipeline (prop|hero|environment|mobile): Decimate + LODs + Auto-UV + GPU Bake + Smart PBR + Colliders + optional .glb and Engine Texture Pack export.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "profile": {"type": "string", "enum": ["prop", "hero", "environment", "mobile"], "default": "prop"},
                "export_glb": {"type": "string"},
                "pack_dir": {"type": "string"},
                "engine": {"type": "string", "enum": ["godot", "unity", "unreal"], "default": "godot"}
            }))
        }),
        json!({
            "name": "export_game_asset",
            "description": "Export a game-ready binary glTF (.glb) containing low-poly mesh, UVs, MikkTSpace tangents and embedded PNG Normal/AO textures.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "path"], json!({
                "node": node,
                "path": {"type": "string", "description": "Output .glb file path"},
                "save_maps_dir": {"type": "string", "description": "Optional directory to dump baked PNG maps"},
                "include_lods": {"type": "boolean", "default": false}
            }))
        }),
    ]
}

#[cfg(test)]
#[path = "live_gamedev_tests.rs"]
mod tests;
