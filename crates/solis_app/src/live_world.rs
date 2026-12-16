//! Live MCP tools for the Environment & Level Kit: `generate_terrain`, `erode_terrain`,
//! `scatter_props`, `generate_level_blockout`, `export_world_glb` (all Undo/Redo tracked).

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use solis_world::{
    BiomePreset, BlockoutConfig, BlockoutPreset, ErosionConfig, PropKind, ScatterConfig,
    TerrainConfig,
};

use crate::editor::world::parse_splat_channel;
use crate::editor::Editor;
use crate::live::node_arg;

pub const WORLD_TOOLS: [&str; 5] = [
    "generate_terrain",
    "erode_terrain",
    "scatter_props",
    "generate_level_blockout",
    "export_world_glb",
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

fn opt_vec2(args: &Value, key: &str) -> Result<Option<[f32; 2]>> {
    let Some(v) = args.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let arr: Vec<f32> = v
        .as_array()
        .with_context(|| format!("'{key}' must be [x, z]"))?
        .iter()
        .map(|x| {
            x.as_f64()
                .map(|f| f as f32)
                .filter(|f| f.is_finite())
                .context("coordinate must be finite")
        })
        .collect::<Result<_>>()?;
    let xz: [f32; 2] = arr
        .try_into()
        .map_err(|_| anyhow!("'{key}' must have 2 elements"))?;
    Ok(Some(xz))
}

fn generate_terrain_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let preset = match args.get("preset").and_then(Value::as_str) {
        Some(s) => BiomePreset::parse(s).with_context(|| {
            format!("unknown biome preset '{s}' (alpine|canyon|highland|volcanic|archipelago)")
        })?,
        None => ed.world.biome,
    };
    let res = opt_u32(args, "resolution", 16, 512)?.unwrap_or(ed.world.terrain_res) as usize;
    let size = opt_f32(args, "size")?
        .unwrap_or(ed.world.terrain_size)
        .max(4.0);
    let size_xz = opt_vec2(args, "size_xz")?.unwrap_or([size, size]);
    let cfg = TerrainConfig {
        preset,
        seed: args
            .get("seed")
            .and_then(Value::as_u64)
            .unwrap_or(ed.world.seed),
        width: res,
        depth: res,
        size_xz,
        height_scale: opt_f32(args, "height_scale")?
            .unwrap_or(ed.world.height_scale)
            .clamp(0.5, 200.0),
        base_frequency: opt_f32(args, "frequency")?.unwrap_or(1.8).clamp(0.2, 8.0),
        octaves: opt_u32(args, "octaves", 1, 10)?.unwrap_or(6),
        warp_strength: opt_f32(args, "warp")?.unwrap_or(0.25).clamp(0.0, 1.5),
    };
    let tex_res = opt_u32(args, "tex_resolution", 64, 2048)?.unwrap_or(ed.world.tex_res);
    let st = ed.generate_terrain(&cfg, tex_res).map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[st.node].name,
        "preset": preset.name(),
        "seed": cfg.seed,
        "resolution": res,
        "vertices": st.vertices,
        "triangles": st.triangles,
        "min_height": st.min_height,
        "max_height": st.max_height,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn erode_terrain_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let cfg = ErosionConfig {
        seed: args
            .get("seed")
            .and_then(Value::as_u64)
            .unwrap_or(ed.world.seed.wrapping_add(1000)),
        droplets: opt_u32(args, "droplets", 0, 500_000)?.unwrap_or(ed.world.hydraulic_drops)
            as usize,
        thermal_iterations: opt_u32(args, "thermal_iters", 0, 250)?
            .unwrap_or(ed.world.thermal_iters) as usize,
        talus_angle_deg: opt_f32(args, "talus_angle_deg")?
            .unwrap_or(ed.world.talus_angle_deg)
            .clamp(10.0, 80.0),
        erode_speed: opt_f32(args, "erode_speed")?
            .unwrap_or(0.28)
            .clamp(0.0, 1.0),
        deposit_speed: opt_f32(args, "deposit_speed")?
            .unwrap_or(0.30)
            .clamp(0.0, 1.0),
        ..Default::default()
    };
    let tex_res = opt_u32(args, "tex_resolution", 64, 2048)?.unwrap_or(ed.world.tex_res);
    let st = ed.erode_terrain(&cfg, tex_res).map_err(|e| anyhow!(e))?;
    Ok(json!({
        "droplets": st.droplets,
        "thermal_iterations": st.thermal_iterations,
        "mean_abs_delta": st.mean_abs_delta,
        "max_abs_delta": st.max_abs_delta,
        "min_height": st.min_height,
        "max_height": st.max_height,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn scatter_props_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let custom_node = if args.get("node").is_some_and(|v| !v.is_null()) {
        Some(node_arg(ed, args, "node")?)
    } else {
        None
    };
    let kind = match args.get("kind").and_then(Value::as_str) {
        Some(s) => Some(PropKind::parse(s).with_context(|| {
            format!("unknown prop kind '{s}' (boulder|pine_tree|ruined_pillar|crate|barrel)")
        })?),
        None if custom_node.is_none() => Some(ed.world.scatter_kind),
        None => None,
    };
    let biome_mask = match args.get("biome").and_then(Value::as_str) {
        Some(s) => Some(
            parse_splat_channel(s)
                .with_context(|| format!("unknown biome channel '{s}' (grass|rock|sand|snow)"))?,
        ),
        None => None,
    };
    let s_min = opt_f32(args, "scale_min")?.unwrap_or(0.80).clamp(0.1, 10.0);
    let s_max = opt_f32(args, "scale_max")?.unwrap_or(1.30).max(s_min);
    let cfg = ScatterConfig {
        seed: args
            .get("seed")
            .and_then(Value::as_u64)
            .unwrap_or(ed.world.seed.wrapping_add(77)),
        min_distance: opt_f32(args, "min_distance")?
            .unwrap_or(ed.world.scatter_min_dist)
            .max(0.25),
        max_count: opt_u32(args, "max_count", 1, 2000)?.unwrap_or(ed.world.scatter_count) as usize,
        min_height_frac: opt_f32(args, "min_height")?.unwrap_or(0.05).clamp(0.0, 1.0),
        max_height_frac: opt_f32(args, "max_height")?.unwrap_or(0.92).clamp(0.0, 1.0),
        max_slope_deg: opt_f32(args, "max_slope_deg")?
            .unwrap_or(ed.world.scatter_max_slope)
            .clamp(0.0, 85.0),
        biome_mask,
        min_biome_weight: opt_f32(args, "min_biome_weight")?
            .unwrap_or(0.25)
            .clamp(0.0, 1.0),
        align_to_normal: opt_f32(args, "align_to_normal")?
            .unwrap_or(0.35)
            .clamp(0.0, 1.0),
        scale_range: [s_min, s_max],
        sink_offset: opt_f32(args, "sink_offset")?
            .unwrap_or(0.06)
            .clamp(0.0, 2.0),
        ..Default::default()
    };
    let st = ed
        .scatter_world_props(kind, custom_node, cfg)
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "spawned": st.spawned,
        "prototype_mesh": st.prototype_mesh,
        "min_distance": st.min_distance,
        "max_slope_deg": st.max_slope_deg,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn generate_level_blockout_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let preset = match args.get("preset").and_then(Value::as_str) {
        Some(s) => BlockoutPreset::parse(s)
            .with_context(|| format!("unknown blockout preset '{s}' (arena|dungeon|ruins)"))?,
        None => ed.world.blockout_preset,
    };
    let tiles = opt_u32(args, "grid_size", 3, 25)?.unwrap_or(ed.world.blockout_tiles) as usize;
    let center = opt_vec2(args, "center_xz")?;
    let flatten_pad = args
        .get("flatten_pad")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let cfg = BlockoutConfig {
        preset,
        seed: args
            .get("seed")
            .and_then(Value::as_u64)
            .unwrap_or(ed.world.seed.wrapping_add(500)),
        grid_size: [tiles, tiles],
        tile_size: opt_f32(args, "tile_size")?
            .unwrap_or(ed.world.blockout_tile_size)
            .clamp(1.0, 8.0),
        wall_height: opt_f32(args, "wall_height")?.unwrap_or(2.8).clamp(1.2, 8.0),
        center_xz: center.unwrap_or([0.0, 0.0]),
        base_y: opt_f32(args, "base_y")?.unwrap_or(0.0),
        generate_colliders: args
            .get("generate_colliders")
            .and_then(Value::as_bool)
            .unwrap_or(true),
    };
    let st = ed
        .generate_world_blockout(cfg, flatten_pad, center.is_none())
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "preset": preset.name(),
        "meshes": st.meshes,
        "colliders": st.colliders,
        "base_y": st.base_y,
        "center_xz": st.center_xz,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn export_world_glb_tool(ed: &Editor, args: &Value) -> Result<Value> {
    let path = args
        .get("path")
        .and_then(Value::as_str)
        .context("missing 'path' (.glb output path)")?;
    let use_gpu_instancing = args
        .get("use_gpu_instancing")
        .and_then(Value::as_bool)
        .unwrap_or(ed.world.use_gpu_instancing);
    let include_colliders = args
        .get("include_colliders")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let save_maps_dir = args.get("save_maps_dir").and_then(Value::as_str);
    let aspect = opt_f32(args, "aspect")?.unwrap_or(16.0 / 9.0).max(0.1);
    let (bytes, instances, colliders) = ed
        .export_world_glb_file(
            Path::new(path),
            use_gpu_instancing,
            include_colliders,
            save_maps_dir.map(Path::new),
            aspect,
        )
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "path": path,
        "bytes": bytes,
        "gpu_instancing": use_gpu_instancing,
        "instances": instances,
        "colliders": colliders,
    }))
}

pub fn world_tool(ed: &mut Editor, tool: &str, args: &Value) -> Option<Result<Value>> {
    Some(match tool {
        "generate_terrain" => generate_terrain_tool(ed, args),
        "erode_terrain" => erode_terrain_tool(ed, args),
        "scatter_props" => scatter_props_tool(ed, args),
        "generate_level_blockout" => generate_level_blockout_tool(ed, args),
        "export_world_glb" => export_world_glb_tool(ed, args),
        _ => return None,
    })
}

pub fn world_schemas(node: &Value) -> Vec<Value> {
    use crate::mcp::obj_schema;
    vec![
        json!({
            "name": "generate_terrain",
            "description": "Generate procedural FBM + Ridged terrain heightfield with biome splatmap and PBR textures (BaseColor, Roughness, Normal, AO). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "preset": {"type": "string", "enum": ["alpine", "canyon", "highland", "volcanic", "archipelago"]},
                "seed": {"type": "integer", "default": 42},
                "resolution": {"type": "integer", "default": 128},
                "size": {"type": "number", "default": 64.0},
                "height_scale": {"type": "number", "default": 15.0},
                "tex_resolution": {"type": "integer", "default": 512}
            }))
        }),
        json!({
            "name": "erode_terrain",
            "description": "Simulate particle hydraulic erosion + thermal talus erosion on the active terrain and re-bake splatmap and PBR textures. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "droplets": {"type": "integer", "default": 45000},
                "thermal_iters": {"type": "integer", "default": 24},
                "talus_angle_deg": {"type": "number", "default": 36.0},
                "seed": {"type": "integer"},
                "tex_resolution": {"type": "integer", "default": 512}
            }))
        }),
        json!({
            "name": "scatter_props",
            "description": "Poisson-disk scatter starter props (boulder, pine_tree, ruined_pillar, crate, barrel) or a custom scene `node` onto the terrain with slope/height/biome filtering. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "kind": {"type": "string", "enum": ["boulder", "pine_tree", "ruined_pillar", "crate", "barrel"]},
                "node": node,
                "seed": {"type": "integer"},
                "min_distance": {"type": "number", "default": 2.6},
                "max_count": {"type": "integer", "default": 75},
                "max_slope_deg": {"type": "number", "default": 32.0},
                "min_height": {"type": "number", "default": 0.05},
                "max_height": {"type": "number", "default": 0.92},
                "biome": {"type": "string", "enum": ["grass", "rock", "sand", "snow"]},
                "align_to_normal": {"type": "number", "default": 0.35},
                "sink_offset": {"type": "number", "default": 0.06}
            }))
        }),
        json!({
            "name": "generate_level_blockout",
            "description": "Generate a modular grid level blockout (arena, dungeon, ruins) snapped to terrain with -colonly Box/ConvexHull colliders. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "preset": {"type": "string", "enum": ["arena", "dungeon", "ruins"]},
                "seed": {"type": "integer"},
                "grid_size": {"type": "integer", "default": 7},
                "tile_size": {"type": "number", "default": 2.2},
                "wall_height": {"type": "number", "default": 2.8},
                "flatten_pad": {"type": "boolean", "default": true},
                "generate_colliders": {"type": "boolean", "default": true}
            }))
        }),
        json!({
            "name": "export_world_glb",
            "description": "Export terrain, PBR textures, modular blockout, -colonly colliders and instanced props (EXT_mesh_gpu_instancing) to a game-ready .glb.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["path"], json!({
                "path": {"type": "string"},
                "use_gpu_instancing": {"type": "boolean", "default": true},
                "include_colliders": {"type": "boolean", "default": true},
                "save_maps_dir": {"type": "string"}
            }))
        }),
    ]
}

#[cfg(test)]
#[path = "live_world_tests.rs"]
mod tests;
