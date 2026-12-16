//! Live MCP tools for Facial Blendshapes & Animation Retargeting:
//! `generate_blendshapes`, `set_morph_weights`, `import_glb_animations`,
//! `retarget_animation`, `export_character_glb` (all Undo/Redo tracked).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use solis_rig::EmotionPreset;

use crate::editor::Editor;
use crate::live::node_arg;

pub const MORPH_TOOLS: [&str; 5] = [
    "generate_blendshapes",
    "set_morph_weights",
    "import_glb_animations",
    "retarget_animation",
    "export_character_glb",
];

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

fn generate_blendshapes_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let names = ed.generate_node_blendshapes(i).map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "targets": names,
        "count": names.len(),
        "undo_steps": ed.history.undo_len(),
    }))
}

fn set_morph_weights_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let mut clear_others = args
        .get("clear_others")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut updates: Vec<(String, f32)> = Vec::new();

    if let Some(preset_s) = args.get("preset").and_then(Value::as_str) {
        let preset = EmotionPreset::ALL
            .into_iter()
            .find(|p| p.label().eq_ignore_ascii_case(preset_s.trim()))
            .with_context(|| format!("unknown emotion preset '{preset_s}'"))?;
        clear_others = true;
        for (n, v) in preset.weights() {
            updates.push((n.to_owned(), v));
        }
    }

    if let Some(obj) = args.get("weights").and_then(Value::as_object) {
        for (k, val) in obj {
            let w = val
                .as_f64()
                .map(|f| f as f32)
                .filter(|f| f.is_finite())
                .with_context(|| format!("weight '{k}' must be a finite number"))?;
            updates.push((k.clone(), w));
        }
    } else if let Some(arr) = args.get("weights").and_then(Value::as_array) {
        let asset = ed.rig_asset(i).context("node has no rig")?;
        let ms = asset.morphs.as_ref().context("node has no blendshapes")?;
        for (idx, val) in arr.iter().enumerate() {
            let w = val
                .as_f64()
                .map(|f| f as f32)
                .filter(|f| f.is_finite())
                .context("weight array values must be finite numbers")?;
            if let Some(t) = ms.targets.get(idx) {
                updates.push((t.name.clone(), w));
            }
        }
    }

    if updates.is_empty() && !clear_others {
        bail!("provide 'weights' object/array or 'preset'");
    }

    let key_clip = match args.get("clip") {
        Some(cv) if !cv.is_null() => {
            let asset = ed.rig_asset(i).context("node has no rig")?;
            let ci = if let Some(idx) = cv.as_u64() {
                idx as usize
            } else if let Some(nm) = cv.as_str() {
                asset
                    .clips
                    .iter()
                    .position(|c| c.name == nm || c.name.eq_ignore_ascii_case(nm))
                    .with_context(|| format!("clip '{nm}' not found"))?
            } else {
                bail!("'clip' must be a name or index");
            };
            let kt = opt_f32(args, "time")?.unwrap_or(0.0).max(0.0);
            Some((ci, kt))
        }
        _ => None,
    };

    let weights = ed
        .set_node_morph_weights(i, &updates, clear_others, key_clip)
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "weights": weights,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn import_glb_animations_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let path = args
        .get("path")
        .and_then(Value::as_str)
        .context("missing 'path' (.glb/.gltf)")?;
    let clips = ed
        .import_glb_clips(Path::new(path))
        .map_err(|e| anyhow!(e))?;
    let joint_count = ed
        .rig
        .imported_rig
        .as_ref()
        .map_or(0, |(s, _)| s.joints.len());
    Ok(json!({
        "path": path,
        "joints": joint_count,
        "clips": clips,
    }))
}

fn retarget_animation_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let clip_name = args.get("clip").and_then(Value::as_str);
    let out_name = args.get("name").and_then(Value::as_str);
    let foot_lock = args
        .get("foot_lock")
        .and_then(Value::as_bool)
        .unwrap_or(ed.rig.foot_lock);
    let ground_y = opt_f32(args, "ground_y")?.unwrap_or(ed.rig.ground_y);
    let mut overrides = HashMap::new();
    if let Some(obj) = args.get("bone_map").and_then(Value::as_object) {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                overrides.insert(k.clone(), s.to_owned());
            }
        }
    }
    let (name, stats) = ed
        .retarget_node_clip(i, clip_name, overrides, foot_lock, ground_y, out_name)
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "clip": name,
        "mapped_joints": stats.mapped_joints,
        "target_joints": stats.target_joints,
        "keyframes": stats.keyframes,
        "hip_scale": stats.hip_scale,
        "min_foot_y": stats.min_foot_y,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn export_character_glb_tool(ed: &Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let path = args
        .get("path")
        .and_then(Value::as_str)
        .context("missing 'path' (.glb)")?;
    let aspect = opt_f32(args, "aspect")?.unwrap_or(16.0 / 9.0).max(0.1);
    let bytes = ed
        .export_character_glb(i, Path::new(path), aspect)
        .map_err(|e| anyhow!(e))?;
    let asset = ed.rig_asset(i);
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "path": path,
        "bytes": bytes,
        "morph_targets": asset.and_then(|a| a.morphs.as_ref()).map_or(0, |m| m.targets.len()),
        "clips": asset.map_or(0, |a| a.clips.len()),
    }))
}

pub fn morph_tool(ed: &mut Editor, tool: &str, args: &Value) -> Option<Result<Value>> {
    Some(match tool {
        "generate_blendshapes" => generate_blendshapes_tool(ed, args),
        "set_morph_weights" => set_morph_weights_tool(ed, args),
        "import_glb_animations" => import_glb_animations_tool(ed, args),
        "retarget_animation" => retarget_animation_tool(ed, args),
        "export_character_glb" => export_character_glb_tool(ed, args),
        _ => return None,
    })
}

pub fn morph_schemas(node: &Value) -> Vec<Value> {
    use crate::mcp::obj_schema;
    vec![
        json!({
            "name": "generate_blendshapes",
            "description": "Generate 8 UV-seam-welded facial blendshapes (Blink_L, Blink_R, JawOpen, Smile, Frown, BrowsUp, BrowsAngry, MouthO) on a rigged character. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({"node": node}))
        }),
        json!({
            "name": "set_morph_weights",
            "description": "Set facial morph target weights (by name map or array or emotion preset) and optionally keyframe them into a clip's `weights` track. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "weights": {"type": ["object", "array"]},
                "preset": {"type": "string", "enum": ["neutral", "smile", "talk", "angry", "blink"]},
                "clear_others": {"type": "boolean", "default": false},
                "clip": {"type": ["string", "integer"]},
                "time": {"type": "number", "default": 0.0}
            }))
        }),
        json!({
            "name": "import_glb_animations",
            "description": "Import skeleton and animation clips from an external .glb/.gltf (Mixamo, VRM, Unity, glTF).",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["path"], json!({"path": {"type": "string"}}))
        }),
        json!({
            "name": "retarget_animation",
            "description": "Retarget an imported .glb animation clip onto a rigged character with rest-pose-invariant rotation transfer, hip-height translation scaling and Foot-Locking. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "clip": {"type": "string"},
                "name": {"type": "string"},
                "foot_lock": {"type": "boolean", "default": true},
                "ground_y": {"type": "number", "default": 0.0},
                "bone_map": {"type": "object"}
            }))
        }),
        json!({
            "name": "export_character_glb",
            "description": "Export a character .glb with morph targets, morph weight animations, PBR textures, skin, sockets and -colonly colliders.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "path"], json!({"node": node, "path": {"type": "string"}}))
        }),
    ]
}

#[cfg(test)]
#[path = "live_morph_tests.rs"]
mod tests;
