//! Live MCP tools for Rigging, Auto-Skinning & Skeletal Animation:
//! `auto_rig`, `skin_mesh`, `create_anim_clip`, `set_keyframe`, `set_anim_time`,
//! `export_animated_glb`. All mutating tools go through `Editor`'s shared `Ctrl+Z` history.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use solis_core::glam::{EulerRot, Quat, Vec3};
use solis_rig::{ChannelTarget, Interpolation, RigPreset, SkinConfig, SkinMode, StarterClip};

use crate::editor::rig::KeyValue;
use crate::editor::Editor;
use crate::live::node_arg;

pub const RIG_TOOLS: [&str; 6] = [
    "auto_rig",
    "skin_mesh",
    "create_anim_clip",
    "set_keyframe",
    "set_anim_time",
    "export_animated_glb",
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

fn resolve_clip(ed: &Editor, node: usize, val: &Value) -> Result<usize> {
    let asset = ed
        .rig_asset(node)
        .context("node has no rig (run auto_rig first)")?;
    if let Some(i) = val.as_u64() {
        let i = i as usize;
        if i < asset.clips.len() {
            return Ok(i);
        }
        bail!("clip index {i} out of range");
    }
    let name = val
        .as_str()
        .context("'clip' must be a clip name or index")?;
    asset
        .clips
        .iter()
        .position(|c| c.name == name)
        .or_else(|| {
            asset
                .clips
                .iter()
                .position(|c| c.name.eq_ignore_ascii_case(name))
        })
        .with_context(|| format!("no clip named '{name}'"))
}

fn resolve_joint(ed: &Editor, node: usize, val: &Value) -> Result<usize> {
    let asset = ed
        .rig_asset(node)
        .context("node has no rig (run auto_rig first)")?;
    if let Some(i) = val.as_u64() {
        let i = i as usize;
        if i < asset.skeleton.joints.len() {
            return Ok(i);
        }
        bail!("joint index {i} out of range");
    }
    let name = val
        .as_str()
        .context("'joint' must be a joint name or index")?;
    asset
        .skeleton
        .find_joint(name)
        .with_context(|| format!("no joint named '{name}'"))
}

fn auto_rig(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let preset_str = args
        .get("preset")
        .and_then(Value::as_str)
        .unwrap_or("humanoid");
    let preset = RigPreset::parse(preset_str).with_context(|| {
        format!("unknown rig preset '{preset_str}' (use humanoid, quadruped, chain)")
    })?;
    let count = ed.auto_rig_node(i, preset).map_err(|e| anyhow!(e))?;
    let asset = ed.rig_asset(i).context("rig missing after auto_rig")?;
    let joint_names: Vec<&str> = asset
        .skeleton
        .joints
        .iter()
        .map(|j| j.name.as_str())
        .collect();
    let clips: Vec<&str> = asset.clips.iter().map(|c| c.name.as_str()).collect();
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "preset": preset.label(),
        "joints": count,
        "joint_names": joint_names,
        "starter_clips": clips,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn skin_mesh_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let mut cfg = SkinConfig::default();
    if let Some(it) = opt_u32(args, "heat_iterations", 8, 256)? {
        cfg.heat_iterations = it;
    }
    if let Some(r) = opt_f32(args, "blend_radius_ratio")? {
        cfg.blend_radius_ratio = r.clamp(0.005, 0.25);
    }
    if let Some(s) = opt_f32(args, "falloff_sharpness")? {
        cfg.falloff_sharpness = s.clamp(0.1, 20.0);
    }
    if let Some(m) = opt_u32(args, "max_influences", 1, 4)? {
        cfg.max_influences = m as usize;
    }
    let st = ed.skin_rig_node(i, &cfg).map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "vertices": st.vertices,
        "welded_vertices": st.welded_vertices,
        "joints": st.joints,
        "visible_seeded_ratio": st.visible_seeded_ratio,
        "avg_influences": st.avg_influences,
        "min_weight_sum": st.min_weight_sum,
        "max_weight_sum": st.max_weight_sum,
        "elapsed_ms": st.elapsed_ms,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn create_anim_clip(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let starter = match args.get("preset").and_then(Value::as_str) {
        Some(p) => Some(
            StarterClip::parse(p)
                .with_context(|| format!("unknown clip preset '{p}' (use idle, walk, wave)"))?,
        ),
        None => None,
    };
    let name = args
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_else(|| starter.map_or("Custom", StarterClip::label));
    let duration = opt_f32(args, "duration")?.unwrap_or(1.0).max(0.0);
    let looping = args.get("looping").and_then(Value::as_bool).unwrap_or(true);
    let idx = ed
        .create_rig_clip(i, name, starter, duration, looping)
        .map_err(|e| anyhow!(e))?;
    let clip = &ed.rig_asset(i).context("rig missing")?.clips[idx];
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "clip_index": idx,
        "name": clip.name,
        "duration": clip.duration,
        "looping": clip.looping,
        "channels": clip.channels.len(),
        "undo_steps": ed.history.undo_len(),
    }))
}

fn parse_key_value(target: ChannelTarget, args: &Value) -> Result<KeyValue> {
    let v = args.get("value").context("missing 'value'")?;
    let arr: Vec<f32> = v
        .as_array()
        .context("'value' must be an array of numbers")?
        .iter()
        .map(|x| {
            x.as_f64()
                .map(|f| f as f32)
                .filter(|f| f.is_finite())
                .context("'value' entries must be finite numbers")
        })
        .collect::<Result<_>>()?;
    match target {
        ChannelTarget::Translation | ChannelTarget::Scale => {
            let a: [f32; 3] = arr
                .try_into()
                .map_err(|_| anyhow!("translation/scale value must be [x, y, z]"))?;
            Ok(KeyValue::Vec3(Vec3::from(a)))
        }
        ChannelTarget::Rotation => match arr.len() {
            4 => {
                let q = Quat::from_xyzw(arr[0], arr[1], arr[2], arr[3]);
                let len = q.length();
                if !len.is_finite() || len < 1e-6 {
                    bail!("rotation quaternion must be non-zero");
                }
                Ok(KeyValue::Quat(q / len))
            }
            3 => {
                // Convenience: [rx, ry, rz] Euler XYZ in degrees.
                let r = Vec3::new(arr[0], arr[1], arr[2]) * (std::f32::consts::PI / 180.0);
                Ok(KeyValue::Quat(Quat::from_euler(
                    EulerRot::ZYX,
                    r.z,
                    r.y,
                    r.x,
                )))
            }
            _ => bail!(
                "rotation value must be [x, y, z, w] quaternion or [rx, ry, rz] Euler degrees"
            ),
        },
        ChannelTarget::Weights => bail!("use set_morph_weights to keyframe morph weights"),
    }
}

fn set_keyframe(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let clip_val = args.get("clip").context("missing 'clip'")?;
    let clip_idx = resolve_clip(ed, i, clip_val)?;
    let joint_val = args.get("joint").context("missing 'joint'")?;
    let joint_idx = resolve_joint(ed, i, joint_val)?;
    let target_str = args
        .get("target")
        .and_then(Value::as_str)
        .context("missing 'target' (translation, rotation, scale)")?;
    let target = ChannelTarget::parse(target_str)
        .with_context(|| format!("unknown target '{target_str}'"))?;
    let time = opt_f32(args, "time")?.context("missing 'time'")?;
    if time < 0.0 {
        bail!("'time' must be >= 0");
    }
    let interp_str = args
        .get("interpolation")
        .and_then(Value::as_str)
        .unwrap_or("linear");
    let interp = Interpolation::parse(interp_str)
        .with_context(|| format!("unknown interpolation '{interp_str}' (use linear, step)"))?;
    let kv = parse_key_value(target, args)?;

    ed.set_rig_keyframe(i, clip_idx, joint_idx, target, time, kv, interp)
        .map_err(|e| anyhow!(e))?;
    let asset = ed.rig_asset(i).context("rig missing")?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "clip": asset.clips[clip_idx].name,
        "joint": asset.skeleton.joints[joint_idx].name,
        "target": target.gltf_path(),
        "time": time,
        "interpolation": interp.gltf_name(),
        "duration": asset.clips[clip_idx].duration,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn set_anim_time(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let clip_idx = match args.get("clip").filter(|v| !v.is_null()) {
        Some(cv) => Some(resolve_clip(ed, i, cv)?),
        None => None,
    };
    let mode = match args.get("skin_mode").and_then(Value::as_str) {
        Some(m) => Some(
            SkinMode::parse(m)
                .with_context(|| format!("unknown skin_mode '{m}' (use lbs, dqs)"))?,
        ),
        None => None,
    };
    let time = opt_f32(args, "time")?.unwrap_or(0.0);
    if time < 0.0 {
        bail!("'time' must be >= 0");
    }
    let playing = args.get("playing").and_then(Value::as_bool);
    let applied = ed
        .set_rig_time(i, clip_idx, time, mode, playing)
        .map_err(|e| anyhow!(e))?;
    let asset = ed.rig_asset(i).context("rig missing")?;
    let clip_name = asset
        .clips
        .get(asset.active_clip)
        .map_or("", |c| c.name.as_str());
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "clip": clip_name,
        "time": applied,
        "skin_mode": asset.skin_mode.label(),
        "playing": ed.rig.playing && ed.rig.play_node == Some(i),
        "undo_steps": ed.history.undo_len(),
    }))
}

fn export_animated_glb_tool(ed: &Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let path = args
        .get("path")
        .and_then(Value::as_str)
        .context("missing 'path' (.glb output path)")?;
    let aspect = opt_f32(args, "aspect")?.unwrap_or(16.0 / 9.0).max(0.1);
    let bytes = ed
        .export_animated_node_glb(i, Path::new(path), aspect)
        .map_err(|e| anyhow!(e))?;
    let asset = ed.rig_asset(i).context("rig missing")?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "path": path,
        "bytes": bytes,
        "joints": asset.skeleton.joints.len(),
        "clips": asset.clips.len(),
    }))
}

/// Live MCP dispatch for rigging & animation tools.
pub fn rig_tool(ed: &mut Editor, tool: &str, args: &Value) -> Option<Result<Value>> {
    Some(match tool {
        "auto_rig" => auto_rig(ed, args),
        "skin_mesh" => skin_mesh_tool(ed, args),
        "create_anim_clip" => create_anim_clip(ed, args),
        "set_keyframe" => set_keyframe(ed, args),
        "set_anim_time" => set_anim_time(ed, args),
        "export_animated_glb" => export_animated_glb_tool(ed, args),
        _ => return None,
    })
}

fn tool(name: &str, description: &str, required: &[&str], props: Value) -> Value {
    json!({"name": name, "description": description,
        "inputSchema": {"type": "object", "required": required, "properties": props}})
}

/// JSON schemas for the live Rigging & Animation MCP tools.
pub fn rig_schemas(node: &Value) -> Vec<Value> {
    vec![
        tool(
            "auto_rig",
            "Fit a skeleton preset (humanoid, quadruped, chain) to a mesh's geometry and proportions and generate starter clips (Idle, Walk, Wave). One undo step.",
            &["node"],
            json!({
                "node": node,
                "preset": {"type": "string", "enum": ["humanoid", "quadruped", "chain"], "default": "humanoid"}
            }),
        ),
        tool(
            "skin_mesh",
            "Compute game-ready bone-heat skinning weights (up to 4 joints per vertex, sum = 1.0, BVH line-of-sight + Laplacian diffusion). One undo step.",
            &["node"],
            json!({
                "node": node,
                "heat_iterations": {"type": "integer", "default": 64},
                "blend_radius_ratio": {"type": "number", "default": 0.045},
                "falloff_sharpness": {"type": "number", "default": 1.5},
                "max_influences": {"type": "integer", "default": 4}
            }),
        ),
        tool(
            "create_anim_clip",
            "Create a new custom or starter (idle, walk, wave) animation clip on a rigged node. One undo step.",
            &["node"],
            json!({
                "node": node,
                "name": {"type": "string"},
                "preset": {"type": ["string", "null"], "enum": ["idle", "walk", "wave", null]},
                "duration": {"type": "number", "default": 1.0},
                "looping": {"type": "boolean", "default": true}
            }),
        ),
        tool(
            "set_keyframe",
            "Insert or replace a keyframe on a joint channel (translation [x,y,z], rotation [x,y,z,w] or Euler deg [rx,ry,rz], scale [x,y,z]). One undo step.",
            &["node", "clip", "joint", "target", "time", "value"],
            json!({
                "node": node,
                "clip": {"type": ["string", "integer"]},
                "joint": {"type": ["string", "integer"]},
                "target": {"type": "string", "enum": ["translation", "rotation", "scale"]},
                "time": {"type": "number"},
                "value": {"type": "array", "items": {"type": "number"}},
                "interpolation": {"type": "string", "enum": ["linear", "step"], "default": "linear"}
            }),
        ),
        tool(
            "set_anim_time",
            "Evaluate and deform a skinned node at a given animation time (and optionally switch clip, skin_mode lbs/dqs, or live playback). One undo step.",
            &["node"],
            json!({
                "node": node,
                "clip": {"type": ["string", "integer", "null"]},
                "time": {"type": "number", "default": 0.0},
                "skin_mode": {"type": ["string", "null"], "enum": ["lbs", "dqs", null]},
                "playing": {"type": ["boolean", "null"]}
            }),
        ),
        tool(
            "export_animated_glb",
            "Export a rigged, skinned and animated glTF 2.0 .glb with JOINTS_0, WEIGHTS_0, skins (inverseBindMatrices) and animations.",
            &["node", "path"],
            json!({
                "node": node,
                "path": {"type": "string"},
                "aspect": {"type": "number", "default": 1.7777778}
            }),
        ),
    ]
}

#[cfg(test)]
#[path = "live_rig_tests.rs"]
mod tests;
