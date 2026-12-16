//! Live MCP tools for Rigging, Auto-Skinning & Skeletal Animation:
//! `auto_rig`, `skin_mesh`, `create_anim_clip`, `set_keyframe`, `set_anim_time`,
//! `export_animated_glb`. All mutating tools go through `Editor`'s shared `Ctrl+Z` history.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use solis_core::glam::{EulerRot, Quat, Vec3};
use solis_rig::{
    ChannelTarget, Interpolation, RigPreset, SkinConfig, SkinMode, StarterClip, WeightBrushMode,
};

use crate::editor::rig::{KeyValue, RigMode};
use crate::editor::Editor;
use crate::live::node_arg;

pub const RIG_TOOLS: [&str; 15] = [
    "auto_rig",
    "move_rig_joint",
    "edit_bone",
    "skin_mesh",
    "paint_skin_weights",
    "create_anim_clip",
    "set_keyframe",
    "pose_joint",
    "key_pose",
    "delete_keyframe",
    "mirror_pose_or_clip",
    "blend_clips",
    "set_anim_time",
    "set_rig_ui",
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
    let interp = Interpolation::parse(interp_str).with_context(|| {
        format!("unknown interpolation '{interp_str}' (use linear, cubic, step)")
    })?;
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

fn move_rig_joint_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let jval = args
        .get("joint")
        .context("missing 'joint' (joint name or index)")?;
    let joint = resolve_joint(ed, i, jval)?;
    let arr: Vec<f32> = args
        .get("position")
        .and_then(Value::as_array)
        .context("missing 'position' [x, y, z]")?
        .iter()
        .filter_map(Value::as_f64)
        .map(|f| f as f32)
        .collect();
    let pos = <[f32; 3]>::try_from(arr)
        .map(Vec3::from)
        .map_err(|_| anyhow!("'position' must be [x, y, z]"))?;
    let move_children = args
        .get("move_children")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    ed.move_rig_joint(i, joint, pos, move_children)
        .map_err(|e| anyhow!(e))?;
    let name = ed
        .rig_asset(i)
        .and_then(|a| a.skeleton.joints.get(joint))
        .map(|j| j.name.as_str())
        .unwrap_or("");
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "joint": name,
        "position": pos.to_array(),
        "move_children": move_children,
    }))
}

fn opt_vec3(args: &Value, key: &str) -> Result<Option<Vec3>> {
    let Some(v) = args.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let arr: Vec<f32> = v
        .as_array()
        .with_context(|| format!("'{key}' must be [x, y, z]"))?
        .iter()
        .filter_map(Value::as_f64)
        .map(|f| f as f32)
        .filter(|f| f.is_finite())
        .collect();
    <[f32; 3]>::try_from(arr)
        .map(|a| Some(Vec3::from(a)))
        .map_err(|_| anyhow!("'{key}' must be 3 finite numbers"))
}

fn edit_bone_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let action = args.get("action").and_then(Value::as_str).unwrap_or("add");
    match action.trim().to_ascii_lowercase().as_str() {
        "add" => {
            let parent = match args.get("parent").filter(|v| !v.is_null()) {
                Some(pv) => Some(resolve_joint(ed, i, pv)?),
                None => None,
            };
            let name = args.get("name").and_then(Value::as_str).unwrap_or("Bone");
            let pos = opt_vec3(args, "position")?.context("missing 'position' [x, y, z]")?;
            let idx = ed
                .rig_add_bone(i, parent, name, pos)
                .map_err(|e| anyhow!(e))?;
            Ok(json!({
                "node": ed.graph.nodes[i].name,
                "action": "add",
                "joint": idx,
                "name": ed.rig_asset(i).map_or("", |a| a.skeleton.joints[idx].name.as_str()),
                "joints": ed.rig_asset(i).map_or(0, |a| a.skeleton.joints.len()),
            }))
        }
        "remove" => {
            let jv = args.get("joint").context("missing 'joint'")?;
            let j = resolve_joint(ed, i, jv)?;
            ed.rig_remove_bone(i, j).map_err(|e| anyhow!(e))?;
            Ok(json!({
                "node": ed.graph.nodes[i].name,
                "action": "remove",
                "joints": ed.rig_asset(i).map_or(0, |a| a.skeleton.joints.len()),
            }))
        }
        "symmetrize" => {
            let added = ed.rig_symmetrize_bones(i).map_err(|e| anyhow!(e))?;
            Ok(json!({
                "node": ed.graph.nodes[i].name,
                "action": "symmetrize",
                "added": added,
                "joints": ed.rig_asset(i).map_or(0, |a| a.skeleton.joints.len()),
            }))
        }
        other => bail!("unknown edit_bone action '{other}' (use add, remove, symmetrize)"),
    }
}

fn pose_joint_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let jv = args.get("joint").context("missing 'joint'")?;
    let j = resolve_joint(ed, i, jv)?;
    let delta_pos = opt_vec3(args, "delta_pos")?.unwrap_or(Vec3::ZERO);
    let delta_rot = opt_vec3(args, "rotation_deg")?.map_or(Quat::IDENTITY, |d| {
        let r = d * (std::f32::consts::PI / 180.0);
        Quat::from_euler(EulerRot::ZYX, r.z, r.y, r.x)
    });
    let scale = opt_vec3(args, "scale")?.unwrap_or(Vec3::ONE);
    let use_ik = args.get("use_ik").and_then(Value::as_bool).unwrap_or(false);
    ed.rig_pose_joint(i, j, delta_pos, delta_rot, scale, use_ik)
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "joint": ed.rig_asset(i).map_or("", |a| a.skeleton.joints[j].name.as_str()),
        "use_ik": use_ik,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn key_pose_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let joints: Option<Vec<usize>> = match args.get("joints").and_then(Value::as_array) {
        Some(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(resolve_joint(ed, i, item)?);
            }
            Some(out)
        }
        None => None,
    };
    let interp = match args.get("interpolation").and_then(Value::as_str) {
        Some(s) => Some(Interpolation::parse(s).with_context(|| format!("unknown interp '{s}'"))?),
        None => None,
    };
    let keyed = ed
        .rig_key_pose(i, joints.as_deref(), interp)
        .map_err(|e| anyhow!(e))?;
    let asset = ed.rig_asset(i).context("rig missing")?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "keyed_joints": keyed,
        "time": asset.time,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn delete_keyframe_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let joint = match args.get("joint").filter(|v| !v.is_null()) {
        Some(jv) => Some(resolve_joint(ed, i, jv)?),
        None => None,
    };
    let time = opt_f32(args, "time")?.context("missing 'time'")?;
    let tol = opt_f32(args, "tol")?.unwrap_or(0.02);
    let removed = ed
        .rig_delete_keyframe(i, joint, time, tol)
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "removed": removed,
        "time": time,
    }))
}

fn mirror_pose_or_clip_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let mode = args.get("mode").and_then(Value::as_str).unwrap_or("pose");
    match mode.trim().to_ascii_lowercase().as_str() {
        "pose" => {
            ed.rig_mirror_pose(i).map_err(|e| anyhow!(e))?;
            Ok(json!({"node": ed.graph.nodes[i].name, "mode": "pose", "mirrored": true}))
        }
        "clip" => {
            let ci = match args.get("clip").filter(|v| !v.is_null()) {
                Some(cv) => resolve_clip(ed, i, cv)?,
                None => ed.rig_asset(i).context("node has no rig")?.active_clip,
            };
            let new_ci = ed.rig_mirror_clip(i, ci).map_err(|e| anyhow!(e))?;
            let name = ed.rig_asset(i).context("rig missing")?.clips[new_ci]
                .name
                .clone();
            Ok(
                json!({"node": ed.graph.nodes[i].name, "mode": "clip", "clip_index": new_ci, "name": name}),
            )
        }
        other => bail!("unknown mirror mode '{other}' (use pose, clip)"),
    }
}

fn blend_clips_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let from = resolve_clip(ed, i, args.get("from").context("missing 'from' clip")?)?;
    let to = resolve_clip(ed, i, args.get("to").context("missing 'to' clip")?)?;
    let name = args.get("name").and_then(Value::as_str);
    let dur = opt_f32(args, "duration")?.unwrap_or(0.4);
    let ci = ed
        .rig_blend_clips(i, from, to, name, dur)
        .map_err(|e| anyhow!(e))?;
    let clip = &ed.rig_asset(i).context("rig missing")?.clips[ci];
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "clip_index": ci,
        "name": clip.name,
        "duration": clip.duration,
        "channels": clip.channels.len(),
    }))
}

fn paint_skin_weights_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let j = resolve_joint(ed, i, args.get("joint").context("missing 'joint'")?)?;
    let center = opt_vec3(args, "center")?.context("missing 'center' [x, y, z]")?;
    let radius = opt_f32(args, "radius")?.unwrap_or(0.12);
    let strength = opt_f32(args, "strength")?.unwrap_or(0.5);
    let mode_str = args.get("mode").and_then(Value::as_str).unwrap_or("add");
    let mode = WeightBrushMode::parse(mode_str)
        .with_context(|| format!("unknown weight brush mode '{mode_str}' (add, sub, smooth)"))?;
    let sym_x = args.get("sym_x").and_then(Value::as_bool).unwrap_or(false);
    let affected = ed
        .rig_paint_weights(i, j, center, radius, strength, mode, sym_x)
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "joint": ed.rig_asset(i).map_or("", |a| a.skeleton.joints[j].name.as_str()),
        "affected_verts": affected,
        "mode": mode.label(),
    }))
}

fn set_rig_ui_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    if let Some(m) = args.get("mode").and_then(Value::as_str) {
        let rm = match m.trim().to_ascii_lowercase().as_str() {
            "object" | "obj" => RigMode::Object,
            "pose" => RigMode::Pose,
            "rest" | "rest_edit" => RigMode::RestEdit,
            "weight" | "weight_paint" => RigMode::WeightPaint,
            other => bail!("unknown rig mode '{other}' (use object, pose, rest, weight)"),
        };
        ed.set_rig_mode(rm);
    }
    if let Some(tl) = args.get("timeline_open").and_then(Value::as_bool) {
        ed.rig.timeline_open = tl;
    }
    if let Some(sk) = args.get("show_skeleton").and_then(Value::as_bool) {
        ed.rig.show_skeleton = sk;
    }
    if let Some(jv) = args.get("joint").filter(|v| !v.is_null()) {
        if let Some(sel) = ed.selected {
            let j = resolve_joint(ed, sel, jv)?;
            ed.rig.selected_joint = j;
        }
    }
    Ok(json!({
        "mode": ed.rig.mode.label(),
        "timeline_open": ed.rig.timeline_open,
        "selected_joint": ed.rig.selected_joint,
        "show_skeleton": ed.rig.show_skeleton,
    }))
}

/// Live MCP dispatch for rigging & animation tools.
pub fn rig_tool(ed: &mut Editor, tool: &str, args: &Value) -> Option<Result<Value>> {
    Some(match tool {
        "auto_rig" => auto_rig(ed, args),
        "move_rig_joint" => move_rig_joint_tool(ed, args),
        "edit_bone" => edit_bone_tool(ed, args),
        "skin_mesh" => skin_mesh_tool(ed, args),
        "paint_skin_weights" => paint_skin_weights_tool(ed, args),
        "create_anim_clip" => create_anim_clip(ed, args),
        "set_keyframe" => set_keyframe(ed, args),
        "pose_joint" => pose_joint_tool(ed, args),
        "key_pose" => key_pose_tool(ed, args),
        "delete_keyframe" => delete_keyframe_tool(ed, args),
        "mirror_pose_or_clip" => mirror_pose_or_clip_tool(ed, args),
        "blend_clips" => blend_clips_tool(ed, args),
        "set_anim_time" => set_anim_time(ed, args),
        "set_rig_ui" => set_rig_ui_tool(ed, args),
        "export_animated_glb" => export_animated_glb_tool(ed, args),
        _ => return None,
    })
}

/// JSON schemas for the live Rigging & Animation MCP tools.
pub fn rig_schemas(node: &Value) -> Vec<Value> {
    use crate::mcp::obj_schema;
    vec![
        json!({
            "name": "auto_rig",
            "description": "Fit a skeleton preset (humanoid, quadruped, chain) to a mesh's geometry and proportions and generate starter clips (Idle, Walk, Wave). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "preset": {"type": "string", "enum": ["humanoid", "quadruped", "chain"], "default": "humanoid"}
            }))
        }),
        json!({
            "name": "move_rig_joint",
            "description": "Move a skeleton joint in rest space (clears outdated skin weights). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "joint", "position"], json!({
                "node": node,
                "joint": {"type": ["string", "integer"]},
                "position": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "move_children": {"type": "boolean", "default": false}
            }))
        }),
        json!({
            "name": "skin_mesh",
            "description": "Compute game-ready bone-heat skinning weights (up to 4 joints per vertex, sum = 1.0, BVH line-of-sight + Laplacian diffusion). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "heat_iterations": {"type": "integer", "default": 64},
                "blend_radius_ratio": {"type": "number", "default": 0.045},
                "falloff_sharpness": {"type": "number", "default": 1.5},
                "max_influences": {"type": "integer", "default": 4}
            }))
        }),
        json!({
            "name": "create_anim_clip",
            "description": "Create a new custom or starter (idle, walk, wave) animation clip on a rigged node. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "name": {"type": "string"},
                "preset": {"type": ["string", "null"], "enum": ["idle", "walk", "wave", null]},
                "duration": {"type": "number", "default": 1.0},
                "looping": {"type": "boolean", "default": true}
            }))
        }),
        json!({
            "name": "set_keyframe",
            "description": "Insert or replace a keyframe on a joint channel (translation [x,y,z], rotation [x,y,z,w] or Euler deg [rx,ry,rz], scale [x,y,z]). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "clip", "joint", "target", "time", "value"], json!({
                "node": node,
                "clip": {"type": ["string", "integer"]},
                "joint": {"type": ["string", "integer"]},
                "target": {"type": "string", "enum": ["translation", "rotation", "scale"]},
                "time": {"type": "number"},
                "value": {"type": "array", "items": {"type": "number"}},
                "interpolation": {"type": "string", "enum": ["linear", "cubic", "step"], "default": "linear"}
            }))
        }),
        json!({
            "name": "edit_bone",
            "description": "Add, remove or symmetrize (L->R) custom bones on a rigged skeleton. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "action"], json!({
                "node": node,
                "action": {"type": "string", "enum": ["add", "remove", "symmetrize"]},
                "parent": {"type": ["string", "integer", "null"]},
                "name": {"type": "string"},
                "position": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "joint": {"type": ["string", "integer"]}
            }))
        }),
        json!({
            "name": "pose_joint",
            "description": "Pose a bone interactively via FK (delta_pos, rotation_deg, scale) or 2-Bone IK (`use_ik: true`). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "joint"], json!({
                "node": node,
                "joint": {"type": ["string", "integer"]},
                "delta_pos": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "rotation_deg": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "scale": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "use_ik": {"type": "boolean", "default": false}
            }))
        }),
        json!({
            "name": "key_pose",
            "description": "Insert keyframes from the current pose at the current playhead time for specified (or all modified) bones. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "joints": {"type": "array", "items": {"type": ["string", "integer"]}},
                "interpolation": {"type": "string", "enum": ["linear", "cubic", "step"]}
            }))
        }),
        json!({
            "name": "delete_keyframe",
            "description": "Delete keyframes near `time` on one joint (or all joints when omitted). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "time"], json!({
                "node": node,
                "joint": {"type": ["string", "integer", "null"]},
                "time": {"type": "number"},
                "tol": {"type": "number", "default": 0.02}
            }))
        }),
        json!({
            "name": "mirror_pose_or_clip",
            "description": "Mirror the current pose or a full animation clip across X = 0 (L <-> R). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "mode": {"type": "string", "enum": ["pose", "clip"], "default": "pose"},
                "clip": {"type": ["string", "integer", "null"]}
            }))
        }),
        json!({
            "name": "blend_clips",
            "description": "Bake a smooth crossfade transition clip blending `from` into `to` over `duration` seconds. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "from", "to"], json!({
                "node": node,
                "from": {"type": ["string", "integer"]},
                "to": {"type": ["string", "integer"]},
                "name": {"type": "string"},
                "duration": {"type": "number", "default": 0.4}
            }))
        }),
        json!({
            "name": "paint_skin_weights",
            "description": "Paint or smooth bone skin weights inside a local-space sphere (`add`, `sub`, `smooth`, optional `sym_x`). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "joint", "center"], json!({
                "node": node,
                "joint": {"type": ["string", "integer"]},
                "center": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "radius": {"type": "number", "default": 0.12},
                "strength": {"type": "number", "default": 0.5},
                "mode": {"type": "string", "enum": ["add", "sub", "smooth"], "default": "add"},
                "sym_x": {"type": "boolean", "default": false}
            }))
        }),
        json!({
            "name": "set_rig_ui",
            "description": "Switch interactive rig viewport mode (`object`, `pose`, `rest`, `weight`), toggle Timeline window or select a bone.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "mode": {"type": "string", "enum": ["object", "pose", "rest", "weight"]},
                "timeline_open": {"type": "boolean"},
                "show_skeleton": {"type": "boolean"},
                "joint": {"type": ["string", "integer", "null"]}
            }))
        }),
        json!({
            "name": "set_anim_time",
            "description": "Evaluate and deform a skinned node at a given animation time (and optionally switch clip, skin_mode lbs/dqs, or live playback). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "clip": {"type": ["string", "integer", "null"]},
                "time": {"type": "number", "default": 0.0},
                "skin_mode": {"type": ["string", "null"], "enum": ["lbs", "dqs", null]},
                "playing": {"type": ["boolean", "null"]}
            }))
        }),
        json!({
            "name": "export_animated_glb",
            "description": "Export a rigged, skinned and animated glTF 2.0 .glb with JOINTS_0, WEIGHTS_0, skins (inverseBindMatrices) and animations.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "path"], json!({
                "node": node,
                "path": {"type": "string"},
                "aspect": {"type": "number", "default": 1.7777778}
            }))
        }),
    ]
}

#[cfg(test)]
#[path = "live_rig_tests.rs"]
mod tests;
