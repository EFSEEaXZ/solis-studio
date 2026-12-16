//! Live MCP tools for IK solving, Foot-Lock game animation packs, attachment sockets,
//! multi-hull collision proxies and game prefab `.glb` export.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_core::graph::Transform;
use solis_phys::{ColliderKind, DecomposeConfig};
use solis_rig::{GameClip, JointConstraint};

use crate::editor::Editor;
use crate::live::node_arg;

pub const PREFAB_TOOLS: [&str; 7] = [
    "solve_ik",
    "add_socket",
    "attach_to_socket",
    "detach_rig_socket",
    "bake_anim_pack",
    "generate_colliders",
    "export_game_prefab",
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

fn opt_vec3(args: &Value, key: &str) -> Result<Option<Vec3>> {
    let Some(v) = args.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    if let Some(s) = v.as_f64().filter(|f| f.is_finite()) {
        return Ok(Some(Vec3::splat(s as f32)));
    }
    let arr: Vec<f32> = v
        .as_array()
        .with_context(|| format!("'{key}' must be [x, y, z]"))?
        .iter()
        .map(|x| {
            x.as_f64()
                .map(|f| f as f32)
                .filter(|f| f.is_finite())
                .context("vector element must be finite")
        })
        .collect::<Result<_>>()?;
    let xyz: [f32; 3] = arr
        .try_into()
        .map_err(|_| anyhow!("'{key}' must have 3 elements"))?;
    Ok(Some(Vec3::from(xyz)))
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
        .context("joint must be a joint name or index")?;
    asset
        .skeleton
        .find_joint(name)
        .with_context(|| format!("no joint named '{name}'"))
}

fn resolve_limb(ed: &Editor, node: usize, limb: &str) -> Result<(usize, usize, usize, Vec3)> {
    let asset = ed
        .rig_asset(node)
        .context("node has no rig (run auto_rig first)")?;
    let skel = &asset.skeleton;
    let (u, m, e, bend) = match limb.trim().to_ascii_lowercase().as_str() {
        "leg_l" | "left_leg" => ("UpperLeg.L", "LowerLeg.L", "Foot.L", Vec3::Z),
        "leg_r" | "right_leg" => ("UpperLeg.R", "LowerLeg.R", "Foot.R", Vec3::Z),
        "arm_l" | "left_arm" => ("UpperArm.L", "LowerArm.L", "Hand.L", Vec3::NEG_Z),
        "arm_r" | "right_arm" => ("UpperArm.R", "LowerArm.R", "Hand.R", Vec3::NEG_Z),
        other => bail!("unknown limb '{other}' (use leg_l, leg_r, arm_l, arm_r)"),
    };
    let ui = skel
        .find_joint(u)
        .with_context(|| format!("missing joint '{u}'"))?;
    let mi = skel
        .find_joint(m)
        .with_context(|| format!("missing joint '{m}'"))?;
    let ei = skel
        .find_joint(e)
        .with_context(|| format!("missing joint '{e}'"))?;
    Ok((ui, mi, ei, bend))
}

fn solve_ik_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let target = opt_vec3(args, "target")?.context("missing 'target' [x, y, z]")?;
    let weight = opt_f32(args, "weight")?.unwrap_or(1.0).clamp(0.0, 1.0);
    let clamp_ground = args
        .get("clamp_ground")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let ground_y = opt_f32(args, "ground_y")?.unwrap_or(ed.rig.ground_y);

    let mode = args.get("mode").and_then(Value::as_str);
    let use_fabrik = mode.is_some_and(|m| m.eq_ignore_ascii_case("fabrik"))
        || (mode.is_none() && args.get("chain").is_some());

    if use_fabrik {
        let arr = args
            .get("chain")
            .and_then(Value::as_array)
            .context("FABRIK requires 'chain' array of joint names or indices")?;
        let mut chain = Vec::with_capacity(arr.len());
        for item in arr {
            chain.push(resolve_joint(ed, i, item)?);
        }
        let constraints = match opt_f32(args, "cone_angle_deg")? {
            Some(deg) => {
                vec![
                    JointConstraint::Cone {
                        max_angle_rad: deg.to_radians().clamp(0.05, std::f32::consts::PI),
                    };
                    chain.len().saturating_sub(1)
                ]
            }
            None => Vec::new(),
        };
        let tol = opt_f32(args, "tolerance")?.unwrap_or(1e-3).max(1e-4);
        let max_iter = args
            .get("max_iterations")
            .and_then(Value::as_u64)
            .unwrap_or(24) as usize;
        let res = ed
            .solve_rig_fabrik(
                i,
                &chain,
                target,
                &constraints,
                tol,
                max_iter,
                weight,
                clamp_ground,
                ground_y,
            )
            .map_err(|e| anyhow!(e))?;
        return Ok(json!({
            "node": ed.graph.nodes[i].name,
            "mode": "fabrik",
            "reached": res.reached,
            "error": res.error,
            "iterations": res.iterations,
            "end_pos": res.end_pos.to_array(),
            "undo_steps": ed.history.undo_len(),
        }));
    }

    let (upper, mid, end, default_bend) =
        if let Some(limb) = args.get("limb").and_then(Value::as_str) {
            resolve_limb(ed, i, limb)?
        } else {
            let u = resolve_joint(
                ed,
                i,
                args.get("upper").context("missing 'upper' or 'limb'")?,
            )?;
            let m = resolve_joint(ed, i, args.get("mid").context("missing 'mid' or 'limb'")?)?;
            let e = resolve_joint(ed, i, args.get("end").context("missing 'end' or 'limb'")?)?;
            (u, m, e, Vec3::Z)
        };
    let pole = opt_vec3(args, "pole_target")?;
    let res = ed
        .solve_rig_two_bone_ik(
            i,
            upper,
            mid,
            end,
            target,
            pole,
            default_bend,
            weight,
            clamp_ground,
            ground_y,
        )
        .map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "mode": "two_bone",
        "reached": res.reached,
        "error": res.error,
        "iterations": res.iterations,
        "end_pos": res.end_pos.to_array(),
        "undo_steps": ed.history.undo_len(),
    }))
}

fn add_socket_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let name = args
        .get("name")
        .and_then(Value::as_str)
        .context("missing 'name'")?;
    let joint = resolve_joint(ed, i, args.get("joint").context("missing 'joint'")?)?;
    let offset = Transform {
        position: opt_vec3(args, "position")?.unwrap_or(Vec3::ZERO),
        rotation_deg: opt_vec3(args, "rotation_deg")?.unwrap_or(Vec3::ZERO),
        scale: opt_vec3(args, "scale")?.unwrap_or(Vec3::ONE),
    };
    let idx = ed
        .add_rig_socket(i, name, joint, offset)
        .map_err(|e| anyhow!(e))?;
    let asset = ed.rig_asset(i).context("rig missing")?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "socket_index": idx,
        "socket": name,
        "joint": asset.skeleton.joints[joint].name,
        "socket_count": asset.sockets.len(),
        "undo_steps": ed.history.undo_len(),
    }))
}

fn attach_to_socket_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let rig_i = node_arg(ed, args, "node")?;
    let child_i = node_arg(ed, args, "child")?;
    let sock = args
        .get("socket")
        .and_then(Value::as_str)
        .context("missing 'socket'")?;
    let has_off = args.get("position").is_some()
        || args.get("rotation_deg").is_some()
        || args.get("scale").is_some();
    let local_offset = if has_off {
        Some(Transform {
            position: opt_vec3(args, "position")?.unwrap_or(Vec3::ZERO),
            rotation_deg: opt_vec3(args, "rotation_deg")?.unwrap_or(Vec3::ZERO),
            scale: opt_vec3(args, "scale")?.unwrap_or(Vec3::ONE),
        })
    } else {
        None
    };
    ed.attach_to_rig_socket(rig_i, sock, child_i, local_offset)
        .map_err(|e| anyhow!(e))?;
    let t = ed.graph.nodes[child_i].transform;
    Ok(json!({
        "node": ed.graph.nodes[rig_i].name,
        "socket": sock,
        "child": ed.graph.nodes[child_i].name,
        "child_position": t.position.to_array(),
        "child_rotation_deg": t.rotation_deg.to_array(),
        "undo_steps": ed.history.undo_len(),
    }))
}

fn bake_anim_pack_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let mut kinds = Vec::new();
    if let Some(arr) = args.get("clips").and_then(Value::as_array) {
        for item in arr {
            let s = item
                .as_str()
                .context("'clips' entries must be clip names")?;
            let k = GameClip::parse(s).with_context(|| {
                format!("unknown game clip '{s}' (use Run, Jump, AttackSlash, HitReact, Death)")
            })?;
            kinds.push(k);
        }
    }
    let foot_lock = args
        .get("foot_lock")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let ground_y = opt_f32(args, "ground_y")?.unwrap_or(ed.rig.ground_y);
    let baked = ed
        .bake_rig_game_pack(i, &kinds, foot_lock, ground_y)
        .map_err(|e| anyhow!(e))?;
    let total = ed.rig_asset(i).map_or(0, |a| a.clips.len());
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "baked_clips": baked,
        "total_clips": total,
        "foot_lock": foot_lock,
        "ground_y": ground_y,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn generate_colliders_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let mode_s = args
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("multi_hull");
    let kind = ColliderKind::parse(mode_s).with_context(|| {
        format!("unknown collider mode '{mode_s}' (use multi_hull, convex_hull, box, capsule)")
    })?;
    let max_hulls = args
        .get("max_hulls")
        .and_then(Value::as_u64)
        .unwrap_or(8)
        .clamp(2, 16) as usize;
    let max_verts = args
        .get("max_verts")
        .and_then(Value::as_u64)
        .unwrap_or(32)
        .clamp(8, 128) as usize;
    let cfg = DecomposeConfig {
        kind,
        max_hulls,
        max_verts_per_hull: max_verts,
        ..Default::default()
    };
    let stats = ed
        .generate_node_colliders(i, &cfg)
        .map_err(|e| anyhow!(e))?;
    let hulls: Vec<Value> = ed
        .node_colliders(i)
        .unwrap_or(&[])
        .iter()
        .map(|p| {
            json!({
                "name": p.name,
                "verts": p.vertex_count,
                "tris": p.tri_count,
                "volume": p.volume,
            })
        })
        .collect();
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "mode": stats.kind.label(),
        "hull_count": stats.hull_count,
        "max_verts": stats.max_verts,
        "total_verts": stats.total_verts,
        "total_tris": stats.total_tris,
        "total_volume": stats.total_volume,
        "elapsed_ms": stats.elapsed_ms,
        "hulls": hulls,
        "undo_steps": ed.history.undo_len(),
    }))
}

fn export_game_prefab_tool(ed: &Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let path = args
        .get("path")
        .and_then(Value::as_str)
        .context("missing 'path' (.glb output path)")?;
    let include_colliders = args
        .get("include_colliders")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let include_sockets = args
        .get("include_sockets")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let include_attachments = args
        .get("include_attachments")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let aspect = opt_f32(args, "aspect")?.unwrap_or(16.0 / 9.0).max(0.1);
    let bytes = ed
        .export_game_prefab(
            i,
            Path::new(path),
            include_colliders,
            include_sockets,
            include_attachments,
            aspect,
        )
        .map_err(|e| anyhow!(e))?;
    let asset = ed.rig_asset(i);
    let colliders = if include_colliders {
        ed.node_colliders(i).map_or(0, |c| c.len())
    } else {
        0
    };
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "path": path,
        "bytes": bytes,
        "joints": asset.map_or(0, |a| a.skeleton.joints.len()),
        "clips": asset.map_or(0, |a| a.clips.len()),
        "sockets": if include_sockets { asset.map_or(0, |a| a.sockets.len()) } else { 0 },
        "attachments": if include_sockets && include_attachments { asset.map_or(0, |a| a.attachments.len()) } else { 0 },
        "colliders": colliders,
    }))
}

fn detach_socket_tool(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let socket = args
        .get("socket")
        .and_then(Value::as_str)
        .context("missing 'socket' name")?;
    let detached = ed.detach_rig_socket(i, socket).map_err(|e| anyhow!(e))?;
    Ok(json!({
        "node": ed.graph.nodes[i].name,
        "socket": socket,
        "detached": detached,
    }))
}

/// Live MCP dispatch for IK, sockets, game clips, colliders and prefab export.
pub fn prefab_tool(ed: &mut Editor, tool: &str, args: &Value) -> Option<Result<Value>> {
    Some(match tool {
        "solve_ik" => solve_ik_tool(ed, args),
        "add_socket" => add_socket_tool(ed, args),
        "attach_to_socket" => attach_to_socket_tool(ed, args),
        "detach_rig_socket" => detach_socket_tool(ed, args),
        "bake_anim_pack" => bake_anim_pack_tool(ed, args),
        "generate_colliders" => generate_colliders_tool(ed, args),
        "export_game_prefab" => export_game_prefab_tool(ed, args),
        _ => return None,
    })
}

/// JSON schemas for the prefab/IK/collider live MCP tools.
pub fn prefab_schemas(node: &Value) -> Vec<Value> {
    use crate::mcp::obj_schema;
    let v3 = json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3});
    vec![
        json!({
            "name": "solve_ik",
            "description": "Solve analytical 2-Bone IK (with pole_target) or constrained FABRIK chain on a rigged node. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "target"], json!({
                "node": node,
                "mode": {"type": "string", "enum": ["two_bone", "fabrik"]},
                "limb": {"type": "string", "enum": ["leg_l", "leg_r", "arm_l", "arm_r"]},
                "upper": {"type": ["string", "integer"]},
                "mid": {"type": ["string", "integer"]},
                "end": {"type": ["string", "integer"]},
                "chain": {"type": "array", "items": {"type": ["string", "integer"]}},
                "target": v3,
                "pole_target": v3,
                "cone_angle_deg": {"type": "number"},
                "weight": {"type": "number", "default": 1.0},
                "clamp_ground": {"type": "boolean", "default": false},
                "ground_y": {"type": "number", "default": 0.0}
            }))
        }),
        json!({
            "name": "add_socket",
            "description": "Add or update a named attachment socket on a skeleton joint (exported as empty child node in .glb). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "name", "joint"], json!({
                "node": node,
                "name": {"type": "string"},
                "joint": {"type": ["string", "integer"]},
                "position": v3,
                "rotation_deg": v3,
                "scale": {"type": ["number", "array"]}
            }))
        }),
        json!({
            "name": "attach_to_socket",
            "description": "Attach a scene mesh/CSG node to a named socket so it tracks the bone during scrubbing and playback. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "socket", "child"], json!({
                "node": node,
                "socket": {"type": "string"},
                "child": node,
                "position": v3,
                "rotation_deg": v3,
                "scale": {"type": ["number", "array"]}
            }))
        }),
        json!({
            "name": "detach_rig_socket",
            "description": "Detach any scene node attached to a named socket on a rigged node. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "socket"], json!({
                "node": node,
                "socket": {"type": "string"}
            }))
        }),
        json!({
            "name": "bake_anim_pack",
            "description": "Generate and bake IK-solved game animation clips (Run, Jump, AttackSlash, HitReact, Death) with optional Foot-Locking into FK keys. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "clips": {"type": "array", "items": {"type": "string"}},
                "foot_lock": {"type": "boolean", "default": true},
                "ground_y": {"type": "number", "default": 0.0}
            }))
        }),
        json!({
            "name": "generate_colliders",
            "description": "Generate Box, Capsule, single ConvexHull or Multi-Hull (2..=16 hulls, <= 32 verts each) collision proxies on a node. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node,
                "mode": {"type": "string", "enum": ["multi_hull", "convex_hull", "box", "capsule"], "default": "multi_hull"},
                "max_hulls": {"type": "integer", "default": 8},
                "max_verts": {"type": "integer", "default": 32}
            }))
        }),
        json!({
            "name": "export_game_prefab",
            "description": "Export a drop-in game prefab .glb containing skinned mesh, PBR textures, multi-clip animations, empty socket nodes, attached meshes and -colonly colliders.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node", "path"], json!({
                "node": node,
                "path": {"type": "string"},
                "include_colliders": {"type": "boolean", "default": true},
                "include_sockets": {"type": "boolean", "default": true},
                "include_attachments": {"type": "boolean", "default": true},
                "aspect": {"type": "number", "default": 1.7777778}
            }))
        }),
    ]
}

#[cfg(test)]
#[path = "live_prefab_tests.rs"]
mod tests;
