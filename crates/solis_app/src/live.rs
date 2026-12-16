//! Live bridge between an agent and the open Studio window. The window listens on
//! 127.0.0.1 (newline-delimited JSON: `{"tool": .., "args": {..}}` -> `{"ok": .., "result"
//! | "error": ..}`); connection threads hand requests to the frame loop over a channel, so
//! every command runs on the UI thread through the same editor and undo history as the mouse.
//! This module holds the transport and the editor-only tools; GPU tools (set_hdri,
//! set_camera, render_preview) live in the viewer.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_core::scene::MaterialKind;
use solis_model::{Blend, Csg, Primitive};

use crate::editor::model::{blend_from, default_shape, BoolOp, CsgMod};
use crate::editor::Editor;
use crate::editor_ops::OriginMode;
use crate::mcp_security::{ApiKeyAuth, RateLimiter};

pub const DEFAULT_PORT: u16 = 7878;

pub struct Request {
    pub tool: String,
    pub args: Value,
    pub reply: Sender<Value>,
}

impl Request {
    pub fn answer(&self, r: Result<Value>) {
        let msg = match r {
            Ok(v) => json!({"ok": true, "result": v}),
            Err(e) => json!({"ok": false, "error": format!("{e:#}")}),
        };
        let _ = self.reply.send(msg);
    }
}

fn serve(
    stream: TcpStream,
    tx: Sender<Request>,
    auth: Arc<ApiKeyAuth>,
    limiter: Arc<Mutex<RateLimiter>>,
) -> Result<()> {
    let mut out = stream.try_clone()?;
    for line in BufReader::new(stream).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(msg) => {
                if let Err(err) = auth.authenticate_request(&msg) {
                    json!({"ok": false, "error": err})
                } else if !limiter
                    .lock()
                    .map(|mut rl| rl.check_rate_limit())
                    .unwrap_or(false)
                {
                    json!({"ok": false, "error": "rate limit exceeded"})
                } else {
                    let (rtx, rrx) = mpsc::channel();
                    let tool = msg
                        .get("tool")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let args = msg.get("args").cloned().unwrap_or(json!({}));
                    tx.send(Request {
                        tool,
                        args,
                        reply: rtx,
                    })
                    .map_err(|_| anyhow!("window closed"))?;
                    rrx.recv()
                        .unwrap_or_else(|_| json!({"ok": false, "error": "window closed"}))
                }
            }
            Err(e) => json!({"ok": false, "error": format!("bad request: {e}")}),
        };
        writeln!(out, "{reply}")?;
        out.flush()?;
    }
    Ok(())
}

/// Binds 127.0.0.1:`port` (0 = any free port) and serves connections on background threads.
/// Enforces optional Authorization Bearer / X-API-Key authentication (`SOLIS_API_KEY` or
/// `SOLIS_LIVE_TOKEN`) and token-bucket rate limiting (`SOLIS_RATE_LIMIT`).
/// Returns the request channel and the bound port.
pub fn spawn_listener(port: u16) -> Result<(Receiver<Request>, u16)> {
    let listener = TcpListener::bind(("127.0.0.1", port))
        .with_context(|| format!("cannot bind 127.0.0.1:{port}"))?;
    let port = listener.local_addr()?.port();
    let (tx, rx) = mpsc::channel();
    let auth = Arc::new(ApiKeyAuth::from_env_vars(&[
        "SOLIS_API_KEY",
        "SOLIS_LIVE_TOKEN",
    ]));
    let limiter = Arc::new(Mutex::new(RateLimiter::from_env()));
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let tx = tx.clone();
            let auth = Arc::clone(&auth);
            let limiter = Arc::clone(&limiter);
            std::thread::spawn(move || {
                if let Err(e) = serve(stream, tx, auth, limiter) {
                    eprintln!("live: connection closed: {e:#}");
                }
            });
        }
    });
    Ok((rx, port))
}

fn vec3(args: &Value, key: &str) -> Result<Option<Vec3>> {
    let Some(v) = args.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    if let Some(s) = v.as_f64() {
        return Ok(Some(Vec3::splat(s as f32)));
    }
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
    Ok(Some(Vec3::from(a)))
}

fn num(args: &Value, key: &str) -> Option<f32> {
    args.get(key).and_then(Value::as_f64).map(|x| x as f32)
}

/// Node by index or exact name (`node`, `target`, `tool` ... keys).
pub fn node_arg(ed: &Editor, args: &Value, key: &str) -> Result<usize> {
    let v = args
        .get(key)
        .with_context(|| format!("missing '{key}' (node name or index)"))?;
    if let Some(i) = v.as_u64() {
        let i = i as usize;
        return if i < ed.graph.nodes.len() {
            Ok(i)
        } else {
            bail!("no node {i}")
        };
    }
    let name = v
        .as_str()
        .with_context(|| format!("'{key}' must be a name or index"))?;
    ed.graph
        .nodes
        .iter()
        .position(|n| n.name == name)
        .with_context(|| format!("no node named '{name}'"))
}

fn node_json(ed: &Editor, i: usize) -> Value {
    let n = &ed.graph.nodes[i];
    let t = &n.transform;
    let m = ed.graph.materials.get(n.material as usize);
    let mesh = ed.graph.meshes.get(n.mesh);
    let tris = mesh.map_or(0, |m| m.indices.len() / 3);
    json!({
        "index": i, "name": n.name, "visible": n.visible, "triangles": tris,
        "has_uv": mesh.is_some_and(|m| m.uvs.is_some()),
        "has_tangents": mesh.is_some_and(|m| m.tangents.is_some()),
        "position": t.position.to_array(), "rotation_deg": t.rotation_deg.to_array(),
        "scale": t.scale.to_array(), "modelled": ed.node_csg(i).is_some(),
        "material": m.map(|m| json!({
            "index": n.material, "name": m.name, "kind": m.kind.name(),
            "base_color": m.albedo.to_array(), "metallic": m.metallic, "roughness": m.roughness,
            "ior": m.ior, "transmission": m.transmission, "emission": m.emission.to_array(),
            "has_normal_map": m.normal_tex.is_some(), "has_ao_map": m.ao_tex.is_some()
        }))
    })
}

pub fn scene_json(ed: &Editor) -> Value {
    let c = &ed.graph.camera;
    json!({
        "nodes": (0..ed.graph.nodes.len()).map(|i| node_json(ed, i)).collect::<Vec<_>>(),
        "selected": ed.selected,
        "undo_steps": ed.history.undo_len(),
        "camera": {"position": c.position.to_array(), "target": c.target.to_array(), "fov_deg": c.vfov_deg},
    })
}

fn set_transform(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let before = ed.graph.edit_state();
    let t = &mut ed.graph.nodes[i].transform;
    if let Some(p) = vec3(args, "position")? {
        t.position = p;
    }
    if let Some(r) = vec3(args, "rotation_deg")? {
        t.rotation_deg = r;
    }
    if let Some(s) = vec3(args, "scale")? {
        t.scale = s;
    }
    if let Some(v) = args.get("visible").and_then(Value::as_bool) {
        ed.graph.nodes[i].visible = v;
    }
    ed.sync_all_socket_attachments();
    ed.commit_step(before);
    Ok(node_json(ed, i))
}

fn apply_material_args(ed: &mut Editor, i: usize, args: &Value) -> Result<()> {
    let mi = ed.graph.nodes[i].material as usize;
    let m = ed
        .graph
        .materials
        .get_mut(mi)
        .context("node has no material")?;
    if let Some(k) = args.get("kind").and_then(Value::as_str) {
        m.kind = [
            MaterialKind::Principled,
            MaterialKind::Diffuse,
            MaterialKind::Mirror,
            MaterialKind::Glass,
        ]
        .into_iter()
        .find(|x| x.name() == k)
        .with_context(|| format!("unknown material kind '{k}'"))?;
    }
    if let Some(c) = vec3(args, "base_color")? {
        m.albedo = c.clamp(Vec3::ZERO, Vec3::ONE);
    }
    for (key, field, lo, hi) in [
        ("metallic", &mut m.metallic, 0.0, 1.0),
        ("roughness", &mut m.roughness, 0.0, 1.0),
        ("transmission", &mut m.transmission, 0.0, 1.0),
        ("ior", &mut m.ior, 1.0, 3.0),
    ] {
        if let Some(x) = num(args, key) {
            *field = x.clamp(lo, hi);
        }
    }
    let color = vec3(args, "emission")?;
    let strength = num(args, "emission_strength");
    if color.is_some() || strength.is_some() {
        let base = color.unwrap_or(Vec3::ONE).max(Vec3::ZERO);
        m.emission = base * strength.unwrap_or(1.0).max(0.0);
    }
    Ok(())
}

fn set_material(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let before = ed.graph.edit_state();
    apply_material_args(ed, i, args)?;
    ed.commit_step(before);
    Ok(node_json(ed, i))
}

fn add_primitive(ed: &mut Editor, args: &Value, at: Vec3) -> Result<Value> {
    let kind = args.get("kind").and_then(Value::as_str).unwrap_or("Box");
    let size = num(args, "size").unwrap_or(0.1).max(1e-3);
    let pos = vec3(args, "position")?.unwrap_or(at);
    let i = if let Some(c) = args.get("csg") {
        let csg: Csg = serde_json::from_value(c.clone()).context("bad 'csg' tree")?;
        ed.add_csg(kind, csg, pos).map_err(anyhow::Error::msg)?
    } else {
        let shape: Primitive = match args.get("shape") {
            Some(s) => serde_json::from_value(s.clone()).context("bad 'shape'")?,
            None => {
                default_shape(kind, size).with_context(|| format!("unknown primitive '{kind}'"))?
            }
        };
        ed.add_primitive(kind, shape, pos)
            .map_err(anyhow::Error::msg)?
    };
    if let Some(name) = args.get("name").and_then(Value::as_str) {
        ed.graph.nodes[i].name = name.to_owned();
    }
    if let Some(m) = args.get("material").filter(|m| m.is_object()) {
        // Apply on the same undo step as creation so one Ctrl+Z removes the whole object.
        let before = ed.graph.edit_state();
        apply_material_args(ed, i, m)?;
        ed.commit(before);
    }
    Ok(node_json(ed, i))
}

fn csg_op(ed: &mut Editor, args: &Value) -> Result<Value> {
    let target = node_arg(ed, args, "target")?;
    let tool = node_arg(ed, args, "tool")?;
    let op_name = args.get("op").and_then(Value::as_str).unwrap_or("subtract");
    let op = BoolOp::ALL
        .into_iter()
        .find(|o| o.label().eq_ignore_ascii_case(op_name))
        .with_context(|| format!("op must be union, subtract or intersect, got '{op_name}'"))?;
    let blend = match args.get("blend") {
        Some(b) if b.is_object() => blend_from(
            b.get("kind").and_then(Value::as_str).unwrap_or("sharp"),
            num(b, "radius").unwrap_or(0.0),
        ),
        _ => Blend::Sharp,
    };
    ed.boolean(target, tool, op, blend)
        .map_err(anyhow::Error::msg)?;
    Ok(node_json(ed, target))
}

fn delete_node(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let name = ed.graph.nodes[i].name.clone();
    ed.selected = Some(i);
    let deleted = ed.delete_selected();
    Ok(json!({"deleted": deleted, "name": name, "nodes": ed.graph.nodes.len()}))
}

fn duplicate_node(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    ed.selected = Some(i);
    let copy = ed
        .duplicate_selected()
        .context("failed to duplicate node")?;
    if let Some(p) = vec3(args, "position")? {
        ed.graph.nodes[copy].transform.position = p;
    }
    if let Some(name) = args.get("name").and_then(Value::as_str) {
        ed.graph.nodes[copy].name = name.to_owned();
    }
    Ok(node_json(ed, copy))
}

fn apply_material_preset(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let name = args
        .get("preset")
        .and_then(Value::as_str)
        .context("missing 'preset'")?;
    let preset = crate::presets::MATERIAL_PRESETS
        .iter()
        .find(|p| p.name.eq_ignore_ascii_case(name.trim()))
        .with_context(|| format!("unknown material preset '{name}'"))?;
    ed.selected = Some(i);
    ed.apply_material_preset(preset);
    Ok(node_json(ed, i))
}

fn apply_light_preset(ed: &mut Editor, args: &Value) -> Result<Value> {
    let name = args
        .get("preset")
        .and_then(Value::as_str)
        .context("missing 'preset'")?;
    let preset = crate::editor::lights::LIGHT_PRESETS
        .iter()
        .find(|p| p.name.eq_ignore_ascii_case(name.trim()))
        .with_context(|| format!("unknown light preset '{name}'"))?;
    let count = ed.apply_light_preset(preset);
    Ok(json!({
        "preset": preset.name,
        "lights": count,
        "env_strength": preset.env_strength,
        "env_rotation_deg": preset.env_rotation_deg,
        "background": preset.background,
    }))
}

fn csg_modifier(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let kind = args
        .get("modifier")
        .and_then(Value::as_str)
        .context("missing 'modifier' (mirror, array, radial, round, shell, pop)")?;
    let axis = match args.get("axis") {
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "x" => 0,
            "y" => 1,
            "z" => 2,
            other => bail!("unknown axis '{other}' (use x, y, z)"),
        },
        Some(v) => v.as_u64().unwrap_or(0).min(2) as usize,
        None => 0,
    };
    let count = args.get("count").and_then(Value::as_u64).unwrap_or(4) as u32;
    let m = match kind.trim().to_ascii_lowercase().as_str() {
        "mirror" => CsgMod::Mirror { axis },
        "array" => {
            let off = vec3(args, "offset")?.unwrap_or(Vec3::new(0.15, 0.0, 0.0));
            CsgMod::Array {
                count,
                offset: off.to_array(),
            }
        }
        "radial" => CsgMod::Radial { count, axis },
        "round" | "bevel" => CsgMod::Round {
            radius: num(args, "radius").unwrap_or(0.01),
        },
        "shell" | "hollow" => CsgMod::Shell {
            thickness: num(args, "thickness").unwrap_or(0.01),
        },
        "pop" => CsgMod::Pop,
        other => bail!("unknown modifier '{other}'"),
    };
    ed.apply_csg_modifier(i, m).map_err(anyhow::Error::msg)?;
    let mut out = node_json(ed, i);
    out["csg_tree"] = json!(ed.node_csg(i).map(|c| c.tree_rows()));
    Ok(out)
}

fn add_profile(ed: &mut Editor, args: &Value, at: Vec3) -> Result<Value> {
    let mode = args
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("lathe")
        .trim()
        .to_ascii_lowercase();
    let size = num(args, "size").unwrap_or(0.25).max(1e-3);
    let bevel = num(args, "bevel").unwrap_or(0.003).max(0.0);
    let pos = vec3(args, "position")?.unwrap_or(at);
    let profile: Vec<[f32; 2]> = if let Some(arr) = args.get("profile").and_then(Value::as_array) {
        let mut pts = Vec::with_capacity(arr.len());
        for p in arr {
            let pair: Vec<f32> = p
                .as_array()
                .context("each profile point must be [x, y]")?
                .iter()
                .filter_map(Value::as_f64)
                .map(|x| x as f32)
                .collect();
            let xy: [f32; 2] = pair
                .try_into()
                .map_err(|_| anyhow!("each profile point must have 2 coordinates"))?;
            pts.push(xy);
        }
        pts
    } else if mode == "extrude" {
        let preset = args
            .get("preset")
            .and_then(Value::as_str)
            .unwrap_or("HexNut");
        solis_model::extrude_preset(preset, size)
            .with_context(|| format!("unknown extrude preset '{preset}'"))?
    } else {
        let preset = args.get("preset").and_then(Value::as_str).unwrap_or("Vase");
        solis_model::lathe_preset(preset, size)
            .with_context(|| format!("unknown lathe preset '{preset}'"))?
    };
    let label = args
        .get("name")
        .and_then(Value::as_str)
        .or_else(|| args.get("preset").and_then(Value::as_str))
        .unwrap_or(if mode == "extrude" {
            "Extrude"
        } else {
            "Lathe"
        });
    let i = match mode.as_str() {
        "extrude" => {
            let height = num(args, "height").unwrap_or(size * 0.25).max(1e-3);
            ed.add_extrude(label, profile, height, bevel, pos)
                .map_err(anyhow::Error::msg)?
        }
        "lathe" | "revolve" => ed
            .add_lathe(label, profile, bevel, pos)
            .map_err(anyhow::Error::msg)?,
        other => bail!("mode must be 'lathe' or 'extrude', got '{other}'"),
    };
    if let Some(name) = args.get("name").and_then(Value::as_str) {
        ed.graph.nodes[i].name = name.to_owned();
    }
    if let Some(m) = args.get("material").filter(|m| m.is_object()) {
        let before = ed.graph.edit_state();
        apply_material_args(ed, i, m)?;
        ed.commit(before);
    }
    Ok(node_json(ed, i))
}

fn join_nodes(ed: &mut Editor, args: &Value) -> Result<Value> {
    if let Some(arr) = args.get("nodes").and_then(Value::as_array) {
        let mut resolved = Vec::new();
        for item in arr {
            let dummy = json!({"n": item});
            resolved.push(node_arg(ed, &dummy, "n")?);
        }
        if resolved.len() < 2 {
            bail!("'nodes' must contain at least 2 nodes");
        }
        ed.multi_selected.clear();
        for &i in &resolved {
            ed.multi_selected.insert(i);
        }
        ed.selected = Some(resolved[0]);
    }
    let idx = ed.join_selected().map_err(anyhow::Error::msg)?;
    Ok(node_json(ed, idx))
}

fn separate_loose(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let created = ed.separate_loose_parts(i).map_err(anyhow::Error::msg)?;
    Ok(json!({
        "node": node_json(ed, i),
        "created": created.iter().map(|&k| node_json(ed, k)).collect::<Vec<_>>(),
    }))
}

fn set_origin(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let m = args
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("geometry");
    let mode = OriginMode::parse(m)
        .with_context(|| format!("mode must be geometry, bottom or world, got '{m}'"))?;
    let pos = ed.set_origin(i, mode).map_err(anyhow::Error::msg)?;
    Ok(json!({"node": node_json(ed, i), "position": pos.to_array()}))
}

/// Editor tools; `None` when `tool` needs the viewer (GPU / camera). `at` is where new
/// objects appear when no position is given.
pub fn editor_tool(ed: &mut Editor, tool: &str, args: &Value, at: Vec3) -> Option<Result<Value>> {
    Some(match tool {
        "get_scene" => Ok(scene_json(ed)),
        "add_primitive" => add_primitive(ed, args, at),
        "add_profile" => add_profile(ed, args, at),
        "csg_op" => csg_op(ed, args),
        "csg_modifier" => csg_modifier(ed, args),
        "set_transform" => set_transform(ed, args),
        "set_material" => set_material(ed, args),
        "delete_node" => delete_node(ed, args),
        "duplicate_node" => duplicate_node(ed, args),
        "join_nodes" => join_nodes(ed, args),
        "separate_loose" => separate_loose(ed, args),
        "set_origin" => set_origin(ed, args),
        "apply_material_preset" => apply_material_preset(ed, args),
        "apply_light_preset" => apply_light_preset(ed, args),
        "select" => node_arg(ed, args, "node").map(|i| {
            ed.select_node(i, false);
            node_json(ed, i)
        }),
        "undo" => Ok(json!({"undone": ed.undo()})),
        "redo" => Ok(json!({"redone": ed.redo()})),
        "export_glb" => {
            let path = args
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("solis_scene.glb");
            let aspect = num(args, "aspect").unwrap_or(16.0 / 9.0);
            ed.export_glb(std::path::Path::new(path), aspect)
                .map(|bytes| json!({"path": path, "bytes": bytes}))
                .map_err(anyhow::Error::msg)
        }
        _ => {
            return crate::live_physics::physics_tool(ed, tool, args)
                .or_else(|| crate::live_sculpt::sculpt_tool(ed, tool, args))
                .or_else(|| crate::live_hair::hair_tool(ed, tool, args))
                .or_else(|| crate::live_gamedev::gamedev_tool(ed, tool, args))
                .or_else(|| crate::live_smart_tex::smart_tex_tool(ed, tool, args))
                .or_else(|| crate::live_rig::rig_tool(ed, tool, args))
                .or_else(|| crate::live_morph::morph_tool(ed, tool, args))
                .or_else(|| crate::live_prefab::prefab_tool(ed, tool, args))
                .or_else(|| crate::live_world::world_tool(ed, tool, args))
                .or_else(|| crate::live_poly::poly_tool(ed, tool, args, at))
                .or_else(|| crate::live_render::render_tool(ed, tool, args))
        }
    })
}

#[cfg(test)]
#[path = "live_tests.rs"]
mod tests;
