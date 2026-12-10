//! Live bridge between an agent and the open Studio window. The window listens on
//! 127.0.0.1 (newline-delimited JSON: `{"tool": .., "args": {..}}` -> `{"ok": .., "result"
//! | "error": ..}`); connection threads hand requests to the frame loop over a channel, so
//! every command runs on the UI thread through the same editor and undo history as the mouse.
//! This module holds the transport and the editor-only tools; GPU tools (set_hdri,
//! set_camera, render_preview) live in the viewer.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{self, Receiver, Sender};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_core::scene::MaterialKind;
use solis_model::{Blend, Csg, Primitive};

use crate::editor::model::{blend_from, default_shape, BoolOp};
use crate::editor::Editor;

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

fn serve(stream: TcpStream, tx: Sender<Request>) -> Result<()> {
    let mut out = stream.try_clone()?;
    for line in BufReader::new(stream).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(msg) => {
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
            Err(e) => json!({"ok": false, "error": format!("bad request: {e}")}),
        };
        writeln!(out, "{reply}")?;
        out.flush()?;
    }
    Ok(())
}

/// Binds 127.0.0.1:`port` (0 = any free port) and serves connections on background threads.
/// Returns the request channel and the bound port.
pub fn spawn_listener(port: u16) -> Result<(Receiver<Request>, u16)> {
    let listener = TcpListener::bind(("127.0.0.1", port))
        .with_context(|| format!("cannot bind 127.0.0.1:{port}"))?;
    let port = listener.local_addr()?.port();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let tx = tx.clone();
            std::thread::spawn(move || {
                if let Err(e) = serve(stream, tx) {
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

fn set_material(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let before = ed.graph.edit_state();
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
        let mut margs = m.clone();
        margs["node"] = json!(i);
        set_material(ed, &margs)?;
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

/// Editor tools; `None` when `tool` needs the viewer (GPU / camera). `at` is where new
/// objects appear when no position is given.
pub fn editor_tool(ed: &mut Editor, tool: &str, args: &Value, at: Vec3) -> Option<Result<Value>> {
    Some(match tool {
        "get_scene" => Ok(scene_json(ed)),
        "add_primitive" => add_primitive(ed, args, at),
        "csg_op" => csg_op(ed, args),
        "set_transform" => set_transform(ed, args),
        "set_material" => set_material(ed, args),
        "select" => node_arg(ed, args, "node").map(|i| {
            ed.selected = Some(i);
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
        }
    })
}

#[cfg(test)]
#[path = "live_tests.rs"]
mod tests;
