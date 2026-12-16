//! Live MCP cloth tools: `add_cloth` (turn a node into cloth, or create a new grid cloth)
//! and `add_soft_body` (turn a node into a pressure soft body, or create a new soft ball).
//! Each is one undo step; `step_physics` / `reset_physics` drive cloth with the rigid
//! bodies in the same fixed-step loop.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_core::physics_props::{PhysicsProps, PinPreset};
use solis_core::scene::{Material, Mesh, Scene};

use crate::demo_cloth::{ball_mesh, cloth_mesh, cloth_props, soft_props};
use crate::editor::Editor;
use crate::live::node_arg;

fn f32_arg(args: &Value, key: &str) -> Option<f32> {
    args.get(key).and_then(Value::as_f64).map(|x| x as f32)
}

fn vec_arg(args: &Value, key: &str) -> Result<Option<Vec3>> {
    let Some(v) = args.get(key) else {
        return Ok(None);
    };
    let a = v
        .as_array()
        .filter(|a| a.len() == 3)
        .with_context(|| format!("'{key}' must be [x, y, z]"))?;
    let c: Vec<f32> = a
        .iter()
        .filter_map(Value::as_f64)
        .map(|x| x as f32)
        .collect();
    match c.as_slice() {
        [x, y, z] if c.iter().all(|v| v.is_finite()) => Ok(Some(Vec3::new(*x, *y, *z))),
        _ => bail!("'{key}' must hold 3 finite numbers"),
    }
}

/// Shared overrides: mass, friction, thickness, damping, compliances, stiffness (0..1).
fn apply_common(p: &mut PhysicsProps, args: &Value) {
    if let Some(m) = f32_arg(args, "mass") {
        p.mass = m.max(0.0);
    }
    if let Some(f) = f32_arg(args, "friction") {
        p.friction = f.clamp(0.0, 2.0);
    }
    let d = &mut p.deform;
    if let Some(t) = f32_arg(args, "thickness") {
        d.thickness = t.clamp(1e-4, 0.1);
    }
    if let Some(v) = f32_arg(args, "damping") {
        d.damping = v.clamp(0.0, 10.0);
    }
    if let Some(s) = f32_arg(args, "stiffness") {
        // 0 = very soft folds (1e4), 1 = stiff (10).
        d.bend_compliance = 10f32.powf(4.0 - 3.0 * s.clamp(0.0, 1.0));
    }
    if let Some(c) = f32_arg(args, "bend_compliance") {
        d.bend_compliance = c.max(0.0);
    }
    if let Some(c) = f32_arg(args, "stretch_compliance") {
        d.stretch_compliance = c.max(0.0);
    }
    if let Some(c) = f32_arg(args, "compression_compliance") {
        d.compression_compliance = c.max(0.0);
    }
    if let Some(v) = f32_arg(args, "pressure") {
        d.pressure = v.clamp(0.0, 4.0);
    }
}

fn new_node(ed: &mut Editor, mesh: Mesh, color: Vec3, roughness: f32) -> Result<usize> {
    let name = mesh.name.clone();
    let scene = Scene {
        meshes: vec![mesh],
        materials: vec![Material::principled(&name, color, 0.0, roughness)],
        camera: ed.graph.camera,
        environment: ed.graph.environment,
        textures: Vec::new(),
    };
    let r = ed.import_scene(scene);
    if r.is_empty() {
        bail!("could not add '{name}'");
    }
    Ok(r.start)
}

fn target(
    ed: &mut Editor,
    args: &Value,
    make: impl FnOnce(&mut Editor) -> Result<usize>,
) -> Result<(usize, bool)> {
    if ed.phys.is_active() {
        bail!("reset the simulation first (reset_physics)");
    }
    if args.get("node").is_some() {
        Ok((node_arg(ed, args, "node")?, false))
    } else {
        Ok((make(ed)?, true))
    }
}

fn finish(ed: &mut Editor, i: usize, p: PhysicsProps, created: bool) -> Value {
    if created {
        // Part of the import's undo step.
        if let Some(n) = ed.graph.nodes.get_mut(i) {
            n.physics = p.clone();
        }
    } else {
        ed.set_physics(i, p.clone());
    }
    let d = &p.deform;
    json!({"node": ed.graph.nodes.get(i).map(|n| n.name.clone()), "created": created,
        "type": p.body.name(), "mass": p.mass, "friction": p.friction,
        "thickness": d.thickness, "bend_compliance": d.bend_compliance,
        "stretch_compliance": d.stretch_compliance, "pressure": d.pressure,
        "pin": d.pin.name(), "vertices": ed.graph.nodes.get(i)
            .and_then(|n| ed.graph.meshes.get(n.mesh)).map(|m| m.positions.len())})
}

fn add_cloth(ed: &mut Editor, args: &Value) -> Result<Value> {
    let pin = match args.get("pinned").and_then(Value::as_str) {
        Some(s) => PinPreset::parse(s).with_context(|| format!("unknown pin preset '{s}'"))?,
        None => PinPreset::None,
    };
    let size = f32_arg(args, "size").unwrap_or(1.0).clamp(0.05, 20.0);
    let res = args
        .get("res")
        .and_then(Value::as_u64)
        .unwrap_or(48)
        .clamp(2, 256) as u32;
    let at = vec_arg(args, "position")?.unwrap_or(Vec3::new(0.0, 1.0, 0.0));
    let (i, created) = target(ed, args, |ed| {
        let name = ed.unique_name("Cloth");
        let m = cloth_mesh(&name, res, size, at, 0);
        new_node(ed, m, Vec3::new(0.55, 0.52, 0.48), 0.85)
    })?;
    let mut p = cloth_props(pin);
    apply_common(&mut p, args);
    Ok(finish(ed, i, p, created))
}

fn add_soft(ed: &mut Editor, args: &Value) -> Result<Value> {
    let r = f32_arg(args, "radius").unwrap_or(0.12).clamp(0.02, 5.0);
    let at = vec_arg(args, "position")?.unwrap_or(Vec3::new(0.0, 1.0, 0.0));
    let (i, created) = target(ed, args, |ed| {
        let name = ed.unique_name("SoftBall");
        let m = ball_mesh(&name, at, r, 3, 0);
        new_node(ed, m, Vec3::new(0.62, 0.05, 0.04), 0.35)
    })?;
    let mut p = soft_props();
    apply_common(&mut p, args);
    Ok(finish(ed, i, p, created))
}

/// `None` when `tool` is not a cloth tool.
pub fn cloth_tool(ed: &mut Editor, tool: &str, args: &Value) -> Option<Result<Value>> {
    Some(match tool {
        "add_cloth" => add_cloth(ed, args),
        "add_soft_body" => add_soft(ed, args),
        _ => return None,
    })
}

pub fn cloth_schemas(node: &Value) -> Vec<Value> {
    use crate::mcp::obj_schema;
    let common = |mut v: Value| {
        if let Some(o) = v.as_object_mut() {
            o.insert("node".into(), node.clone());
            for k in [
                "mass",
                "friction",
                "thickness",
                "damping",
                "stiffness",
                "bend_compliance",
                "stretch_compliance",
                "compression_compliance",
                "pressure",
            ] {
                o.insert(k.into(), json!({"type": "number"}));
            }
            o.insert(
                "position".into(),
                json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}),
            );
        }
        v
    };
    vec![
        json!({"name": "add_cloth",
            "description": "Make `node` an XPBD cloth, or (without node) add a new square grid cloth of `size` m with `res` x `res` vertices at `position` (centre, lying flat). pinned: none | corners | top_corners | top_edge. stiffness 0..1 (bending), mass kg (0 = 0.3 kg/m^2), thickness m. One undo step; simulate with play_physics / step_physics.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&[], common(json!({
                "size": {"type": "number", "default": 1.0}, "res": {"type": "integer", "default": 48},
                "pinned": {"type": "string", "enum": ["none", "corners", "top_corners", "top_edge"]}})))}),
        json!({"name": "add_soft_body",
            "description": "Make `node` (a closed mesh) a pressure soft body, or (without node) add a new soft ball of `radius` m at `position`. pressure = target volume / rest volume. One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&[], common(json!({"radius": {"type": "number", "default": 0.12}})))}),
    ]
}
