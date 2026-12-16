//! Live MCP physics tools: add_physics_body, fracture_node, step_physics, reset_physics,
//! play_physics. They run on the UI thread like the other editor tools (shared undo).

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use solis_core::physics_props::{BodyKind, ColliderKind};

use crate::editor::Editor;
use crate::live::node_arg;
use crate::physics_sim::SimState;

pub const PHYSICS_TOOLS: [&str; 9] = [
    "add_physics_body",
    "fracture_node",
    "step_physics",
    "reset_physics",
    "play_physics",
    "set_physics_world",
    "add_cloth",
    "add_soft_body",
    "add_fluid_emitter",
];

fn state_name(s: SimState) -> &'static str {
    match s {
        SimState::Stopped => "stopped",
        SimState::Playing => "playing",
        SimState::Paused => "paused",
    }
}

pub fn status(ed: &Editor) -> Value {
    let st = &ed.phys.stats;
    json!({
        "state": state_name(ed.phys.state), "steps": st.steps, "time": ed.phys.sim_time(),
        "bodies": st.bodies, "fractures": st.fractures, "nodes": ed.graph.nodes.len(),
        "sim_ms": st.sim_ms, "bvh_ms": st.bvh_ms, "flatten_ms": st.flatten_ms,
        "upload_ms": st.upload_ms, "bvh_full_rebuild": st.full, "undo_steps": ed.history.undo_len(),
        "particles": st.particles, "cloth_ms": st.deform_ms, "gpu_refit": st.gpu_refit,
        "fluid": fluid_status(ed),
    })
}

fn fluid_status(ed: &Editor) -> Value {
    let f = &ed.phys.fluid;
    let s = &f.stats;
    json!({"running": f.is_running(), "particles": f.particles(), "substeps": s.substeps,
        "sim_ms": s.sim_ms, "gpu_timed": s.gpu_timed, "readback_ms": s.readback_ms,
        "surface_ms": s.surface_ms, "triangles": s.triangles, "grid": s.dims,
        "error": f.error})
}

fn f32_arg(args: &Value, key: &str) -> Option<f32> {
    args.get(key).and_then(Value::as_f64).map(|x| x as f32)
}

fn add_body(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let mut p = ed.graph.nodes[i].physics.clone();
    let kind = args
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("dynamic");
    p.body = BodyKind::parse(kind).with_context(|| format!("unknown body type '{kind}'"))?;
    if let Some(c) = args.get("collider").and_then(Value::as_str) {
        p.collider = ColliderKind::parse(c).with_context(|| format!("unknown collider '{c}'"))?;
    }
    if let Some(m) = f32_arg(args, "mass") {
        p.mass = m.max(0.0);
    }
    if let Some(f) = f32_arg(args, "friction") {
        p.friction = f.clamp(0.0, 2.0);
    }
    if let Some(r) = f32_arg(args, "restitution") {
        p.restitution = r.clamp(0.0, 1.0);
    }
    if let Some(f) = args.get("fracture").filter(|f| f.is_object()) {
        let fr = &mut p.fracture;
        fr.on_impact = f.get("on_impact").and_then(Value::as_bool).unwrap_or(true);
        if let Some(n) = f.get("count").and_then(Value::as_u64) {
            fr.shards = n.clamp(2, 256) as u32;
        }
        if let Some(s) = f.get("seed").and_then(Value::as_u64) {
            fr.seed = s;
        }
        if let Some(t) = f32_arg(f, "threshold") {
            fr.threshold = t.max(0.0);
        }
    }
    ed.set_physics(i, p.clone());
    Ok(
        json!({"node": ed.graph.nodes[i].name, "type": p.body.name(),
        "collider": p.collider.name(), "mass": p.mass, "friction": p.friction,
        "restitution": p.restitution, "fracture_on_impact": p.fracture.on_impact}),
    )
}

fn fracture(ed: &mut Editor, args: &Value) -> Result<Value> {
    let i = node_arg(ed, args, "node")?;
    let count = args.get("count").and_then(Value::as_u64).unwrap_or(24) as u32;
    let seed = args.get("seed").and_then(Value::as_u64).unwrap_or(1);
    let shards = ed.fracture_node(i, count, seed).map_err(|e| anyhow!(e))?;
    let names: Vec<&str> = shards
        .iter()
        .filter_map(|&s| ed.graph.nodes.get(s).map(|n| n.name.as_str()))
        .collect();
    Ok(json!({"shards": names.len(), "nodes": names}))
}

fn set_world(ed: &mut Editor, args: &Value) -> Result<Value> {
    if let Some(arr) = args.get("gravity").and_then(Value::as_array) {
        let g: Vec<f32> = arr
            .iter()
            .filter_map(Value::as_f64)
            .map(|x| x as f32)
            .collect();
        if let Ok(a) = <[f32; 3]>::try_from(g) {
            ed.phys.gravity = solis_core::glam::Vec3::from(a);
        }
    }
    if let Some(n) = args.get("substeps").and_then(Value::as_u64) {
        ed.phys.substeps = n.clamp(1, 16) as u32;
    }
    if let Some(n) = args.get("cloth_substeps").and_then(Value::as_u64) {
        ed.phys.cloth_substeps = n.clamp(1, 64) as u32;
    }
    if let Some(arr) = args.get("wind_direction").and_then(Value::as_array) {
        let w: Vec<f32> = arr
            .iter()
            .filter_map(Value::as_f64)
            .map(|x| x as f32)
            .collect();
        if let Ok(a) = <[f32; 3]>::try_from(w) {
            ed.phys.wind.direction = solis_core::glam::Vec3::from(a);
        }
    }
    if let Some(s) = f32_arg(args, "wind_strength") {
        ed.phys.wind.strength = s.max(0.0);
    }
    if let Some(t) = f32_arg(args, "wind_turbulence") {
        ed.phys.wind.turbulence = t.clamp(0.0, 2.0);
    }
    Ok(json!({
        "gravity": ed.phys.gravity.to_array(),
        "substeps": ed.phys.substeps,
        "cloth_substeps": ed.phys.cloth_substeps,
        "wind_direction": ed.phys.wind.direction.to_array(),
        "wind_strength": ed.phys.wind.strength,
        "wind_turbulence": ed.phys.wind.turbulence,
    }))
}

/// `None` when `tool` is not a physics tool.
pub fn physics_tool(ed: &mut Editor, tool: &str, args: &Value) -> Option<Result<Value>> {
    Some(match tool {
        "add_physics_body" => add_body(ed, args),
        "fracture_node" => fracture(ed, args),
        "set_physics_world" => set_world(ed, args),
        "step_physics" => {
            let n = args
                .get("n")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .min(100_000) as u32;
            ed.phys_step(n);
            Ok(status(ed))
        }
        "reset_physics" => {
            let reset = ed.phys_reset();
            Ok(json!({"reset": reset, "status": status(ed)}))
        }
        "play_physics" => {
            let play = args.get("play").and_then(Value::as_bool).unwrap_or(true);
            ed.phys_play(play);
            Ok(status(ed))
        }
        _ => {
            return crate::live_cloth::cloth_tool(ed, tool, args)
                .or_else(|| crate::live_fluid::fluid_tool(ed, tool, args))
        }
    })
}

/// Schemas of the live physics tools.
pub fn physics_schemas(node: &Value) -> Vec<Value> {
    use crate::mcp::obj_schema;
    let mut v = vec![
        json!({"name": "add_physics_body",
            "description": "Make a node a rigid body (one undo step). type: dynamic | static | none; collider: auto (convex hull) | box | sphere | plane; mass in kg (0 = density x volume). Optional fracture {on_impact, count, seed, threshold (N s)}.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node, "type": {"type": "string", "enum": ["dynamic", "static", "none"]},
                "collider": {"type": "string", "enum": ["auto", "box", "sphere", "plane"]},
                "mass": {"type": "number"}, "friction": {"type": "number"}, "restitution": {"type": "number"},
                "fracture": {"type": "object"}}))}),
        json!({"name": "fracture_node",
            "description": "Split a node into `count` Voronoi shards now (outer + cut-face nodes with dynamic bodies). One undo step.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["node"], json!({
                "node": node, "count": {"type": "integer", "default": 24}, "seed": {"type": "integer", "default": 1}}))}),
        json!({"name": "step_physics",
            "description": "Advance the simulation (rigid bodies, cloth, soft bodies, fluids) by n fixed 1/120 s steps (starts it paused if stopped).",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({"n": {"type": "integer", "default": 1}}))}),
        json!({"name": "reset_physics",
            "description": "Reset the simulation: exact pre-play transforms and cloth / soft body shapes, shards and fluid particles removed.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({}))}),
        json!({"name": "play_physics",
            "description": "Play (true) or pause (false) the live simulation.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({"play": {"type": "boolean", "default": true}}))}),
        json!({"name": "set_physics_world",
            "description": "Configure global gravity, substeps, cloth substeps and wind field.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "gravity": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "substeps": {"type": "integer"}, "cloth_substeps": {"type": "integer"},
                "wind_direction": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "wind_strength": {"type": "number"}, "wind_turbulence": {"type": "number"}}))}),
    ];
    v.extend(crate::live_cloth::cloth_schemas(node));
    v.extend(crate::live_fluid::fluid_schemas());
    v
}
