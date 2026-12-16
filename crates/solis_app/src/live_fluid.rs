//! Live MCP fluid tool: `add_fluid_emitter` adds a fluid source node (block = dam break
//! volume, nozzle = continuous disk emitter) with its simulation domain. One undo step;
//! `play_physics` / `step_physics` / `reset_physics` drive it with rigid bodies and cloth.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_core::physics_props::{
    BodyKind, FluidKind, FluidProps, FluidResolution, FluidSource, PhysicsProps,
};
use solis_core::primitives::{oriented_box, BoxSpec};
use solis_core::scene::Scene;

use crate::editor::Editor;
use crate::physics_fluid::render_material;

fn f32_arg(args: &Value, key: &str) -> Option<f32> {
    args.get(key).and_then(Value::as_f64).map(|x| x as f32)
}

fn vec_arg(args: &Value, key: &str) -> Result<Option<Vec3>> {
    let Some(v) = args.get(key) else {
        return Ok(None);
    };
    if let Some(s) = v.as_f64() {
        return Ok(Some(Vec3::splat(s as f32)));
    }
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

fn parse<T>(args: &Value, key: &str, f: fn(&str) -> Option<T>, default: T) -> Result<T> {
    match args.get(key).and_then(Value::as_str) {
        Some(s) => f(s).with_context(|| format!("unknown {key} '{s}'")),
        None => Ok(default),
    }
}

fn add_fluid(ed: &mut Editor, args: &Value) -> Result<Value> {
    if ed.phys.is_active() {
        bail!("reset the simulation first (reset_physics)");
    }
    let source = parse(args, "type", FluidSource::parse, FluidSource::Block)?;
    let kind = parse(args, "material", FluidKind::parse, FluidKind::Water)?;
    let resolution = parse(
        args,
        "resolution",
        FluidResolution::parse,
        FluidResolution::Preview,
    )?;
    let at = vec_arg(args, "position")?.unwrap_or(Vec3::new(0.0, 0.3, 0.0));
    let radius = f32_arg(args, "radius").unwrap_or(0.03).clamp(0.005, 1.0);
    let size = match source {
        FluidSource::Block => vec_arg(args, "size")?.unwrap_or(Vec3::splat(0.2)),
        FluidSource::Nozzle => Vec3::splat(radius * 2.0),
    }
    .clamp(Vec3::splat(0.01), Vec3::splat(10.0));
    let velocity = vec_arg(args, "velocity")?.unwrap_or(match source {
        FluidSource::Block => Vec3::ZERO,
        FluidSource::Nozzle => Vec3::new(0.0, -1.0, 0.0),
    });
    let rate = f32_arg(args, "rate").unwrap_or(20_000.0).clamp(0.0, 1.0e6);
    // Domain: explicit, else the existing fluid's, else around the source down to the floor.
    let existing = ed
        .graph
        .nodes
        .iter()
        .find(|n| n.physics.body == BodyKind::Fluid)
        .map(|n| (n.physics.fluid.domain_min, n.physics.fluid.domain_max));
    let auto = (
        Vec3::new(at.x - 0.6, -0.07, at.z - 0.6),
        Vec3::new(at.x + 0.6, (at.y + size.y + 0.4).max(0.8), at.z + 0.6),
    );
    let (dmin, dmax) = existing.unwrap_or(auto);
    let domain_min = vec_arg(args, "domain_min")?.unwrap_or(dmin);
    let domain_max = vec_arg(args, "domain_max")?.unwrap_or(dmax);
    if domain_max.cmple(domain_min).any() {
        bail!("domain_max must exceed domain_min on every axis");
    }
    let name = ed.unique_name(match source {
        FluidSource::Block => "FluidBlock",
        FluidSource::Nozzle => "FluidNozzle",
    });
    let spec = BoxSpec {
        center: at,
        half: size * 0.5,
        yaw_deg: 0.0,
        open_bottom: false,
    };
    let scene = Scene {
        meshes: vec![oriented_box(&name, &spec, 0)],
        materials: vec![render_material(kind)],
        camera: ed.graph.camera,
        environment: ed.graph.environment,
        textures: Vec::new(),
    };
    let r = ed.import_scene(scene);
    if r.is_empty() {
        bail!("could not add '{name}'");
    }
    let fluid = FluidProps {
        source,
        kind,
        velocity,
        radius,
        rate,
        resolution,
        domain_min,
        domain_max,
    };
    if let Some(n) = ed.graph.nodes.get_mut(r.start) {
        // Part of the import's undo step.
        n.physics = PhysicsProps {
            body: BodyKind::Fluid,
            fluid,
            ..PhysicsProps::default()
        };
    }
    let cfg =
        crate::physics_fluid::fluid_config(&ed.graph.nodes[r.start].physics.fluid, resolution);
    Ok(
        json!({"node": name, "type": source.name(), "material": kind.name(),
        "resolution": resolution.name(), "grid": cfg.dims, "dx": cfg.dx,
        "position": at.to_array(), "size": size.to_array(), "velocity": velocity.to_array(),
        "radius": radius, "rate": rate,
        "domain_min": domain_min.to_array(), "domain_max": domain_max.to_array()}),
    )
}

/// `None` when `tool` is not a fluid tool.
pub fn fluid_tool(ed: &mut Editor, tool: &str, args: &Value) -> Option<Result<Value>> {
    (tool == "add_fluid_emitter").then(|| add_fluid(ed, args))
}

pub fn fluid_schemas() -> Vec<Value> {
    let v3 = json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3});
    vec![json!({"name": "add_fluid_emitter",
        "description": "Add a GPU MLS-MPM fluid source node (one undo step). type block: fills a box of `size` m centred at `position` at Play (dam break); type nozzle: a disk of `radius` m at `position` emitting `rate` particles/s with `velocity` m/s. material: water | viscous (honey) | sand. resolution: preview (64 cells, live) | final (128 cells). The domain (domain_min / domain_max, world m) defaults to the existing fluid's or a box around the source down to y = -0.07; static rigid bodies (plane / sphere / box / auto as box) are colliders. Simulate with play_physics / step_physics; reset_physics restores.",
        "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
        "inputSchema": {"type": "object", "required": [], "properties": {
            "type": {"type": "string", "enum": ["block", "nozzle"]},
            "material": {"type": "string", "enum": ["water", "viscous", "sand"]},
            "resolution": {"type": "string", "enum": ["preview", "final"]},
            "position": v3, "size": v3, "velocity": v3,
            "radius": {"type": "number", "default": 0.03},
            "rate": {"type": "number", "default": 20000},
            "domain_min": v3, "domain_max": v3}}})]
}
