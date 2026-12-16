//! Live MCP tools for Render, Light, Camera & Post 2.0:
//! `set_sky`, `add_light`, `edit_light`, `clear_lights`, `set_post_process`,
//! `set_camera_lens`, and `render_turntable`.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use solis_gpu::{AnalyticLight, AnalyticLightKind, PostProcess};

use crate::editor::Editor;

pub const RENDER_TOOLS: [&str; 7] = [
    "set_sky",
    "add_light",
    "edit_light",
    "clear_lights",
    "set_post_process",
    "set_camera_lens",
    "render_turntable",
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

fn opt_vec3(args: &Value, key: &str) -> Result<Option<[f32; 3]>> {
    let Some(v) = args.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let a = v
        .as_array()
        .filter(|a| a.len() == 3)
        .with_context(|| format!("'{key}' must be [x, y, z]"))?;
    let mut out = [0.0f32; 3];
    for (i, item) in a.iter().enumerate() {
        out[i] = item
            .as_f64()
            .map(|f| f as f32)
            .filter(|f| f.is_finite())
            .with_context(|| format!("'{key}[{i}]' must be finite"))?;
    }
    Ok(Some(out))
}

fn set_sky(ed: &mut Editor, args: &Value) -> Result<Value> {
    let s = &mut ed.render2.sky;
    if let Some(v) = args.get("enabled").and_then(Value::as_bool) {
        s.enabled = v;
    } else if args.get("elevation_deg").is_some()
        || args.get("azimuth_deg").is_some()
        || args.get("intensity").is_some()
    {
        s.enabled = true;
    }
    if let Some(v) = opt_f32(args, "elevation_deg")? {
        s.elevation_deg = v.clamp(-10.0, 89.5);
    }
    if let Some(v) = opt_f32(args, "azimuth_deg")? {
        s.azimuth_deg = v.rem_euclid(360.0);
    }
    if let Some(v) = opt_f32(args, "sun_angular_deg")? {
        s.sun_angular_deg = v.clamp(0.15, 18.0);
    }
    if let Some(v) = opt_f32(args, "intensity")? {
        s.intensity = v.clamp(0.0, 20.0);
    }
    if let Some(v) = opt_f32(args, "turbidity")? {
        s.turbidity = v.clamp(1.5, 8.0);
    }
    Ok(json!({
        "enabled": s.enabled,
        "elevation_deg": s.elevation_deg,
        "azimuth_deg": s.azimuth_deg,
        "sun_angular_deg": s.sun_angular_deg,
        "intensity": s.intensity,
        "turbidity": s.turbidity,
    }))
}

fn apply_light_fields(lt: &mut AnalyticLight, args: &Value) -> Result<()> {
    if let Some(name) = args.get("name").and_then(Value::as_str) {
        lt.name = name.to_owned();
    }
    if let Some(k) = args.get("kind").and_then(Value::as_str) {
        lt.kind = AnalyticLightKind::parse(k)
            .with_context(|| format!("unknown light kind '{k}' (point|spot|directional)"))?;
    }
    if let Some(en) = args.get("enabled").and_then(Value::as_bool) {
        lt.enabled = en;
    }
    if let Some(p) = opt_vec3(args, "position")? {
        lt.position = p;
    }
    if let Some(d) = opt_vec3(args, "direction")? {
        lt.direction = d;
    }
    if let Some(c) = opt_vec3(args, "color")? {
        lt.color = [c[0].max(0.0), c[1].max(0.0), c[2].max(0.0)];
    }
    if let Some(v) = opt_f32(args, "intensity")? {
        lt.intensity = v.max(0.0);
    }
    if let Some(v) = opt_f32(args, "radius")? {
        lt.radius = v.max(0.0);
    }
    if let Some(v) = opt_f32(args, "spot_deg")? {
        lt.spot_deg = v.clamp(1.0, 175.0);
    }
    if let Some(v) = opt_f32(args, "spot_blend")? {
        lt.spot_blend = v.clamp(0.0, 1.0);
    }
    Ok(())
}

fn add_light(ed: &mut Editor, args: &Value) -> Result<Value> {
    let mut lt = AnalyticLight::default();
    if let Some(k) = args.get("kind").and_then(Value::as_str) {
        lt.kind = AnalyticLightKind::parse(k)
            .with_context(|| format!("unknown light kind '{k}' (point|spot|directional)"))?;
    }
    if args.get("name").is_none() {
        lt.name.clear();
    }
    apply_light_fields(&mut lt, args)?;
    let idx = ed.add_analytic_light(lt).map_err(|e| anyhow!(e))?;
    let saved = &ed.render2.analytic_lights[idx];
    Ok(json!({
        "index": idx,
        "name": saved.name,
        "kind": saved.kind.label(),
        "total_lights": ed.render2.analytic_lights.len(),
    }))
}

fn edit_light(ed: &mut Editor, args: &Value) -> Result<Value> {
    let idx = if let Some(i) = args.get("index").and_then(Value::as_u64) {
        i as usize
    } else if let Some(name) = args.get("light").and_then(Value::as_str) {
        ed.render2
            .analytic_lights
            .iter()
            .position(|l| l.name == name)
            .with_context(|| format!("no analytic light named '{name}'"))?
    } else {
        bail!("provide 'index' or 'light' name");
    };
    let lt = ed
        .render2
        .analytic_lights
        .get_mut(idx)
        .with_context(|| format!("no analytic light at index {idx}"))?;
    apply_light_fields(lt, args)?;
    Ok(json!({
        "index": idx,
        "name": lt.name,
        "kind": lt.kind.label(),
        "enabled": lt.enabled,
        "intensity": lt.intensity,
    }))
}

fn clear_lights(ed: &mut Editor) -> Result<Value> {
    let removed = ed.render2.analytic_lights.len();
    ed.render2.analytic_lights.clear();
    ed.render2.selected_light = None;
    Ok(json!({ "removed": removed }))
}

fn set_post_process(ed: &mut Editor, args: &Value) -> Result<Value> {
    if args.get("reset").and_then(Value::as_bool) == Some(true) {
        ed.render2.post = PostProcess::default();
    }
    let p = &mut ed.render2.post;
    if let Some(v) = opt_f32(args, "bloom_strength")? {
        p.bloom_strength = v.clamp(0.0, 2.5);
    }
    if let Some(v) = opt_f32(args, "bloom_threshold")? {
        p.bloom_threshold = v.clamp(0.05, 10.0);
    }
    if let Some(v) = opt_f32(args, "bloom_radius")? {
        p.bloom_radius = v.clamp(0.1, 4.0);
    }
    if let Some(v) = opt_f32(args, "vignette")? {
        p.vignette = v.clamp(0.0, 1.5);
    }
    if let Some(v) = opt_f32(args, "contrast")? {
        p.contrast = v.clamp(0.3, 2.5);
    }
    if let Some(v) = opt_f32(args, "saturation")? {
        p.saturation = v.clamp(0.0, 2.5);
    }
    if let Some(v) = opt_f32(args, "temperature")? {
        p.temperature = v.clamp(-1.0, 1.0);
    }
    if let Some(v) = opt_f32(args, "tint")? {
        p.tint = v.clamp(-1.0, 1.0);
    }
    Ok(json!({
        "bloom_strength": p.bloom_strength,
        "bloom_threshold": p.bloom_threshold,
        "bloom_radius": p.bloom_radius,
        "vignette": p.vignette,
        "contrast": p.contrast,
        "saturation": p.saturation,
        "temperature": p.temperature,
        "tint": p.tint,
    }))
}

/// Editor-level Render 2.0 tools; `set_camera_lens` and `render_turntable` live in `viewer_live`.
pub fn render_tool(ed: &mut Editor, tool: &str, args: &Value) -> Option<Result<Value>> {
    Some(match tool {
        "set_sky" => set_sky(ed, args),
        "add_light" => add_light(ed, args),
        "edit_light" => edit_light(ed, args),
        "clear_lights" => clear_lights(ed),
        "set_post_process" => set_post_process(ed, args),
        _ => return None,
    })
}

pub fn render_schemas() -> Vec<Value> {
    use crate::mcp::obj_schema;
    let v3 = json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3});
    vec![
        json!({
            "name": "set_sky",
            "description": "Configure procedural Rayleigh/Mie Physical Sky + Solar Disk NEE (used when no HDRI is loaded).",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "enabled": {"type": "boolean"},
                "elevation_deg": {"type": "number"},
                "azimuth_deg": {"type": "number"},
                "sun_angular_deg": {"type": "number"},
                "intensity": {"type": "number"},
                "turbidity": {"type": "number"}
            }))
        }),
        json!({
            "name": "add_light",
            "description": "Add an analytic Point, Spot, or Directional light with soft shadows (up to 8).",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false},
            "inputSchema": obj_schema(&["kind"], json!({
                "kind": {"type": "string", "enum": ["point", "spot", "directional"]},
                "name": {"type": "string"},
                "enabled": {"type": "boolean", "default": true},
                "position": v3,
                "direction": v3,
                "color": v3,
                "intensity": {"type": "number"},
                "radius": {"type": "number"},
                "spot_deg": {"type": "number"},
                "spot_blend": {"type": "number"}
            }))
        }),
        json!({
            "name": "edit_light",
            "description": "Modify an existing analytic light by `index` or `light` name.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "index": {"type": "integer"},
                "light": {"type": "string"},
                "name": {"type": "string"},
                "kind": {"type": "string", "enum": ["point", "spot", "directional"]},
                "enabled": {"type": "boolean"},
                "position": v3,
                "direction": v3,
                "color": v3,
                "intensity": {"type": "number"},
                "radius": {"type": "number"},
                "spot_deg": {"type": "number"},
                "spot_blend": {"type": "number"}
            }))
        }),
        json!({
            "name": "clear_lights",
            "description": "Remove all analytic Point / Spot / Directional lights from the scene.",
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({}))
        }),
        json!({
            "name": "set_post_process",
            "description": "Configure real-time GPU & PNG-export post-processing: HDR Bloom, Vignette, Contrast, Saturation, Temperature, and Tint.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "reset": {"type": "boolean"},
                "bloom_strength": {"type": "number"},
                "bloom_threshold": {"type": "number"},
                "bloom_radius": {"type": "number"},
                "vignette": {"type": "number"},
                "contrast": {"type": "number"},
                "saturation": {"type": "number"},
                "temperature": {"type": "number"},
                "tint": {"type": "number"}
            }))
        }),
        json!({
            "name": "set_camera_lens",
            "description": "Configure 35mm focal length (e.g. 24/35/50/85/135mm), thin-lens Depth of Field (dof_enabled, fstop, focus_dist), exposure/tonemap, and indirect firefly_clamp.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&[], json!({
                "focal_mm": {"type": "number"},
                "dof_enabled": {"type": "boolean"},
                "fstop": {"type": "number"},
                "focus_dist": {"type": "number"},
                "firefly_clamp": {"type": "number"},
                "exposure": {"type": "number"},
                "tonemap": {"type": "string", "enum": ["standard", "aces", "agx"]},
                "denoise": {"type": "boolean"},
                "show_light_gizmos": {"type": "boolean"},
                "tab": {"type": "string", "enum": ["scene", "model", "sculpt", "bake", "rig", "world", "sim", "render"]}
            }))
        }),
        json!({
            "name": "render_turntable",
            "description": "Render a 360-degree camera orbit turntable sequence of PNG frames (`frame_000.png` ..) into `dir`.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": obj_schema(&["dir"], json!({
                "dir": {"type": "string"},
                "frames": {"type": "integer", "default": 24},
                "samples": {"type": "integer", "default": 32}
            }))
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live::editor_tool;
    use crate::mcp_live::{is_live_tool, live_tools};
    use crate::scenes::load_scene;

    #[test]
    fn render_tools_registered_in_mcp() {
        let schemas = live_tools();
        let names: Vec<&str> = schemas
            .iter()
            .filter_map(|t| t.get("name").and_then(|n| n.as_str()))
            .collect();
        for t in RENDER_TOOLS {
            assert!(is_live_tool(t), "{t} missing from is_live_tool");
            assert!(names.contains(&t), "{t} missing from live_tools()");
        }
    }

    #[test]
    fn render_mcp_sky_lights_and_post() {
        let mut ed = Editor::new(load_scene("cornell").unwrap());
        let at = solis_core::glam::Vec3::ZERO;
        let sky = editor_tool(
            &mut ed,
            "set_sky",
            &json!({"elevation_deg": 18.0, "azimuth_deg": 120.0, "intensity": 1.4}),
            at,
        )
        .unwrap()
        .unwrap();
        assert_eq!(sky["enabled"], true);
        assert!(ed.render2.sky.enabled);

        let lt = editor_tool(
            &mut ed,
            "add_light",
            &json!({"kind": "spot", "name": "KeySpot", "position": [1.0, 2.0, 1.0], "intensity": 18.0}),
            at,
        )
        .unwrap()
        .unwrap();
        assert_eq!(lt["total_lights"], 1);
        editor_tool(
            &mut ed,
            "edit_light",
            &json!({"light": "KeySpot", "intensity": 24.0}),
            at,
        )
        .unwrap()
        .unwrap();
        assert!((ed.render2.analytic_lights[0].intensity - 24.0).abs() < 1e-4);

        editor_tool(
            &mut ed,
            "set_post_process",
            &json!({"bloom_strength": 0.4, "vignette": 0.3, "contrast": 1.15}),
            at,
        )
        .unwrap()
        .unwrap();
        assert!((ed.render2.post.bloom_strength - 0.4).abs() < 1e-4);

        let cl = editor_tool(&mut ed, "clear_lights", &json!({}), at)
            .unwrap()
            .unwrap();
        assert_eq!(cl["removed"], 1);
        assert!(ed.render2.analytic_lights.is_empty());
    }
}
