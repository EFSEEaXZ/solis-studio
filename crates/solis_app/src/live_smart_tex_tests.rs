//! Unit tests for the live Smart Materials MCP tools and undo/redo integration.

use serde_json::json;
use solis_gpu::GpuContext;

use crate::editor::Editor;
use crate::live::editor_tool;
use crate::live_smart_tex::{bake_smart_textures_tool, SMART_TEX_TOOLS};
use crate::mcp_live::{is_live_tool, live_tools};
use crate::scenes::load_scene;

#[test]
fn smart_tex_tools_registered_in_mcp() {
    let schemas = live_tools();
    let names: Vec<&str> = schemas
        .iter()
        .filter_map(|t| t.get("name").and_then(|n| n.as_str()))
        .collect();
    for tool in SMART_TEX_TOOLS {
        assert!(is_live_tool(tool), "{tool} missing from is_live_tool");
        assert!(names.contains(&tool), "{tool} missing from live_tools()");
    }
}

#[test]
fn smart_tex_mcp_pipeline_and_undo_redo() {
    let Ok(ctx) = GpuContext::headless() else {
        return;
    };
    let mut ed = Editor::new(load_scene("cornell").unwrap());
    let at = solis_core::glam::Vec3::ZERO;

    // Add a sphere primitive, unwrap its UVs, apply WornSteel, bake Smart PBR, undo, redo, export.
    let added = editor_tool(
        &mut ed,
        "add_primitive",
        &json!({"kind": "Sphere", "size": 0.25, "name": "TestBall"}),
        at,
    )
    .unwrap()
    .unwrap();
    let name = added["name"].as_str().unwrap().to_owned();

    editor_tool(
        &mut ed,
        "unwrap_uv",
        &json!({"node": name, "texture_size": 128, "margin_px": 2}),
        at,
    )
    .unwrap()
    .unwrap();

    let applied = editor_tool(
        &mut ed,
        "apply_smart_material",
        &json!({"node": name, "preset": "worn_steel", "edge_wear": 1.2, "dirt": 0.8}),
        at,
    )
    .unwrap()
    .unwrap();
    assert_eq!(applied["preset"], "worn_steel");
    assert_eq!(applied["layers"], 4);

    // Custom layer stack update via set_material_layers.
    let layered = editor_tool(
        &mut ed,
        "set_material_layers",
        &json!({
            "node": name,
            "name": "CustomSteel",
            "layers": [{
                "name": "Base",
                "albedo": [0.3, 0.32, 0.35],
                "roughness": 0.4,
                "metallic": 0.9
            }]
        }),
        at,
    )
    .unwrap()
    .unwrap();
    assert_eq!(layered["layers"], 1);

    let undo_before = ed.history.undo_len();
    let baked = bake_smart_textures_tool(
        &mut ed,
        &ctx,
        &json!({"node": name, "resolution": 128, "margin_px": 2}),
    )
    .unwrap();
    assert_eq!(baked["width"], 128);
    assert_eq!(baked["applied_to_viewport"], true);
    assert_eq!(ed.history.undo_len(), undo_before + 1);

    let node_idx = ed.graph.nodes.iter().position(|n| n.name == name).unwrap();
    let mat_id = ed.graph.nodes[node_idx].material as usize;
    assert!(ed.graph.materials[mat_id].base_tex.is_some());
    assert!(ed.graph.materials[mat_id].mr_tex.is_some());
    assert!(ed.graph.materials[mat_id].normal_tex.is_some());
    assert!(ed.graph.materials[mat_id].ao_tex.is_some());

    // Undo restores untextured material; redo restores all 4 PBR maps.
    assert!(ed.undo());
    let mat_after_undo = &ed.graph.materials[ed.graph.nodes[node_idx].material as usize];
    assert!(mat_after_undo.base_tex.is_none());
    assert!(ed.redo());
    let mat_after_redo = &ed.graph.materials[ed.graph.nodes[node_idx].material as usize];
    assert!(mat_after_redo.base_tex.is_some());

    // Export textured .glb to a temporary path.
    let tmp = std::env::temp_dir().join("solis_smart_tex_mcp_test.glb");
    let exp = editor_tool(
        &mut ed,
        "export_textured_glb",
        &json!({"node": name, "path": tmp.display().to_string()}),
        at,
    )
    .unwrap()
    .unwrap();
    assert!(exp["bytes"].as_u64().unwrap() > 1024);
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn paint_pbr_mcp_dab_island_sample_and_undo() {
    let mut ed = Editor::new(load_scene("cornell").unwrap());
    let at = solis_core::glam::Vec3::ZERO;
    let added = editor_tool(
        &mut ed,
        "add_primitive",
        &json!({"kind": "Box", "size": 0.4, "name": "PaintBox"}),
        at,
    )
    .unwrap()
    .unwrap();
    let name = added["name"].as_str().unwrap().to_owned();

    editor_tool(
        &mut ed,
        "unwrap_uv",
        &json!({"node": name, "texture_size": 256, "margin_px": 2}),
        at,
    )
    .unwrap()
    .unwrap();

    let filled = editor_tool(
        &mut ed,
        "paint_fill_island",
        &json!({
            "node": name,
            "resolution": 256,
            "color": [0.18, 0.34, 0.62],
            "metallic": 0.2,
            "roughness": 0.45,
            "strength": 1.0
        }),
        at,
    )
    .unwrap()
    .unwrap();
    assert!(filled["filled_texels"].as_u64().unwrap() > 5000);

    let dab = editor_tool(
        &mut ed,
        "paint_pbr_dab",
        &json!({
            "node": name,
            "local": true,
            "position": [0.08, 0.0, 0.2],
            "normal": [0.0, 0.0, 1.0],
            "color": [0.95, 0.72, 0.15],
            "metallic": 0.95,
            "roughness": 0.18,
            "height": 0.92,
            "paint_height": true,
            "height_strength": 4.0,
            "radius": 0.12,
            "strength": 1.0,
            "stamp": "bolt",
            "sym_x": true
        }),
        at,
    )
    .unwrap()
    .unwrap();
    assert!(dab["painted_texels"].as_u64().unwrap() > 50);

    let node_idx = ed.graph.nodes.iter().position(|n| n.name == name).unwrap();
    let mesh = &ed.graph.meshes[ed.graph.nodes[node_idx].mesh];
    let uv0 = mesh.uvs.as_ref().unwrap()[0];
    let sample = editor_tool(
        &mut ed,
        "paint_sample",
        &json!({"node": name, "uv": [uv0.x, uv0.y]}),
        at,
    )
    .unwrap()
    .unwrap();
    assert!(sample["roughness"].as_f64().unwrap() > 0.0);

    let mat = &ed.graph.materials[ed.graph.nodes[node_idx].material as usize];
    assert!(mat.base_tex.is_some() && mat.mr_tex.is_some() && mat.normal_tex.is_some());

    // Undo reverts the last dab cleanly.
    let tex_before_undo = mat.base_tex;
    assert!(ed.undo());
    let mat_after = &ed.graph.materials[ed.graph.nodes[node_idx].material as usize];
    assert_ne!(mat_after.base_tex, tex_before_undo);
    assert!(ed.redo());

    let cleared = editor_tool(&mut ed, "paint_clear_canvas", &json!({"node": name}), at)
        .unwrap()
        .unwrap();
    assert_eq!(cleared["cleared"], true);
}
