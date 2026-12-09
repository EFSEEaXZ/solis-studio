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
