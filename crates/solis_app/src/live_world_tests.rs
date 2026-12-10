//! Integration tests for live MCP world tools: `generate_terrain`, `erode_terrain`,
//! `scatter_props`, `generate_level_blockout`, `export_world_glb`, JSON-RPC dispatch and Undo/Redo.

use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_core::scene::{Camera, Material, Scene};

use crate::editor::Editor;
use crate::live::editor_tool;
use crate::mcp::Server;

fn empty_world_editor() -> Editor {
    let scene = Scene {
        meshes: Vec::new(),
        materials: vec![Material::diffuse("Default", Vec3::splat(0.5))],
        camera: Camera {
            position: Vec3::new(0.0, 20.0, 35.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            vfov_deg: 45.0,
        },
        environment: Vec3::splat(0.35),
        textures: Vec::new(),
    };
    Editor::new(scene)
}

#[test]
fn mcp_live_lists_all_world_tools() {
    let mut s = Server::with_live(Some(0));
    let line = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).to_string();
    let reply: Value = serde_json::from_str(&s.handle_line(&line).unwrap()).unwrap();
    let names: Vec<&str> = reply["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    for expected in [
        "generate_terrain",
        "erode_terrain",
        "scatter_props",
        "generate_level_blockout",
        "export_world_glb",
    ] {
        assert!(names.contains(&expected), "missing MCP tool '{expected}'");
    }
}

#[test]
fn live_world_pipeline_undo_redo_and_glb_export() {
    let mut ed = empty_world_editor();

    // 1. generate_terrain
    let gen_res = editor_tool(
        &mut ed,
        "generate_terrain",
        &json!({"preset": "alpine", "seed": 42, "resolution": 48, "size": 40.0, "tex_resolution": 128}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(gen_res["preset"], "alpine");
    let pre_erosion_mesh = ed.graph.nodes[ed.active_terrain_node().unwrap()].mesh;

    // 2. erode_terrain + Undo/Redo verifies active heightfield and mesh revert cleanly
    let ero_res = editor_tool(
        &mut ed,
        "erode_terrain",
        &json!({"droplets": 3000, "thermal_iters": 8, "tex_resolution": 128}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(ero_res["mean_abs_delta"].as_f64().unwrap() > 0.0);
    let post_erosion_mesh = ed.graph.nodes[ed.active_terrain_node().unwrap()].mesh;
    assert_ne!(pre_erosion_mesh, post_erosion_mesh);
    assert!(ed.undo());
    assert_eq!(
        ed.graph.nodes[ed.active_terrain_node().unwrap()].mesh,
        pre_erosion_mesh
    );
    assert!(ed.redo());
    assert_eq!(
        ed.graph.nodes[ed.active_terrain_node().unwrap()].mesh,
        post_erosion_mesh
    );

    // 3. generate_level_blockout + scatter_props + Undo/Redo
    let blk_res = editor_tool(
        &mut ed,
        "generate_level_blockout",
        &json!({"preset": "arena", "grid_size": 5, "tile_size": 2.0, "flatten_pad": true}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(blk_res["colliders"].as_u64().unwrap() > 0);
    let nodes_after_blockout = ed.graph.nodes.len();

    let sc_res = editor_tool(
        &mut ed,
        "scatter_props",
        &json!({"kind": "pine_tree", "max_count": 20, "min_distance": 2.5, "max_slope_deg": 36.0}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    let spawned = sc_res["spawned"].as_u64().unwrap() as usize;
    assert!(spawned > 0);
    assert_eq!(ed.graph.nodes.len(), nodes_after_blockout + spawned);

    assert!(ed.undo());
    assert_eq!(ed.graph.nodes.len(), nodes_after_blockout);
    assert!(ed.redo());
    assert_eq!(ed.graph.nodes.len(), nodes_after_blockout + spawned);

    // 4. export_world_glb
    let out_glb = std::env::temp_dir().join(format!("solis_live_world_{}.glb", std::process::id()));
    let exp_res = editor_tool(
        &mut ed,
        "export_world_glb",
        &json!({"path": out_glb.display().to_string(), "use_gpu_instancing": true}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(exp_res["instances"].as_u64().unwrap(), spawned as u64);
    assert!(exp_res["colliders"].as_u64().unwrap() > 0);

    let bytes = std::fs::read(&out_glb).unwrap();
    let _ = std::fs::remove_file(&out_glb);
    let (doc, _, _) = gltf::import_slice(&bytes).unwrap();
    assert!(doc
        .extensions_used()
        .any(|e| e == "EXT_mesh_gpu_instancing"));
}
