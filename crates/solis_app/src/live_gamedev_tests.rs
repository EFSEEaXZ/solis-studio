//! Integration tests for live MCP gamedev tools, JSON-RPC tool registration and Undo/Redo.

use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_core::gltf_load::load_gltf;
use solis_core::scene::{Camera, Material, Scene};
use solis_gamedev::count_uv_overlaps;
use solis_gpu::GpuContext;
use solis_model::{mesh_csg, Csg, Primitive, Xform};

use crate::editor::Editor;
use crate::live::editor_tool;
use crate::live_gamedev::bake_maps_tool;
use crate::mcp::Server;

fn test_editor() -> Editor {
    let csg = Csg::prim(
        Primitive::RoundedBox {
            size: [0.2, 0.2, 0.2],
            radius: 0.03,
        },
        Xform::default(),
    );
    let mesh = mesh_csg("Part", &csg, 0.006, 0).unwrap();
    let scene = Scene {
        meshes: vec![mesh],
        materials: vec![Material::principled("Clay", Vec3::splat(0.6), 0.0, 0.5)],
        camera: Camera {
            position: Vec3::new(0.0, 0.2, 0.6),
            target: Vec3::ZERO,
            up: Vec3::Y,
            vfov_deg: 35.0,
        },
        environment: Vec3::splat(0.2),
        textures: Vec::new(),
    };
    Editor::new(scene)
}

#[test]
fn mcp_live_lists_all_gamedev_tools() {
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
        "decimate_mesh",
        "unwrap_uv",
        "bake_maps",
        "export_game_asset",
        "run_asset_pipeline",
        "export_texture_pack",
    ] {
        assert!(
            names.contains(&expected),
            "missing live MCP tool '{expected}' in {names:?}"
        );
    }
}

#[test]
fn live_gamedev_pipeline_and_undo_redo() {
    let mut ed = test_editor();
    let orig_tris = ed.graph.meshes[ed.graph.nodes[0].mesh].indices.len() / 3;
    assert!(orig_tris > 1500);

    // 1. Decimate + LODs via live MCP tool
    let dec = editor_tool(
        &mut ed,
        "decimate_mesh",
        &json!({"node": "Part", "target_tris": 500, "lods": [800, 300]}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    let low_tris = dec["output_tris"].as_u64().unwrap() as usize;
    assert!((400..=550).contains(&low_tris), "low_tris={low_tris}");
    assert_eq!(dec["lods"].as_array().unwrap().len(), 2);
    assert_eq!(ed.graph.nodes.len(), 3);

    // Undo restores original high-poly mesh & removes LOD nodes
    assert!(ed.undo());
    assert_eq!(ed.graph.nodes.len(), 1);
    assert_eq!(
        ed.graph.meshes[ed.graph.nodes[0].mesh].indices.len() / 3,
        orig_tris
    );
    // Redo brings back decimated mesh + LOD nodes
    assert!(ed.redo());
    assert_eq!(ed.graph.nodes.len(), 3);
    assert_eq!(
        ed.graph.meshes[ed.graph.nodes[0].mesh].indices.len() / 3,
        low_tris
    );

    // 2. Auto-UV unwrap
    let uv = editor_tool(
        &mut ed,
        "unwrap_uv",
        &json!({"node": "Part", "texture_size": 256, "margin_px": 4}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(uv["islands"].as_u64().unwrap() >= 1);
    let low_mesh = &ed.graph.meshes[ed.graph.nodes[0].mesh];
    assert!(low_mesh.uvs.is_some());
    assert!(low_mesh.tangents.is_some());
    assert_eq!(count_uv_overlaps(low_mesh), 0);

    // 3. GPU bake + export .glb (when GPU is available)
    if let Ok(ctx) = GpuContext::headless() {
        let baked = bake_maps_tool(
            &mut ed,
            &ctx,
            &json!({"node": "Part", "resolution": 128, "ao_samples": 16, "supersample": 1}),
        )
        .unwrap();
        assert_eq!(baked["width"].as_u64().unwrap(), 128);
        assert!(ed.graph.materials[ed.graph.nodes[0].material as usize]
            .normal_tex
            .is_some());
        assert!(ed.graph.materials[ed.graph.nodes[0].material as usize]
            .ao_tex
            .is_some());

        let out_glb = std::env::temp_dir().join(format!(
            "solis_live_gamedev_test_{}.glb",
            std::process::id()
        ));
        let exp = editor_tool(
            &mut ed,
            "export_game_asset",
            &json!({"node": "Part", "path": out_glb.display().to_string()}),
            Vec3::ZERO,
        )
        .unwrap()
        .unwrap();
        assert!(exp["bytes"].as_u64().unwrap() > 1000);
        let loaded = load_gltf(&out_glb).unwrap();
        let _ = std::fs::remove_file(&out_glb);
        assert_eq!(loaded.meshes.len(), 1);
        assert_eq!(loaded.textures.len(), 2);
        assert!(loaded.materials[0].normal_tex.is_some());
        assert!(loaded.materials[0].ao_tex.is_some());

        // Undo removes baked material bindings cleanly and export does not dump undone maps.
        assert!(ed.undo());
        assert!(ed.graph.materials[ed.graph.nodes[0].material as usize]
            .normal_tex
            .is_none());
        let stale_dir =
            std::env::temp_dir().join(format!("solis_stale_maps_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&stale_dir);
        let out_glb2 = std::env::temp_dir().join(format!(
            "solis_live_gamedev_undone_{}.glb",
            std::process::id()
        ));
        let exp2 = editor_tool(
            &mut ed,
            "export_game_asset",
            &json!({"node": "Part", "path": out_glb2.display().to_string(),
                    "save_maps_dir": stale_dir.display().to_string()}),
            Vec3::ZERO,
        )
        .unwrap()
        .unwrap();
        let _ = std::fs::remove_file(&out_glb2);
        assert!(exp2["extras"].as_array().unwrap().is_empty());
        assert!(!stale_dir.exists(), "undone baked maps must not be written");
    }
}

#[test]
fn mcp_validation_and_lineage_after_undo() {
    let mut ed = test_editor();
    // Invalid MCP params return explicit errors instead of silent fallbacks.
    assert!(editor_tool(
        &mut ed,
        "decimate_mesh",
        &json!({"node": "Part", "target_tris": 0}),
        Vec3::ZERO
    )
    .unwrap()
    .is_err());
    assert!(editor_tool(
        &mut ed,
        "unwrap_uv",
        &json!({"node": "Part", "margin_px": 0}),
        Vec3::ZERO
    )
    .unwrap()
    .is_err());

    // Decimate -> undo -> replace node with a new high-poly mesh -> decimate again:
    // high_source lineage must point to the NEW mesh, not the stale original!
    editor_tool(
        &mut ed,
        "decimate_mesh",
        &json!({"node": "Part", "target_tris": 400}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(ed.undo());

    let sphere_csg = Csg::prim(Primitive::Sphere { radius: 0.12 }, Xform::default());
    let sphere_mesh = mesh_csg("Part", &sphere_csg, 0.006, 0).unwrap();
    let new_hi_idx = ed.graph.meshes.len();
    ed.graph.meshes.push(sphere_mesh);
    ed.graph.nodes[0].mesh = new_hi_idx;

    editor_tool(
        &mut ed,
        "decimate_mesh",
        &json!({"node": "Part", "target_tris": 300}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    let low_slot = ed.graph.nodes[0].mesh;
    assert_eq!(ed.gamedev.high_source.get(&low_slot), Some(&new_hi_idx));
}

#[test]
fn one_click_asset_pipeline_runs_end_to_end() {
    let Ok(ctx) = GpuContext::headless() else {
        return;
    };
    let mut ed = test_editor();
    let tmp = std::env::temp_dir().join("solis_test_1click");
    let _ = std::fs::remove_dir_all(&tmp);
    let glb = tmp.join("mobile_part.glb");
    let pack = tmp.join("ue_pack");
    let rep = crate::live_gamedev::run_asset_pipeline_tool(
        &mut ed,
        &ctx,
        &json!({
            "node": "Part",
            "profile": "mobile",
            "export_glb": glb.to_string_lossy(),
            "pack_dir": pack.to_string_lossy(),
            "engine": "unreal",
        }),
    )
    .unwrap();
    assert_eq!(rep["profile"], "mobile");
    assert!(rep["output_tris"].as_u64().unwrap() <= 850);
    assert_eq!(rep["lod_count"], 2);
    assert!(rep["uv_islands"].as_u64().unwrap() >= 1);
    assert!(rep["hull_count"].as_u64().unwrap() >= 1);
    assert!(rep["pack_files"].as_u64().unwrap() >= 4);
    assert!(glb.exists());
    assert!(pack.join("Part_Normal_DX.png").exists());
    let _ = std::fs::remove_dir_all(&tmp);
}
