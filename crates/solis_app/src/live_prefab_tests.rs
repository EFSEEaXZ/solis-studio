//! Integration tests for live MCP prefab tools: `solve_ik`, `add_socket`,
//! `attach_to_socket`, `bake_anim_pack`, `generate_colliders`, `export_game_prefab`,
//! scrubbing synchronization and `Ctrl+Z` / `Ctrl+Y` undo/redo.

use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_core::scene::{Camera, Material, Scene};
use solis_model::{Primitive, Xform};
use solis_phys::{is_valid_convex_hull, ConvexHull};
use solis_rig::socket_world_transform;

use crate::demo_rig::humanoid_mesh;
use crate::editor::Editor;
use crate::live::editor_tool;
use crate::mcp::Server;

fn prefab_editor() -> anyhow::Result<Editor> {
    let mesh = humanoid_mesh(0.035, 0)?;
    let scene = Scene {
        meshes: vec![mesh],
        materials: vec![Material::principled("Clay", Vec3::splat(0.6), 0.1, 0.5)],
        camera: Camera {
            position: Vec3::new(0.0, 1.0, 2.5),
            target: Vec3::new(0.0, 0.9, 0.0),
            up: Vec3::Y,
            vfov_deg: 36.0,
        },
        environment: Vec3::splat(0.2),
        textures: Vec::new(),
    };
    let mut ed = Editor::new(scene);
    ed.add_primitive(
        "Sword",
        Primitive::RoundedBox {
            size: [0.05, 0.6, 0.02],
            radius: 0.005,
        },
        Vec3::new(1.0, 1.0, 0.0),
    )
    .map_err(|e| anyhow::anyhow!(e))?;
    Ok(ed)
}

#[test]
fn mcp_live_lists_all_prefab_tools() {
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
        "solve_ik",
        "add_socket",
        "attach_to_socket",
        "bake_anim_pack",
        "generate_colliders",
        "export_game_prefab",
    ] {
        assert!(
            names.contains(&expected),
            "missing live MCP tool '{expected}' in {names:?}"
        );
    }
}

#[test]
fn live_prefab_ik_sockets_scrub_sync_colliders_undo_redo_and_glb() {
    let mut ed = prefab_editor().unwrap();
    editor_tool(
        &mut ed,
        "auto_rig",
        &json!({"node": "Golem", "preset": "humanoid"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    editor_tool(&mut ed, "skin_mesh", &json!({"node": "Golem"}), Vec3::ZERO)
        .unwrap()
        .unwrap();

    // 1. solve_ik (2-Bone + FABRIK) + Undo/Redo.
    let ik_res = editor_tool(
        &mut ed,
        "solve_ik",
        &json!({
            "node": "Golem",
            "limb": "arm_r",
            "target": [-0.35, 1.30, 0.30],
            "pole_target": [-0.45, 0.90, -0.30]
        }),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(ik_res["reached"].as_bool().unwrap());

    let fab_res = editor_tool(
        &mut ed,
        "solve_ik",
        &json!({
            "node": "Golem",
            "mode": "fabrik",
            "chain": ["Hips", "Spine", "Chest", "Neck", "Head"],
            "target": [0.05, 1.50, 0.15],
            "cone_angle_deg": 35.0
        }),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(fab_res["error"].as_f64().unwrap() < 0.05);
    assert!(ed.undo()); // undo FABRIK
    assert!(ed.undo()); // undo 2-Bone IK

    // 2. add_socket + attach_to_socket + Undo/Redo.
    let orig_sword_pos = ed.graph.nodes[1].transform.position;
    editor_tool(
        &mut ed,
        "add_socket",
        &json!({
            "node": "Golem",
            "name": "custom_grip",
            "joint": "Hand.R",
            "position": [0.0, 0.0, 0.02],
            "rotation_deg": [70.0, 0.0, 0.0]
        }),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();

    editor_tool(
        &mut ed,
        "attach_to_socket",
        &json!({"node": "Golem", "socket": "custom_grip", "child": 1}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!((ed.graph.nodes[1].transform.position - orig_sword_pos).length() > 0.1);
    assert!(ed.undo()); // undo attach restores Sword transform & detaches!
    assert!((ed.graph.nodes[1].transform.position - orig_sword_pos).length() < 1e-4);
    assert!(ed.redo());

    // 3. bake_anim_pack + scrubbing synchronization of attached Sword.
    let pack = editor_tool(
        &mut ed,
        "bake_anim_pack",
        &json!({"node": "Golem", "foot_lock": true, "ground_y": 0.0}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(pack["baked_clips"].as_array().unwrap().len(), 5);

    let asset = ed.rig_asset(0).unwrap().clone();
    let attack_idx = asset
        .clips
        .iter()
        .position(|c| c.name == "AttackSlash")
        .unwrap();
    let dur = asset.clips[attack_idx].duration;

    // Scrub via live slider path and verify Sword transform matches exact socket world matrix.
    ed.rig_scrub_live(0, Some(attack_idx), dur * 0.28, None)
        .unwrap();
    let pos_wind = ed.graph.nodes[1].transform.position;
    ed.rig_scrub_live(0, Some(attack_idx), dur * 0.48, None)
        .unwrap();
    let pos_strike = ed.graph.nodes[1].transform.position;
    assert!(
        (pos_wind - pos_strike).length() > 0.25,
        "attached sword did not track AttackSlash scrubbing: wind={pos_wind:?} strike={pos_strike:?}"
    );

    let cur_asset = ed.rig_asset(0).unwrap();
    let sock = cur_asset
        .sockets
        .iter()
        .find(|s| s.name == "custom_grip")
        .unwrap();
    let cur_pose = cur_asset.effective_pose(ed.rig.foot_lock, ed.rig.ground_y);
    let expected_xform = socket_world_transform(
        sock,
        &cur_asset.skeleton,
        &cur_pose,
        ed.graph.nodes[0].transform.matrix(),
    )
    .unwrap();
    assert!(
        (ed.graph.nodes[1].transform.position - expected_xform.position).length() < 1e-4,
        "socket sync drift"
    );

    // 4. generate_colliders + Undo/Redo.
    let cols = editor_tool(
        &mut ed,
        "generate_colliders",
        &json!({"node": "Golem", "mode": "multi_hull", "max_hulls": 6, "max_verts": 32}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    let hull_count = cols["hull_count"].as_u64().unwrap() as usize;
    assert!((2..=6).contains(&hull_count));
    assert!(cols["max_verts"].as_u64().unwrap() <= 32);
    assert!(ed.node_colliders(0).is_some());
    assert!(ed.undo());
    assert!(ed.node_colliders(0).is_none());
    assert!(ed.redo());
    assert_eq!(ed.node_colliders(0).unwrap().len(), hull_count);

    // 5. export_game_prefab + strict glTF 2.0 roundtrip.
    let out_glb =
        std::env::temp_dir().join(format!("solis_prefab_test_{}.glb", std::process::id()));
    let exp = editor_tool(
        &mut ed,
        "export_game_prefab",
        &json!({"node": "Golem", "path": out_glb.display().to_string()}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(exp["clips"].as_u64().unwrap(), 8); // 3 starter + 5 game pack
    assert_eq!(exp["colliders"].as_u64().unwrap(), hull_count as u64);

    let bytes = std::fs::read(&out_glb).unwrap();
    let _ = std::fs::remove_file(&out_glb);
    let (doc, buffers, _) = gltf::import_slice(&bytes).unwrap();
    assert_eq!(doc.animations().count(), 8);
    assert_eq!(doc.skins().next().unwrap().joints().count(), 21);

    let col_nodes: Vec<_> = doc
        .nodes()
        .filter(|n| n.name().is_some_and(|nm| nm.ends_with("-colonly")))
        .collect();
    assert_eq!(col_nodes.len(), hull_count);
    for cn in col_nodes {
        let prim = cn.mesh().unwrap().primitives().next().unwrap();
        let pts: Vec<Vec3> = prim
            .reader(|b| Some(&buffers[b.index()].0))
            .read_positions()
            .unwrap()
            .map(Vec3::from)
            .collect();
        assert!(pts.len() <= 32);
        let hull = ConvexHull::from_points(&pts).unwrap();
        assert!(is_valid_convex_hull(&hull, 1e-4));
    }
    let _ = Xform::default();
}
