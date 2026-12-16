//! Integration tests for live MCP rigging & animation tools, JSON-RPC registration,
//! Undo/Redo integrity and animated `.glb` export round-trip.

use serde_json::{json, Value};
use solis_core::glam::Vec3;
use solis_core::scene::{Camera, Material, Scene};

use crate::demo_rig::humanoid_mesh;
use crate::editor::Editor;
use crate::live::editor_tool;
use crate::mcp::Server;

fn rig_editor() -> anyhow::Result<Editor> {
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
    Ok(Editor::new(scene))
}

#[test]
fn mcp_live_lists_all_rig_tools() {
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
        "auto_rig",
        "skin_mesh",
        "create_anim_clip",
        "set_keyframe",
        "set_anim_time",
        "export_animated_glb",
    ] {
        assert!(
            names.contains(&expected),
            "missing live MCP tool '{expected}' in {names:?}"
        );
    }
}

#[test]
fn live_rig_pipeline_undo_redo_and_glb_export() {
    let mut ed = rig_editor().unwrap();
    assert!(ed.rig_asset(0).is_none());

    // 1. auto_rig
    let rigged = editor_tool(
        &mut ed,
        "auto_rig",
        &json!({"node": "Golem", "preset": "humanoid"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rigged["joints"].as_u64().unwrap(), 21);
    assert!(ed.rig_asset(0).is_some());

    // Undo removes the rig completely; Redo restores it.
    assert!(ed.undo());
    assert!(ed.rig_asset(0).is_none());
    assert!(ed.redo());
    assert!(ed.rig_asset(0).is_some());

    // 2. skin_mesh
    let skinned = editor_tool(&mut ed, "skin_mesh", &json!({"node": "Golem"}), Vec3::ZERO)
        .unwrap()
        .unwrap();
    assert!((skinned["min_weight_sum"].as_f64().unwrap() - 1.0).abs() < 1e-4);
    assert!(ed.rig_asset(0).unwrap().weights.is_some());

    // 3. create_anim_clip + set_keyframe
    let clip = editor_tool(
        &mut ed,
        "create_anim_clip",
        &json!({"node": "Golem", "name": "TestNod", "duration": 1.0, "looping": true}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(clip["name"].as_str().unwrap(), "TestNod");

    editor_tool(
        &mut ed,
        "set_keyframe",
        &json!({
            "node": "Golem", "clip": "TestNod", "joint": "Head",
            "target": "rotation", "time": 0.0, "value": [0.0, 0.0, 0.0]
        }),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    editor_tool(
        &mut ed,
        "set_keyframe",
        &json!({
            "node": "Golem", "clip": "TestNod", "joint": "Head",
            "target": "rotation", "time": 0.5, "value": [30.0, 0.0, 0.0]
        }),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();

    // 4. set_anim_time deforms the mesh; undo restores rest pose.
    let rest_pos = ed.graph.meshes[ed.graph.nodes[0].mesh].positions.clone();
    editor_tool(
        &mut ed,
        "set_anim_time",
        &json!({"node": "Golem", "clip": "Walk", "time": 0.25, "skin_mode": "dqs"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    let moved_pos = &ed.graph.meshes[ed.graph.nodes[0].mesh].positions;
    let max_disp = rest_pos
        .iter()
        .zip(moved_pos.iter())
        .map(|(a, b)| (*a - *b).length())
        .fold(0.0f32, f32::max);
    assert!(
        max_disp > 0.05,
        "expected visible deformation, got {max_disp}"
    );

    assert!(ed.undo());
    let undone_pos = &ed.graph.meshes[ed.graph.nodes[0].mesh].positions;
    let max_err = rest_pos
        .iter()
        .zip(undone_pos.iter())
        .map(|(a, b)| (*a - *b).length())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-5, "undo did not restore pose: {max_err}");
    assert!(ed.redo());

    // 5. export_animated_glb
    let out_glb =
        std::env::temp_dir().join(format!("solis_live_rig_test_{}.glb", std::process::id()));
    let exp = editor_tool(
        &mut ed,
        "export_animated_glb",
        &json!({"node": "Golem", "path": out_glb.display().to_string()}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(exp["bytes"].as_u64().unwrap() > 2000);
    assert_eq!(exp["joints"].as_u64().unwrap(), 21);
    assert_eq!(exp["clips"].as_u64().unwrap(), 4);
    let _ = std::fs::remove_file(&out_glb);

    // 6. set_anim_time with playing=true records exactly ONE undo step, and undo stops playback.
    let steps_before = ed.history.undo_len();
    let play_res = editor_tool(
        &mut ed,
        "set_anim_time",
        &json!({"node": "Golem", "clip": "Walk", "time": 0.5, "playing": true}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(play_res["playing"].as_bool().unwrap());
    assert_eq!(ed.history.undo_len(), steps_before + 1);
    assert!(ed.rig.playing);
    assert!(ed.undo());
    assert!(!ed.rig.playing, "undo must stop active rig playback");

    // 7. Decimating a rigged mesh detaches the stale rig cleanly (no vertex count mismatch).
    editor_tool(
        &mut ed,
        "decimate_mesh",
        &json!({"node": "Golem", "target_tris": 400}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(ed.rig_asset(0).is_none());
}

#[test]
fn rig_2_0_live_tools_roundtrip_with_undo() {
    let mut ed = rig_editor().unwrap();
    editor_tool(
        &mut ed,
        "auto_rig",
        &json!({"node": "Golem", "preset": "humanoid"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();

    // 1. Custom bone add + symmetrize + remove
    let add = editor_tool(
        &mut ed,
        "edit_bone",
        &json!({"node": "Golem", "action": "add", "parent": "Chest", "name": "Wing.L", "position": [0.42, 1.32, -0.12]}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(add["joints"], 22);
    let sym = editor_tool(
        &mut ed,
        "edit_bone",
        &json!({"node": "Golem", "action": "symmetrize"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(sym["added"], 1);
    assert_eq!(sym["joints"], 23);

    // 2. Skin + 3D Weight Paint at the actual local UpperArm.L rest joint position
    editor_tool(&mut ed, "skin_mesh", &json!({"node": "Golem"}), Vec3::ZERO)
        .unwrap()
        .unwrap();
    let arm_pos = {
        let a = ed.rig_asset(0).unwrap();
        let j = a.skeleton.find_joint("UpperArm.L").unwrap();
        a.skeleton.world_rest_positions()[j].to_array()
    };
    let wp = editor_tool(
        &mut ed,
        "paint_skin_weights",
        &json!({"node": "Golem", "joint": "UpperArm.L", "center": arm_pos, "radius": 0.22, "strength": 0.6, "mode": "add", "sym_x": true}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(wp["affected_verts"].as_u64().unwrap() > 5);

    // 3. Live IK pose + Cubic key_pose + delete_keyframe + mirror clip + crossfade blend
    let posed = editor_tool(
        &mut ed,
        "pose_joint",
        &json!({"node": "Golem", "joint": "Hand.L", "delta_pos": [0.0, 0.25, 0.15], "use_ik": true}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(posed["use_ik"], true);

    let keyed = editor_tool(
        &mut ed,
        "key_pose",
        &json!({"node": "Golem", "interpolation": "cubic"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(keyed["keyed_joints"].as_u64().unwrap() >= 2);

    let mir_clip = editor_tool(
        &mut ed,
        "mirror_pose_or_clip",
        &json!({"node": "Golem", "mode": "clip", "clip": "Wave"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(mir_clip["name"], "Wave_Mirrored");

    let blend = editor_tool(
        &mut ed,
        "blend_clips",
        &json!({"node": "Golem", "from": "Idle", "to": "Walk", "name": "IdleToWalk", "duration": 0.4}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(blend["name"], "IdleToWalk");

    // Undo removes the blended clip cleanly.
    let clips_after = ed.rig_asset(0).unwrap().clips.len();
    assert!(ed.undo());
    assert_eq!(ed.rig_asset(0).unwrap().clips.len(), clips_after - 1);
    assert!(ed.redo());
    assert_eq!(ed.rig_asset(0).unwrap().clips.len(), clips_after);
}
