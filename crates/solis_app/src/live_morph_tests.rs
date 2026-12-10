//! Integration tests for live MCP morph & retarget tools: `generate_blendshapes`,
//! `set_morph_weights`, `import_glb_animations`, `retarget_animation`,
//! `export_character_glb` and `Ctrl+Z` / `Ctrl+Y` undo/redo.

#![allow(clippy::unwrap_used)]

use serde_json::{json, Value};
use solis_core::glam::{Quat, Vec3};
use solis_core::graph::Transform;
use solis_core::scene::{Camera, Material, Scene};
use solis_gamedev::export_animated_glb;
use solis_rig::{auto_skin, AnimationClip, Interpolation, RigPreset, Skeleton, SkinConfig};

use crate::demo_rig::humanoid_mesh;
use crate::editor::Editor;
use crate::live::editor_tool;
use crate::mcp::Server;

fn morph_editor() -> Editor {
    let mesh = humanoid_mesh(0.035, 0).unwrap();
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
    Editor::new(scene)
}

#[test]
fn mcp_live_lists_all_morph_and_retarget_tools() {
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
        "generate_blendshapes",
        "set_morph_weights",
        "import_glb_animations",
        "retarget_animation",
        "export_character_glb",
    ] {
        assert!(names.contains(&expected), "missing MCP tool '{expected}'");
    }
}

#[test]
fn live_morph_retarget_undo_redo_and_glb_roundtrip() {
    let mut ed = morph_editor();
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

    // 1. generate_blendshapes + set_morph_weights + Undo/Redo.
    let gen = editor_tool(
        &mut ed,
        "generate_blendshapes",
        &json!({"node": "Golem"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(gen["count"].as_u64().unwrap(), 8);

    let set_w = editor_tool(
        &mut ed,
        "set_morph_weights",
        &json!({"node": "Golem", "weights": {"JawOpen": 0.8, "Smile": 0.6}, "clip": "Idle", "time": 0.5}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!((set_w["weights"][2].as_f64().unwrap() - 0.8).abs() < 1e-4);

    assert!(ed.undo());
    let w_after_undo = ed.rig_asset(0).unwrap().effective_morph_weights().unwrap();
    assert!(w_after_undo.iter().all(|&w| w.abs() < 1e-6));
    assert!(ed.redo());
    let w_after_redo = ed.rig_asset(0).unwrap().effective_morph_weights().unwrap();
    assert!((w_after_redo[2] - 0.8).abs() < 1e-4);

    // 2. Build an external Mixamo-named .glb clip, import and retarget it.
    let ext_mesh = humanoid_mesh(0.04, 0).unwrap();
    let ext_skel = Skeleton::from_world_joints(
        "MixamoRig",
        RigPreset::Humanoid,
        &[
            ("mixamorig:Hips", None, Vec3::new(0.0, 0.9, 0.0)),
            ("mixamorig:Spine", Some(0), Vec3::new(0.0, 1.15, 0.0)),
            ("mixamorig:Spine2", Some(1), Vec3::new(0.0, 1.38, 0.0)),
            ("mixamorig:LeftArm", Some(2), Vec3::new(0.20, 1.44, 0.0)),
            ("mixamorig:LeftForeArm", Some(3), Vec3::new(0.45, 1.44, 0.0)),
            ("mixamorig:LeftUpLeg", Some(0), Vec3::new(0.10, 0.86, 0.0)),
            ("mixamorig:LeftLeg", Some(5), Vec3::new(0.10, 0.45, 0.0)),
            ("mixamorig:LeftFoot", Some(6), Vec3::new(0.10, 0.05, 0.0)),
        ],
    )
    .unwrap();
    let (ext_w, _) = auto_skin(&ext_mesh, &ext_skel, &SkinConfig::default()).unwrap();
    let mut ext_clip = AnimationClip::new("MixamoWave", 1.0, true);
    ext_clip
        .set_rotation_key(3, 0.0, Quat::IDENTITY, Interpolation::Linear)
        .unwrap();
    ext_clip
        .set_rotation_key(
            3,
            0.5,
            Quat::from_rotation_z(45.0f32.to_radians()),
            Interpolation::Linear,
        )
        .unwrap();
    ext_clip
        .set_rotation_key(3, 1.0, Quat::IDENTITY, Interpolation::Linear)
        .unwrap();

    let ext_mat = Material::principled("Ext", Vec3::splat(0.5), 0.0, 0.5);
    let ext_bytes = export_animated_glb(
        &ext_mesh,
        &ext_mat,
        &[],
        &ext_skel,
        &ext_w,
        &[ext_clip],
        Transform::default(),
        None,
    )
    .unwrap();
    let ext_path = std::env::temp_dir().join(format!("solis_ext_anim_{}.glb", std::process::id()));
    std::fs::write(&ext_path, &ext_bytes).unwrap();

    let imp = editor_tool(
        &mut ed,
        "import_glb_animations",
        &json!({"path": ext_path.display().to_string()}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    let _ = std::fs::remove_file(&ext_path);
    assert_eq!(imp["clips"][0], "MixamoWave");

    let ret = editor_tool(
        &mut ed,
        "retarget_animation",
        &json!({"node": "Golem", "clip": "MixamoWave", "foot_lock": true}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(ret["mapped_joints"].as_u64().unwrap() >= 8);
    assert!(ed
        .rig_asset(0)
        .unwrap()
        .clips
        .iter()
        .any(|c| c.name == "MixamoWave"));

    // Undo/Redo retargeted clip.
    assert!(ed.undo());
    assert!(!ed
        .rig_asset(0)
        .unwrap()
        .clips
        .iter()
        .any(|c| c.name == "MixamoWave"));
    assert!(ed.redo());
    assert!(ed
        .rig_asset(0)
        .unwrap()
        .clips
        .iter()
        .any(|c| c.name == "MixamoWave"));

    // 3. export_character_glb with morph targets + weights animation.
    let out_glb = std::env::temp_dir().join(format!("solis_char_morph_{}.glb", std::process::id()));
    let exp = editor_tool(
        &mut ed,
        "export_character_glb",
        &json!({"node": "Golem", "path": out_glb.display().to_string()}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(exp["morph_targets"].as_u64().unwrap(), 8);

    let out_bytes = std::fs::read(&out_glb).unwrap();
    let _ = std::fs::remove_file(&out_glb);
    let (doc, _, _) = gltf::import_slice(&out_bytes).unwrap();
    assert_eq!(
        doc.meshes()
            .next()
            .unwrap()
            .primitives()
            .next()
            .unwrap()
            .morph_targets()
            .count(),
        8
    );
}
