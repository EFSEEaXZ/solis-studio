//! End-to-end integration tests for the `solis mcp` stdio JSON-RPC 2.0 server:
//! - Spawns the compiled `solis` binary (`CARGO_BIN_EXE_solis`).
//! - Verifies `initialize`, `tools/list` across all 112 tools + MCP `ToolAnnotations`, and `scene_info`.
//! - Verifies `SOLIS_API_KEY` (`Authorization: Bearer` & `X-API-Key`) authentication and `SOLIS_RATE_LIMIT`.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

use anyhow::{Context, Result};
use serde_json::{json, Value};

const ALL_112_TOOLS: [&str; 112] = [
    // Offline stdio tools (3)
    "render",
    "scene_info",
    "diff",
    // Live Scene & CSG (24)
    "get_scene",
    "add_primitive",
    "add_profile",
    "csg_op",
    "csg_modifier",
    "set_transform",
    "set_material",
    "delete_node",
    "duplicate_node",
    "join_nodes",
    "separate_loose",
    "set_origin",
    "apply_material_preset",
    "apply_light_preset",
    "set_hdri",
    "set_camera",
    "set_view_mode",
    "render_preview",
    "export_glb",
    "save_project",
    "open_project",
    "select",
    "undo",
    "redo",
    // Physics, Cloth & Fluids (9)
    "add_physics_body",
    "fracture_node",
    "step_physics",
    "reset_physics",
    "play_physics",
    "set_physics_world",
    "add_cloth",
    "add_soft_body",
    "add_fluid_emitter",
    // Sculpt (3)
    "sculpt_convert",
    "sculpt_stroke",
    "sculpt_remesh",
    // Hair (4)
    "hair_generate",
    "hair_style",
    "hair_shading",
    "hair_undo",
    // Game Asset (5)
    "decimate_mesh",
    "unwrap_uv",
    "bake_maps",
    "run_asset_pipeline",
    "export_game_asset",
    // Smart PBR & 3D Paint (9)
    "apply_smart_material",
    "set_material_layers",
    "bake_smart_textures",
    "export_textured_glb",
    "export_texture_pack",
    "paint_pbr_dab",
    "paint_fill_island",
    "paint_sample",
    "paint_clear_canvas",
    // Rig & Animation 2.0 (15)
    "auto_rig",
    "move_rig_joint",
    "skin_mesh",
    "create_anim_clip",
    "set_keyframe",
    "edit_bone",
    "pose_joint",
    "key_pose",
    "delete_keyframe",
    "mirror_pose_or_clip",
    "blend_clips",
    "paint_skin_weights",
    "set_rig_ui",
    "set_anim_time",
    "export_animated_glb",
    // Morphs & Retarget (5)
    "generate_blendshapes",
    "set_morph_weights",
    "import_glb_animations",
    "retarget_animation",
    "export_character_glb",
    // Prefab & IK (7)
    "solve_ik",
    "add_socket",
    "attach_to_socket",
    "detach_rig_socket",
    "bake_anim_pack",
    "generate_colliders",
    "export_game_prefab",
    // World & Terrain (5)
    "generate_terrain",
    "erode_terrain",
    "scatter_props",
    "generate_level_blockout",
    "export_world_glb",
    // Quad Modeling & UV (16)
    "add_poly_mesh",
    "add_quad_profile",
    "add_curve_sweep",
    "poly_modifier",
    "poly_extrude",
    "poly_inset",
    "poly_bevel",
    "poly_loop_cut",
    "poly_knife",
    "poly_select_loop",
    "poly_mark_seam",
    "poly_subdivide",
    "poly_merge",
    "poly_transform_verts",
    "unwrap_uv_seams",
    "transform_uv_island",
    // Render, Light & Camera 2.0 (7)
    "set_sky",
    "add_light",
    "edit_light",
    "clear_lights",
    "set_post_process",
    "set_camera_lens",
    "render_turntable",
];

fn run_mcp_session(args: &[&str], envs: &[(&str, &str)], requests: &[Value]) -> Result<Vec<Value>> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_solis"));
    cmd.args(args)
        .env_remove("SOLIS_API_KEY")
        .env_remove("SOLIS_MCP_TOKEN")
        .env_remove("SOLIS_LIVE_TOKEN")
        .env_remove("SOLIS_RATE_LIMIT")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().context("spawn solis mcp")?;
    {
        let mut stdin = child.stdin.take().context("mcp stdin")?;
        for req in requests {
            writeln!(stdin, "{req}").context("write mcp request")?;
        }
        stdin.flush().context("flush mcp stdin")?;
    }
    let stdout = child.stdout.take().context("mcp stdout")?;
    let mut replies = Vec::new();
    for line in BufReader::new(stdout).lines() {
        let line = line.context("read line")?;
        replies.push(serde_json::from_str(&line).context("valid json reply")?);
    }
    let status = child.wait().context("wait solis mcp")?;
    assert!(status.success(), "solis mcp exited with {status}");
    Ok(replies)
}

#[test]
fn mcp_cli_lists_all_112_annotated_tools_and_runs_scene_info() -> Result<()> {
    let replies = run_mcp_session(
        &["mcp", "--live"],
        &[],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {}}
            }),
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "scene_info", "arguments": {"scene": "cornell"}}
            }),
        ],
    )?;
    assert_eq!(replies.len(), 3);
    assert_eq!(replies[0]["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(replies[0]["result"]["serverInfo"]["name"], "solis-studio");

    let tools = replies[1]["result"]["tools"]
        .as_array()
        .context("tools array")?;
    assert_eq!(tools.len(), ALL_112_TOOLS.len());
    let mut seen = std::collections::BTreeSet::new();
    for tool in tools {
        let name = tool["name"].as_str().context("tool name")?;
        seen.insert(name);
        let ann = tool["annotations"]
            .as_object()
            .with_context(|| format!("tool '{name}' missing annotations"))?;
        for hint in [
            "readOnlyHint",
            "destructiveHint",
            "idempotentHint",
            "openWorldHint",
        ] {
            assert!(
                ann.get(hint).and_then(Value::as_bool).is_some(),
                "tool '{name}' missing boolean '{hint}'"
            );
        }
        assert_eq!(ann["openWorldHint"], false);
    }
    for expected in ALL_112_TOOLS {
        assert!(
            seen.contains(expected),
            "tool '{expected}' missing from live tools/list"
        );
    }

    assert_eq!(replies[2]["result"]["isError"], false);
    assert!(
        replies[2]["result"]["structuredContent"]["triangles"]
            .as_u64()
            .context("triangles")?
            > 1000
    );
    Ok(())
}

#[test]
fn mcp_cli_enforces_api_key_auth_and_rate_limit() -> Result<()> {
    let replies = run_mcp_session(
        &["mcp"],
        &[
            ("SOLIS_API_KEY", "solis-e2e-key"),
            ("SOLIS_RATE_LIMIT", "1"),
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "scene_info", "arguments": {"scene": "cornell"}}
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "scene_info",
                    "arguments": {"scene": "cornell"},
                    "_meta": {"Authorization": "Bearer solis-e2e-key"}
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "scene_info",
                    "arguments": {"scene": "cornell"},
                    "_meta": {"X-API-Key": "solis-e2e-key"}
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "scene_info",
                    "arguments": {"scene": "cornell"},
                    "_meta": {"X-API-Key": "solis-e2e-key"}
                }
            }),
        ],
    )?;
    assert_eq!(replies.len(), 4);
    assert_eq!(replies[0]["error"]["code"], -32001);
    assert_eq!(replies[1]["result"]["isError"], false);
    assert_eq!(replies[2]["result"]["isError"], false);
    assert_eq!(replies[3]["error"]["code"], -32029);
    Ok(())
}
