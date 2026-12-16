//! solis: interactive viewer, headless renderer and Cycles diff tool.

mod cli;
mod create_panel;
mod demo_banner;
mod demo_cloth;
mod demo_fluid;
mod demo_fracture;
mod demo_hair;
mod demo_rig;
mod demo_sculpt;
mod diff_cmd;
mod editor;
mod editor_ops;
mod gamedev_cmd;
mod gamedev_panel;
mod gizmo;
mod hair_build;
mod hair_panel;
mod headless;
mod inspector;
mod live;
mod live_cloth;
mod live_fluid;
mod live_gamedev;
mod live_hair;
mod live_morph;
mod live_physics;
mod live_poly;
mod live_prefab;
mod live_render;
mod live_rig;
mod live_sculpt;
mod live_smart_tex;
mod live_world;
mod mcp;
mod mcp_live;
mod mcp_security;
mod morph_cmd;
mod morph_mesh;
mod morph_panel;
mod orbit;
mod outliner;
mod physics_build;
mod physics_deform;
mod physics_fluid;
mod physics_panel;
mod physics_panel_deform;
mod physics_panel_fluid;
mod physics_sim;
mod poly_panel;
mod prefab_cmd;
mod presets;
mod project;
mod render_panel;
mod rig_cmd;
mod rig_panel;
mod scenes;
mod sculpt_panel;
mod sequence;
mod smart_tex_panel;
mod texture_cmd;
mod timeline;
mod uv_viewer;
mod viewer;
mod viewer_gpu;
mod world_cmd;
mod world_panel;

use std::process::ExitCode;

use anyhow::{Context, Result};
use solis_core::export::{export_scene, to_json};

fn run() -> Result<()> {
    match cli::parse(std::env::args().skip(1))? {
        cli::Command::Version => {
            println!("solis {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        cli::Command::Help => {
            print!("{}", cli::USAGE);
            Ok(())
        }
        cli::Command::View(opts) => viewer::run(opts),
        cli::Command::Headless(opts, h) => headless::run(&opts, &h),
        cli::Command::Diff(d) => diff_cmd::run(&d),
        cli::Command::Mcp(live) => mcp::run(live),
        cli::Command::Sequence(shot, out) => sequence::run(&shot, &out),
        cli::Command::DumpScene(opts, out) => {
            let scene = scenes::load_scene_for(&opts)?;
            let export = export_scene(&scene, opts.width, opts.height, opts.max_bounces);
            std::fs::write(&out, to_json(&export)?)
                .with_context(|| format!("cannot write {}", out.display()))?;
            println!("scene written to {}", out.display());
            Ok(())
        }
        cli::Command::ExportGlb(opts, out) => {
            let graph = solis_core::graph::SceneGraph::from_scene(scenes::load_scene_for(&opts)?);
            let aspect = opts.width as f32 / opts.height.max(1) as f32;
            let bytes =
                solis_gamedev::export_scene_glb(&graph, aspect).map_err(anyhow::Error::msg)?;
            std::fs::write(&out, &bytes)
                .with_context(|| format!("cannot write {}", out.display()))?;
            println!("{} bytes written to {}", bytes.len(), out.display());
            Ok(())
        }
        cli::Command::GameAsset(opts, g) => gamedev_cmd::run(&opts, &g),
        cli::Command::TextureAsset(opts, t) => texture_cmd::run(&opts, &t),
        cli::Command::RigAsset(opts, r) => rig_cmd::run(&opts, &r),
        cli::Command::PrefabAsset(opts, p) => prefab_cmd::run(&opts, &p),
        cli::Command::WorldAsset(opts, w) => world_cmd::run(&opts, &w),
        cli::Command::MorphRetarget(opts, m) => morph_cmd::run(&opts, &m),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}
