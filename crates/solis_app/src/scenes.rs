//! Scene lookup: built-in names or a glTF / .glb path, plus the optional HDRI.

use std::path::{Path, PathBuf};

use anyhow::{bail, Result};
use solis_core::cornell::cornell_box;
use solis_core::envmap::EnvMap;
use solis_core::glam::Vec3;
use solis_core::gltf_load::{load_glb_bytes, load_gltf};
use solis_core::scene::Scene;
use solis_gpu::{GpuContext, PathTracer};
use solis_model::Csg;

use crate::cli::RenderOpts;

/// Glass, metal and stone still life lit by a softbox (the Cycles comparison scene).
pub const HERO: &str = "hero";
const HERO_GLB: &[u8] = include_bytes!("../../../assets/scenes/hero.glb");
const HERO_HDRI: &str = "brown_photostudio_02_2k.hdr";

/// Built-in demo scenes of the Studio Demos menu: (scene name, label).
pub const DEMOS: [(&str, &str); 6] = [
    (HERO, "Hero Glass"),
    (crate::demo_fracture::NAME, "Voronoi Fracture"),
    (crate::demo_cloth::NAME, "XPBD Cloth"),
    (crate::demo_fluid::NAME, "MLS-MPM Water"),
    (crate::demo_hair::NAME, "Character Sculpt + Hair"),
    (crate::demo_rig::NAME, "Humanoid Rig + Walk"),
];

/// The studio HDRI of the hero scene, if `tools/fetch_hdri.py` put it in `assets/hdri`
/// next to the working directory or the executable.
pub fn hero_hdri() -> Option<PathBuf> {
    let rel = Path::new("assets").join("hdri").join(HERO_HDRI);
    let exe = std::env::current_exe().ok();
    let roots = std::env::current_dir().ok().into_iter().chain(
        exe.iter()
            .flat_map(|e| e.ancestors().skip(1).take(4).map(Path::to_path_buf)),
    );
    roots.map(|r| r.join(&rel)).find(|p| p.is_file())
}

pub fn load_scene(name: &str) -> Result<Scene> {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".glb") || lower.ends_with(".gltf") {
        return Ok(load_gltf(Path::new(name))?);
    }
    match name {
        "cornell" => Ok(cornell_box()),
        "lamp" => Ok(build_lamp()?.0),
        HERO => Ok(load_glb_bytes(HERO_GLB)?),
        crate::demo_banner::BANNER => crate::demo_banner::banner(),
        crate::demo_banner::LOGO => crate::demo_banner::logo(),
        crate::demo_fracture::NAME => Ok(crate::demo_fracture::scene()),
        crate::demo_cloth::NAME => Ok(crate::demo_cloth::scene()),
        crate::demo_fluid::NAME => Ok(crate::demo_fluid::scene()),
        crate::demo_sculpt::NAME => crate::demo_sculpt::scene(),
        crate::demo_hair::NAME => crate::demo_hair::scene(),
        crate::demo_rig::NAME => crate::demo_rig::scene(),
        other => {
            bail!("unknown scene '{other}' (built-in: cornell, lamp, hero, fracture, cloth, fluid, sculpt, hair, rig, or a path to .glb / .gltf)")
        }
    }
}

/// Loads `opts.scene` and applies the camera overrides.
pub fn load_scene_for(opts: &RenderOpts) -> Result<Scene> {
    Ok(load_studio_scene(opts)?.0)
}

/// Like [`load_scene_for`], plus the world-space CSG of every mesh built with solis_model
/// (the `lamp` scene), so Studio can run booleans on them.
pub fn load_studio_scene(opts: &RenderOpts) -> Result<(Scene, Vec<Option<Csg>>)> {
    let (mut scene, csg) = if opts.scene == "lamp" {
        build_lamp()?
    } else {
        let scene = load_scene(&opts.scene)?;
        let n = scene.meshes.len();
        (scene, vec![None; n])
    };
    if let Some(p) = opts.camera_pos {
        scene.camera.position = Vec3::from(p);
    }
    if let Some(t) = opts.camera_target {
        scene.camera.target = Vec3::from(t);
    }
    if let Some(f) = opts.fov_deg {
        scene.camera.vfov_deg = f.clamp(1.0, 170.0);
    }
    Ok((scene, csg))
}

/// Loads `--hdri` (if any) into the tracer with strength and rotation.
pub fn apply_env(ctx: &GpuContext, tracer: &mut PathTracer, opts: &RenderOpts) -> Result<()> {
    if let Some(path) = &opts.hdri {
        let env = EnvMap::load(path)?;
        tracer.set_environment(ctx, Some(&env))?;
    }
    tracer.set_env_strength(opts.env_strength);
    tracer.set_env_rotation(opts.env_rotation_deg);
    if let Some(p) = opts.env_nee_prob {
        tracer.set_env_nee_prob(p);
    }
    Ok(())
}

/// Meshes the solis_model desk lamp; returns the scene and the world-space CSG per mesh.
fn build_lamp() -> Result<(Scene, Vec<Option<Csg>>)> {
    let (parts, camera) = solis_model::desk_lamp();
    let t0 = std::time::Instant::now();
    let scene = solis_model::parts_to_scene(&parts, camera).map_err(anyhow::Error::msg)?;
    let tris: usize = scene.meshes.iter().map(|m| m.indices.len() / 3).sum();
    eprintln!(
        "lamp: {tris} triangles meshed in {:.2} s",
        t0.elapsed().as_secs_f64()
    );
    Ok((scene, parts.into_iter().map(|p| Some(p.csg)).collect()))
}
