//! `--scene hair`: the sculpted bust from `--scene sculpt` with a groom grown on it (Bangs
//! preset, clumped strands, dark chestnut Principled Hair), the same calls an agent makes
//! through `hair_generate`. Studio re-attaches the bust as a sculpt and the groom as live
//! hair so both stay editable.

use anyhow::{Context, Result};
use solis_core::glam::Vec3;
use solis_core::material::HairShading;
use solis_core::scene::{Material, Mesh, Scene};
use solis_hair::{GenParams, Groom, Mask, Preset, Surface, TubeOpts};

use crate::cli::RenderOpts;
use crate::demo_sculpt::BUST_AT;
use crate::editor::Editor;
use crate::hair_build::{groom_mesh, resolve_params};

pub const NAME: &str = "hair";

/// Groom settings in the bust's local frame (cranium centre near (0, 0.036, -0.012)).
pub fn params() -> GenParams {
    GenParams {
        guides: 900,
        children: 18,
        root_radius: 3.2e-4,
        tip_radius: 7e-5,
        seed: 7,
        preset: Preset::Bangs,
        mask: Mask {
            center: Vec3::new(0.0, 0.036, -0.012),
            radius: 0.105,
            up: Vec3::new(0.0, 0.85, -0.53).normalize(),
            min_dot: -0.3,
            min_height: -0.008,
        },
        ..GenParams::default()
    }
}

pub fn shading() -> HairShading {
    HairShading {
        melanin: 0.82,
        redness: 0.4,
        roughness: 0.26,
        radial_roughness: 0.3,
        ..HairShading::default()
    }
}

/// Groom on a bust mesh given in its local frame.
pub fn groom(bust: &Mesh) -> Groom {
    let surf = Surface::new(&bust.positions, bust.normals.as_deref(), &bust.indices);
    solis_hair::generate(&surf, &resolve_params(&surf, &params()))
}

pub fn scene() -> Result<Scene> {
    let mut scene = crate::demo_sculpt::scene()?;
    let bust = scene
        .meshes
        .iter()
        .find(|m| m.name == "Bust")
        .context("sculpt scene has no Bust")?;
    let mut local = bust.clone();
    for p in &mut local.positions {
        *p -= BUST_AT;
    }
    let t0 = std::time::Instant::now();
    let g = groom(&local);
    let material = scene.materials.len() as u32;
    let surf = Surface::new(&local.positions, local.normals.as_deref(), &local.indices);
    let (mut hair, strands) = groom_mesh(&surf, &g, TubeOpts::default(), "Hair", material);
    for p in &mut hair.positions {
        *p += BUST_AT;
    }
    eprintln!(
        "hair: {} guides, {strands} strands, {} triangles in {:.2} s",
        g.guides.len(),
        hair.indices.len() / 3,
        t0.elapsed().as_secs_f64()
    );
    scene.materials.push(Material::hair("Hair", shading()));
    if let Some(clay) = scene.materials.iter_mut().find(|m| m.name == "Clay") {
        clay.albedo = Vec3::new(0.56, 0.47, 0.41);
        clay.roughness = 0.62;
    }
    scene.meshes.push(hair);
    scene.camera.position = Vec3::new(0.5, 0.96, 0.74);
    scene.camera.target = Vec3::new(0.0, 0.81, 0.0);
    scene.camera.vfov_deg = 30.0;
    Ok(scene)
}

/// Studio start: the bust becomes a live sculpt (see `demo_sculpt`), then the groom is
/// regrown on it and attached to the Hair node.
pub fn setup_editor(opts: &RenderOpts, ed: &mut Editor) {
    if opts.scene != NAME {
        return;
    }
    let find = |name: &str| ed.graph.nodes.iter().position(|n| n.name == name);
    let (Some(bust), Some(hair)) = (find("Bust"), find("Hair")) else {
        return;
    };
    let Some(mesh) = ed.graph.meshes.get(ed.graph.nodes[bust].mesh) else {
        return;
    };
    let g = groom(mesh);
    if let Err(e) = ed.attach_groom(hair, bust, g) {
        eprintln!("hair: {e}");
    }
}
