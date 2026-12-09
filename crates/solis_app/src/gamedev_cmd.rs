//! `solis game-asset`: headless end-to-end pipeline (decimate -> LODs -> Auto-UV -> GPU bake
//! -> game-ready `.glb` export -> optional reload & side-by-side path-traced comparison).

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use solis_core::glam::Vec3;
use solis_core::gltf_load::load_gltf;
use solis_core::graph::{SceneGraph, Transform};
use solis_core::scene::{Camera, Material, MaterialKind, Mesh, Scene};
use solis_core::tonemap::resolve_rgba8;
use solis_gamedev::{
    bake_maps, count_uv_overlaps, decimate, export_game_glb, generate_lods, unwrap_uv, BakeConfig,
    DecimateConfig, UvConfig,
};
use solis_gpu::{GpuContext, PathTracer};

use crate::cli::RenderOpts;
use crate::headless::save_rgba;
use crate::scenes::{apply_env, load_scene_for};

#[derive(Debug, Clone, PartialEq)]
pub struct GameAssetOpts {
    pub node: Option<String>,
    pub target_tris: usize,
    pub lods: Vec<usize>,
    pub resolution: u32,
    pub margin_px: u32,
    pub ao_samples: u32,
    pub samples: u32,
    pub output: PathBuf,
    pub maps_dir: Option<PathBuf>,
    pub side_by_side: Option<PathBuf>,
}

fn pick_mesh(scene: &Scene, name: Option<&str>) -> Result<usize> {
    if let Some(n) = name {
        scene
            .meshes
            .iter()
            .position(|m| m.name == n)
            .with_context(|| format!("no mesh named '{n}'"))
    } else {
        // Default to the densest mesh in the scene (e.g. Bust in `--scene sculpt`).
        scene
            .meshes
            .iter()
            .enumerate()
            .max_by_key(|(_, m)| m.indices.len())
            .map(|(i, _)| i)
            .context("scene has no meshes")
    }
}

fn mesh_bounds(m: &Mesh) -> (Vec3, Vec3) {
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for &p in &m.positions {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    (lo, hi)
}

fn shift_mesh(m: &Mesh, offset: Vec3) -> Mesh {
    let mut out = m.clone();
    for p in &mut out.positions {
        *p += offset;
    }
    out
}

/// Renders original high-poly (left) and reloaded game-ready `.glb` (right) side by side.
fn render_comparison(
    ctx: &GpuContext,
    base_scene: &Scene,
    high_idx: usize,
    reloaded_glb: &Path,
    opts: &RenderOpts,
    samples: u32,
    out_png: &Path,
) -> Result<()> {
    let loaded = load_gltf(reloaded_glb).map_err(|e| anyhow!("{e}"))?;
    let loaded_mesh = loaded
        .meshes
        .first()
        .context("reloaded .glb has no mesh")?
        .clone();
    let loaded_mat = loaded
        .materials
        .first()
        .context("reloaded .glb has no material")?
        .clone();

    let hi_mesh = &base_scene.meshes[high_idx];
    let (lo, hi) = mesh_bounds(hi_mesh);
    let centre = 0.5 * (lo + hi);
    let ext = hi - lo;
    let sep = (ext.x * 0.65).max(0.14);

    // Build a comparison scene preserving studio lights & floor from base_scene (skipping plinth).
    let mut comp = base_scene.clone();
    comp.meshes
        .retain(|m| m.name != "Plinth" && m.name != hi_mesh.name);
    let hi_mat_idx = hi_mesh.material as usize;
    let mut hi_copy = shift_mesh(hi_mesh, Vec3::new(-sep, 0.0, 0.0));
    hi_copy.name = format!("{}_HighPoly", hi_mesh.name);
    comp.meshes.push(hi_copy);

    // Align reloaded low-poly mesh center to the right side of the high-poly.
    let (llo, lhi) = mesh_bounds(&loaded_mesh);
    let lcentre = 0.5 * (llo + lhi);
    let mut low_copy = shift_mesh(&loaded_mesh, centre - lcentre + Vec3::new(sep, 0.0, 0.0));
    low_copy.name = format!("{}_LowPolyBaked", hi_mesh.name);

    let tex_off = comp.textures.len() as u32;
    comp.textures.extend(loaded.textures);
    let mut low_mat = loaded_mat;
    for t in [
        &mut low_mat.base_tex,
        &mut low_mat.mr_tex,
        &mut low_mat.normal_tex,
        &mut low_mat.ao_tex,
    ] {
        *t = t.map(|i| i + tex_off);
    }
    if let Some(orig_m) = base_scene.materials.get(hi_mat_idx) {
        low_mat.albedo = orig_m.albedo;
        low_mat.roughness = orig_m.roughness;
        low_mat.metallic = orig_m.metallic;
    }
    let low_mat_id = comp.materials.len() as u32;
    comp.materials.push(low_mat);
    low_copy.material = low_mat_id;
    comp.meshes.push(low_copy);

    let radius = (ext.length() * 0.5).max(0.1);
    comp.camera = Camera {
        position: centre + Vec3::new(0.0, ext.y * 0.12, radius * 3.4),
        target: centre,
        up: Vec3::Y,
        vfov_deg: 28.0,
    };

    let (w, h) = (opts.width, opts.height);
    let mut tracer = PathTracer::new(ctx, &comp, w, h, opts.max_bounces)?;
    apply_env(ctx, &mut tracer, opts)?;
    tracer.set_sampler(opts.sampler);
    let mut done = 0u32;
    while done < samples {
        let step = (samples - done).min(8);
        tracer.render_samples(ctx, step)?;
        done += step;
    }
    let accum = tracer.read_accum(ctx)?;
    let rgba = resolve_rgba8(&accum, opts.exposure, opts.tonemap);
    save_rgba(out_png, &rgba, w, h)?;
    Ok(())
}

pub fn run(opts: &RenderOpts, g: &GameAssetOpts) -> Result<()> {
    let ctx = GpuContext::headless()?;
    let scene = load_scene_for(opts)?;
    let mesh_idx = pick_mesh(&scene, g.node.as_deref())?;
    let graph = SceneGraph::from_scene(scene.clone());
    let hi_local = &graph.meshes[mesh_idx];
    let hi_mat = scene
        .materials
        .get(hi_local.material as usize)
        .cloned()
        .unwrap_or_else(|| Material::principled("Asset", Vec3::splat(0.6), 0.0, 0.6));

    let dec_cfg = DecimateConfig {
        target_tris: g.target_tris,
        ..Default::default()
    };
    let (low_raw, dec_stats) = decimate(hi_local, &dec_cfg).map_err(anyhow::Error::msg)?;
    let lods = if g.lods.is_empty() {
        Vec::new()
    } else {
        generate_lods(hi_local, &g.lods, &dec_cfg).map_err(anyhow::Error::msg)?
    };
    let (low_uv, uv_stats) = unwrap_uv(
        &low_raw,
        &UvConfig {
            texture_size: g.resolution,
            margin_px: g.margin_px,
            angle_limit_deg: 52.0,
        },
    )
    .map_err(anyhow::Error::msg)?;
    let uv_overlaps = count_uv_overlaps(&low_uv);

    let baked = bake_maps(
        &ctx,
        hi_local,
        &low_uv,
        &BakeConfig {
            width: g.resolution,
            height: g.resolution,
            ao_samples: g.ao_samples,
            margin_px: g.margin_px,
            supersample: 2,
            ..Default::default()
        },
    )?;

    if let Some(dir) = &g.maps_dir {
        baked.save_pngs(dir)?;
    }

    let mut out_mat = hi_mat;
    out_mat.kind = MaterialKind::Principled;
    out_mat.normal_tex = Some(0);
    out_mat.normal_scale = 1.0;
    out_mat.ao_tex = Some(1);
    let textures = [baked.normal.clone(), baked.ao.clone()];

    if let Some(p) = g.output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(p)?;
    }
    let glb_bytes = export_game_glb(&low_uv, &out_mat, &textures, Transform::default(), None)
        .map_err(anyhow::Error::msg)?;
    std::fs::write(&g.output, &glb_bytes)
        .with_context(|| format!("cannot write {}", g.output.display()))?;

    let mut lod_reports = Vec::new();
    let stem = g
        .output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("asset");
    let parent = g.output.parent().unwrap_or_else(|| Path::new("."));
    for (idx, lod) in lods.iter().enumerate() {
        let lp = parent.join(format!("{stem}_LOD{idx}.glb"));
        let (lod_uv, _) = unwrap_uv(
            &lod.mesh,
            &UvConfig {
                texture_size: g.resolution,
                margin_px: g.margin_px,
                angle_limit_deg: 52.0,
            },
        )
        .map_err(anyhow::Error::msg)?;
        let lod_baked = bake_maps(
            &ctx,
            hi_local,
            &lod_uv,
            &BakeConfig {
                width: g.resolution,
                height: g.resolution,
                ao_samples: g.ao_samples.min(32),
                margin_px: g.margin_px,
                supersample: 1,
                ..Default::default()
            },
        )?;
        let lod_tex = [lod_baked.normal, lod_baked.ao];
        let lb = export_game_glb(&lod_uv, &out_mat, &lod_tex, Transform::default(), None)
            .map_err(anyhow::Error::msg)?;
        std::fs::write(&lp, &lb)?;
        lod_reports.push(serde_json::json!({
            "lod": idx,
            "target_tris": lod.target_tris,
            "tris": lod.stats.output_tris,
            "path": lp.display().to_string(),
            "bytes": lb.len(),
        }));
    }

    if let Some(cmp_path) = &g.side_by_side {
        render_comparison(&ctx, &scene, mesh_idx, &g.output, opts, g.samples, cmp_path)?;
    }

    let report = serde_json::json!({
        "mesh": hi_local.name,
        "high_tris": dec_stats.input_tris,
        "low_tris": dec_stats.output_tris,
        "decimate_ms": dec_stats.elapsed_ms,
        "uv_islands": uv_stats.islands,
        "uv_coverage": uv_stats.coverage,
        "uv_overlaps": uv_overlaps,
        "uv_ms": uv_stats.elapsed_ms,
        "bake_resolution": g.resolution,
        "bake_ao_samples": g.ao_samples,
        "bake_cage_offset": baked.stats.cage_offset,
        "bake_ms": baked.stats.elapsed_ms,
        "glb_path": g.output.display().to_string(),
        "glb_bytes": glb_bytes.len(),
        "lods": lod_reports,
        "side_by_side": g.side_by_side.as_ref().map(|p| p.display().to_string()),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
