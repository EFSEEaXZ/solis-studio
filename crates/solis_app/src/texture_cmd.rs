//! `solis texture-asset`: headless Smart Material pipeline (decimate -> Auto-UV -> GPU bake
//! -> GPU Smart PBR -> `.glb` export -> reload & render comparison + 2x2 maps sheet).

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use solis_core::glam::Vec3;
use solis_core::gltf_load::load_gltf;
use solis_core::graph::{SceneGraph, Transform};
use solis_core::scene::{Camera, Material, Mesh, Scene};
use solis_core::tonemap::resolve_rgba8;
use solis_gamedev::{
    bake_maps, bake_smart_textures, decimate, export_engine_pack, export_game_glb, unwrap_uv,
    BakeConfig, DecimateConfig, EngineTarget, SmartPreset, SmartTexConfig, UvConfig,
};
use solis_gpu::{GpuContext, PathTracer};

use crate::cli::RenderOpts;
use crate::headless::save_rgba;
use crate::scenes::{apply_env, load_scene_for};

#[derive(Debug, Clone, PartialEq)]
pub struct TextureAssetOpts {
    pub node: Option<String>,
    pub target_tris: usize,
    pub resolution: u32,
    pub margin_px: u32,
    pub ao_samples: u32,
    pub samples: u32,
    pub preset: SmartPreset,
    pub compare_preset: Option<SmartPreset>,
    pub edge_wear: f32,
    pub dirt: f32,
    pub grunge: f32,
    pub output: PathBuf,
    pub maps_dir: Option<PathBuf>,
    pub maps_sheet: Option<PathBuf>,
    pub side_by_side: Option<PathBuf>,
    pub engine: Option<EngineTarget>,
}

fn pick_mesh(scene: &Scene, name: Option<&str>) -> Result<usize> {
    if let Some(n) = name {
        scene
            .meshes
            .iter()
            .position(|m| m.name == n)
            .with_context(|| format!("no mesh named '{n}'"))
    } else {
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

fn add_reloaded_glb(
    comp: &mut Scene,
    glb_path: &Path,
    target_centre: Vec3,
    label: &str,
) -> Result<()> {
    let loaded = load_gltf(glb_path).map_err(|e| anyhow!("{e}"))?;
    let mesh = loaded
        .meshes
        .first()
        .context("reloaded .glb has no mesh")?
        .clone();
    let mat_idx = mesh.material as usize;
    let mut mat = loaded
        .materials
        .get(mat_idx)
        .cloned()
        .context("reloaded .glb has no material")?;

    let (lo, hi) = mesh_bounds(&mesh);
    let centre = 0.5 * (lo + hi);
    let mut copy = shift_mesh(&mesh, target_centre - centre);
    copy.name = label.to_owned();

    let tex_off = comp.textures.len() as u32;
    comp.textures.extend(loaded.textures);
    for t in [
        &mut mat.base_tex,
        &mut mat.mr_tex,
        &mut mat.normal_tex,
        &mut mat.ao_tex,
    ] {
        *t = t.map(|i| i + tex_off);
    }
    let id = comp.materials.len() as u32;
    comp.materials.push(mat);
    copy.material = id;
    comp.meshes.push(copy);
    Ok(())
}

fn render_side_by_side(
    ctx: &GpuContext,
    base_scene: &Scene,
    orig_idx: usize,
    right_glb: Option<&Path>,
    opts: &RenderOpts,
    t: &TextureAssetOpts,
    out_png: &Path,
) -> Result<()> {
    let orig_mesh = &base_scene.meshes[orig_idx];
    let (lo, hi) = mesh_bounds(orig_mesh);
    let centre = 0.5 * (lo + hi);
    let ext = hi - lo;
    let sep = (ext.x * 0.68).max(0.14);

    let mut comp = base_scene.clone();
    comp.meshes
        .retain(|m| m.name != "Plinth" && m.name != orig_mesh.name);

    if let Some(r_glb) = right_glb {
        add_reloaded_glb(
            &mut comp,
            &t.output,
            centre + Vec3::new(-sep, 0.0, 0.0),
            "SmartLeft",
        )?;
        add_reloaded_glb(
            &mut comp,
            r_glb,
            centre + Vec3::new(sep, 0.0, 0.0),
            "SmartRight",
        )?;
    } else {
        add_reloaded_glb(&mut comp, &t.output, centre, "SmartSingle")?;
    }

    let radius = (ext.length() * 0.5).max(0.1);
    let dist_mult = if right_glb.is_some() { 3.5 } else { 2.5 };
    comp.camera = Camera {
        position: centre + Vec3::new(0.0, ext.y * 0.14, radius * dist_mult),
        target: centre,
        up: Vec3::Y,
        vfov_deg: 28.0,
    };

    let (w, h) = (opts.width, opts.height);
    let mut tracer = PathTracer::new(ctx, &comp, w, h, opts.max_bounces)?;
    apply_env(ctx, &mut tracer, opts)?;
    tracer.set_sampler(opts.sampler);
    let mut done = 0u32;
    while done < t.samples {
        let step = (t.samples - done).min(8);
        tracer.render_samples(ctx, step)?;
        done += step;
    }
    let accum = tracer.read_accum(ctx)?;
    let rgba = resolve_rgba8(&accum, opts.exposure, opts.tonemap);
    save_rgba(out_png, &rgba, w, h)?;
    Ok(())
}

pub fn run(opts: &RenderOpts, t: &TextureAssetOpts) -> Result<()> {
    let ctx = GpuContext::headless()?;
    let scene = load_scene_for(opts)?;
    let mesh_idx = pick_mesh(&scene, t.node.as_deref())?;
    let graph = SceneGraph::from_scene(scene.clone());
    let hi_local = &graph.meshes[mesh_idx];

    let (low_raw, dec_stats) = decimate(
        hi_local,
        &DecimateConfig {
            target_tris: t.target_tris,
            ..Default::default()
        },
    )
    .map_err(anyhow::Error::msg)?;

    let (low_uv, uv_stats) = unwrap_uv(
        &low_raw,
        &UvConfig {
            texture_size: t.resolution,
            margin_px: t.margin_px,
            angle_limit_deg: 52.0,
        },
    )
    .map_err(anyhow::Error::msg)?;

    let baked = bake_maps(
        &ctx,
        hi_local,
        &low_uv,
        &BakeConfig {
            width: t.resolution,
            height: t.resolution,
            ao_samples: t.ao_samples,
            margin_px: t.margin_px,
            supersample: 2,
            ..Default::default()
        },
    )?;

    let smart_cfg = SmartTexConfig {
        width: t.resolution,
        height: t.resolution,
        margin_px: t.margin_px,
    };

    let mut stack = t.preset.build_stack();
    stack.apply_knobs(t.edge_wear, t.dirt, t.grunge);
    let pbr = bake_smart_textures(&ctx, &low_uv, Some(&baked), &stack, &smart_cfg)?;

    if let Some(dir) = &t.maps_dir {
        if let Some(engine) = t.engine {
            let stem = t
                .output
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&hi_local.name);
            export_engine_pack(&pbr, Some(&baked), engine, dir, stem)?;
        } else {
            pbr.save_pngs(dir)?;
        }
    }
    if let Some(sheet_path) = &t.maps_sheet {
        if let Some(p) = sheet_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(p)?;
        }
        let sheet = pbr.contact_sheet_2x2();
        image::save_buffer(
            sheet_path,
            &sheet.rgba8,
            sheet.width,
            sheet.height,
            image::ExtendedColorType::Rgba8,
        )?;
    }

    let mut mat = Material::principled(t.preset.label(), Vec3::ONE, 1.0, 1.0);
    pbr.apply_to_material(&mut mat, 0);
    let textures = pbr.as_textures();

    if let Some(p) = t.output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(p)?;
    }
    let glb_bytes = export_game_glb(&low_uv, &mat, &textures, Transform::default(), None)
        .map_err(anyhow::Error::msg)?;
    std::fs::write(&t.output, &glb_bytes)
        .with_context(|| format!("cannot write {}", t.output.display()))?;

    let mut compare_glb_path: Option<PathBuf> = None;
    if let Some(cmp_preset) = t.compare_preset {
        let mut cmp_stack = cmp_preset.build_stack();
        cmp_stack.apply_knobs(t.edge_wear, t.dirt, t.grunge);
        let cmp_pbr = bake_smart_textures(&ctx, &low_uv, Some(&baked), &cmp_stack, &smart_cfg)?;
        let mut cmp_mat = Material::principled(cmp_preset.label(), Vec3::ONE, 1.0, 1.0);
        cmp_pbr.apply_to_material(&mut cmp_mat, 0);
        let cmp_tex = cmp_pbr.as_textures();
        let stem = t
            .output
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("asset");
        let parent = t.output.parent().unwrap_or_else(|| Path::new("."));
        let cp = parent.join(format!("{stem}_{}.glb", cmp_preset.name()));
        let cb = export_game_glb(&low_uv, &cmp_mat, &cmp_tex, Transform::default(), None)
            .map_err(anyhow::Error::msg)?;
        std::fs::write(&cp, &cb)?;
        compare_glb_path = Some(cp);
    }

    if let Some(cmp_png) = &t.side_by_side {
        render_side_by_side(
            &ctx,
            &scene,
            mesh_idx,
            compare_glb_path.as_deref(),
            opts,
            t,
            cmp_png,
        )?;
    }

    let report = serde_json::json!({
        "mesh": hi_local.name,
        "preset": t.preset.name(),
        "compare_preset": t.compare_preset.map(SmartPreset::name),
        "high_tris": dec_stats.input_tris,
        "low_tris": dec_stats.output_tris,
        "uv_islands": uv_stats.islands,
        "bake_ms": baked.stats.elapsed_ms,
        "smart_tex_ms": pbr.stats.elapsed_ms,
        "resolution": t.resolution,
        "glb_path": t.output.display().to_string(),
        "glb_bytes": glb_bytes.len(),
        "maps_sheet": t.maps_sheet.as_ref().map(|p| p.display().to_string()),
        "side_by_side": t.side_by_side.as_ref().map(|p| p.display().to_string()),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
