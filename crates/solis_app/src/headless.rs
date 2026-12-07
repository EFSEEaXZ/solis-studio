//! `--headless`: progressive render to PNG with timing and Mrays/s stats.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use solis_core::tonemap::resolve_rgba8;
use solis_gpu::{read_vec4, Denoiser, GpuContext, PathTracer};

use crate::cli::{HeadlessOpts, RenderOpts};
use crate::scenes::{apply_env, load_scene_for};

pub fn save_rgba(path: &Path, rgba: &[u8], width: u32, height: u32) -> Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    }
    image::save_buffer(path, rgba, width, height, image::ExtendedColorType::Rgba8)
        .with_context(|| format!("cannot write {}", path.display()))
}

pub fn run(opts: &RenderOpts, h: &HeadlessOpts) -> Result<()> {
    let ctx = GpuContext::headless()?;
    let (report, _) = render(&ctx, opts, h)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

/// Renders to `h.output` (+ `.json` stats, + `_denoised.png` with `opts.denoise`).
/// Returns the stats report and the tonemapped RGBA8 pixels.
pub fn render(
    ctx: &GpuContext,
    opts: &RenderOpts,
    h: &HeadlessOpts,
) -> Result<(serde_json::Value, Vec<u8>)> {
    let scene = crate::demo_fracture::simulated(opts, load_scene_for(opts)?, Some(ctx))?;
    let t_setup = Instant::now();
    let mut tracer = PathTracer::new(ctx, &scene, opts.width, opts.height, opts.max_bounces)?;
    apply_env(ctx, &mut tracer, opts)?;
    // Warm-up dispatch: pipeline compilation and first-use costs stay out of the timing.
    tracer.render_samples(ctx, 1)?;
    tracer.set_sampler(opts.sampler);
    tracer.set_seed(h.seed);
    let setup_s = t_setup.elapsed().as_secs_f64();

    let start = Instant::now();
    let mut rays = 0u64;
    while tracer.samples() < h.samples {
        let n = (h.samples - tracer.samples()).min(h.spp_per_pass);
        rays += tracer.render_samples(ctx, n)?;
    }
    let secs = start.elapsed().as_secs_f64().max(1e-9);

    let accum = tracer.read_accum(ctx)?;
    let rgba = resolve_rgba8(&accum, opts.exposure, opts.tonemap);
    save_rgba(&h.output, &rgba, opts.width, opts.height)?;
    if opts.denoise {
        // Viewport denoiser output, for inspection only (never used in Cycles diffs).
        let dn = Denoiser::new(ctx, &tracer, 5)?;
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        dn.encode(&mut enc);
        ctx.queue.submit([enc.finish()]);
        let out = read_vec4(ctx, dn.output())?;
        let dn_rgba = resolve_rgba8(&out, opts.exposure, opts.tonemap);
        let stem = h.output.with_extension("");
        let path = PathBuf::from(format!("{}_denoised.png", stem.display()));
        save_rgba(&path, &dn_rgba, opts.width, opts.height)?;
    }

    let stats = tracer.stats();
    let pixels = f64::from(opts.width) * f64::from(opts.height);
    let report = serde_json::json!({
        "adapter": ctx.adapter_label(),
        "scene": opts.scene,
        "width": opts.width,
        "height": opts.height,
        "samples": h.samples,
        "spp_per_pass": h.spp_per_pass,
        "seed": h.seed,
        "sampler": opts.sampler.name(),
        "max_bounces": opts.max_bounces,
        "tonemap": opts.tonemap.name(),
        "render_seconds": secs,
        "setup_seconds": setup_s,
        "rays": rays,
        "mrays_per_sec": rays as f64 / secs / 1e6,
        "msamples_per_sec": pixels * f64::from(h.samples) / secs / 1e6,
        "rays_per_sample": rays as f64 / (pixels * f64::from(h.samples)),
        "triangles": stats.triangles,
        "bvh_nodes": stats.bvh_nodes,
        "bvh_build_ms": stats.bvh_build_ms,
        "emissive_triangles": stats.lights,
        "textures": stats.textures,
        "texture_bytes": stats.texture_bytes,
        "hdri": opts.hdri.as_ref().map(|p| p.display().to_string()),
        "env_strength": opts.env_strength,
        "env_rotation_deg": opts.env_rotation_deg,
        "output": h.output.display().to_string(),
        "camera": {
            "position": scene.camera.position.to_array(),
            "target": scene.camera.target.to_array(),
            "vfov_deg": scene.camera.vfov_deg,
        },
    });
    let json = serde_json::to_string_pretty(&report)?;
    let stats_path = h.output.with_extension("json");
    std::fs::write(&stats_path, &json)
        .with_context(|| format!("cannot write {}", stats_path.display()))?;
    Ok((report, rgba))
}
