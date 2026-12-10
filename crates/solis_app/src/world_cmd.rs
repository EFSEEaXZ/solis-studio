//! `solis world-asset`: reproducible headless procedural world generator (eroded terrain +
//! biome splatmap/PBR + modular stone blockout + Poisson-disk scattered boulders/trees/pillars +
//! `.glb` export with `EXT_mesh_gpu_instancing` + overview/closeup render + 2x2 maps sheet).

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use solis_core::glam::{Vec2, Vec3};
use solis_core::scene::{Camera, Material, Mesh, Scene};
use solis_core::tonemap::resolve_rgba8;
use solis_gpu::{read_vec4, Denoiser, GpuContext, PathTracer};
use solis_world::{
    BiomePreset, BlockoutConfig, BlockoutPreset, ErosionConfig, PropKind, ScatterConfig,
    SplatChannel, TerrainConfig,
};

use crate::cli::RenderOpts;
use crate::editor::Editor;
use crate::headless::save_rgba;
use crate::scenes::apply_env;

#[derive(Debug, Clone, PartialEq)]
pub struct WorldAssetOpts {
    pub biome: BiomePreset,
    pub blockout: BlockoutPreset,
    pub seed: u64,
    pub terrain_res: usize,
    pub terrain_size: f32,
    pub height_scale: f32,
    pub tex_res: u32,
    pub droplets: usize,
    pub thermal_iters: usize,
    pub samples: u32,
    pub output: PathBuf,
    pub preview: Option<PathBuf>,
    pub maps_sheet: Option<PathBuf>,
    pub maps_dir: Option<PathBuf>,
    pub gpu_instancing: bool,
    pub anim_dir: Option<PathBuf>,
}

fn add_sun_disk(scene: &mut Scene, pos: Vec3, radius: f32, radiance: Vec3) {
    let mat_id = scene.materials.len() as u32;
    scene.materials.push(Material::emitter("SunDisk", radiance));
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    let dir = (-pos).try_normalize().unwrap_or(Vec3::NEG_Y);
    let up = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let u = dir.cross(up).normalize() * radius;
    let v = dir.cross(u).normalize() * radius;
    positions.push(pos);
    normals.push(dir);
    let segs = 16usize;
    for i in 0..=segs {
        let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
        positions.push(pos + u * ang.cos() + v * ang.sin());
        normals.push(dir);
    }
    for i in 0..segs as u32 {
        indices.extend_from_slice(&[0, 1 + i, 2 + i]);
    }
    let mut m = Mesh::new("SunDisk", positions, Some(normals), indices, mat_id);
    m.uvs = Some(vec![Vec2::ZERO; m.positions.len()]);
    scene.meshes.push(m);
}

fn render_view(
    ctx: &GpuContext,
    scene: &mut Scene,
    cam: Camera,
    opts: &RenderOpts,
    samples: u32,
) -> Result<Vec<u8>> {
    scene.camera = cam;
    let (w, h) = (opts.width, opts.height);
    let mut tracer = PathTracer::new(ctx, scene, w, h, opts.max_bounces)?;
    apply_env(ctx, &mut tracer, opts)?;
    tracer.set_sampler(opts.sampler);
    let mut done = 0u32;
    while done < samples {
        let step = (samples - done).min(8);
        tracer.render_samples(ctx, step)?;
        done += step;
    }
    let accum = if opts.denoise {
        let dn = Denoiser::new(ctx, &tracer, 5)?;
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        dn.encode(&mut enc);
        ctx.queue.submit([enc.finish()]);
        read_vec4(ctx, dn.output())?
    } else {
        tracer.read_accum(ctx)?
    };
    Ok(resolve_rgba8(&accum, opts.exposure, opts.tonemap))
}

fn side_by_side_png(left: &[u8], right: &[u8], w: u32, h: u32, out: &Path) -> Result<()> {
    let gw = w * 2;
    let mut buf = vec![0u8; (gw * h * 4) as usize];
    for y in 0..h {
        let s = (y * w * 4) as usize;
        let dl = (y * gw * 4) as usize;
        let dr = ((y * gw + w) * 4) as usize;
        buf[dl..dl + (w * 4) as usize].copy_from_slice(&left[s..s + (w * 4) as usize]);
        buf[dr..dr + (w * 4) as usize].copy_from_slice(&right[s..s + (w * 4) as usize]);
    }
    save_rgba(out, &buf, gw, h)
}

pub fn run(opts: &RenderOpts, wopts: &WorldAssetOpts) -> Result<()> {
    let base_scene = Scene {
        meshes: Vec::new(),
        materials: vec![Material::diffuse("Default", Vec3::splat(0.5))],
        camera: Camera {
            position: Vec3::new(0.0, 26.0, 42.0),
            target: Vec3::new(0.0, 4.0, 0.0),
            up: Vec3::Y,
            vfov_deg: 44.0,
        },
        environment: Vec3::new(0.42, 0.56, 0.78),
        textures: Vec::new(),
    };
    let mut ed = Editor::new(base_scene);

    let t_stats = ed
        .generate_terrain(
            &TerrainConfig {
                preset: wopts.biome,
                seed: wopts.seed,
                width: wopts.terrain_res,
                depth: wopts.terrain_res,
                size_xz: [wopts.terrain_size, wopts.terrain_size],
                height_scale: wopts.height_scale,
                ..Default::default()
            },
            wopts.tex_res,
        )
        .map_err(|e| anyhow!(e))?;

    let e_stats = ed
        .erode_terrain(
            &ErosionConfig {
                seed: wopts.seed.wrapping_add(1000),
                droplets: wopts.droplets,
                thermal_iterations: wopts.thermal_iters,
                ..Default::default()
            },
            wopts.tex_res,
        )
        .map_err(|e| anyhow!(e))?;

    let b_stats = ed
        .generate_world_blockout(
            BlockoutConfig {
                preset: wopts.blockout,
                seed: wopts.seed.wrapping_add(500),
                grid_size: [7, 7],
                tile_size: 2.2,
                wall_height: 2.8,
                ..Default::default()
            },
            true,
            true,
        )
        .map_err(|e| anyhow!(e))?;

    let trees = ed
        .scatter_world_props(
            Some(PropKind::PineTree),
            None,
            ScatterConfig {
                seed: wopts.seed.wrapping_add(11),
                min_distance: 3.1,
                max_count: 65,
                min_height_frac: 0.04,
                max_height_frac: 0.68,
                max_slope_deg: 28.0,
                biome_mask: Some(SplatChannel::Grass),
                min_biome_weight: 0.18,
                align_to_normal: 0.15,
                scale_range: [0.85, 1.35],
                sink_offset: 0.08,
                ..Default::default()
            },
        )
        .map_err(|e| anyhow!(e))?;

    let boulders = ed
        .scatter_world_props(
            Some(PropKind::Boulder),
            None,
            ScatterConfig {
                seed: wopts.seed.wrapping_add(23),
                min_distance: 2.4,
                max_count: 60,
                min_height_frac: 0.03,
                max_height_frac: 0.85,
                max_slope_deg: 42.0,
                biome_mask: None,
                align_to_normal: 0.65,
                scale_range: [0.65, 1.35],
                sink_offset: 0.10,
                ..Default::default()
            },
        )
        .map_err(|e| anyhow!(e))?;

    let pillars = ed
        .scatter_world_props(
            Some(PropKind::RuinedPillar),
            None,
            ScatterConfig {
                seed: wopts.seed.wrapping_add(37),
                min_distance: 5.5,
                max_count: 14,
                min_height_frac: 0.08,
                max_height_frac: 0.62,
                max_slope_deg: 20.0,
                biome_mask: None,
                align_to_normal: 0.15,
                scale_range: [0.90, 1.15],
                sink_offset: 0.10,
                ..Default::default()
            },
        )
        .map_err(|e| anyhow!(e))?;

    let aspect = opts.width as f32 / opts.height.max(1) as f32;
    let (glb_bytes, n_inst, n_col) = ed
        .export_world_glb_file(
            &wopts.output,
            wopts.gpu_instancing,
            wopts.gpu_instancing,
            wopts.maps_dir.as_deref(),
            aspect,
        )
        .map_err(|e| anyhow!(e))?;

    if let Some(sheet_path) = &wopts.maps_sheet {
        let maps = ed.active_terrain_maps().context("terrain maps missing")?;
        let sheet = maps.maps_sheet_2x2();
        save_rgba(sheet_path, &sheet.rgba8, sheet.width, sheet.height)?;
    }

    if let Some(preview_path) = &wopts.preview {
        let ctx = GpuContext::headless()?;
        let mut render_scene = ed.graph.bake();
        add_sun_disk(
            &mut render_scene,
            Vec3::new(42.0, 52.0, 30.0),
            9.0,
            Vec3::new(34.0, 31.0, 26.0),
        );
        let c = Vec3::new(b_stats.center_xz[0], b_stats.base_y, b_stats.center_xz[1]);
        let overview_cam = Camera {
            position: c + Vec3::new(28.0, 22.0, 30.0),
            target: c + Vec3::new(0.0, 2.0, 0.0),
            up: Vec3::Y,
            vfov_deg: 42.0,
        };
        // Slope closeup looking past the arena gate and grounded boulders/pines up the eroded ridge.
        let hf = ed.active_heightfield().context("heightfield missing")?;
        let close_x = (b_stats.center_xz[0] + 10.5).clamp(-26.0, 26.0);
        let close_z = (b_stats.center_xz[1] + 9.5).clamp(-26.0, 26.0);
        let (close_y, _) = hf.sample_surface(close_x, close_z);
        let closeup_cam = Camera {
            position: Vec3::new(close_x + 7.5, close_y + 4.2, close_z + 8.5),
            target: Vec3::new(close_x - 3.5, close_y + 1.8, close_z - 4.0),
            up: Vec3::Y,
            vfov_deg: 44.0,
        };
        let left = render_view(&ctx, &mut render_scene, overview_cam, opts, wopts.samples)?;
        let right = render_view(&ctx, &mut render_scene, closeup_cam, opts, wopts.samples)?;
        side_by_side_png(&left, &right, opts.width, opts.height, preview_path)?;
    }

    if let Some(anim_dir) = &wopts.anim_dir {
        std::fs::create_dir_all(anim_dir)?;
        let ctx = GpuContext::headless()?;
        let mut render_scene = ed.graph.bake();
        render_scene.environment = Vec3::new(0.45, 0.64, 0.92);
        add_sun_disk(
            &mut render_scene,
            Vec3::new(42.0, 52.0, 30.0),
            9.0,
            Vec3::new(36.0, 33.0, 27.0),
        );
        let c = Vec3::new(b_stats.center_xz[0], b_stats.base_y, b_stats.center_xz[1]);
        let mut dn_opts = opts.clone();
        dn_opts.hdri = None;
        dn_opts.denoise = true;
        let total_frames = 300u32;
        for f in 0..total_frames {
            let u = f as f32 / (total_frames - 1) as f32;
            let s = u * u * (3.0 - 2.0 * u);
            let ang = (28.0 + s * 95.0).to_radians();
            let rad = 24.0 - 9.0 * s;
            let y = c.y + 13.5 - 6.5 * s;
            let cam = Camera {
                position: Vec3::new(c.x + ang.cos() * rad, y, c.z + ang.sin() * rad),
                target: c + Vec3::new(0.0, 2.2, 0.0),
                up: Vec3::Y,
                vfov_deg: 42.0,
            };
            let rgba = render_view(&ctx, &mut render_scene, cam, &dn_opts, wopts.samples)?;
            save_rgba(
                &anim_dir.join(format!("frame_{f:04}.png")),
                &rgba,
                opts.width,
                opts.height,
            )?;
        }
    }

    let report = serde_json::json!({
        "output": wopts.output.display().to_string(),
        "bytes": glb_bytes,
        "biome": wopts.biome.name(),
        "blockout": wopts.blockout.name(),
        "seed": wopts.seed,
        "terrain_tris": t_stats.triangles,
        "erosion_mean_delta": e_stats.mean_abs_delta,
        "blockout_center_xz": b_stats.center_xz,
        "blockout_base_y": b_stats.base_y,
        "colliders": n_col,
        "trees": trees.spawned,
        "boulders": boulders.spawned,
        "pillars": pillars.spawned,
        "total_instances": n_inst,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
