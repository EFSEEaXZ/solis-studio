//! Principled BSDF energy (white furnace) and sampler quality on the GPU.
//! Skipped (with a message) when no adapter exists.

use solis_core::glam::Vec3;
use solis_core::scene::{Camera, Material, Mesh, Scene};
use solis_gpu::{GpuContext, PathTracer, SamplerKind};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn plane(size: f32, y: f32, material: u32) -> Mesh {
    let s = size;
    Mesh::new(
        "plane",
        vec![
            Vec3::new(-s, y, s),
            Vec3::new(s, y, s),
            Vec3::new(s, y, -s),
            Vec3::new(-s, y, -s),
        ],
        None,
        vec![0, 1, 2, 0, 2, 3],
        material,
    )
}

fn top_camera() -> Camera {
    Camera {
        position: Vec3::new(0.0, 1.0, 0.0),
        target: Vec3::new(0.0, 0.0, -0.4),
        up: Vec3::Z,
        vfov_deg: 30.0,
    }
}

fn mean_luma(pt: &PathTracer, ctx: &GpuContext) -> anyhow::Result<f64> {
    let accum = pt.read_accum(ctx)?;
    let s: f64 = accum
        .iter()
        .map(|a| f64::from(a[0] + a[1] + a[2]) / 3.0 / f64::from(a[3]))
        .sum();
    Ok(s / accum.len() as f64)
}

/// A white (base 1) material under a uniform env of 1 must stay at 1: this checks the
/// multiple-scattering compensation of the metal / dielectric lobes and glass.
#[test]
fn principled_white_furnace_conserves_energy() {
    let Some(ctx) = gpu() else { return };
    let mut glass = Material::principled("glass", Vec3::ONE, 0.0, 0.0);
    glass.transmission = 1.0;
    let mut mixed_glass = Material::principled("mixed_glass", Vec3::ONE, 0.0, 0.0);
    mixed_glass.transmission = 0.5;
    let cases = [
        ("metal r0.6", Material::principled("m", Vec3::ONE, 1.0, 0.6)),
        ("metal r1.0", Material::principled("m", Vec3::ONE, 1.0, 1.0)),
        (
            "dielectric r0.5",
            Material::principled("d", Vec3::ONE, 0.0, 0.5),
        ),
        ("glass r0", glass),
        ("mixed transmission 0.5", mixed_glass),
    ];
    for (name, mat) in cases {
        let scene = Scene {
            meshes: vec![plane(1000.0, 0.0, 0)],
            materials: vec![mat],
            camera: top_camera(),
            environment: Vec3::ONE,
            textures: Vec::new(),
        };
        let mut pt = PathTracer::new(&ctx, &scene, 32, 32, 16).unwrap();
        for _ in 0..8 {
            pt.render_samples(&ctx, 16).unwrap();
        }
        let m = mean_luma(&pt, &ctx).unwrap();
        assert!((m - 1.0).abs() < 0.02, "{name}: furnace {m}");
    }

    // Partially transmissive Principled under an HDRI (NEE active, env_prob = 1.0):
    // verifies direct_light is not attenuated by (1 - p_glass).
    let mut partial = Material::principled("partial", Vec3::ONE, 0.0, 0.4);
    partial.transmission = 0.5;
    let scene = Scene {
        meshes: vec![plane(1000.0, 0.0, 0)],
        materials: vec![partial],
        camera: top_camera(),
        environment: Vec3::ZERO,
        textures: Vec::new(),
    };
    let env = solis_core::envmap::EnvMap {
        width: 4,
        height: 2,
        pixels: vec![[1.0, 1.0, 1.0]; 8],
    };
    let mut pt = PathTracer::new(&ctx, &scene, 32, 32, 16).unwrap();
    pt.set_environment(&ctx, Some(&env)).unwrap();
    for _ in 0..8 {
        pt.render_samples(&ctx, 16).unwrap();
    }
    let m = mean_luma(&pt, &ctx).unwrap();
    assert!(
        (m - 1.0).abs() < 0.03,
        "partial transmission under HDRI NEE: furnace {m}"
    );
}

fn soft_shadow_scene() -> Scene {
    let light = Mesh::new(
        "light",
        vec![
            Vec3::new(-0.3, 0.8, -0.7),
            Vec3::new(0.3, 0.8, -0.7),
            Vec3::new(0.3, 0.8, -0.1),
            Vec3::new(-0.3, 0.8, -0.1),
        ],
        None,
        vec![0, 1, 2, 0, 2, 3],
        1,
    );
    Scene {
        meshes: vec![plane(2.0, 0.0, 0), light],
        materials: vec![
            Material::principled("floor", Vec3::splat(0.7), 0.0, 0.4),
            Material::emitter("light", Vec3::splat(4.0)),
        ],
        camera: top_camera(),
        environment: Vec3::ZERO,
        textures: Vec::new(),
    }
}

fn render(
    ctx: &GpuContext,
    scene: &Scene,
    sampler: SamplerKind,
    spp: u32,
    passes: u32,
) -> anyhow::Result<Vec<f64>> {
    let mut pt = PathTracer::new(ctx, scene, 32, 32, 2)?;
    pt.set_sampler(sampler);
    for _ in 0..passes {
        pt.render_samples(ctx, spp)?;
    }
    Ok(pt
        .read_accum(ctx)?
        .iter()
        .map(|a| f64::from(a[0] + a[1] + a[2]) / f64::from(a[3]))
        .collect())
}

fn mean(img: &[f64]) -> f64 {
    img.iter().sum::<f64>() / img.len() as f64
}

/// Regression: one long dispatch must keep every sample (a per-invocation loop
/// budget once silently zeroed Sobol samples after about 143 per dispatch).
#[test]
fn long_dispatch_keeps_all_samples() {
    let Some(ctx) = gpu() else { return };
    let scene = soft_shadow_scene();
    for sampler in [SamplerKind::Sobol, SamplerKind::Pcg] {
        let short = mean(&render(&ctx, &scene, sampler, 16, 32).unwrap());
        let long = mean(&render(&ctx, &scene, sampler, 512, 1).unwrap());
        assert!(
            (long / short - 1.0).abs() < 0.02,
            "{sampler:?}: 512 spp in one dispatch {long:.4} vs 32 x 16 spp {short:.4}"
        );
    }
}

/// Owen-scrambled Sobol must beat PCG white noise on a soft-shadow / area-light setup.
#[test]
fn sobol_has_lower_error_than_pcg_at_equal_spp() {
    let Some(ctx) = gpu() else { return };
    let scene = soft_shadow_scene();
    let reference = render(&ctx, &scene, SamplerKind::Sobol, 64, 64).unwrap();
    let mse = |img: &[f64]| {
        img.iter()
            .zip(&reference)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            / img.len() as f64
    };
    let sobol = mse(&render(&ctx, &scene, SamplerKind::Sobol, 16, 1).unwrap());
    let pcg = mse(&render(&ctx, &scene, SamplerKind::Pcg, 16, 1).unwrap());
    eprintln!(
        "16 spp mse: sobol {sobol:.4e} pcg {pcg:.4e} ratio {:.3}",
        sobol / pcg
    );
    assert!(sobol < 0.8 * pcg, "sobol mse {sobol:.3e} vs pcg {pcg:.3e}");
}
