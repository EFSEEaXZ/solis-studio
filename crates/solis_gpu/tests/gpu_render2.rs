//! GPU tests for Render, Light & Camera 2.0: Physical Sky + Sun NEE, Analytic Lights
//! (Point / Spot / Directional), Thin-Lens Depth of Field, Firefly Clamp, and Post-Processing.

use solis_core::glam::Vec3;
use solis_core::scene::{Camera, Material, Mesh, Scene};
use solis_core::tonemap::ToneMap;
use solis_gpu::{
    tonemap_rgba8_post, AnalyticLight, AnalyticLightKind, GpuContext, PathTracer, PostProcess,
    SkyConfig,
};

fn gpu() -> Option<GpuContext> {
    GpuContext::headless().ok()
}

fn plane_scene() -> Scene {
    // Dark scene with a horizontal grey diffuse floor at y = 0 and a back wall at z = -2.
    let floor = Mesh {
        name: "floor".into(),
        positions: vec![
            Vec3::new(-4.0, 0.0, 4.0),
            Vec3::new(4.0, 0.0, 4.0),
            Vec3::new(4.0, 0.0, -4.0),
            Vec3::new(-4.0, 0.0, -4.0),
        ],
        normals: None,
        uvs: None,
        tangents: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
    };
    let card = Mesh {
        name: "card".into(),
        positions: vec![
            Vec3::new(-0.4, 0.0, -0.5),
            Vec3::new(0.4, 0.0, -0.5),
            Vec3::new(0.4, 0.8, -0.5),
            Vec3::new(-0.4, 0.8, -0.5),
        ],
        normals: None,
        uvs: None,
        tangents: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
    };
    Scene {
        meshes: vec![floor, card],
        materials: vec![Material::diffuse("grey", Vec3::splat(0.7))],
        camera: Camera {
            position: Vec3::new(0.0, 0.6, 2.2),
            target: Vec3::new(0.0, 0.35, -0.5),
            up: Vec3::Y,
            vfov_deg: 45.0,
        },
        environment: Vec3::ZERO,
        textures: Vec::new(),
    }
}

fn mean_luma(accum: &[[f32; 4]]) -> f64 {
    let sum: f64 = accum
        .iter()
        .map(|a| {
            let n = f64::from(a[3].max(1.0));
            (0.2126 * f64::from(a[0]) + 0.7152 * f64::from(a[1]) + 0.0722 * f64::from(a[2])) / n
        })
        .sum();
    sum / accum.len().max(1) as f64
}

#[test]
fn physical_sky_illuminates_dark_scene_and_renders_sky_dome() {
    let Some(ctx) = gpu() else { return };
    let mut pt = PathTracer::new(&ctx, &plane_scene(), 64, 64, 4).unwrap();
    pt.render_samples(&ctx, 8).unwrap();
    let dark = mean_luma(&pt.read_accum(&ctx).unwrap());
    assert!(
        dark < 1e-6,
        "scene without lights or sky must be black: {dark}"
    );

    pt.set_physical_sky(SkyConfig {
        enabled: true,
        elevation_deg: 32.0,
        azimuth_deg: 25.0,
        sun_angular_deg: 1.5,
        intensity: 1.2,
        turbidity: 2.5,
    });
    pt.render_samples(&ctx, 16).unwrap();
    let acc = pt.read_accum(&ctx).unwrap();
    assert!(acc.iter().all(|a| a.iter().all(|v| v.is_finite())));
    let sky_luma = mean_luma(&acc);
    assert!(
        sky_luma > 0.15,
        "physical sky must brighten sky & floor: {sky_luma}"
    );
}

#[test]
fn analytic_point_spot_and_directional_lights_illuminate_scene() {
    let Some(ctx) = gpu() else { return };
    let mut pt = PathTracer::new(&ctx, &plane_scene(), 64, 64, 4).unwrap();

    for (kind, pos, dir, intensity) in [
        (
            AnalyticLightKind::Point,
            [0.0, 1.2, 0.5],
            [0.0, -1.0, 0.0],
            4.0,
        ),
        (
            AnalyticLightKind::Spot,
            [0.0, 1.5, 0.8],
            [0.0, -0.7, -0.7],
            6.0,
        ),
        (
            AnalyticLightKind::Directional,
            [0.0, 2.0, 0.0],
            [0.2, -0.8, -0.5],
            2.5,
        ),
    ] {
        pt.set_analytic_lights(&[AnalyticLight {
            name: format!("{kind:?}"),
            kind,
            enabled: true,
            position: pos,
            direction: dir,
            color: [1.0, 0.9, 0.75],
            intensity,
            radius: if kind == AnalyticLightKind::Directional {
                2.0
            } else {
                0.1
            },
            spot_deg: 55.0,
            spot_blend: 0.35,
        }]);
        pt.render_samples(&ctx, 16).unwrap();
        let acc = pt.read_accum(&ctx).unwrap();
        assert!(acc.iter().all(|a| a.iter().all(|v| v.is_finite())));
        let y = mean_luma(&acc);
        assert!(
            y > 0.02,
            "{kind:?} light must visibly illuminate floor/card: {y}"
        );
    }
}

#[test]
fn thin_lens_dof_blurs_out_of_focus_edge_and_firefly_clamp_is_finite() {
    let Some(ctx) = gpu() else { return };
    let mut scene = plane_scene();
    scene.environment = Vec3::new(0.2, 0.2, 0.2);
    let mut pt = PathTracer::new(&ctx, &scene, 64, 64, 4).unwrap();
    pt.set_analytic_lights(&[AnalyticLight {
        kind: AnalyticLightKind::Directional,
        direction: [0.0, -0.7, -0.7],
        intensity: 3.0,
        ..Default::default()
    }]);

    // Pinhole baseline
    pt.set_dof(0.0, 2.7);
    pt.render_samples(&ctx, 32).unwrap();
    let sharp = pt.read_accum(&ctx).unwrap();

    // Very wide aperture focused way in front of the card -> card edge blurs noticeably.
    pt.set_dof(0.22, 0.8);
    pt.set_firefly_clamp(8.0);
    pt.render_samples(&ctx, 32).unwrap();
    let blurred = pt.read_accum(&ctx).unwrap();
    assert!(blurred.iter().all(|a| a.iter().all(|v| v.is_finite())));

    let diff: f64 = sharp
        .iter()
        .zip(&blurred)
        .map(|(a, b)| {
            let ax = f64::from(a[0] / a[3].max(1.0));
            let bx = f64::from(b[0] / b[3].max(1.0));
            (ax - bx).abs()
        })
        .sum::<f64>()
        / sharp.len() as f64;
    assert!(
        diff > 0.01,
        "shallow DoF must produce noticeable blur vs pinhole: {diff}"
    );
}

#[test]
fn post_process_bloom_grading_and_vignette_cpu_mirror() {
    let (w, h) = (32u32, 32u32);
    let mut accum = vec![[0.2f32, 0.2, 0.2, 1.0]; (w * h) as usize];
    // Bright 3x3 HDR emitter highlight at the center.
    for dy in 15..=17 {
        for dx in 15..=17 {
            accum[(dy * w + dx) as usize] = [12.0, 10.0, 6.0, 1.0];
        }
    }

    let base = tonemap_rgba8_post(&accum, w, h, 0.0, ToneMap::Agx, PostProcess::default());
    let post = tonemap_rgba8_post(
        &accum,
        w,
        h,
        0.0,
        ToneMap::Agx,
        PostProcess {
            bloom_strength: 0.65,
            bloom_threshold: 0.8,
            bloom_radius: 1.0,
            vignette: 0.6,
            contrast: 1.15,
            saturation: 1.1,
            temperature: 0.25,
            tint: 0.0,
        },
    );

    // Neighbor pixel near the bright center must glow brighter with bloom.
    let near = ((16 * w + 18) * 4) as usize;
    assert!(
        post[near] > base[near] + 10,
        "bloom must brighten neighbor ({} vs {})",
        post[near],
        base[near]
    );
    // Corner pixel must darken under vignette.
    assert!(
        post[0] < base[0],
        "vignette must darken corner ({} vs {})",
        post[0],
        base[0]
    );
}
