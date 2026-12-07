//! GPU smoke + correctness tests. Skipped (with a message) when no adapter exists.

use solis_core::cornell::cornell_box;
use solis_core::glam::Vec3;
use solis_core::scene::{Camera, Material, Mesh, Scene};
use solis_gpu::{GpuContext, PathTracer};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn mean_rgb(accum: &[[f32; 4]]) -> [f64; 3] {
    let mut s = [0.0f64; 3];
    for a in accum {
        for (c, v) in s.iter_mut().zip(a) {
            *c += f64::from(*v / a[3].max(1.0));
        }
    }
    s.map(|c| c / accum.len() as f64)
}

#[test]
fn cornell_renders_finite_nonzero_image() {
    let Some(ctx) = gpu() else { return };
    let mut pt = PathTracer::new(&ctx, &cornell_box(), 64, 64, 8).unwrap();
    let mut rays = 0;
    for _ in 0..4 {
        rays += pt.render_samples(&ctx, 4).unwrap();
    }
    assert_eq!(pt.samples(), 16);
    let accum = pt.read_accum(&ctx).unwrap();
    assert!(accum.iter().all(|a| a.iter().all(|v| v.is_finite())));
    assert!(accum.iter().all(|a| a[3] == 16.0));
    let m = mean_rgb(&accum);
    assert!(m[0] > 0.05 && m[1] > 0.05, "image too dark: {m:?}");
    assert!(rays >= 64 * 64 * 16, "at least one ray per sample: {rays}");
}

/// Bounce semantics follow Cycles: max_bounces = 0 is direct light only, so the
/// ceiling (lit only via a bounce: the light faces down) must be exactly black.
#[test]
fn zero_bounces_is_direct_light_only() {
    let Some(ctx) = gpu() else { return };
    let ceiling = |bounces: u32| {
        let mut pt = PathTracer::new(&ctx, &cornell_box(), 64, 64, bounces).unwrap();
        pt.render_samples(&ctx, 64).unwrap();
        let accum = pt.read_accum(&ctx).unwrap();
        let mut sum = 0.0f64;
        for y in 1..5 {
            for x in 6..18 {
                let a = accum[y * 64 + x];
                sum += f64::from(a[0] + a[1] + a[2]) / f64::from(a[3]);
            }
        }
        sum
    };
    assert_eq!(ceiling(0), 0.0, "direct-only must leave the ceiling black");
    assert!(ceiling(1) > 0.1, "one bounce must light the ceiling");
}

/// White furnace: a closed sphere, albedo 0.5, interior environment is impossible,
/// so use the classic open test instead: camera inside nothing, env = 1 -> pixel = 1.
#[test]
fn empty_view_returns_environment_radiance() {
    let Some(ctx) = gpu() else { return };
    // One tiny triangle far behind the camera so the scene is non-empty.
    let mesh = Mesh {
        name: "speck".into(),
        positions: vec![
            Vec3::new(0.0, 0.0, 50.0),
            Vec3::new(0.01, 0.0, 50.0),
            Vec3::new(0.0, 0.01, 50.0),
        ],
        normals: None,
        uvs: None,
        tangents: None,
        indices: vec![0, 1, 2],
        material: 0,
    };
    let scene = Scene {
        meshes: vec![mesh],
        materials: vec![Material::diffuse("m", Vec3::splat(0.5))],
        camera: Camera {
            position: Vec3::ZERO,
            target: Vec3::NEG_Z,
            up: Vec3::Y,
            vfov_deg: 40.0,
        },
        environment: Vec3::new(0.25, 0.5, 1.0),
        textures: Vec::new(),
    };
    let mut pt = PathTracer::new(&ctx, &scene, 16, 16, 4).unwrap();
    pt.render_samples(&ctx, 4).unwrap();
    let m = mean_rgb(&pt.read_accum(&ctx).unwrap());
    for (got, want) in m.iter().zip([0.25, 0.5, 1.0]) {
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
    }
}

/// Furnace test: diffuse plane of albedo a under uniform env L=1, seen from above.
/// Exact answer for an infinite plane is a (plus env leaking past finite edges -> use a big plane).
#[test]
fn diffuse_plane_furnace_matches_albedo() {
    let Some(ctx) = gpu() else { return };
    let s = 1000.0;
    let mesh = Mesh {
        name: "plane".into(),
        positions: vec![
            Vec3::new(-s, 0.0, s),
            Vec3::new(s, 0.0, s),
            Vec3::new(s, 0.0, -s),
            Vec3::new(-s, 0.0, -s),
        ],
        normals: None,
        uvs: None,
        tangents: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
    };
    let albedo = 0.6f32;
    let scene = Scene {
        meshes: vec![mesh],
        materials: vec![Material::diffuse("m", Vec3::splat(albedo))],
        camera: Camera {
            position: Vec3::new(0.0, 1.0, 0.0),
            target: Vec3::ZERO,
            up: Vec3::Z,
            vfov_deg: 20.0,
        },
        environment: Vec3::ONE,
        textures: Vec::new(),
    };
    let mut pt = PathTracer::new(&ctx, &scene, 32, 32, 8).unwrap();
    for _ in 0..16 {
        pt.render_samples(&ctx, 16).unwrap();
    }
    let m = mean_rgb(&pt.read_accum(&ctx).unwrap());
    for got in m {
        assert!(
            (got - f64::from(albedo)).abs() < 0.01,
            "furnace {got} vs {albedo}"
        );
    }
}
