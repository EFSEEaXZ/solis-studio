//! GPU tests: HDRI importance sampling against CPU quadrature, and the
//! A-Trous denoiser. Skipped (with a message) when no adapter exists.

use std::f32::consts::PI;

use solis_core::cornell::cornell_box;
use solis_core::envmap::{image_to_dir, EnvMap};
use solis_core::glam::Vec3;
use solis_core::primitives::uv_sphere;
use solis_core::scene::{Camera, Material, Scene};
use solis_gpu::{read_vec4, Denoiser, GpuContext, PathTracer};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// Smooth sky-like map: bright zenith, warm broad blob, dim ground.
fn sky(w: u32, h: u32) -> EnvMap {
    let mut env = EnvMap::constant(w, h, [0.0; 3]);
    let blob = Vec3::new(0.6, 0.5, 0.6).normalize();
    for y in 0..h {
        for x in 0..w {
            let d = image_to_dir(x as f32 + 0.5, y as f32 + 0.5, 0.0, w, h);
            let up = d.y.max(0.0);
            let b = d.dot(blob).max(0.0).powi(8) * 6.0;
            env.pixels[(y * w + x) as usize] = [
                0.15 + up * up * 2.0 + b,
                0.15 + up * 1.5 + 0.7 * b,
                0.2 + up * 1.2 + 0.4 * b,
            ];
        }
    }
    env
}

fn sphere_scene(albedo: f32) -> Scene {
    Scene {
        meshes: vec![uv_sphere("s", Vec3::ZERO, 1.0, 256, 128, 0)],
        materials: vec![Material::diffuse("white", Vec3::splat(albedo))],
        camera: Camera {
            position: Vec3::new(0.0, 0.0, 4.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            vfov_deg: 30.0,
        },
        environment: Vec3::ZERO,
        textures: vec![],
    }
}

fn centre(accum: &[[f32; 4]], w: usize) -> [f32; 3] {
    let a = accum[(w / 2) * w + w / 2];
    [a[0] / a[3], a[1] / a[3], a[2] / a[3]]
}

#[test]
fn white_furnace_with_uniform_hdri() {
    let Some(ctx) = gpu() else { return };
    let mut pt = PathTracer::new(&ctx, &sphere_scene(0.8), 33, 33, 8).unwrap();
    pt.set_environment(&ctx, Some(&EnvMap::constant(64, 32, [1.0; 3])))
        .unwrap();
    pt.render_samples(&ctx, 512).unwrap();
    let acc = pt.read_accum(&ctx).unwrap();
    let c = centre(&acc, 33);
    assert!(c.iter().all(|v| (v - 0.8).abs() < 0.01), "sphere {c:?}");
    let corner = acc[0][0] / acc[0][3];
    assert!((corner - 1.0).abs() < 1e-4, "background {corner}");
}

#[test]
fn hdri_importance_sampling_matches_cpu_irradiance() {
    let Some(ctx) = gpu() else { return };
    let env = sky(128, 64);
    let rot = 50.0f32;
    let mut pt = PathTracer::new(&ctx, &sphere_scene(0.8), 33, 33, 0).unwrap();
    pt.set_environment(&ctx, Some(&env)).unwrap();
    pt.set_env_rotation(rot);
    pt.set_env_strength(1.5);
    for _ in 0..16 {
        pt.render_samples(&ctx, 256).unwrap();
    }
    let gpu_c = centre(&pt.read_accum(&ctx).unwrap(), 33);
    // Centre pixel normal is +Z: L = albedo / pi * E(+Z), E by midpoint quadrature.
    let (n, r) = (Vec3::Z, rot.to_radians());
    let (gw, gh) = (1024u32, 512u32);
    let mut e = [0.0f64; 3];
    for y in 0..gh {
        let theta = (y as f32 + 0.5) / gh as f32 * PI;
        let dw = f64::from(theta.sin() * (PI / gh as f32) * (2.0 * PI / gw as f32));
        for x in 0..gw {
            let fx = (x as f32 + 0.5) / gw as f32 * env.width as f32;
            let fy = (y as f32 + 0.5) / gh as f32 * env.height as f32;
            let d = image_to_dir(fx, fy, r, env.width, env.height);
            let cos = d.dot(n);
            if cos > 0.0 {
                let l = env.eval(d, r);
                for (acc, c) in e.iter_mut().zip(l) {
                    *acc += f64::from(c * cos) * dw;
                }
            }
        }
    }
    for (g, e) in gpu_c.iter().zip(e) {
        let cpu = 0.8 * 1.5 * e / f64::from(PI);
        assert!(
            (f64::from(*g) / cpu - 1.0).abs() < 0.02,
            "gpu {gpu_c:?} cpu {cpu}"
        );
    }
}

fn mse(a: &[[f32; 4]], b: &[[f32; 4]]) -> f64 {
    let px = |p: &[f32; 4], c: usize| f64::from((p[c] / p[3].max(1.0)).min(1.0));
    let mut s = 0.0;
    for (p, q) in a.iter().zip(b) {
        for c in 0..3 {
            s += (px(p, c) - px(q, c)).powi(2);
        }
    }
    s / (a.len() * 3) as f64
}

#[test]
fn atrous_denoiser_reduces_error() {
    let Some(ctx) = gpu() else { return };
    let mut pt = PathTracer::new(&ctx, &cornell_box(), 96, 96, 8).unwrap();
    for _ in 0..8 {
        pt.render_samples(&ctx, 128).unwrap();
    }
    let reference = pt.read_accum(&ctx).unwrap();
    pt.set_seed(7);
    pt.render_samples(&ctx, 4).unwrap();
    let noisy = pt.read_accum(&ctx).unwrap();
    let dn = Denoiser::new(&ctx, &pt, 5).unwrap();
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    dn.encode(&mut enc);
    ctx.queue.submit([enc.finish()]);
    let out = read_vec4(&ctx, dn.output()).unwrap();
    assert!(out.iter().all(|p| p.iter().all(|v| v.is_finite())));
    let (e_noisy, e_dn) = (mse(&noisy, &reference), mse(&out, &reference));
    assert!(e_dn < 0.5 * e_noisy, "denoised {e_dn} vs noisy {e_noisy}");
}
