//! `solis sequence shot.json -o DIR`: renders an animated shot to numbered PNGs with one GPU
//! context. The shot file gives the scene, resolution, samples, frame count and fps, camera
//! keys joined by a Catmull-Rom path (cubic Bezier segments) with optional ease in / out,
//! and time-scale keys for physics. The simulation advances `scale / fps` seconds per frame
//! in steps no longer than 1/120 s, so a scale of 0.25 at 60 fps renders true 240 Hz
//! physics steps (4x slow motion), not interpolated frames.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use solis_core::glam::Vec3;
use solis_core::graph::SceneGraph;
use solis_core::scene::Camera;
use solis_core::tonemap::{resolve_rgba8, ToneMap};
use solis_gpu::{read_vec4, Denoiser, GpuContext, PathTracer};

use crate::cli::RenderOpts;
use crate::headless::save_rgba;
use crate::physics_sim::{PhysicsSim, TIMESTEP};
use crate::scenes::{apply_env, load_scene_for};

#[derive(Debug, Clone, Deserialize)]
struct CamKey {
    frame: f32,
    position: [f32; 3],
    target: [f32; 3],
    fov: Option<f32>,
}

fn fps60() -> f32 {
    60.0
}

fn one() -> f32 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
struct Shot {
    scene: String,
    width: u32,
    height: u32,
    samples: u32,
    frames: u32,
    #[serde(default = "fps60")]
    fps: f32,
    /// Simulated seconds before frame 0.
    #[serde(default)]
    pre_roll: f32,
    /// `[frame, scale]` keys, linearly interpolated; empty = static scene.
    #[serde(default)]
    time_scale: Vec<[f32; 2]>,
    #[serde(default)]
    camera: Vec<CamKey>,
    /// Smoothstep over the whole camera path.
    #[serde(default)]
    ease: bool,
    hdri: Option<PathBuf>,
    #[serde(default = "one")]
    env_strength: f32,
    #[serde(default)]
    env_rotation_deg: f32,
    tonemap: Option<String>,
    #[serde(default)]
    exposure: f32,
    max_bounces: Option<u32>,
    /// Frames before this are simulated but not rendered (resume an interrupted shot).
    #[serde(default)]
    start_frame: u32,
    #[serde(default)]
    denoise: bool,
}

fn lerp_keys(keys: &[[f32; 2]], f: f32) -> f32 {
    let Some(first) = keys.first() else {
        return 1.0;
    };
    if f <= first[0] {
        return first[1];
    }
    for w in keys.windows(2) {
        let ([f0, v0], [f1, v1]) = (w[0], w[1]);
        if f <= f1 {
            let u = if f1 > f0 { (f - f0) / (f1 - f0) } else { 1.0 };
            return v0 + (v1 - v0) * u;
        }
    }
    keys.last().map_or(1.0, |k| k[1])
}

/// Uniform Catmull-Rom as a cubic Bezier: controls p1 + (p2 - p0) / 6, p2 - (p3 - p1) / 6.
fn bezier(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: f32) -> Vec3 {
    let c1 = p1 + (p2 - p0) / 6.0;
    let c2 = p2 - (p3 - p1) / 6.0;
    let v = 1.0 - u;
    p1 * (v * v * v) + c1 * (3.0 * v * v * u) + c2 * (3.0 * v * u * u) + p2 * (u * u * u)
}

fn camera_at(keys: &[CamKey], ease: bool, frame: f32, fallback: Camera) -> Camera {
    let (Some(first), Some(last)) = (keys.first(), keys.last()) else {
        return fallback;
    };
    let mut f = frame.clamp(first.frame, last.frame);
    if ease && last.frame > first.frame {
        let t = (f - first.frame) / (last.frame - first.frame);
        f = first.frame + t * t * (3.0 - 2.0 * t) * (last.frame - first.frame);
    }
    let i = keys
        .windows(2)
        .position(|w| f <= w[1].frame)
        .unwrap_or(keys.len().saturating_sub(2));
    let at = |j: isize| &keys[j.clamp(0, keys.len() as isize - 1) as usize];
    let (k0, k1, k2, k3) = (
        at(i as isize - 1),
        at(i as isize),
        at(i as isize + 1),
        at(i as isize + 2),
    );
    let span = k2.frame - k1.frame;
    let u = if span > 0.0 {
        ((f - k1.frame) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let pos = |k: &CamKey| Vec3::from(k.position);
    let tgt = |k: &CamKey| Vec3::from(k.target);
    let fov = |k: &CamKey| Vec3::splat(k.fov.unwrap_or(fallback.vfov_deg));
    Camera {
        position: bezier(pos(k0), pos(k1), pos(k2), pos(k3), u),
        target: bezier(tgt(k0), tgt(k1), tgt(k2), tgt(k3), u),
        up: Vec3::Y,
        vfov_deg: bezier(fov(k0), fov(k1), fov(k2), fov(k3), u)
            .x
            .clamp(1.0, 170.0),
    }
}

/// Advances the simulation by `seconds` in equal steps of at most `TIMESTEP`.
fn advance(sim: &mut PhysicsSim, g: &mut SceneGraph, seconds: f32) {
    if seconds <= 0.0 {
        return;
    }
    let n = (seconds / TIMESTEP - 1e-4).ceil().max(1.0) as u32;
    sim.step_dt = seconds / n as f32;
    sim.step(g, n);
}

pub fn run(shot_path: &Path, out_dir: &Path) -> Result<()> {
    let text = std::fs::read_to_string(shot_path)
        .with_context(|| format!("cannot read {}", shot_path.display()))?;
    let shot: Shot = serde_json::from_str(&text).context("bad shot file")?;
    if shot.frames == 0 || shot.fps <= 0.0 || shot.width == 0 || shot.height == 0 {
        bail!("shot needs frames, fps, width and height > 0");
    }
    let mut opts = RenderOpts {
        scene: shot.scene.clone(),
        width: shot.width,
        height: shot.height,
        hdri: shot.hdri.clone(),
        env_strength: shot.env_strength,
        env_rotation_deg: shot.env_rotation_deg,
        exposure: shot.exposure,
        ..RenderOpts::default()
    };
    if let Some(b) = shot.max_bounces {
        opts.max_bounces = b.clamp(1, 64);
    }
    if let Some(t) = &shot.tonemap {
        opts.tonemap = ToneMap::parse(t).with_context(|| format!("unknown tonemap '{t}'"))?;
    }
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("cannot create {}", out_dir.display()))?;
    let ctx = GpuContext::headless()?;
    let scene = load_scene_for(&opts)?;
    let home = scene.camera;
    let mut g = SceneGraph::from_scene(scene);
    crate::demo_cloth::apply_demo(&opts.scene, &mut g);
    let dynamic = !shot.time_scale.is_empty();
    let mut sim = PhysicsSim::default();
    if dynamic {
        sim.fluid.gpu = Some(crate::physics_fluid::GpuHandle::new(&ctx));
        sim.fluid.force_final = true;
        advance(&mut sim, &mut g, shot.pre_roll);
    }
    let t0 = Instant::now();
    let mut tracer: Option<PathTracer> = None;
    for f in 0..shot.frames {
        if dynamic && f > 0 {
            let scale = lerp_keys(&shot.time_scale, f as f32).max(0.0);
            advance(&mut sim, &mut g, scale / shot.fps);
        }
        if f < shot.start_frame {
            continue;
        }
        let cam = camera_at(&shot.camera, shot.ease, f as f32, home);
        g.camera = cam;
        if dynamic || tracer.is_none() {
            let mut t =
                PathTracer::new(&ctx, &g.bake(), opts.width, opts.height, opts.max_bounces)?;
            apply_env(&ctx, &mut t, &opts)?;
            tracer = Some(t);
        }
        let Some(t) = tracer.as_mut() else {
            continue;
        };
        t.set_camera(&cam);
        t.set_seed(f);
        while t.samples() < shot.samples {
            let n = (shot.samples - t.samples()).min(8);
            t.render_samples(&ctx, n)?;
        }
        let rgba = if shot.denoise {
            let dn = Denoiser::new(&ctx, t, 5)?;
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            dn.encode(&mut enc);
            ctx.queue.submit([enc.finish()]);
            resolve_rgba8(&read_vec4(&ctx, dn.output())?, opts.exposure, opts.tonemap)
        } else {
            resolve_rgba8(&t.read_accum(&ctx)?, opts.exposure, opts.tonemap)
        };
        save_rgba(
            &out_dir.join(format!("frame_{f:04}.png")),
            &rgba,
            opts.width,
            opts.height,
        )?;
        eprintln!(
            "frame {f}/{} sim {:.4} s, {:.1} s elapsed",
            shot.frames,
            sim.sim_time(),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(frame: f32, x: f32) -> CamKey {
        CamKey {
            frame,
            position: [x, 1.0, 2.0],
            target: [0.0; 3],
            fov: Some(30.0),
        }
    }

    #[test]
    fn camera_path_passes_through_keys_and_is_monotone_here() {
        let keys = [key(0.0, 0.0), key(10.0, 1.0), key(20.0, 2.0)];
        let home = Camera {
            position: Vec3::ZERO,
            target: Vec3::Z,
            up: Vec3::Y,
            vfov_deg: 40.0,
        };
        for (f, x) in [(0.0, 0.0), (10.0, 1.0), (20.0, 2.0)] {
            assert!((camera_at(&keys, false, f, home).position.x - x).abs() < 1e-5);
        }
        let mut prev = -1.0;
        for f in 0..=20 {
            let x = camera_at(&keys, true, f as f32, home).position.x;
            assert!(x >= prev - 1e-6);
            prev = x;
        }
        assert_eq!(camera_at(&[], false, 3.0, home).vfov_deg, 40.0);
    }

    #[test]
    fn time_scale_keys_interpolate() {
        let k = [[0.0, 1.0], [10.0, 0.25]];
        assert_eq!(lerp_keys(&k, -1.0), 1.0);
        assert!((lerp_keys(&k, 5.0) - 0.625).abs() < 1e-6);
        assert_eq!(lerp_keys(&k, 50.0), 0.25);
        assert_eq!(lerp_keys(&[], 3.0), 1.0);
    }
}
