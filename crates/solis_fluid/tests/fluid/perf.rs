//! Throughput of the GPU solver (run with `--ignored --nocapture`).

use crate::common::*;
use glam::Vec3;
use solis_fluid::*;

fn measure(d: &wgpu::Device, q: &wgpu::Queue, res: u32, count: u32) {
    let mut cfg = FluidConfig::cube(res, 1.0);
    cfg.capacity = count;
    let (lo, hi) = cfg.interior();
    let mut sim = FluidSim::new(d, cfg).unwrap();
    // Lattice is 8 particles per cell; size the block a bit larger, capacity truncates.
    let per_m3 = 8.0 / (cfg.dx * cfg.dx * cfg.dx);
    let base = (hi.x - lo.x) * 0.5 * (hi.z - lo.z);
    let height = (count as f32 / per_m3 / base * 1.1).min(hi.y - lo.y);
    sim.add_block(
        q,
        Block {
            shape: Shape::Box {
                min: lo,
                max: Vec3::new(lo.x + (hi.x - lo.x) * 0.5, lo.y + height, hi.z),
            },
            material: Material::Water,
            velocity: Vec3::ZERO,
        },
    );
    run(&mut sim, d, q, 0.25);
    let stats = run(&mut sim, d, q, 0.5);
    let subs: u32 = stats.iter().map(|s| s.substeps).sum();
    let gpu: f64 = stats.iter().map(|s| s.gpu_ms.unwrap_or(s.wall_ms)).sum();
    let wall: f64 = stats.iter().map(|s| s.wall_ms).sum();
    let frames = stats.len() as f64;
    println!(
        "{res}^3, {} particles: {:.3} ms/substep (gpu ts: {}), {:.1} substeps per 1/60 s frame, \
         {:.2} ms GPU / {:.2} ms wall per frame",
        sim.alive(),
        gpu / subs as f64,
        sim.has_timestamps(),
        subs as f64 / frames,
        gpu / frames,
        wall / frames
    );
}

#[test]
#[ignore]
fn perf_water() {
    let Some((d, q)) = gpu() else { return };
    for (res, n) in [(128, 50_000), (128, 100_000), (128, 200_000), (96, 100_000)] {
        measure(&d, &q, res, n);
    }
}
