//! Shared GPU setup and measurements for the fluid tests.

use glam::Vec3;
use solis_fluid::{FluidSim, FluidStats, GpuParticle};

/// Device with TIMESTAMP_QUERY when supported; `None` (test skipped) without a GPU.
pub fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }));
    let Some(adapter) = adapter else {
        eprintln!("no GPU adapter: skipping fluid test");
        return None;
    };
    let features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("fluid_test"),
            required_features: features,
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .ok()?;
    device.on_uncaptured_error(Box::new(|e| panic!("wgpu error: {e}")));
    Some((device, queue))
}

pub fn run(sim: &mut FluidSim, d: &wgpu::Device, q: &wgpu::Queue, seconds: f32) -> Vec<FluidStats> {
    let frames = (seconds * 60.0).round() as u32;
    (0..frames)
        .map(|_| sim.step(d, q, 1.0 / 60.0).expect("step"))
        .collect()
}

pub fn kinetic(parts: &[GpuParticle]) -> f64 {
    parts
        .iter()
        .map(|p| 0.5 * p.velocity().length_squared() as f64)
        .sum()
}

pub fn points(pos: &[[f32; 4]]) -> Vec<Vec3> {
    pos.iter().map(|p| Vec3::new(p[0], p[1], p[2])).collect()
}

pub fn all_finite(pos: &[[f32; 4]]) -> bool {
    pos.iter().all(|p| p.iter().all(|v| v.is_finite()))
}

pub fn percentile(mut v: Vec<f32>, q: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    let i = ((v.len() - 1) as f32 * q).round() as usize;
    v[i.min(v.len() - 1)]
}

/// Horizontal distance from the vertical axis through `c`.
pub fn radial(p: Vec3, c: Vec3) -> f32 {
    ((p.x - c.x).powi(2) + (p.z - c.z).powi(2)).sqrt()
}
