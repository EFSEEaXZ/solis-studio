//! Scene-level behaviour of the GPU MLS-MPM solver.

use crate::common::*;
use glam::Vec3;
use solis_fluid::*;

fn boxed(min: Vec3, max: Vec3, material: Material) -> Block {
    Block {
        shape: Shape::Box { min, max },
        material,
        velocity: Vec3::ZERO,
    }
}

#[test]
fn grid_mass_matches_particle_mass_after_p2g() {
    let Some((d, q)) = gpu() else { return };
    let mut sim = FluidSim::new(&d, FluidConfig::cube(32, 1.0)).unwrap();
    sim.add_block(
        &q,
        boxed(Vec3::splat(0.1), Vec3::new(0.4, 0.6, 0.9), Material::Water),
    );
    sim.step(&d, &q, 1.0 / 60.0).unwrap();
    let grid = sim.readback_grid(&d, &q).unwrap();
    let total: i64 = grid.iter().map(|c| c[3] as i64).sum();
    let mass = total as f64 / MASS_SCALE as f64;
    let n = sim.alive() as f64;
    // 27 contributions per particle, each rounded by at most half a unit.
    let eps = n * 27.0 * 0.5 / MASS_SCALE as f64;
    println!(
        "particles {n}, grid mass {mass:.6}, |err| {:.3e} <= {eps:.3e}",
        (mass - n).abs()
    );
    assert!(n > 10_000.0);
    assert!((mass - n).abs() <= eps);
}

#[test]
fn water_dam_break_settles() {
    let Some((d, q)) = gpu() else { return };
    let cfg = FluidConfig::cube(32, 1.0);
    let (lo, hi) = cfg.interior();
    let mut sim = FluidSim::new(&d, cfg).unwrap();
    let top = Vec3::new(0.45, 0.6, hi.z);
    sim.add_block(&q, boxed(lo, top, Material::Water));
    let n = sim.alive() as f64;
    let s = cfg.dx as f64 * 0.5;
    let volume = n * s * s * s;
    let mut ke = Vec::new();
    for _ in 0..10 {
        run(&mut sim, &d, &q, 0.25);
        ke.push(kinetic(&sim.readback_particles(&d, &q).unwrap()));
    }
    let pos = sim.readback_positions(&d, &q).unwrap();
    assert!(all_finite(&pos), "NaN in positions");
    let pts = points(&pos);
    let (dlo, dhi) = (cfg.origin, cfg.domain_max());
    assert!(pts.iter().all(|p| p.cmpge(dlo).all() && p.cmple(dhi).all()));
    // Measured footprint and floor: wall nodes stop particles ~2 cells from each face.
    let ext = |f: fn(&Vec3) -> f32| {
        let v: Vec<f32> = pts.iter().map(f).collect();
        (percentile(v.clone(), 0.001), percentile(v, 0.999))
    };
    let ((x0, x1), (y0, _), (z0, z1)) = (ext(|p| p.x), ext(|p| p.y), ext(|p| p.z));
    let area = ((x1 - x0) * (z1 - z0)) as f64;
    let expected = volume / area;
    let ys: Vec<f32> = pts.iter().map(|p| p.y - y0).collect();
    let mean = ys.iter().map(|&y| y as f64).sum::<f64>() / ys.len() as f64;
    let level = 2.0 * mean;
    let p98 = percentile(ys, 0.98) as f64;
    println!("KE per 0.25 s: {ke:?}");
    println!("expected level {expected:.4}, mean-based level {level:.4}, p98 height {p98:.4}");
    let peak = ke.iter().cloned().fold(0.0, f64::max);
    assert!(
        *ke.last().unwrap() < 0.2 * peak,
        "kinetic energy did not decay"
    );
    assert!((level - expected).abs() < 0.15 * expected, "rest level off");
    // The tank still sloshes at 2 s (|v|rms ~0.2 m/s), so the wave crest is looser.
    assert!((p98 - expected).abs() < 0.6 * expected, "max height off");
}

/// Column of `material` collapsed for `seconds`; returns (peak height, p95 radius).
fn collapse(material: Material, seconds: f32) -> Option<(f32, f32, u32)> {
    let (d, q) = gpu()?;
    let mut cfg = FluidConfig::cube(48, 1.0);
    cfg.capacity = 60_000;
    let (lo, _) = cfg.interior();
    let mut sim = FluidSim::new(&d, cfg).unwrap();
    let c = Vec3::new(0.5, lo.y, 0.5);
    sim.add_block(
        &q,
        Block {
            shape: Shape::Box {
                min: Vec3::new(0.38, lo.y, 0.38),
                max: Vec3::new(0.62, 0.55, 0.62),
            },
            material,
            velocity: Vec3::ZERO,
        },
    );
    run(&mut sim, &d, &q, seconds);
    let pos = sim.readback_positions(&d, &q).unwrap();
    assert!(all_finite(&pos));
    let pts = points(&pos);
    let h = percentile(pts.iter().map(|p| p.y - c.y).collect(), 0.995);
    let r = percentile(pts.iter().map(|p| radial(*p, c)).collect(), 0.95);
    Some((h, r, sim.alive()))
}

#[test]
fn sand_forms_heap_at_repose_angle() {
    let Some((sand, n)) = pour(Material::Sand) else {
        return;
    };
    let Some((water, _)) = pour(Material::Water) else {
        return;
    };
    println!("poured {n} particles: sand slope {sand:.1} deg, water slope {water:.1} deg");
    assert!((20.0..=40.0).contains(&sand), "repose angle {sand}");
    assert!(water < 0.5 * sand, "sand flowed flat like water");
}

/// Pours `material` from a low nozzle for 2 s, settles 1 s; returns the heap's surface
/// slope (deg) from a line fit of the radial height profile between 15% and 85% of the
/// peak height.
fn pour(material: Material) -> Option<(f32, u32)> {
    let (d, q) = gpu()?;
    let mut cfg = FluidConfig::cube(48, 1.0);
    cfg.wall_sticky = true;
    cfg.capacity = 30_000;
    let (lo, _) = cfg.interior();
    let mut sim = FluidSim::new(&d, cfg).unwrap();
    sim.add_emitter(Emitter {
        origin: Vec3::new(0.5, 0.3, 0.5),
        velocity: Vec3::new(0.0, -0.5, 0.0),
        radius: 0.03,
        rate: 15_000.0,
        material,
    });
    run(&mut sim, &d, &q, 2.0);
    sim.clear_emitters();
    run(&mut sim, &d, &q, 1.0);
    let pos = sim.readback_positions(&d, &q).unwrap();
    assert!(all_finite(&pos));
    let c = Vec3::new(0.5, lo.y, 0.5);
    let bin = 0.0125;
    let mut prof = [0.0f32; 40];
    for p in points(&pos) {
        if let Some(h) = prof.get_mut((radial(p, c) / bin) as usize) {
            *h = h.max(p.y - c.y);
        }
    }
    let peak = prof.iter().cloned().fold(0.0, f32::max);
    let pts: Vec<(f32, f32)> = prof
        .iter()
        .enumerate()
        .filter(|(_, &h)| h > 0.15 * peak && h < 0.85 * peak)
        .map(|(i, &h)| ((i as f32 + 0.5) * bin, h))
        .collect();
    let slope = if pts.len() < 2 {
        0.0
    } else {
        let n = pts.len() as f32;
        let (mx, my) = pts
            .iter()
            .fold((0.0, 0.0), |a, p| (a.0 + p.0 / n, a.1 + p.1 / n));
        let sxy: f32 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
        let sxx: f32 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
        -sxy / sxx
    };
    Some((slope.atan().to_degrees(), sim.alive()))
}

#[test]
fn viscous_fluid_spreads_slower_than_water() {
    let Some((_, rw, _)) = collapse(Material::Water, 0.5) else {
        return;
    };
    let Some((_, rv, _)) = collapse(Material::Viscous, 0.5) else {
        return;
    };
    println!("spread radius after 0.5 s: water {rw:.3}, viscous {rv:.3}");
    assert!(rv < 0.9 * rw);
}

fn scene(d: &wgpu::Device, q: &wgpu::Queue) -> FluidSim {
    let mut cfg = FluidConfig::cube(32, 1.0);
    cfg.capacity = 30_000;
    let mut sim = FluidSim::new(d, cfg).unwrap();
    sim.add_block(
        q,
        boxed(Vec3::splat(0.1), Vec3::new(0.4, 0.5, 0.5), Material::Water),
    );
    sim.add_block(
        q,
        boxed(
            Vec3::new(0.6, 0.1, 0.6),
            Vec3::new(0.8, 0.3, 0.8),
            Material::Sand,
        ),
    );
    sim.add_emitter(Emitter {
        origin: Vec3::new(0.5, 0.8, 0.5),
        velocity: Vec3::new(0.5, -1.0, 0.0),
        radius: 0.05,
        rate: 20_000.0,
        material: Material::Viscous,
    });
    sim.set_colliders(
        q,
        &[
            Collider {
                shape: ColliderShape::Sphere {
                    center: Vec3::new(0.5, 0.35, 0.5),
                    radius: 0.1,
                },
                friction: 0.3,
                sticky: false,
            },
            Collider {
                shape: ColliderShape::Box {
                    center: Vec3::new(0.25, 0.15, 0.75),
                    half_extents: Vec3::splat(0.06),
                },
                friction: 0.0,
                sticky: true,
            },
            Collider {
                shape: ColliderShape::Plane {
                    normal: Vec3::new(0.2, 1.0, 0.0),
                    offset: 0.12,
                },
                friction: 0.5,
                sticky: false,
            },
        ],
    )
    .unwrap();
    sim
}

#[test]
fn gpu_runs_are_bitwise_deterministic() {
    let Some((d, q)) = gpu() else { return };
    let mut a = scene(&d, &q);
    let mut b = scene(&d, &q);
    run(&mut a, &d, &q, 0.5);
    run(&mut b, &d, &q, 0.5);
    let pa = a.readback_positions(&d, &q).unwrap();
    let pb = b.readback_positions(&d, &q).unwrap();
    assert_eq!(a.alive(), b.alive());
    assert!(all_finite(&pa));
    let same = pa
        .iter()
        .zip(&pb)
        .all(|(x, y)| x.iter().zip(y).all(|(u, v)| u.to_bits() == v.to_bits()));
    assert!(same, "positions differ between identical runs");
    // reset replays the same history
    a.reset(&q);
    run(&mut a, &d, &q, 0.5);
    let pr = a.readback_positions(&d, &q).unwrap();
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(&pr),
        bytemuck::cast_slice::<_, u8>(&pb)
    );
}

#[test]
fn emitter_fills_up_to_capacity() {
    let Some((d, q)) = gpu() else { return };
    let mut sim = scene(&d, &q);
    let start = sim.alive();
    let st = sim.step(&d, &q, 1.0 / 60.0).unwrap();
    assert!(st.alive > start && st.substeps >= 1);
    run(&mut sim, &d, &q, 2.0);
    assert_eq!(sim.alive(), sim.config().capacity);
    let st = sim.last_stats();
    println!("stats {st:?}, timestamps {}", sim.has_timestamps());
    assert!(st.dt <= sim.config().max_dt + 1e-9);
}
