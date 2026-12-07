//! CPU reference of the MLS-MPM water step, cross-checked against the GPU solver.

use crate::common::*;
use glam::{IVec3, Mat3, Vec3};
use solis_fluid::*;

const BOUND: i32 = BOUND_CELLS as i32;

fn v3(a: [f32; 4]) -> Vec3 {
    Vec3::new(a[0], a[1], a[2])
}

fn tau(p: &GpuParticle) -> Mat3 {
    let (d, o) = (p.tau_d, p.tau_o);
    Mat3::from_cols(
        Vec3::new(d[0], o[0], o[1]),
        Vec3::new(o[0], d[1], o[2]),
        Vec3::new(o[1], o[2], d[2]),
    )
}

fn fixed(x: f32, s: f32) -> i64 {
    (x * s).round_ties_even() as i64
}

struct Stencil {
    base: IVec3,
    fx: Vec3,
    w: [Vec3; 3],
}

fn stencil(p: &GpuParams, x: Vec3) -> Stencil {
    let xp = (x - v3(p.origin_dx)) / p.origin_dx[3];
    let base = (xp - 0.5).floor().as_ivec3();
    let fx = xp - base.as_vec3();
    let w = [
        0.5 * (1.5 - fx) * (1.5 - fx),
        0.75 - (fx - 1.0) * (fx - 1.0),
        0.5 * (fx - 0.5) * (fx - 0.5),
    ];
    Stencil { base, fx, w }
}

fn offsets() -> impl Iterator<Item = IVec3> {
    (0..27).map(|i| IVec3::new(i / 9, (i / 3) % 3, i % 3))
}

/// One water substep, mirroring `mpm.wgsl` / `g2p.wgsl` (walls slip, no colliders).
fn substep(p: &GpuParams, pos: &mut [[f32; 4]], parts: &mut [GpuParticle]) {
    let dims = IVec3::new(p.dims[0] as i32, p.dims[1] as i32, p.dims[2] as i32);
    let idx = |c: IVec3| (c.x + dims.x * (c.y + dims.y * c.z)) as usize;
    let cells = (dims.x * dims.y * dims.z) as usize;
    let (dx, dt) = (p.origin_dx[3], p.gravity_dt[3]);
    let mut grid = vec![[0i64; 4]; cells];
    for (x, q) in pos.iter().zip(parts.iter()) {
        let s = stencil(p, v3(*x));
        let c = Mat3::from_cols(v3(q.c[0]), v3(q.c[1]), v3(q.c[2]));
        let affine = c - tau(q) * (dt * 4.0 / (dx * dx));
        for off in offsets() {
            let w = s.w[off.x as usize].x * s.w[off.y as usize].y * s.w[off.z as usize].z;
            let dpos = (off.as_vec3() - s.fx) * dx;
            let mom = (q.velocity() + affine * dpos) * w;
            let g = &mut grid[idx(s.base + off)];
            g[0] += fixed(mom.x, p.scale[1]);
            g[1] += fixed(mom.y, p.scale[1]);
            g[2] += fixed(mom.z, p.scale[1]);
            g[3] += fixed(w, p.scale[0]);
        }
    }
    let mut gv = vec![Vec3::ZERO; cells];
    for (i, g) in grid.iter().enumerate() {
        let m = g[3] as i32 as f32 * p.scale[2];
        if m <= 0.0 {
            continue;
        }
        let mom = Vec3::new(g[0] as i32 as f32, g[1] as i32 as f32, g[2] as i32 as f32);
        let mut v = mom * p.scale[3] / m + v3(p.gravity_dt) * dt;
        let i = i as i32;
        let c = IVec3::new(i % dims.x, (i / dims.x) % dims.y, i / (dims.x * dims.y));
        for axis in 0..3 {
            if (c[axis] < BOUND && v[axis] < 0.0)
                || (c[axis] >= dims[axis] - BOUND && v[axis] > 0.0)
            {
                v[axis] = 0.0;
            }
        }
        gv[i as usize] = v;
    }
    for (x, q) in pos.iter_mut().zip(parts.iter_mut()) {
        let s = stencil(p, v3(*x));
        let mut v = Vec3::ZERO;
        let mut b = Mat3::ZERO;
        for off in offsets() {
            let w = s.w[off.x as usize].x * s.w[off.y as usize].y * s.w[off.z as usize].z;
            let dpos = (off.as_vec3() - s.fx) * dx;
            let g = gv[idx(s.base + off)];
            v += g * w;
            b += Mat3::from_cols(g * dpos.x, g * dpos.y, g * dpos.z) * w;
        }
        let c = b * (4.0 / (dx * dx));
        if v.length() > p.bounds[2] {
            v *= p.bounds[2] / v.length();
        }
        let o = v3(p.origin_dx);
        let dimf = dims.as_vec3();
        let nx = (v3(*x) + v * dt).clamp(o + dx, o + (dimf - 2.0) * dx);
        let tr = c.x_axis.x + c.y_axis.y + c.z_axis.z;
        let j = (q.v[3] * (1.0 + dt * tr)).clamp(0.5, 1.5);
        let sym = c + c.transpose();
        let trs = sym.x_axis.x + sym.y_axis.y + sym.z_axis.z;
        let dev = sym - Mat3::IDENTITY * (trs / 3.0);
        let t = dev * p.water[1] + Mat3::IDENTITY * (p.water[0] * (j - 1.0) * j);
        q.v = [v.x, v.y, v.z, j];
        let mat = q.c[0][3];
        q.c = [
            [c.x_axis.x, c.x_axis.y, c.x_axis.z, mat],
            [c.y_axis.x, c.y_axis.y, c.y_axis.z, 0.0],
            [c.z_axis.x, c.z_axis.y, c.z_axis.z, 0.0],
        ];
        q.tau_d = [t.x_axis.x, t.y_axis.y, t.z_axis.z, 0.0];
        q.tau_o = [t.y_axis.x, t.z_axis.x, t.z_axis.y, 0.0];
        *x = [nx.x, nx.y, nx.z, x[3]];
    }
}

#[test]
fn gpu_matches_cpu_reference_water() {
    let Some((d, q)) = gpu() else { return };
    let mut cfg = FluidConfig::cube(32, 1.0);
    cfg.capacity = 2_000;
    let mut sim = FluidSim::new(&d, cfg).unwrap();
    sim.add_block(
        &q,
        Block {
            shape: Shape::Sphere {
                center: Vec3::new(0.4, 0.3, 0.5),
                radius: 0.2,
            },
            material: Material::Water,
            velocity: Vec3::new(1.0, -0.5, 0.3),
        },
    );
    assert_eq!(sim.alive(), 2_000);
    let mut pos = sim.readback_positions(&d, &q).unwrap();
    let mut parts = sim.readback_particles(&d, &q).unwrap();
    let mut max_err = 0.0f32;
    let mut total = 0;
    for _ in 0..4 {
        let st = sim.step(&d, &q, 1.0 / 240.0).unwrap();
        let params = sim.params(st.dt);
        for _ in 0..st.substeps {
            substep(&params, &mut pos, &mut parts);
        }
        total += st.substeps;
        let gpu = sim.readback_positions(&d, &q).unwrap();
        for (a, b) in gpu.iter().zip(&pos) {
            max_err = max_err.max((v3(*a) - v3(*b)).abs().max_element());
        }
    }
    println!("{total} substeps, max |gpu - cpu| = {max_err:.3e} m");
    assert!(max_err < 2e-5, "GPU and CPU diverge: {max_err}");
}
