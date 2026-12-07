//! XPBD cloth and soft body behaviour.

use glam::Vec3;
use solis_phys::icosphere;
use solis_phys::xpbd::{
    dihedral, grid_mesh, weld, Collider, DeformParams, Deformable, StaticMesh, Wind, XpbdWorld,
};

const DT: f32 = 1.0 / 120.0;

fn cloth(
    n: u32,
    size: f32,
    lift: Vec3,
    pin: impl Fn(Vec3) -> bool,
    p: &DeformParams,
) -> Deformable {
    let m = grid_mesh(n, n, size, size);
    let (x, tris, _) = weld(&m.positions, &m.indices);
    let x: Vec<Vec3> = x.into_iter().map(|q| q + lift).collect();
    let pinned: Vec<bool> = x.iter().map(|&q| pin(q - lift)).collect();
    Deformable::cloth(x, tris, &pinned, p)
}

fn run(w: &mut XpbdWorld, seconds: f32) {
    for _ in 0..(seconds / DT).round() as u32 {
        w.step(DT);
    }
}

#[test]
fn dihedral_gradient_matches_finite_differences() {
    let pts = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.1, 0.0),
        Vec3::new(0.4, 0.2, 0.9),
        Vec3::new(0.6, 0.5, -0.8),
    ];
    let Some((_, g)) = dihedral(pts[0], pts[1], pts[2], pts[3]) else {
        panic!("degenerate");
    };
    // g is ordered [c, d, a, b].
    let grad_of = [2usize, 3, 0, 1];
    let eps = 1e-3;
    for (gi, &pi) in grad_of.iter().enumerate() {
        for axis in 0..3 {
            let mut p = pts;
            p[pi][axis] += eps;
            let hi = dihedral(p[0], p[1], p[2], p[3]).map_or(0.0, |r| r.0);
            p[pi][axis] -= 2.0 * eps;
            let lo = dihedral(p[0], p[1], p[2], p[3]).map_or(0.0, |r| r.0);
            let fd = (hi - lo) / (2.0 * eps);
            assert!(
                (fd - g[gi][axis]).abs() < 2e-3,
                "vertex {pi} axis {axis}: fd {fd} vs {}",
                g[gi][axis]
            );
        }
    }
}

#[test]
fn hanging_cloth_is_bounded_and_rests() {
    let p = DeformParams {
        damping: 1.0,
        ..DeformParams::default()
    };
    // Pin the two corners of the z = -0.5 edge.
    let pin = |q: Vec3| q.z < -0.49 && q.x.abs() > 0.49;
    let mut w = XpbdWorld::default();
    w.substeps = 16;
    w.add(cloth(24, 1.0, Vec3::new(0.0, 2.0, 0.0), pin, &p));
    run(&mut w, 8.0);
    let b = &w.bodies[0];
    let stretch = b.max_stretch();
    assert!(stretch < 0.03, "max stretch {stretch}");
    assert!(b.max_speed() < 0.05, "still moving at {}", b.max_speed());
    assert!(b
        .x
        .iter()
        .all(|q| q.is_finite() && q.y > 0.5 && q.y <= 2.0 + 1e-4));
}

#[test]
fn cloth_drapes_over_sphere_without_penetration() {
    let p = DeformParams::default();
    let (c, r) = (Vec3::new(0.0, 0.5, 0.0), 0.35);
    let mut w = XpbdWorld::default();
    w.colliders.push((
        Collider::Sphere {
            centre: c,
            radius: r,
        },
        0.5,
    ));
    w.colliders.push((
        Collider::Plane {
            normal: Vec3::Y,
            offset: 0.0,
        },
        0.6,
    ));
    w.add(cloth(32, 1.4, Vec3::new(0.0, 1.2, 0.0), |_| false, &p));
    run(&mut w, 2.5);
    let b = &w.bodies[0];
    let min = b.x.iter().map(|q| q.distance(c)).fold(f32::MAX, f32::min);
    assert!(
        min >= r + p.thickness - 1e-3,
        "particle inside sphere: {min}"
    );
    assert!(b.x.iter().all(|q| q.y >= p.thickness - 1e-3));
    assert!(b.max_stretch() < 0.1, "stretch {}", b.max_stretch());
    let top = b.x.iter().map(|q| q.y).fold(f32::MIN, f32::max);
    assert!(top > 0.8 && top < 0.95, "cloth top at {top}");
}

#[test]
fn cloth_collides_with_static_mesh() {
    let p = DeformParams::default();
    let bx = solis_phys::box_mesh(Vec3::new(0.3, 0.25, 0.3));
    let pos: Vec<Vec3> = bx.positions.iter().map(|q| *q + Vec3::Y * 0.25).collect();
    let mut w = XpbdWorld::default();
    w.meshes.push(StaticMesh::new(pos, &bx.indices, 0.05, 0.5));
    w.colliders.push((
        Collider::Plane {
            normal: Vec3::Y,
            offset: 0.0,
        },
        0.6,
    ));
    w.add(cloth(24, 1.0, Vec3::new(0.0, 0.8, 0.0), |_| false, &p));
    run(&mut w, 2.0);
    let b = &w.bodies[0];
    let inside =
        b.x.iter()
            .filter(|q| q.x.abs() < 0.29 && q.z.abs() < 0.29 && q.y < 0.5)
            .count();
    assert_eq!(inside, 0, "particles inside the box");
    let top =
        b.x.iter()
            .filter(|q| q.x.abs() < 0.2 && q.z.abs() < 0.2)
            .map(|q| q.y)
            .fold(f32::MAX, f32::min);
    assert!(top > 0.5 && top < 0.56, "cloth on the box top at {top}");
}

#[test]
fn soft_ball_keeps_volume_on_floor() {
    let s = icosphere(0.2, 3);
    let (x, tris, _) = weld(&s.positions, &s.indices);
    let x: Vec<Vec3> = x.into_iter().map(|q| q + Vec3::Y * 0.6).collect();
    let p = DeformParams {
        mass: 0.5,
        stretch_compliance: 1e-5,
        bend_compliance: 2.0,
        pressure: 1.0,
        ..DeformParams::default()
    };
    let mut w = XpbdWorld::default();
    w.colliders.push((
        Collider::Plane {
            normal: Vec3::Y,
            offset: 0.0,
        },
        0.8,
    ));
    let ball = Deformable::soft(x, tris, &p);
    let rest = ball.current_volume();
    w.add(ball);
    run(&mut w, 2.0);
    let b = &w.bodies[0];
    let ratio = b.current_volume() / rest;
    assert!((ratio - 1.0).abs() < 0.05, "volume ratio {ratio}");
    let low = b.x.iter().map(|q| q.y).fold(f32::MAX, f32::min);
    assert!(
        low >= p.thickness - 1e-3 && low < 0.05,
        "ball bottom at {low}"
    );
}

#[test]
fn wind_pushes_flag_downwind() {
    let p = DeformParams::default();
    let m = grid_mesh(16, 12, 1.0, 0.7);
    let (x, tris, _) = weld(&m.positions, &m.indices);
    // Vertical flag in the XY plane, pinned along x = -0.5.
    let x: Vec<Vec3> = x.iter().map(|q| Vec3::new(q.x, 1.5 - q.z, 0.0)).collect();
    let pinned: Vec<bool> = x.iter().map(|q| q.x < -0.49).collect();
    let mut w = XpbdWorld::default();
    w.gravity = Vec3::ZERO;
    w.wind = Wind {
        direction: Vec3::new(0.3, 0.0, 1.0),
        strength: 6.0,
        turbulence: 0.2,
    };
    w.add(Deformable::cloth(x.clone(), tris, &pinned, &p));
    run(&mut w, 2.0);
    let b = &w.bodies[0];
    let mean_dz: f32 = b.x.iter().zip(&x).map(|(a, o)| a.z - o.z).sum::<f32>() / x.len() as f32;
    assert!(mean_dz > 0.1, "flag moved {mean_dz} along the wind");
    assert!(b.x.iter().all(|q| q.is_finite()));
}

#[test]
fn deterministic_bit_identical() {
    let make = || {
        let mut w = XpbdWorld::default();
        w.wind = Wind {
            strength: 3.0,
            ..Wind::default()
        };
        w.colliders.push((
            Collider::Sphere {
                centre: Vec3::Y * 0.4,
                radius: 0.3,
            },
            0.5,
        ));
        w.colliders.push((
            Collider::Plane {
                normal: Vec3::Y,
                offset: 0.0,
            },
            0.5,
        ));
        w.add(cloth(20, 1.0, Vec3::Y, |_| false, &DeformParams::default()));
        w
    };
    let (mut a, mut b) = (make(), make());
    run(&mut a, 1.0);
    run(&mut b, 1.0);
    let bits = |w: &XpbdWorld| -> Vec<u32> {
        w.bodies[0]
            .x
            .iter()
            .flat_map(|q| q.to_array().map(f32::to_bits))
            .collect()
    };
    assert_eq!(bits(&a), bits(&b));
}

#[test]
fn colliders_report_contacts() {
    let r = 0.01;
    let cap = Collider::Capsule {
        a: Vec3::ZERO,
        b: Vec3::X,
        radius: 0.1,
    };
    assert!(cap.contact(Vec3::new(0.5, 0.05, 0.0), r).is_some());
    assert!(cap.contact(Vec3::new(0.5, 0.2, 0.0), r).is_none());
    let bx = Collider::Box {
        centre: Vec3::ZERO,
        rot: glam::Quat::IDENTITY,
        half: Vec3::splat(0.5),
    };
    let c = bx.contact(Vec3::new(0.0, 0.45, 0.0), r).map(|c| c.normal);
    assert_eq!(c, Some(Vec3::Y));
    assert!(bx.contact(Vec3::new(0.0, 0.6, 0.0), r).is_none());
}
