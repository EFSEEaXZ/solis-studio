#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::time::Instant;

use glam::{Quat, Vec3};
use solis_phys::{box_mesh, fracture_random, BodyDesc, World};

fn scene() -> World {
    let mut w = World::new();
    w.add_body(BodyDesc::plane(Vec3::Y, 0.0));
    for i in 0..3 {
        w.add_body(BodyDesc::cuboid(Vec3::splat(0.4)).position(Vec3::new(
            0.0,
            0.4 + i as f32 * 0.8,
            0.0,
        )));
    }
    w.add_body(
        BodyDesc::cuboid(Vec3::new(0.3, 0.2, 0.5))
            .position(Vec3::new(0.2, 4.0, 0.1))
            .rotation(Quat::from_euler(glam::EulerRot::XYZ, 0.4, 0.7, 0.1))
            .angular_velocity(Vec3::new(1.0, 2.0, -0.5)),
    );
    w.add_body(
        BodyDesc::sphere(0.3)
            .position(Vec3::new(2.0, 2.0, 0.0))
            .restitution(0.4),
    );
    w.add_body(BodyDesc::sphere(0.25).position(Vec3::new(0.1, 6.0, 0.0)));
    let shards = fracture_random(&box_mesh(Vec3::splat(0.5)), 6, 99);
    for s in &shards {
        if let Some(d) = s.body_desc() {
            w.add_body(d.position(s.centroid + Vec3::new(3.0, 1.5, 0.0)));
        }
    }
    w
}

fn bits(w: &World) -> Vec<u32> {
    w.transforms()
        .iter()
        .flat_map(|m| m.to_cols_array().map(f32::to_bits))
        .collect()
}

#[test]
fn identical_worlds_are_bit_identical() {
    let mut a = scene();
    let mut b = scene();
    for _ in 0..600 {
        a.step_fixed();
        b.step_fixed();
    }
    assert_eq!(bits(&a), bits(&b));
    // Reset + replay reproduces the same trajectory too.
    let first = bits(&a);
    a.reset();
    for _ in 0..600 {
        a.step_fixed();
    }
    assert_eq!(first, bits(&a));
}

#[test]
fn shards_settle_on_plane() {
    let mut w = World::new();
    w.add_body(BodyDesc::plane(Vec3::Y, 0.0));
    let shards = fracture_random(&box_mesh(Vec3::splat(0.5)), 8, 5);
    for s in &shards {
        w.add_body(
            s.body_desc()
                .unwrap()
                .position(s.centroid + Vec3::new(0.0, 1.0, 0.0)),
        );
    }
    for _ in 0..600 {
        w.step_fixed();
    }
    for b in w.bodies.iter().skip(1) {
        assert!(b.pos.y > 0.0, "shard fell through: {}", b.pos);
        assert!(
            b.lin_vel.length() < 0.2,
            "shard still moving: {}",
            b.lin_vel
        );
    }
}

#[test]
fn perf_200_boxes() {
    let mut w = World::new();
    w.add_body(BodyDesc::plane(Vec3::Y, 0.0));
    for i in 0..200 {
        let (x, z, y) = ((i % 10) as f32, ((i / 10) % 10) as f32, (i / 100) as f32);
        w.add_body(
            BodyDesc::cuboid(Vec3::splat(0.25))
                .position(Vec3::new(x * 0.6 - 3.0, 0.5 + y * 0.7, z * 0.6 - 3.0))
                .rotation(Quat::from_rotation_y(i as f32 * 0.1)),
        );
    }
    let t = Instant::now();
    for _ in 0..240 {
        w.step_fixed();
    }
    let secs = t.elapsed().as_secs_f64();
    let contacts: usize = w.manifolds().iter().map(|m| m.points.len()).sum();
    println!("200 boxes, 2 s simulated (240 steps): {secs:.3} s wall, {contacts} contacts");
    for b in w.bodies.iter().skip(1) {
        assert!(b.pos.y > 0.0, "box fell through: {}", b.pos);
    }
}
