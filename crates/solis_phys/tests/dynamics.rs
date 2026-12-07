#![allow(clippy::unwrap_used, clippy::expect_used)]

use glam::Vec3;
use solis_phys::{BodyDesc, World};

fn ground(w: &mut World) {
    w.add_body(BodyDesc::plane(Vec3::Y, 0.0).friction(0.5).restitution(0.0));
}

#[test]
fn sphere_free_fall_matches_analytic() {
    let mut w = World::new();
    let h = w.add_body(BodyDesc::sphere(0.5).position(Vec3::new(0.0, 100.0, 0.0)));
    let dt = w.settings.timestep;
    let g = 9.81f32;
    for n in 1..=120 {
        w.step_fixed();
        let y = w.body(h).unwrap().pos.y;
        let t = n as f32 * dt;
        let expected = 100.0 - 0.5 * g * t * t;
        // Semi-implicit Euler lags the analytic curve by exactly g*t*dt/2.
        let tol = 0.5 * g * t * dt + 1e-3;
        assert!(
            (y - expected).abs() <= tol,
            "n={n} y={y} expected={expected}"
        );
    }
}

#[test]
fn sphere_settles_on_plane() {
    let mut w = World::new();
    ground(&mut w);
    let h = w.add_body(BodyDesc::sphere(0.5).position(Vec3::new(0.0, 1.0, 0.0)));
    for _ in 0..240 {
        w.step_fixed();
    }
    let b = w.body(h).unwrap();
    let pen = 0.5 - b.pos.y;
    assert!(b.lin_vel.length() < 1e-3, "vel {}", b.lin_vel);
    assert!(pen < w.settings.slop * 2.0, "penetration {pen}");
    assert!(pen > -1e-3, "floating {pen}");
}

#[test]
fn restitution_bounce_ratio() {
    let e = 0.5f32;
    let mut w = World::new();
    w.add_body(BodyDesc::plane(Vec3::Y, 0.0).restitution(e));
    let drop = 2.0f32;
    let h = w.add_body(
        BodyDesc::sphere(0.5)
            .position(Vec3::new(0.0, 0.5 + drop, 0.0))
            .restitution(e),
    );
    let mut bounced = false;
    let mut peak = 0.0f32;
    for _ in 0..600 {
        w.step_fixed();
        let b = w.body(h).unwrap();
        if !bounced && b.lin_vel.y > 0.0 {
            bounced = true;
        }
        if bounced {
            peak = peak.max(b.pos.y - 0.5);
            if b.lin_vel.y < 0.0 {
                break;
            }
        }
    }
    let ratio = peak / drop;
    println!("bounce ratio {ratio} (e^2 = {})", e * e);
    assert!(bounced);
    assert!((ratio - e * e).abs() < 0.07, "ratio {ratio}");
}

#[test]
fn box_stack_of_five_is_stable_and_sleeps() {
    let mut w = World::new();
    ground(&mut w);
    let mut ids = Vec::new();
    for i in 0..5 {
        let y = 0.5 + i as f32 * 1.0;
        ids.push(w.add_body(BodyDesc::cuboid(Vec3::splat(0.5)).position(Vec3::new(0.0, y, 0.0))));
    }
    let top = *ids.last().unwrap();
    let start = w.body(top).unwrap().pos;
    for _ in 0..1200 {
        w.step_fixed();
    }
    let end = w.body(top).unwrap().pos;
    let horiz = Vec3::new(end.x - start.x, 0.0, end.z - start.z).length();
    println!("top drift horiz {horiz} vertical {}", start.y - end.y);
    assert!(horiz < 0.01, "horizontal drift {horiz}");
    assert!(
        (start.y - end.y).abs() < 0.05,
        "vertical drift {}",
        start.y - end.y
    );
    assert!(w.all_sleeping(), "stack did not sleep");
}

fn incline_slide(mu: f32) -> f32 {
    let mut w = World::new();
    let rot = glam::Quat::from_rotation_z(30f32.to_radians());
    let n = rot * Vec3::Y;
    w.add_body(BodyDesc::plane(n, 0.0).friction(mu));
    let h = w.add_body(
        BodyDesc::cuboid(Vec3::splat(0.5))
            .rotation(rot)
            .position(n * 0.5)
            .friction(mu),
    );
    let start = w.body(h).unwrap().pos;
    for _ in 0..240 {
        w.step_fixed();
    }
    (w.body(h).unwrap().pos - start).length()
}

#[test]
fn friction_on_incline() {
    let stick = incline_slide(0.8);
    let slide = incline_slide(0.1);
    println!("incline displacement mu=0.8: {stick}, mu=0.1: {slide}");
    assert!(stick < 0.05, "mu 0.8 slid {stick}");
    assert!(slide > 1.0, "mu 0.1 only moved {slide}");
}

#[test]
fn reset_restores_initial_state() {
    let mut w = World::new();
    ground(&mut w);
    w.add_body(BodyDesc::sphere(0.3).position(Vec3::new(0.0, 3.0, 0.0)));
    let before = w.transforms();
    for _ in 0..50 {
        w.step_fixed();
    }
    assert_ne!(before, w.transforms());
    w.reset();
    assert_eq!(before, w.transforms());
    assert_eq!(w.step_count(), 0);
    assert_eq!(w.step(1.0 / 60.0), 2);
}
