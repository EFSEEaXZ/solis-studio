use super::*;

fn front_view() -> View {
    View {
        cam: Camera {
            position: Vec3::new(0.0, 0.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            vfov_deg: 40.0,
        },
        width: 800.0,
        height: 600.0,
        ortho_half_h: 0.0,
    }
}

fn drag(mode: Mode, axis: usize, start_cursor: Vec2) -> Drag {
    Drag {
        mode,
        axis,
        start: Transform::default(),
        start_cursor,
    }
}

#[test]
fn handle_has_constant_screen_length() {
    let v = front_view();
    let t = Transform::default();
    let pts = handle_polyline(&v, Mode::Move, &t, 0);
    assert_eq!(pts.len(), 2);
    assert!((pts[0].distance(pts[1]) - HANDLE_PX).abs() < 0.5);
    let far = Transform::at(Vec3::new(0.0, 0.0, -20.0));
    let pts = handle_polyline(&v, Mode::Move, &far, 1);
    assert!((pts[0].distance(pts[1]) - HANDLE_PX).abs() < 0.5);
}

#[test]
fn hit_finds_the_axis_under_the_cursor() {
    let v = front_view();
    let t = Transform::default();
    let c = v.project(Vec3::ZERO).unwrap_or_default();
    assert_eq!(hit(&v, Mode::Move, &t, c + Vec2::new(60.0, 2.0)), Some(0));
    assert_eq!(hit(&v, Mode::Move, &t, c + Vec2::new(-2.0, -60.0)), Some(1));
    assert_eq!(hit(&v, Mode::Move, &t, c + Vec2::new(60.0, 60.0)), None);
    // Z points at the camera: its arrow is a dot, not a pickable handle.
    assert_ne!(hit(&v, Mode::Move, &t, c), Some(2));
    // The Z rotation ring is a circle of radius HANDLE_PX (diagonal: away from the X / Y rings,
    // which project to lines through the centre).
    let diag = Vec2::splat(HANDLE_PX * std::f32::consts::FRAC_1_SQRT_2);
    assert_eq!(hit(&v, Mode::Rotate, &t, c + diag), Some(2));
}

#[test]
fn move_follows_the_projected_axis() {
    let v = front_view();
    let c = v.project(Vec3::ZERO).unwrap_or_default();
    let d = drag(Mode::Move, 0, c + Vec2::new(50.0, 0.0));
    let l = v.handle_len(Vec3::ZERO);
    let out = apply(&v, &d, c + Vec2::new(50.0 + HANDLE_PX, 37.0));
    assert!((out.position - Vec3::new(l, 0.0, 0.0)).length() < 1e-4);
    // Screen up is +Y.
    let d = drag(Mode::Move, 1, c);
    let out = apply(&v, &d, c - Vec2::new(0.0, HANDLE_PX * 0.5));
    assert!((out.position.y - 0.5 * l).abs() < 1e-4);
}

#[test]
fn rotate_counter_clockwise_about_an_axis_facing_the_viewer_is_positive() {
    let v = front_view();
    let c = v.project(Vec3::ZERO).unwrap_or_default();
    let d = drag(Mode::Rotate, 2, c + Vec2::new(100.0, 0.0));
    let out = apply(&v, &d, c + Vec2::new(0.0, -100.0));
    assert!((out.rotation_deg - Vec3::new(0.0, 0.0, 90.0)).length() < 1e-3);
    assert!((out.rotation() * Vec3::X - Vec3::Y).length() < 1e-4);
}

#[test]
fn scale_doubles_after_one_handle_length() {
    let v = front_view();
    let c = v.project(Vec3::ZERO).unwrap_or_default();
    let d = drag(Mode::Scale, 0, c);
    let out = apply(&v, &d, c + Vec2::new(HANDLE_PX, 0.0));
    assert!((out.scale - Vec3::new(2.0, 1.0, 1.0)).length() < 1e-4);
    let out = apply(&v, &d, c - Vec2::new(HANDLE_PX * 5.0, 0.0));
    assert!(out.scale.x > 0.0);
}
