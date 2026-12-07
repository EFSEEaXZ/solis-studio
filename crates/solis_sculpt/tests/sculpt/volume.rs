//! Volume construction, meshing accuracy, serialisation and incremental re-meshing.

use crate::common::{area, gradient_ok_fraction, sphere, sphere_volume, Lcg};
use solis_core::glam::Vec3;
use solis_model::{is_watertight, mesh_csg, volume, Csg, Primitive, Xform};
use solis_sculpt::{Brush, BrushKind, Sculpt, Volume};

const PI: f32 = std::f32::consts::PI;

#[test]
fn sphere_mesh_matches_analytic_area_and_volume() {
    let r = 0.5;
    let mut s = sphere(r, 0.02).unwrap();
    let m = s.mesh("sphere", 0);
    let (a, v) = (area(&m), volume(&m));
    let (a0, v0) = (4.0 * PI * r * r, 4.0 / 3.0 * PI * r.powi(3));
    assert!((a / a0 - 1.0).abs() < 0.03, "area {a} vs {a0}");
    assert!((v / v0 - 1.0).abs() < 0.03, "volume {v} vs {v0}");
    assert!(is_watertight(&m.indices), "open mesh");
    for p in &m.positions {
        assert!(
            (p.length() - r).abs() < 0.02 * 0.25,
            "vertex off the sphere: {p}"
        );
    }
    let n = m.normals.as_ref().unwrap();
    for (p, nn) in m.positions.iter().zip(n) {
        assert!(p.normalize().dot(*nn) > 0.98, "normal not outward");
    }
    let (frac, count) = gradient_ok_fraction(&s.vol);
    assert!(frac > 0.99 && count > 1000, "{frac} of {count}");
}

#[test]
fn csg_and_mesh_conversions_keep_the_shape() {
    let csg = Csg::prim(Primitive::Box { size: [0.4; 3] }, Xform::default());
    let mut b = Sculpt::new(Volume::from_csg(&csg, 0.01).unwrap());
    let v = volume(&b.mesh("box", 0));
    assert!((v / 0.064 - 1.0).abs() < 0.03, "box volume {v}");

    let sph = Csg::prim(Primitive::Sphere { radius: 0.3 }, Xform::default());
    let src = mesh_csg("s", &sph, 0.008, 0).unwrap();
    let vol = Volume::from_mesh(&src.positions, &src.indices, 0.01).unwrap();
    assert!(vol.eval(Vec3::ZERO) < 0.0 && vol.eval(Vec3::splat(0.5)) > 0.0);
    let mut s = Sculpt::new(vol);
    let m = s.mesh("from_mesh", 0);
    let v0 = 4.0 / 3.0 * PI * 0.027;
    assert!((volume(&m) / v0 - 1.0).abs() < 0.03, "{}", volume(&m));
    assert!(is_watertight(&m.indices));
    let (frac, _) = gradient_ok_fraction(&s.vol);
    assert!(frac > 0.95, "mesh SDF gradient {frac}");
}

#[test]
fn bytes_round_trip() {
    let mut s = sphere(0.3, 0.01).unwrap();
    s.stroke(
        Brush::default(),
        &[Vec3::new(0.0, 0.0, 0.3), Vec3::new(0.1, 0.05, 0.28)],
    );
    let bytes = s.vol.to_bytes();
    let back = Volume::from_bytes(&bytes).unwrap();
    assert_eq!(back.to_bytes(), bytes);
    assert_eq!(back.brick_count(), s.vol.brick_count());
    let tol = s.vol.clamp_dist() / 30000.0;
    for (g, d) in crate::common::samples(&s.vol) {
        assert!((back.sample(g) - d).abs() <= tol);
    }
    assert!(Volume::from_bytes(&bytes[..bytes.len() - 1]).is_err());
    assert!(Volume::from_bytes(b"nope").is_err());
}

#[test]
fn resample_changes_resolution_and_keeps_volume() {
    let mut s = sphere(0.3, 0.01).unwrap();
    let v1 = volume(&s.mesh("a", 0));
    s.resample(0.015).unwrap();
    assert_eq!(s.voxel(), 0.015);
    let m = s.mesh("b", 0);
    assert!((volume(&m) / v1 - 1.0).abs() < 0.03);
    assert!(is_watertight(&m.indices));
    assert!(gradient_ok_fraction(&s.vol).0 > 0.95);
}

/// Random strokes of every brush; the incremental mesh must equal a full re-mesh.
#[test]
fn incremental_remesh_equals_full_remesh() {
    let mut s = sphere(0.3, 0.01).unwrap();
    let mut rng = Lcg(7);
    s.mesh("init", 0);
    for i in 0..40 {
        let kind = BrushKind::ALL[i % BrushKind::ALL.len()];
        let p = rng.unit() * 0.3;
        let q = p + rng.unit() * 0.03;
        let brush = Brush {
            kind,
            radius: 0.03 + rng.next() * 0.04,
            strength: 0.6,
            invert: rng.next() < 0.3,
            ..Brush::default()
        };
        s.stroke(brush, &[p, q]);
        if i % 7 == 0 {
            s.mesh("partial", 0);
        }
    }
    let inc = s.mesh("inc", 0);
    let full = Sculpt::new(s.vol.clone()).mesh("inc", 0);
    assert_eq!(inc.indices.len(), full.indices.len());
    assert_eq!(inc.indices, full.indices);
    assert!(inc
        .positions
        .iter()
        .zip(&full.positions)
        .all(|(a, b)| a.to_array().map(f32::to_bits) == b.to_array().map(f32::to_bits)));
    assert!(is_watertight(&inc.indices));
}

#[test]
fn raycast_hits_the_surface() {
    let s = sphere(0.3, 0.01).unwrap();
    let (t, n) = s
        .raycast(Vec3::new(0.0, 0.0, 2.0), Vec3::NEG_Z, 10.0)
        .unwrap();
    assert!((t - 1.7).abs() < 0.002, "t {t}");
    assert!(n.dot(Vec3::Z) > 0.99);
    assert!(s
        .raycast(Vec3::new(0.5, 0.5, 2.0), Vec3::NEG_Z, 10.0)
        .is_none());
    assert!(sphere_volume(0.3, 0.01).unwrap().brick_count() > 0);
}
