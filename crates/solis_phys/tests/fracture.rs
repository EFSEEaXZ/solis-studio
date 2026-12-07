#![allow(clippy::unwrap_used, clippy::expect_used)]

use glam::Vec3;
use solis_phys::{box_mesh, fracture, fracture_random, icosphere, ConvexHull, Shard, TriMesh};

fn check_shards(input: &TriMesh, shards: &[Shard], expected: usize) {
    assert_eq!(shards.len(), expected);
    let total: f32 = shards.iter().map(|s| s.mesh.signed_volume()).sum();
    let reference = ConvexHull::from_points(&input.positions).unwrap().volume();
    let rel = (total - reference).abs() / reference;
    println!("volume sum {total} vs {reference} (rel {rel:e})");
    assert!(rel < 1e-3, "relative volume error {rel}");
    for (i, s) in shards.iter().enumerate() {
        assert!(s.mesh.is_watertight(), "shard {i} not watertight");
        assert!(s.mesh.signed_volume() > 0.0, "shard {i} inward");
        assert_eq!(s.interior.len(), s.mesh.triangle_count());
        assert_eq!(s.face_normals.len(), s.mesh.triangle_count());
        assert!(s.interior.iter().any(|&f| f), "shard {i} has no cut face");
        let hull = s.hull.as_ref().expect("hull");
        assert!((hull.volume() - s.volume).abs() < 1e-3 * s.volume.max(1e-6));
        assert!(s.local_mesh().signed_volume() > 0.0);
        assert!(s.body_desc().is_some());
        for (t, n) in s.face_normals.iter().enumerate() {
            assert!((n.length() - 1.0).abs() < 1e-3, "shard {i} tri {t} normal");
        }
    }
}

#[test]
fn fracture_box_conserves_volume() {
    let mesh = box_mesh(Vec3::new(1.0, 0.5, 0.75));
    let shards = fracture_random(&mesh, 12, 7);
    check_shards(&mesh, &shards, 12);
}

#[test]
fn fracture_icosphere_conserves_volume() {
    let mesh = icosphere(1.0, 2);
    let shards = fracture_random(&mesh, 16, 42);
    check_shards(&mesh, &shards, 16);
}

#[test]
fn fracture_explicit_seeds_split_box_in_half() {
    let mesh = box_mesh(Vec3::ONE);
    let shards = fracture(
        &mesh,
        &[Vec3::new(-0.5, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0)],
    );
    check_shards(&mesh, &shards, 2);
    for s in &shards {
        assert!((s.volume - 4.0).abs() < 1e-4);
        assert!((s.centroid.x.abs() - 0.5).abs() < 1e-4);
    }
}

#[test]
fn fracture_random_is_deterministic() {
    let mesh = icosphere(0.8, 1);
    let a = fracture_random(&mesh, 10, 1234);
    let b = fracture_random(&mesh, 10, 1234);
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.mesh.indices, y.mesh.indices);
        let bits = |m: &TriMesh| -> Vec<u32> {
            m.positions
                .iter()
                .flat_map(|p| p.to_array().map(f32::to_bits))
                .collect()
        };
        assert_eq!(bits(&x.mesh), bits(&y.mesh));
        assert_eq!(x.interior, y.interior);
    }
    let c = fracture_random(&mesh, 10, 1235);
    assert_ne!(a.first().map(|s| s.seed), c.first().map(|s| s.seed));
}

#[test]
fn hull_of_cube_points() {
    let mut pts: Vec<Vec3> = box_mesh(Vec3::ONE).positions;
    pts.extend([
        Vec3::ZERO,
        Vec3::new(0.3, -0.2, 0.1),
        Vec3::new(1.0, 0.0, 0.0),
    ]);
    let h = ConvexHull::from_points(&pts).unwrap();
    assert_eq!(h.vertices.len(), 8);
    assert_eq!(h.faces.len(), 6);
    assert_eq!(h.edges.len(), 12);
    let mp = h.mass_props();
    assert!((mp.volume - 8.0).abs() < 1e-4);
    assert!(mp.centroid.length() < 1e-5);
    // Cube side 2, mass 8: I = m (a^2 + a^2) / 12 = 8 * 8 / 12.
    assert!((mp.inertia.x_axis.x - 64.0 / 12.0).abs() < 1e-3);
    assert!(h.to_trimesh().is_watertight());
}

#[test]
fn hull_of_icosphere_matches_mesh_volume() {
    let mesh = icosphere(1.0, 2);
    let h = ConvexHull::from_points(&mesh.positions).unwrap();
    let v = mesh.signed_volume();
    assert!((h.volume() - v).abs() < 1e-4 * v, "{} vs {v}", h.volume());
    assert!(mesh.is_watertight());
    assert!(mesh.contains_point(Vec3::new(0.1, 0.2, -0.3)));
    assert!(!mesh.contains_point(Vec3::new(0.9, 0.9, 0.0)));
}
