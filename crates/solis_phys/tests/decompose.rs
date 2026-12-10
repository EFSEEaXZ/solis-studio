use glam::Vec3;
use solis_phys::{
    generate_collision_proxies, is_valid_convex_hull, ColliderKind, DecomposeConfig, TriMesh,
};

fn l_shaped_mesh() -> TriMesh {
    // Non-convex L-shape composed of two axis-aligned boxes merged into one triangle soup.
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    let mut push_box = |lo: Vec3, hi: Vec3| {
        let base = positions.len() as u32;
        for iz in 0..2 {
            for iy in 0..2 {
                for ix in 0..2 {
                    positions.push(Vec3::new(
                        if ix == 0 { lo.x } else { hi.x },
                        if iy == 0 { lo.y } else { hi.y },
                        if iz == 0 { lo.z } else { hi.z },
                    ));
                }
            }
        }
        let faces = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        for f in faces {
            indices.extend_from_slice(&[
                base + f[0],
                base + f[1],
                base + f[2],
                base + f[0],
                base + f[2],
                base + f[3],
            ]);
        }
    };
    // Vertical pillar + horizontal arm + angled wing
    push_box(Vec3::new(-0.2, 0.0, -0.2), Vec3::new(0.2, 1.4, 0.2));
    push_box(Vec3::new(0.2, 0.9, -0.15), Vec3::new(1.0, 1.25, 0.15));
    push_box(Vec3::new(-0.9, 0.0, -0.15), Vec3::new(-0.2, 0.35, 0.15));
    TriMesh::new(positions, indices)
}

#[test]
fn multi_hull_respects_count_vertex_budget_and_convexity() {
    let mesh = l_shaped_mesh();
    let cfg = DecomposeConfig {
        kind: ColliderKind::MultiHull,
        max_hulls: 6,
        max_verts_per_hull: 32,
        min_thickness: 0.004,
    };
    let (proxies, stats) = generate_collision_proxies("LShape", &mesh, &cfg).unwrap();
    assert!(
        (2..=6).contains(&proxies.len()),
        "unexpected hull count: {}",
        proxies.len()
    );
    assert_eq!(stats.hull_count, proxies.len());
    assert!(stats.max_verts <= 32);

    // Multi-hull decomposition must tightly reduce total volume compared to single hull.
    let single_cfg = DecomposeConfig {
        kind: ColliderKind::ConvexHull,
        max_verts_per_hull: 32,
        ..Default::default()
    };
    let (single, single_stats) = generate_collision_proxies("LShape", &mesh, &single_cfg).unwrap();
    assert_eq!(single.len(), 1);
    assert!(
        stats.total_volume < single_stats.total_volume * 0.75,
        "multi-hull did not reduce volume: multi={} vs single={}",
        stats.total_volume,
        single_stats.total_volume
    );

    for p in &proxies {
        assert!(p.name.ends_with("-colonly"));
        assert!(p.vertex_count <= 32, "{} exceeded vertex budget", p.name);
        assert!(
            is_valid_convex_hull(&p.hull, 1e-4),
            "{} is not a valid convex hull",
            p.name
        );
    }
}

#[test]
fn box_capsule_and_flat_planar_mesh_produce_valid_colliders() {
    let mesh = l_shaped_mesh();
    for kind in [ColliderKind::Box, ColliderKind::Capsule] {
        let cfg = DecomposeConfig {
            kind,
            ..Default::default()
        };
        let (proxies, _) = generate_collision_proxies("Prim", &mesh, &cfg).unwrap();
        assert_eq!(proxies.len(), 1);
        assert!(proxies[0].name.ends_with("-colonly"));
        assert!(proxies[0].vertex_count <= 32);
        assert!(is_valid_convex_hull(&proxies[0].hull, 1e-4));
    }

    // Flat coplanar quad in XZ plane must NOT fail QuickHull; falls back to thickened OBB.
    let flat = TriMesh::new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.5),
            Vec3::new(0.0, 0.0, 0.5),
            Vec3::new(0.5, 0.0, 0.25),
        ],
        vec![0, 1, 2, 0, 2, 3, 0, 1, 4],
    );
    let (proxies, _) = generate_collision_proxies(
        "FlatBlade",
        &flat,
        &DecomposeConfig {
            kind: ColliderKind::ConvexHull,
            max_verts_per_hull: 32,
            min_thickness: 0.005,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(proxies.len(), 1);
    assert_eq!(proxies[0].vertex_count, 8);
    assert!(is_valid_convex_hull(&proxies[0].hull, 1e-4));
}
