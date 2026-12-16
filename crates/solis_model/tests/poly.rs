//! Integration tests for polygonal Edit Mode (`PolyMesh`: primitives, extrude, inset,
//! bevel, loop cut, Catmull-Clark subdivision, weld, delete, flip, bridge, re-quadrangulation).

use solis_core::glam::Vec3;
use solis_model::{edge_key, is_watertight, volume, PolyMesh};

fn assert_closed(pm: &PolyMesh, label: &str) {
    assert!(
        pm.is_closed(),
        "{label}: poly topology is not closed manifold"
    );
    let mut smooth = pm.clone();
    smooth.smooth = true;
    let m = smooth.to_mesh(label, 0);
    assert!(
        is_watertight(&m.indices),
        "{label}: triangulated mesh is not watertight"
    );
}

#[test]
fn poly_primitives_are_closed_with_expected_volumes() {
    let cube = PolyMesh::cube(Vec3::splat(1.0));
    assert_eq!(cube.faces.len(), 6);
    assert_closed(&cube, "cube");
    let m = cube.to_mesh("cube", 0);
    assert!((volume(&m) - 1.0).abs() < 1e-4);

    let cyl = PolyMesh::cylinder(0.5, 1.0, 24);
    assert_closed(&cyl, "cyl");
    let mc = cyl.to_mesh("cyl", 0);
    let expected_cyl = std::f32::consts::PI * 0.25;
    assert!((volume(&mc) - expected_cyl).abs() < 0.03);

    let sph = PolyMesh::uv_sphere(0.5, 24, 12);
    assert_closed(&sph, "sph");
    let ms = sph.to_mesh("sph", 0);
    let expected_sph = 4.0 / 3.0 * std::f32::consts::PI * 0.125;
    assert!((volume(&ms) - expected_sph).abs() < 0.03);

    // Re-quadrangulating triangulated cube restores 6 clean quads.
    let back = PolyMesh::from_mesh(&m);
    assert_eq!(back.faces.len(), 6);
    assert!(back.faces.iter().all(|f| f.len() == 4));
    assert_closed(&back, "requad_cube");
}

#[test]
fn extrude_inset_bevel_loop_cut_and_catmull_clark_keep_closed_manifolds() {
    // Extrude top face (+Y = face 4) of unit cube by +1 -> volume 2.0
    let mut pm = PolyMesh::cube(Vec3::ONE);
    pm.extrude_faces(&[4], 1.0);
    assert_eq!(pm.faces.len(), 10);
    assert_closed(&pm, "extrude");
    assert!((volume(&pm.to_mesh("ext", 0)) - 2.0).abs() < 1e-4);

    // Inset top face with slight depth -> still closed, +4 border quads
    pm.inset_faces(&[4], 0.35, 0.1);
    assert_eq!(pm.faces.len(), 14);
    assert_closed(&pm, "inset");

    // Loop cut across a vertical edge of a fresh cube -> splits 4 side faces into 12
    let mut lc = PolyMesh::cube(Vec3::ONE);
    let new_edges = lc.loop_cut(edge_key(0, 3), 2, 0.0);
    assert_eq!(new_edges.len(), 8);
    assert_eq!(lc.faces.len(), 14);
    assert_closed(&lc, "loop_cut");
    assert!((volume(&lc.to_mesh("lc", 0)) - 1.0).abs() < 1e-4);

    // Bevel all 12 edges of unit cube with 2 segments -> chamfered/rounded closed mesh
    let mut bv = PolyMesh::cube(Vec3::ONE);
    let all_edges = bv.edges();
    bv.bevel_edges(&all_edges, 0.12, 2);
    assert_closed(&bv, "bevel");
    let v_bv = volume(&bv.to_mesh("bv", 0));
    assert!(v_bv > 0.7 && v_bv < 0.99, "bevel vol {v_bv}");

    // Catmull-Clark subdivision 2 levels on unit cube -> 6 * 16 = 96 quads
    let mut sub = PolyMesh::cube(Vec3::ONE);
    sub.subdivide_catmull_clark(2);
    assert_eq!(sub.faces.len(), 96);
    assert!(sub.faces.iter().all(|f| f.len() == 4));
    assert_closed(&sub, "subdiv");
    // Catmull-Clark on a unit cube converges inside the inscribed sphere (vol ~0.35).
    let v_sub = volume(&sub.to_mesh("sub", 0));
    assert!(v_sub > 0.30 && v_sub < 0.42, "subdiv vol {v_sub}");
}

#[test]
fn merge_delete_flip_and_bridge_work() {
    let mut p = PolyMesh::plane([2.0, 2.0], [2, 2]);
    assert_eq!(p.faces.len(), 4);
    p.delete_faces(&[0]);
    assert_eq!(p.faces.len(), 3);
    p.flip_normals(&[]);
    assert!(p.face_normal(0).y < -0.9);

    let mut two = PolyMesh::new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
        ],
        Vec::new(),
        false,
    );
    let fi = two.bridge_edges([0, 1], [2, 3]).unwrap();
    assert_eq!(fi, 0);
    assert_eq!(two.faces[0].len(), 4);
}

#[test]
fn quad_lathe_extrude_and_curve_sweep_presets_are_closed_and_outward() {
    for name in solis_model::LATHE_PRESETS {
        let prof = solis_model::lathe_preset(name, 1.0).unwrap();
        let pm = PolyMesh::lathe(&prof, 24, 1).unwrap();
        assert_closed(&pm, &format!("lathe {name}"));
        let vol = volume(&pm.to_mesh(name, 0));
        assert!(vol > 0.01, "lathe {name} vol={vol}");
    }

    for name in solis_model::EXTRUDE_PRESETS {
        let prof = solis_model::extrude_preset(name, 1.0).unwrap();
        let pm = PolyMesh::extrude_2d(&prof, 0.2, 0.015, 2).unwrap();
        assert_closed(&pm, &format!("extrude {name}"));
        let vol = volume(&pm.to_mesh(name, 0));
        assert!(vol > 0.01, "extrude {name} vol={vol}");
    }

    for name in solis_model::CURVE_PRESETS {
        let (pts, rad, closed) = solis_model::curve_preset(name, 1.0).unwrap();
        let pm = PolyMesh::sweep_curve(&pts, rad, 12, 4, closed, true).unwrap();
        assert_closed(&pm, &format!("curve {name}"));
        let vol = volume(&pm.to_mesh(name, 0));
        assert!(vol > 1e-4, "curve {name} vol={vol}");
    }
}

#[test]
fn poly_modifiers_loops_knife_proportional_and_seams_work() {
    use solis_model::PolyModifier;

    // 1. Solidify turns open 2x2 plane into a closed slab of thickness 0.2 -> vol ~0.8
    let plane = PolyMesh::plane([2.0, 2.0], [2, 2]);
    let slab = plane.apply_modifiers(&[PolyModifier::Solidify {
        thickness: 0.2,
        offset: 0.5,
    }]);
    assert_closed(&slab, "solidify");
    let v_slab = volume(&slab.to_mesh("slab", 0));
    assert!((v_slab - 0.8).abs() < 1e-3, "solidify vol={v_slab}");

    // 2. Mirror turns half-cube [0..0.5] into full unit cube [-0.5..0.5] -> vol ~1.0
    let mut half = PolyMesh::cube(Vec3::new(0.5, 1.0, 1.0));
    for v in &mut half.vertices {
        v.x += 0.25;
    }
    let mirrored = half.apply_modifiers(&[
        PolyModifier::Mirror {
            axis: 0,
            merge_dist: 1e-3,
            clip: true,
        },
        PolyModifier::BevelEdges {
            width: 0.04,
            segments: 1,
            angle_deg: 60.0,
        },
    ]);
    assert_closed(&mirrored, "mirror+bevel");
    let v_mir = volume(&mirrored.to_mesh("mir", 0));
    assert!(v_mir > 0.85 && v_mir < 1.0, "mirror+bevel vol={v_mir}");

    // 3. Array duplicates cleanly
    let arr = PolyMesh::cube(Vec3::splat(0.5)).apply_modifiers(&[PolyModifier::Array {
        count: 3,
        offset: [1.0, 0.0, 0.0],
    }]);
    assert_eq!(arr.faces.len(), 18);
    assert_closed(&arr, "array");

    // 4. Edge loop & edge ring on a subdivided cube (pick an equator edge away from valence-3 corners 0..8)
    let mut sub = PolyMesh::cube(Vec3::ONE);
    sub.subdivide_catmull_clark(1);
    let seed = sub
        .edges()
        .into_iter()
        .find(|e| e[0] >= 8 && e[1] >= 8)
        .unwrap();
    let eloop = sub.edge_loop(seed);
    let ering = sub.edge_ring(seed);
    assert_eq!(eloop.len(), 8, "equator edge_loop len={}", eloop.len());
    assert_eq!(ering.len(), 8, "equator edge_ring len={}", ering.len());

    // 5. Knife plane splits cube diagonally while keeping closed manifold & exact volume
    let mut knife_cube = PolyMesh::cube(Vec3::ONE);
    let seam_e = edge_key(0, 1);
    knife_cube.mark_seams(&[seam_e], true);
    let splits = knife_cube.knife_plane(Vec3::ZERO, Vec3::new(1.0, 0.4, 0.0), None);
    assert!(splits >= 4, "expected >=4 split faces, got {splits}");
    assert_closed(&knife_cube, "knife");
    let v_knife = volume(&knife_cube.to_mesh("knife", 0));
    assert!((v_knife - 1.0).abs() < 1e-4, "knife vol={v_knife}");
    assert!(knife_cube.seams.len() >= 2, "seam split preserved");

    // 6. Proportional editing moves nearby vertices smoothly while leaving distant ones fixed
    let mut grid = PolyMesh::plane([4.0, 4.0], [8, 8]);
    let center_v = (0..grid.vertices.len())
        .min_by(|&a, &b| {
            grid.vertices[a]
                .length_squared()
                .total_cmp(&grid.vertices[b].length_squared())
        })
        .unwrap();
    grid.transform_proportional(
        &[center_v],
        Vec3::new(0.0, 1.0, 0.0),
        1.0,
        glam::Quat::IDENTITY,
        1.2,
    );
    assert!((grid.vertices[center_v].y - 1.0).abs() < 1e-5);
    assert!(grid.vertices.iter().any(|v| v.y > 0.1 && v.y < 0.9));
    assert!(grid.vertices.iter().any(|v| v.y.abs() < 1e-5));
}
