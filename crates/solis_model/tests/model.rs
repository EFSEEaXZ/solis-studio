//! Meshing accuracy, watertightness, booleans, arrays and .glb round trip.

use std::f32::consts::PI;

use solis_core::glam::Vec3;
use solis_core::gltf_load::load_gltf;
use solis_core::graph::SceneGraph;
use solis_core::scene::{Camera, Material, Mesh, Scene};
use solis_model::{
    desk_lamp, export_glb, is_watertight, mesh_csg, parts_to_scene, volume, Blend, Csg, Primitive,
    Xform,
};

fn mesh(c: &Csg, cell: f32) -> Mesh {
    match mesh_csg("t", c, cell, 0) {
        Ok(m) => m,
        Err(e) => panic!("meshing failed: {e}"),
    }
}

fn prim(shape: Primitive) -> Csg {
    Csg::prim(shape, Xform::default())
}

fn sphere_at(r: f32, x: f32) -> Csg {
    Csg::prim(Primitive::Sphere { radius: r }, Xform::at([x, 0.0, 0.0]))
}

fn check(c: &Csg, cell: f32, expected: f32, tol: f32) -> Mesh {
    let m = mesh(c, cell);
    assert!(is_watertight(&m.indices), "not watertight");
    let v = volume(&m);
    let err = (v - expected).abs() / expected;
    assert!(err < tol, "volume {v} vs {expected} ({:.2}%)", err * 100.0);
    m
}

#[test]
fn primitives_are_closed_and_have_the_analytic_volume() {
    let cases = [
        (
            Primitive::Box {
                size: [1.0, 0.6, 0.4],
            },
            0.24,
        ),
        (Primitive::Sphere { radius: 0.5 }, 4.0 / 3.0 * PI * 0.125),
        (
            Primitive::Cylinder {
                radius: 0.3,
                height: 0.8,
                bevel: 0.0,
            },
            PI * 0.09 * 0.8,
        ),
        (
            Primitive::Capsule {
                radius: 0.2,
                height: 0.6,
            },
            PI * 0.04 * 0.6 + 4.0 / 3.0 * PI * 0.008,
        ),
        (
            Primitive::Torus {
                major: 0.4,
                minor: 0.12,
            },
            2.0 * PI * PI * 0.4 * 0.0144,
        ),
        (
            Primitive::Cone {
                radius: 0.4,
                height: 0.6,
                top_radius: 0.1,
            },
            PI * 0.6 / 3.0 * (0.16 + 0.04 + 0.01),
        ),
    ];
    for (shape, v) in cases {
        check(&prim(shape), 0.015, v, 0.03);
    }
    // Rounded cube: (a-2r)^3 + 6 (a-2r)^2 r + 3 pi r^2 (a-2r) + 4/3 pi r^3.
    let (a, r) = (1.0f32, 0.2f32);
    let k = a - 2.0 * r;
    let v = k.powi(3) + 6.0 * k * k * r + 3.0 * PI * r * r * k + 4.0 / 3.0 * PI * r.powi(3);
    let shape = Primitive::RoundedBox {
        size: [a, a, a],
        radius: r,
    };
    check(&prim(shape), 0.015, v, 0.03);
}

#[test]
fn normals_point_outward_and_uvs_are_finite() {
    let m = mesh(&prim(Primitive::Sphere { radius: 0.5 }), 0.02);
    let normals = m.normals.clone().unwrap_or_default();
    let uvs = m.uvs.clone().unwrap_or_default();
    assert_eq!(normals.len(), m.positions.len());
    assert_eq!(uvs.len(), m.positions.len());
    for (p, n) in m.positions.iter().zip(&normals) {
        assert!((n.length() - 1.0).abs() < 1e-3);
        assert!(n.dot(p.normalize()) > 0.99, "normal not radial at {p}");
        assert!(
            (p.length() - 0.5).abs() < 0.002,
            "vertex off the surface: {p}"
        );
    }
    assert!(uvs.iter().all(|t| t.is_finite()));
    // Outward winding: every face normal agrees with the radial direction.
    for t in m.indices.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|i| m.positions[i as usize]);
        assert!((b - a).cross(c - a).dot(a + b + c) >= 0.0);
    }
}

#[test]
fn booleans_give_the_expected_volumes() {
    let cube = prim(Primitive::Box {
        size: [1.0, 1.0, 1.0],
    });
    let ball = prim(Primitive::Sphere { radius: 0.3 });
    let vs = 4.0 / 3.0 * PI * 0.027;
    check(
        &cube.clone().subtract(ball.clone(), Blend::Sharp),
        0.015,
        1.0 - vs,
        0.03,
    );
    check(
        &sphere_at(0.3, -0.5).union(sphere_at(0.3, 0.5), Blend::Sharp),
        0.015,
        2.0 * vs,
        0.03,
    );
    // Lens of two r = 0.3 spheres 0.3 apart: V = pi (4r + d)(2r - d)^2 / 12.
    let lens = PI * (1.2 + 0.3) * 0.09 / 12.0;
    check(
        &sphere_at(0.3, -0.15).intersect(sphere_at(0.3, 0.15), Blend::Sharp),
        0.01,
        lens,
        0.04,
    );
    // Fillets and chamfers add material at the seam and stay closed.
    let pair = |b| sphere_at(0.3, -0.2).union(sphere_at(0.3, 0.2), b);
    let sharp = volume(&mesh(&pair(Blend::Sharp), 0.015));
    let filleted = check(&pair(Blend::Round { radius: 0.05 }), 0.015, sharp, 0.2);
    let chamfered = check(&pair(Blend::Chamfer { radius: 0.05 }), 0.015, sharp, 0.2);
    assert!(volume(&filleted) > sharp * 1.005);
    assert!(volume(&chamfered) > sharp * 1.005);
    let groove = cube.subtract(
        prim(Primitive::Torus {
            major: 0.5,
            minor: 0.1,
        }),
        Blend::Round { radius: 0.02 },
    );
    assert!(is_watertight(&mesh(&groove, 0.02).indices));
}

#[test]
fn mirror_and_arrays_copy_the_child() {
    let vs = 4.0 / 3.0 * PI * 0.001;
    check(&sphere_at(0.1, 0.3).mirrored(0), 0.008, 2.0 * vs, 0.04);
    check(
        &sphere_at(0.1, 0.0).array(3, [0.3, 0.0, 0.0]),
        0.008,
        3.0 * vs,
        0.04,
    );
    check(&sphere_at(0.1, 0.4).radial(5, 1), 0.008, 5.0 * vs, 0.04);
    let shell = prim(Primitive::Sphere { radius: 0.4 }).shell(0.04);
    let v_shell = 4.0 / 3.0 * PI * (0.42f32.powi(3) - 0.38f32.powi(3));
    check(&shell, 0.008, v_shell, 0.04);
}

#[test]
fn glb_round_trip_preserves_geometry_materials_and_camera() {
    let a = mesh(
        &prim(Primitive::RoundedBox {
            size: [0.4, 0.2, 0.3],
            radius: 0.03,
        }),
        0.01,
    );
    let mut b = mesh(
        &prim(Primitive::Cylinder {
            radius: 0.1,
            height: 0.3,
            bevel: 0.02,
        }),
        0.01,
    );
    b.material = 1;
    let mut glass = Material::principled("glass", Vec3::ONE, 0.0, 0.0);
    glass.transmission = 1.0;
    glass.emission = Vec3::new(2.0, 1.0, 0.5);
    let scene = Scene {
        meshes: vec![a, b],
        materials: vec![
            Material::principled("steel", Vec3::splat(0.8), 1.0, 0.3),
            glass,
        ],
        camera: Camera {
            position: Vec3::new(1.0, 0.8, 1.5),
            target: Vec3::ZERO,
            up: Vec3::Y,
            vfov_deg: 35.0,
        },
        environment: Vec3::ZERO,
        textures: Vec::new(),
    };
    let mut g = SceneGraph::from_scene(scene);
    g.nodes[1].transform.position = Vec3::new(0.5, 0.1, -0.2);
    g.nodes[1].transform.rotation_deg = Vec3::new(20.0, 45.0, 0.0);
    g.nodes[1].transform.scale = Vec3::new(1.0, 2.0, 1.0);
    let bytes = export_glb(&g, 16.0 / 9.0).unwrap_or_default();
    assert_eq!(&bytes[..4], b"glTF");
    let path = std::env::temp_dir().join(format!("solis_roundtrip_{}.glb", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let back = load_gltf(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let (orig, loaded) = (g.bake().triangles().unwrap(), back.triangles().unwrap());
    assert_eq!(orig.len(), loaded.len());
    for (x, y) in orig.iter().zip(&loaded) {
        for k in 0..3 {
            assert!((x.v[k] - y.v[k]).length() < 1e-4);
            assert!((x.n[k] - y.n[k]).length() < 1e-3);
        }
    }
    let m = back.materials.iter().find(|m| m.name == "glass").unwrap();
    assert!(back
        .materials
        .iter()
        .any(|m| m.name == "steel" && m.metallic == 1.0));
    assert!((m.transmission - 1.0).abs() < 1e-6);
    assert!((m.emission - Vec3::new(2.0, 1.0, 0.5)).length() < 1e-4);
    assert!((back.camera.position - g.camera.position).length() < 1e-4);
    assert!((back.camera.vfov_deg - 35.0).abs() < 1e-3);
}

#[test]
fn desk_lamp_parts_are_closed_meshes() {
    let (mut parts, cam) = desk_lamp();
    for p in &mut parts {
        if p.cell < 0.005 {
            p.cell *= 3.0; // coarse grid for the test, same topology checks
        }
    }
    let scene = parts_to_scene(&parts, cam).unwrap();
    assert_eq!(scene.meshes.len(), parts.len());
    for m in &scene.meshes {
        assert!(is_watertight(&m.indices), "{} is open", m.name);
        assert!(volume(m) > 0.0, "{} is inside out", m.name);
    }
    assert!(scene.materials.iter().any(|m| m.is_emissive()));
}

#[test]
fn extrude_and_lathe_profiles_are_watertight_with_accurate_volume() {
    // Extruded unit square of height 0.5 -> volume 0.5
    let sq = vec![[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
    let ext = Csg::extrude(sq, 0.5, 0.0);
    let m = mesh_csg("ext_sq", &ext, 0.025, 0).unwrap();
    assert!(is_watertight(&m.indices));
    assert!(
        (volume(&m) - 0.5).abs() < 0.02,
        "extrude vol {}",
        volume(&m)
    );

    // Revolved rectangle [0, 0.5] x [-0.5, 0.5] -> cylinder r=0.5, h=1.0 -> pi * 0.25
    let rect = vec![[0.0, -0.5], [0.5, -0.5], [0.5, 0.5], [0.0, 0.5]];
    let rev = Csg::lathe(rect, 0.0);
    let m = mesh_csg("rev_cyl", &rev, 0.025, 0).unwrap();
    let expected = std::f32::consts::PI * 0.25;
    assert!(is_watertight(&m.indices));
    assert!(
        (volume(&m) - expected).abs() < 0.025,
        "lathe vol {} vs {expected}",
        volume(&m)
    );

    // Every built-in preset must mesh cleanly and stay watertight.
    for name in solis_model::LATHE_PRESETS {
        let prof = solis_model::lathe_preset(name, 0.4).unwrap();
        let csg = Csg::lathe(prof, 0.004);
        let mesh = mesh_csg(name, &csg, 0.015, 0).unwrap();
        assert!(is_watertight(&mesh.indices), "lathe {name} not watertight");
        assert!(volume(&mesh) > 0.0, "lathe {name} zero volume");
    }
    for name in solis_model::EXTRUDE_PRESETS {
        let prof = solis_model::extrude_preset(name, 0.4).unwrap();
        let csg = Csg::extrude(prof, 0.08, 0.004);
        let mesh = mesh_csg(name, &csg, 0.015, 0).unwrap();
        assert!(
            is_watertight(&mesh.indices),
            "extrude {name} not watertight"
        );
        assert!(volume(&mesh) > 0.0, "extrude {name} zero volume");
    }

    // pop_modifier & tree_rows
    let mod_tree = ext.mirrored(0).shell(0.02);
    assert_eq!(mod_tree.tree_rows().len(), 3);
    assert!(mod_tree.pop_modifier().is_some());
}
