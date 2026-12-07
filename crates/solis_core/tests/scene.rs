//! Scene, export, tonemap and metric tests.

use solis_core::cornell::{cornell_box, LIGHT_HALF, MAT_GLASS, MAT_LIGHT};
use solis_core::export::{export_scene, to_json};
use solis_core::glam::Vec3;
use solis_core::metrics::{compare_rgb8, diff_heatmap, PSNR_CAP_DB};
use solis_core::scene::{Camera, Material, Mesh, Scene, SceneError};
use solis_core::tonemap::{aces_fitted, display_rgb, resolve_rgba8, srgb_eotf, srgb_oetf, ToneMap};

#[test]
fn cornell_walls_face_inward_and_light_faces_down() {
    let scene = cornell_box();
    let tris = scene.triangles().unwrap();
    let center = Vec3::new(0.0, 1.0, 0.0);
    let mut light_area = 0.0;
    for t in &tris {
        let n = t.face_normal().normalize();
        if t.material == MAT_LIGHT {
            assert!(n.y < -0.999, "light must face down: {n}");
            light_area += t.area();
        } else if t.material == MAT_GLASS {
            let c = Vec3::new(0.42, 0.38, 0.3);
            assert!(n.dot(t.centroid() - c) > 0.0, "sphere must face outward");
        } else if t.material <= 2 {
            assert!(n.dot(center - t.centroid()) > 0.0, "wall must face inward");
        }
    }
    let expected = (2.0 * LIGHT_HALF).powi(2);
    assert!(
        (light_area - expected).abs() < 1e-5,
        "light area {light_area}"
    );
}

#[test]
fn scene_validation_reports_errors() {
    let mesh = Mesh {
        name: "bad".into(),
        positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
        normals: None,
        uvs: None,
        tangents: None,
        indices: vec![0, 1, 7],
        material: 0,
    };
    let mut scene = Scene {
        meshes: vec![mesh],
        materials: vec![Material::diffuse("m", Vec3::ONE)],
        camera: Camera {
            position: Vec3::Z,
            target: Vec3::ZERO,
            up: Vec3::Y,
            vfov_deg: 40.0,
        },
        environment: Vec3::ZERO,
        textures: Vec::new(),
    };
    assert!(matches!(
        scene.triangles(),
        Err(SceneError::IndexOutOfRange { .. })
    ));
    scene.meshes[0].indices = vec![0, 1];
    assert!(matches!(
        scene.triangles(),
        Err(SceneError::IndexCount { .. })
    ));
    scene.meshes[0].indices = vec![0, 1, 2];
    scene.meshes[0].material = 3;
    assert!(matches!(
        scene.triangles(),
        Err(SceneError::MaterialOutOfRange { .. })
    ));
    scene.meshes[0].material = 0;
    scene.meshes[0].indices = vec![0, 0, 1];
    assert_eq!(scene.triangles(), Err(SceneError::Empty));
}

#[test]
fn export_is_valid_json_with_all_meshes() {
    let scene = cornell_box();
    let json = to_json(&export_scene(&scene, 64, 48, 12)).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(
        v["meshes"].as_array().map(Vec::len),
        Some(scene.meshes.len())
    );
    assert_eq!(v["width"], 64);
    assert_eq!(v["materials"][5]["kind"], "glass");
}

#[test]
fn srgb_roundtrip_and_tonemap_bounds() {
    for i in 0..=255u32 {
        let x = i as f32 / 255.0;
        assert!((srgb_oetf(srgb_eotf(x)) - x).abs() < 1e-4);
    }
    let mut prev = -1.0;
    for i in 0..200 {
        let v = i as f32 * 0.1;
        let y = aces_fitted([v; 3])[1];
        assert!((0.0..=1.0).contains(&y));
        assert!(y >= prev - 1e-6, "ACES must be monotonic");
        prev = y;
    }
    let d = display_rgb([4.0, 0.5, -1.0], 0.0, ToneMap::Standard);
    assert!((d[0] - 1.0).abs() < 1e-6, "clipped to white: {}", d[0]);
    assert_eq!(d[2], 0.0);
    let px = resolve_rgba8(&[[2.0, 2.0, 2.0, 4.0]], 0.0, ToneMap::Standard);
    assert_eq!(px, vec![188, 188, 188, 255]);
}

#[test]
fn metrics_are_sane() {
    let a = vec![100u8; 30 * 30 * 3];
    let s = compare_rgb8(&a, &a, 30, 30).unwrap();
    assert_eq!(s.mse, 0.0);
    assert_eq!(s.psnr_db, PSNR_CAP_DB);
    assert!((s.energy_ratio - 1.0).abs() < 1e-12);
    let b = vec![110u8; 30 * 30 * 3];
    let s = compare_rgb8(&a, &b, 30, 30).unwrap();
    let expected = 10.0 * (1.0 / (10.0f64 / 255.0).powi(2)).log10();
    assert!((s.psnr_db - expected).abs() < 1e-9);
    assert!(s.energy_ratio < 1.0);
    assert!(compare_rgb8(&a, &b[1..], 30, 30).is_err());
    let heat = diff_heatmap(&a, &a, 30, 30, 4.0).unwrap();
    assert!(heat.iter().all(|&x| x == 0));
}
