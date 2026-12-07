use super::*;
use solis_core::glam::Vec3;
use solis_core::primitives::{oriented_box, BoxSpec};
use solis_core::scene::{Camera, Scene};

pub(crate) fn editor() -> Editor {
    let cube = |name: &str, x: f32| {
        let spec = BoxSpec {
            center: Vec3::new(x, 0.0, 0.0),
            half: Vec3::splat(0.5),
            yaw_deg: 0.0,
            open_bottom: false,
        };
        oriented_box(name, &spec, 0)
    };
    Editor::new(Scene {
        meshes: vec![cube("left", -1.0), cube("right", 1.0)],
        materials: vec![Material::diffuse("m", Vec3::splat(0.5))],
        camera: Camera {
            position: Vec3::new(0.0, 0.0, 6.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            vfov_deg: 40.0,
        },
        environment: Vec3::ZERO,
        textures: Vec::new(),
    })
}

fn by_name(name: &str) -> MaterialPreset {
    MATERIAL_PRESETS
        .iter()
        .copied()
        .find(|p| p.name == name)
        .unwrap_or(MATERIAL_PRESETS[0])
}

#[test]
fn presets_have_expected_params() {
    assert_eq!(MATERIAL_PRESETS.len(), 6);
    let glass = by_name("Clear Glass");
    assert_eq!(
        (glass.transmission, glass.ior, glass.roughness),
        (1.0, 1.5, 0.0)
    );
    let chrome = by_name("Chrome");
    assert_eq!((chrome.metallic, chrome.roughness), (1.0, 0.05));
    assert!(chrome.base.iter().all(|&c| c >= 0.9));
    let brushed = by_name("Brushed Metal");
    assert_eq!((brushed.metallic, brushed.roughness), (1.0, 0.35));
    let ceramic = by_name("Ceramic");
    assert_eq!(
        (ceramic.metallic, ceramic.roughness, ceramic.ior),
        (0.0, 0.15, 1.5)
    );
    assert_eq!(by_name("Matte Plastic").roughness, 0.6);
    let wood = by_name("Warm Wood");
    assert_eq!(wood.base, [0.42, 0.24, 0.12]);
    assert_eq!(wood.roughness, 0.55);
    for p in MATERIAL_PRESETS {
        let all = [p.metallic, p.roughness, p.transmission];
        assert!(all.iter().all(|v| (0.0..=1.0).contains(v)), "{}", p.name);
        assert!(p.ior >= 1.0 && p.base.iter().all(|c| (0.0..=1.0).contains(c)));
    }
}

#[test]
fn each_preset_applies_and_undoes() {
    for p in MATERIAL_PRESETS {
        let mut ed = editor();
        assert!(!ed.apply_material_preset(&p), "no selection");
        ed.selected = Some(1);
        let original = ed.graph.materials[0].clone();
        assert!(ed.apply_material_preset(&p));
        let m = &ed.graph.materials[0];
        assert_eq!(m.kind, MaterialKind::Principled);
        assert_eq!(m.albedo, Vec3::from(p.base));
        assert_eq!((m.metallic, m.roughness), (p.metallic, p.roughness));
        assert_eq!((m.transmission, m.ior), (p.transmission, p.ior));
        assert_eq!(m.name, original.name);
        assert_eq!(ed.history.undo_len(), 1);
        assert!(ed.undo());
        assert_eq!(ed.graph.materials[0], original, "{}", p.name);
        assert!(ed.redo());
        assert_eq!(ed.graph.materials[0].roughness, p.roughness);
    }
}

#[test]
fn ui_frame_commit_does_not_duplicate_preset_step() {
    let mut ed = editor();
    ed.selected = Some(0);
    let before = ed.graph.edit_state();
    ed.apply_material_preset(&by_name("Chrome"));
    ed.commit(before);
    assert_eq!(ed.history.undo_len(), 1);
}
