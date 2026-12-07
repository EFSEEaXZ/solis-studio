use super::*;
use solis_core::primitives::{oriented_box, BoxSpec};
use solis_core::scene::{Camera, Scene};

fn editor() -> Editor {
    let spec = BoxSpec {
        center: Vec3::new(0.0, 0.5, 0.0),
        half: Vec3::splat(0.5),
        yaw_deg: 0.0,
        open_bottom: false,
    };
    Editor::new(Scene {
        meshes: vec![oriented_box("cube", &spec, 0)],
        materials: vec![Material::diffuse("m", Vec3::splat(0.5))],
        camera: Camera {
            position: Vec3::new(0.0, 1.0, 6.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            vfov_deg: 40.0,
        },
        environment: Vec3::ZERO,
        textures: Vec::new(),
    })
}

fn lights(ed: &Editor) -> Vec<&Node> {
    ed.graph
        .nodes
        .iter()
        .filter(|n| is_light(&n.name))
        .collect()
}

#[test]
fn presets_are_finite_and_named() {
    for p in LIGHT_PRESETS {
        assert!(p.env_strength.is_finite() && p.env_strength >= 0.0);
        assert!(!p.lights.is_empty());
        for s in p.lights {
            assert!(s.distance > 1.0 && s.size > 0.0, "{} {}", p.name, s.role);
            assert!(s.radiance.iter().all(|r| r.is_finite() && *r > 0.0));
        }
    }
}

#[test]
fn switching_replaces_previous_lights() {
    let mut ed = editor();
    ed.selected = Some(0);
    let meshes0 = ed.graph.meshes.len();
    let [a, b, c] = LIGHT_PRESETS;
    assert_eq!(ed.apply_light_preset(&a), a.lights.len());
    let after_a = ed.graph.nodes.len();
    assert_eq!(after_a, 1 + a.lights.len());
    let mats_a = ed.graph.materials.len();
    ed.apply_light_preset(&c);
    assert_eq!(lights(&ed).len(), c.lights.len());
    ed.apply_light_preset(&b);
    assert_eq!(lights(&ed).len(), b.lights.len());
    ed.apply_light_preset(&a);
    assert_eq!(
        ed.graph.nodes.len(),
        after_a,
        "count stable when switching back"
    );
    assert_eq!(ed.graph.meshes.len(), meshes0 + 1, "one shared quad mesh");
    // One material per light role across all presets: Key, Fill, Top, Rim, Back.
    assert_eq!(ed.graph.materials.len(), mats_a + 2);
    assert_eq!(ed.selected, Some(0));
    assert_eq!(ed.graph.nodes[0].name, "cube");
    for n in lights(&ed) {
        assert!(n.transform.is_finite(), "{}", n.name);
        let m = &ed.graph.materials[n.material as usize];
        assert!(m.is_emissive() && m.two_sided_emission && m.emission.is_finite());
        assert!(n.transform.position.distance(Vec3::new(0.0, 0.5, 0.0)) > 1.0);
    }
    assert_eq!(ed.graph.environment, Vec3::from(a.background));
}

#[test]
fn light_preset_is_one_undo_step() {
    let mut ed = editor();
    ed.apply_light_preset(&LIGHT_PRESETS[0]);
    ed.apply_light_preset(&LIGHT_PRESETS[1]);
    assert_eq!(ed.history.undo_len(), 2);
    assert!(ed.undo());
    assert_eq!(lights(&ed).len(), LIGHT_PRESETS[0].lights.len());
    assert!(ed.undo());
    assert!(lights(&ed).is_empty());
    assert_eq!(ed.graph.nodes.len(), 1);
}
