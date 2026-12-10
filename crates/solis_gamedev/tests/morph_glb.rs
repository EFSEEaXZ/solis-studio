//! Roundtrip glTF 2.0 compliance tests for morph targets (`primitives[].targets`,
//! `mesh.weights`, `extras.targetNames`) and `path: "weights"` animation channels alongside
//! skins, sockets, PBR textures and `-colonly` colliders.

#![allow(clippy::unwrap_used)]

use glam::Vec3;
use serde_json::Value;
use solis_core::graph::Transform;
use solis_core::scene::{Material, Mesh};
use solis_gamedev::{export_game_prefab_glb, unwrap_uv, GamePrefabInput, UvConfig};
use solis_model::{mesh_csg, Blend, Csg, Primitive, Xform};
use solis_phys::{generate_collision_proxies, ColliderKind, DecomposeConfig, TriMesh};
use solis_rig::{
    auto_skin, default_sockets_for, generate_facial_blendshapes, generate_starter_clips,
    import_glb_animations_slice, Interpolation, RigPreset, Skeleton, SkinConfig,
};

fn small_humanoid() -> Mesh {
    let prim = |shape: Primitive, at: [f32; 3]| Csg::prim(shape, Xform::at(at));
    let round = |r: f32| Blend::Round { radius: r };
    let torso = prim(
        Primitive::Capsule {
            radius: 0.13,
            height: 0.45,
        },
        [0.0, 1.1, 0.0],
    );
    let head = prim(Primitive::Sphere { radius: 0.12 }, [0.0, 1.56, 0.0]);
    let leg = |s: f32| {
        prim(
            Primitive::Capsule {
                radius: 0.065,
                height: 0.72,
            },
            [s * 0.11, 0.42, 0.0],
        )
    };
    let arm = |s: f32| {
        Csg::prim(
            Primitive::Capsule {
                radius: 0.05,
                height: 0.45,
            },
            Xform {
                translation: [s * 0.34, 1.2, 0.0],
                rotation_deg: [0.0, 0.0, s * 48.0],
                scale: 1.0,
            },
        )
    };
    mesh_csg(
        "Char",
        &torso
            .union(head, round(0.02))
            .union(leg(1.0), round(0.02))
            .union(leg(-1.0), round(0.02))
            .union(arm(1.0), round(0.02))
            .union(arm(-1.0), round(0.02)),
        0.04,
        0,
    )
    .unwrap()
}

#[test]
fn character_glb_roundtrips_morph_targets_weights_animation_and_skin() {
    let raw = small_humanoid();
    let (uv_mesh, _) = unwrap_uv(
        &raw,
        &UvConfig {
            texture_size: 256,
            margin_px: 2,
            angle_limit_deg: 55.0,
        },
    )
    .unwrap();
    let skel = Skeleton::auto_fit(&uv_mesh, RigPreset::Humanoid).unwrap();
    let (weights, _) = auto_skin(&uv_mesh, &skel, &SkinConfig::default()).unwrap();
    let mut morphs = generate_facial_blendshapes(&uv_mesh, &skel).unwrap();
    morphs.weights[2] = 0.65;
    morphs.weights[3] = 0.40;

    let mut clips = generate_starter_clips(&skel);
    clips[0]
        .set_morph_weights_key(0.0, &[0.0; 8], Interpolation::Linear)
        .unwrap();
    clips[0]
        .set_morph_weights_key(
            0.5,
            &[0.0, 0.0, 0.9, 0.8, 0.0, 0.3, 0.0, 0.4],
            Interpolation::Linear,
        )
        .unwrap();
    clips[0]
        .set_morph_weights_key(1.0, &[0.0; 8], Interpolation::Linear)
        .unwrap();

    let sockets = default_sockets_for(&skel);
    let tm = TriMesh::new(uv_mesh.positions.clone(), uv_mesh.indices.clone());
    let (colliders, _) = generate_collision_proxies(
        "Char",
        &tm,
        &DecomposeConfig {
            kind: ColliderKind::Capsule,
            max_hulls: 1,
            max_verts_per_hull: 24,
            min_thickness: 0.004,
        },
    )
    .unwrap();

    let mat = Material::principled("CharMat", Vec3::splat(0.65), 0.1, 0.45);
    let bytes = export_game_prefab_glb(&GamePrefabInput {
        mesh: &uv_mesh,
        material: &mat,
        textures: &[],
        skeleton: Some(&skel),
        weights: Some(&weights),
        morphs: Some(&morphs),
        clips: &clips,
        sockets: &sockets,
        attachments: &[],
        colliders: &colliders,
        transform: Transform::default(),
        camera: None,
    })
    .unwrap();

    // Verify raw glTF JSON chunk for morph targets, min/max bounds, targetNames & weights channel.
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let root: Value = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();
    let mesh0 = &root["meshes"][0];
    let targets = mesh0["primitives"][0]["targets"].as_array().unwrap();
    assert_eq!(targets.len(), 8);
    assert_eq!(mesh0["weights"].as_array().unwrap().len(), 8);
    assert_eq!(mesh0["extras"]["targetNames"].as_array().unwrap().len(), 8);
    for t in targets {
        let p_acc = t["POSITION"].as_u64().unwrap() as usize;
        let acc = &root["accessors"][p_acc];
        assert_eq!(
            acc["count"].as_u64().unwrap(),
            uv_mesh.positions.len() as u64
        );
        assert!(acc.get("min").is_some() && acc.get("max").is_some());
        let bv_idx = acc["bufferView"].as_u64().unwrap() as usize;
        assert_eq!(root["bufferViews"][bv_idx]["target"].as_u64(), Some(34962));
    }

    // Verify `gltf` crate import and our `import_glb_animations_slice` loader both see it.
    let (doc, buffers, _) = gltf::import_slice(&bytes).unwrap();
    let prim0 = doc.meshes().next().unwrap().primitives().next().unwrap();
    assert_eq!(prim0.morph_targets().count(), 8);
    let reader = prim0.reader(|b| Some(&buffers[b.index()].0));
    let mut mt_count = 0usize;
    for (pos_it, norm_it, _) in reader.read_morph_targets() {
        let pos_d: Vec<[f32; 3]> = pos_it.map(Iterator::collect).unwrap_or_default();
        let norm_d: Vec<[f32; 3]> = norm_it.map(Iterator::collect).unwrap_or_default();
        assert_eq!(pos_d.len(), uv_mesh.positions.len());
        assert_eq!(norm_d.len(), uv_mesh.positions.len());
        mt_count += 1;
    }
    assert_eq!(mt_count, 8);

    let imported = import_glb_animations_slice(&bytes).unwrap();
    assert_eq!(imported.skeleton.joints.len(), skel.joints.len());
    assert_eq!(imported.clips.len(), 3);
    assert_eq!(imported.morph_weights.len(), 8);
    let mw = imported.clips[0].sample_morph_weights(0.5).unwrap();
    assert!((mw[2] - 0.9).abs() < 1e-4);
    assert!((mw[3] - 0.8).abs() < 1e-4);
}
