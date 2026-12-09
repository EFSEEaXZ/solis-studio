//! glTF 2.0 round-trip tests for rigged, skinned and animated `.glb` export: validates
//! `skins`, `inverseBindMatrices` (column-major), `JOINTS_0`, `WEIGHTS_0`, `animations`
//! (`samplers` + `channels`), 4-byte bufferView alignment, accessor min/max and UV/textures.

use glam::{Mat4, Vec3};
use solis_core::graph::Transform;
use solis_core::scene::{Material, Texture};
use solis_gamedev::{export_animated_glb, unwrap_uv, UvConfig};
use solis_model::{mesh_csg, Blend, Csg, Primitive, Xform};
use solis_rig::{auto_skin, generate_starter_clips, RigPreset, Skeleton, SkinConfig};

fn small_humanoid() -> Result<solis_core::scene::Mesh, String> {
    let prim = |shape: Primitive, at: [f32; 3]| Csg::prim(shape, Xform::at(at));
    let round = |r: f32| Blend::Round { radius: r };
    let torso = prim(
        Primitive::Capsule {
            radius: 0.13,
            height: 0.45,
        },
        [0.0, 1.1, 0.0],
    );
    let head = prim(Primitive::Sphere { radius: 0.11 }, [0.0, 1.56, 0.0]);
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
                rotation_deg: [0.0, 0.0, s * 55.0],
                scale: 1.0,
            },
        )
    };
    let csg = torso
        .union(head, round(0.02))
        .union(leg(1.0), round(0.02))
        .union(leg(-1.0), round(0.02))
        .union(arm(1.0), round(0.02))
        .union(arm(-1.0), round(0.02));
    mesh_csg("Golem", &csg, 0.04, 0)
}

#[test]
fn animated_glb_roundtrips_with_strict_gltf2_compliance() {
    let raw = small_humanoid().unwrap();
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
    let clips = generate_starter_clips(&skel);

    let tex = Texture {
        name: "albedo".to_owned(),
        width: 4,
        height: 4,
        srgb: true,
        rgba8: vec![200u8; 4 * 4 * 4],
    };
    let mut mat = Material::principled("GolemMat", Vec3::splat(0.7), 0.1, 0.6);
    mat.base_tex = Some(0);

    let bytes = export_animated_glb(
        &uv_mesh,
        &mat,
        &[tex],
        &skel,
        &weights,
        &clips,
        Transform::default(),
        None,
    )
    .unwrap();

    // 1. Validate GLB binary header and chunk alignment.
    assert_eq!(&bytes[0..4], b"glTF");
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let total_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    assert_eq!(version, 2);
    assert_eq!(total_len, bytes.len());
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    assert_eq!(json_len % 4, 0);
    assert_eq!(&bytes[16..20], b"JSON");

    let json_val: serde_json::Value = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();
    // Every bufferView must be 4-byte aligned.
    for bv in json_val["bufferViews"].as_array().unwrap() {
        let off = bv["byteOffset"].as_u64().unwrap();
        assert_eq!(off % 4, 0, "bufferView byteOffset {off} not 4-byte aligned");
    }

    // 2. Parse with strict `gltf` crate and verify skins, JOINTS_0, WEIGHTS_0, IBMs & animations.
    let (doc, buffers, images) = gltf::import_slice(&bytes).unwrap();
    assert_eq!(images.len(), 1);
    assert_eq!(doc.meshes().count(), 1);
    assert_eq!(doc.skins().count(), 1);
    assert_eq!(doc.animations().count(), 3);

    // Verify skinned mesh primitive attributes.
    let mesh = doc.meshes().next().unwrap();
    let prim = mesh.primitives().next().unwrap();
    let reader = prim.reader(|b| Some(&buffers[b.index()].0));
    let pos_count = reader.read_positions().unwrap().count();
    assert_eq!(pos_count, uv_mesh.positions.len());
    assert!(reader.read_normals().is_some());
    assert!(reader.read_tex_coords(0).is_some());
    assert!(reader.read_tangents().is_some());

    let read_joints: Vec<[u16; 4]> = reader.read_joints(0).unwrap().into_u16().collect();
    let read_weights: Vec<[f32; 4]> = reader.read_weights(0).unwrap().into_f32().collect();
    assert_eq!(read_joints, weights.joints);
    assert_eq!(read_weights.len(), weights.weights.len());
    for (a, b) in read_weights.iter().zip(weights.weights.iter()) {
        for c in 0..4 {
            assert!((a[c] - b[c]).abs() < 1e-6);
        }
    }

    // Verify skin joints & inverse bind matrices (column-major match + no bufferView target).
    let skin = doc.skins().next().unwrap();
    assert_eq!(skin.joints().count(), skel.joints.len());
    let ibm_acc = skin.inverse_bind_matrices().unwrap();
    assert!(
        ibm_acc.view().unwrap().target().is_none(),
        "inverseBindMatrices bufferView must not specify target"
    );
    let skin_reader = skin.reader(|b| Some(&buffers[b.index()].0));
    let read_ibms: Vec<Mat4> = skin_reader
        .read_inverse_bind_matrices()
        .unwrap()
        .map(|m| Mat4::from_cols_array_2d(&m))
        .collect();
    assert_eq!(read_ibms.len(), skel.joints.len());
    for (i, (got, exp)) in read_ibms
        .iter()
        .zip(skel.joints.iter().map(|j| j.inverse_bind_matrix))
        .enumerate()
    {
        let err = (*got - exp)
            .to_cols_array()
            .into_iter()
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        assert!(err < 1e-5, "IBM mismatch on joint {i}: err={err}");
    }

    // Verify every animation sampler has valid min/max on input and NO bufferView target.
    for anim in doc.animations() {
        assert!(anim.channels().count() > 0);
        for ch in anim.channels() {
            let sampler = ch.sampler();
            let input = sampler.input();
            assert!(
                input.min().is_some() && input.max().is_some(),
                "animation input accessor missing min/max"
            );
            assert!(
                input.view().unwrap().target().is_none(),
                "animation input bufferView must not specify target"
            );
            assert!(
                sampler.output().view().unwrap().target().is_none(),
                "animation output bufferView must not specify target"
            );
            let ch_reader = ch.reader(|b| Some(&buffers[b.index()].0));
            let inputs: Vec<f32> = ch_reader.read_inputs().unwrap().collect();
            assert!(!inputs.is_empty());
            for w in inputs.windows(2) {
                assert!(w[1] >= w[0], "animation times not monotonic");
            }
            assert!(ch_reader.read_outputs().is_some());
        }
    }
}

#[test]
fn animated_glb_guards_multi_root_skeleton_and_non_monotonic_times() {
    let mesh = small_humanoid().unwrap();
    let multi = Skeleton::from_world_joints(
        "MultiRoot",
        RigPreset::Chain,
        &[
            ("RootA", None, Vec3::new(-0.1, 0.5, 0.0)),
            ("RootB", None, Vec3::new(0.1, 0.5, 0.0)),
        ],
    )
    .unwrap();
    let (weights, _) = auto_skin(&mesh, &multi, &SkinConfig::default()).unwrap();
    let mat = Material::principled("M", Vec3::splat(0.5), 0.0, 0.5);

    // Multi-root skin must omit `skin.skeleton` per glTF 2.0 spec.
    let bytes = export_animated_glb(
        &mesh,
        &mat,
        &[],
        &multi,
        &weights,
        &[],
        Transform::default(),
        None,
    )
    .unwrap();
    let (doc, _, _) = gltf::import_slice(&bytes).unwrap();
    assert!(doc.skins().next().unwrap().skeleton().is_none());

    // Non-monotonic animation timestamps must fail cleanly instead of writing invalid glTF.
    let mut bad_clip = solis_rig::AnimationClip::new("Bad", 1.0, false);
    bad_clip.channels.push(solis_rig::AnimChannel {
        joint: 0,
        target: solis_rig::ChannelTarget::Translation,
        interpolation: solis_rig::Interpolation::Linear,
        times: vec![0.5, 0.1],
        values: solis_rig::ChannelValues::Vec3(vec![Vec3::ZERO, Vec3::Y]),
    });
    assert!(export_animated_glb(
        &mesh,
        &mat,
        &[],
        &multi,
        &weights,
        &[bad_clip],
        Transform::default(),
        None,
    )
    .is_err());
}
