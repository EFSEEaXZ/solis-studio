//! Tests for facial blendshapes (`MorphSet`), UV-seam welding, `morph -> skinning`
//! order, Mixamo/VRM/Solis bone normalization and cross-proportion T/A-pose retargeting.

#![allow(clippy::unwrap_used)]

use std::collections::HashMap;

use glam::{Quat, Vec2, Vec3};
use solis_core::scene::Mesh;
use solis_model::{mesh_csg, Blend, Csg, Primitive, Xform};
use solis_rig::{
    auto_skin, generate_facial_blendshapes, map_skeleton_bones, normalize_bone_name, retarget_clip,
    skin_mesh_with_morphs, AnimationClip, Interpolation, Joint, RetargetConfig, RigPreset,
    Skeleton, SkinConfig, SkinMode, FACIAL_TARGET_NAMES,
};

fn small_humanoid_with_split_seam() -> Mesh {
    let torso = Csg::prim(
        Primitive::Capsule {
            radius: 0.13,
            height: 0.44,
        },
        Xform::at([0.0, 1.1, 0.0]),
    );
    let head = Csg::prim(
        Primitive::Sphere { radius: 0.12 },
        Xform::at([0.0, 1.58, 0.0]),
    );
    let leg = |s: f32| {
        Csg::prim(
            Primitive::Capsule {
                radius: 0.06,
                height: 0.72,
            },
            Xform::at([s * 0.11, 0.42, 0.0]),
        )
    };
    let arm = |s: f32| {
        Csg::prim(
            Primitive::Capsule {
                radius: 0.05,
                height: 0.44,
            },
            Xform {
                translation: [s * 0.34, 1.2, 0.0],
                rotation_deg: [0.0, 0.0, s * 48.0],
                scale: 1.0,
            },
        )
    };
    let mut mesh = mesh_csg(
        "Char",
        &torso
            .union(head, Blend::Round { radius: 0.02 })
            .union(leg(1.0), Blend::Round { radius: 0.02 })
            .union(leg(-1.0), Blend::Round { radius: 0.02 })
            .union(arm(1.0), Blend::Round { radius: 0.02 })
            .union(arm(-1.0), Blend::Round { radius: 0.02 }),
        0.04,
        0,
    )
    .unwrap();

    // Duplicate a front-face head vertex as an explicit UV-seam split vertex at identical XYZ.
    let face_vi = mesh
        .positions
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| (a.y + a.z).total_cmp(&(b.y + b.z)))
        .map(|(i, _)| i)
        .unwrap();
    let split_vi = mesh.positions.len() as u32;
    mesh.positions.push(mesh.positions[face_vi]);
    if let Some(ns) = &mut mesh.normals {
        ns.push(ns[face_vi]);
    }
    mesh.uvs = Some(vec![Vec2::ZERO; mesh.positions.len()]);
    if let Some(uvs) = &mut mesh.uvs {
        uvs[split_vi as usize] = Vec2::ONE;
    }
    // Rebind one triangle using `face_vi` to `split_vi` so both share the exact 3D point.
    for tri in mesh.indices.as_chunks_mut::<3>().0 {
        if let Some(slot) = tri.iter_mut().find(|&&mut idx| idx as usize == face_vi) {
            *slot = split_vi;
            break;
        }
    }
    mesh
}

#[test]
fn blendshapes_weld_uv_seams_and_deform_before_skinning() {
    let mesh = small_humanoid_with_split_seam();
    let skel = Skeleton::auto_fit(&mesh, RigPreset::Humanoid).unwrap();
    let (weights, _) = auto_skin(&mesh, &skel, &SkinConfig::default()).unwrap();
    let mut morphs = generate_facial_blendshapes(&mesh, &skel).unwrap();

    assert_eq!(morphs.targets.len(), 8);
    for (i, name) in FACIAL_TARGET_NAMES.iter().enumerate() {
        assert_eq!(morphs.targets[i].name, *name);
        let max_d = morphs.targets[i]
            .position_deltas
            .iter()
            .map(|d| d.length())
            .fold(0.0f32, f32::max);
        assert!(max_d > 1e-4, "morph '{name}' produced zero deformation");
    }

    // Check split seam vertex (last index) has identical position_delta & normal_delta.
    let split_idx = mesh.positions.len() - 1;
    let orig_idx = mesh
        .positions
        .iter()
        .position(|&p| (p - mesh.positions[split_idx]).length() < 1e-6)
        .unwrap();
    assert_ne!(orig_idx, split_idx);
    for t in &morphs.targets {
        assert!(
            (t.position_deltas[orig_idx] - t.position_deltas[split_idx]).length() < 1e-6,
            "UV seam split in '{}' position_deltas",
            t.name
        );
        assert!(
            (t.normal_deltas[orig_idx] - t.normal_deltas[split_idx]).length() < 1e-6,
            "UV seam split in '{}' normal_deltas",
            t.name
        );
    }

    // Apply JawOpen + Smile while turning Head joint 35 deg around Y.
    morphs.weights[2] = 0.85; // JawOpen
    morphs.weights[3] = 0.70; // Smile
    let mut pose = skel.rest_pose();
    let head_j = skel.find_joint("Head").unwrap();
    pose.rotations[head_j] = Quat::from_rotation_y(35.0f32.to_radians());

    let posed_morph = skin_mesh_with_morphs(
        &mesh,
        Some(&morphs),
        None,
        &skel,
        &weights,
        &pose,
        SkinMode::DualQuaternion,
    )
    .unwrap();
    let posed_only = skin_mesh_with_morphs(
        &mesh,
        None,
        None,
        &skel,
        &weights,
        &pose,
        SkinMode::DualQuaternion,
    )
    .unwrap();

    for p in &posed_morph.positions {
        assert!(p.is_finite());
    }
    let diff = posed_morph
        .positions
        .iter()
        .zip(posed_only.positions.iter())
        .map(|(a, b)| (*a - *b).length())
        .fold(0.0f32, f32::max);
    assert!(diff > 0.01, "morph + skinning did not move face vertices");
}

#[test]
fn bone_mapping_handles_mixamo_vrm_unity_and_solis() {
    assert_eq!(normalize_bone_name("mixamorig:Hips"), "Hips");
    assert_eq!(normalize_bone_name("mixamorig:LeftUpLeg"), "UpperLeg.L");
    assert_eq!(normalize_bone_name("mixamorig1:RightForeArm"), "LowerArm.R");
    assert_eq!(normalize_bone_name("mixamorig2_Hips"), "Hips");
    assert_eq!(normalize_bone_name("def_l_thigh"), "UpperLeg.L");
    assert_eq!(normalize_bone_name("J_Bip_L_UpperArm"), "UpperArm.L");
    assert_eq!(normalize_bone_name("J_Bip_C_Chest"), "Chest");
    assert_eq!(normalize_bone_name("LeftLowerLeg"), "LowerLeg.L");
    assert_eq!(normalize_bone_name("thigh_r"), "UpperLeg.R");

    let t_pose_src = Skeleton::from_world_joints(
        "MixamoSource",
        RigPreset::Humanoid,
        &[
            ("mixamorig:Hips", None, Vec3::new(0.0, 1.0, 0.0)),
            ("mixamorig:Spine", Some(0), Vec3::new(0.0, 1.25, 0.0)),
            ("mixamorig:Spine2", Some(1), Vec3::new(0.0, 1.48, 0.0)),
            ("mixamorig:Neck", Some(2), Vec3::new(0.0, 1.62, 0.0)),
            ("mixamorig:Head", Some(3), Vec3::new(0.0, 1.76, 0.0)),
            ("mixamorig:LeftArm", Some(2), Vec3::new(0.22, 1.54, 0.0)),
            ("mixamorig:LeftForeArm", Some(5), Vec3::new(0.52, 1.54, 0.0)),
            ("mixamorig:LeftHand", Some(6), Vec3::new(0.78, 1.54, 0.0)),
            ("mixamorig:LeftUpLeg", Some(0), Vec3::new(0.11, 0.96, 0.0)),
            ("mixamorig:LeftLeg", Some(8), Vec3::new(0.11, 0.50, 0.0)),
            ("mixamorig:LeftFoot", Some(9), Vec3::new(0.11, 0.08, 0.0)),
        ],
    )
    .unwrap();

    let mesh = small_humanoid_with_split_seam();
    let target = Skeleton::auto_fit(&mesh, RigPreset::Humanoid).unwrap();
    let pairs = map_skeleton_bones(&t_pose_src, &target, &HashMap::new());
    assert!(pairs.len() >= 11, "mapped only {} bones", pairs.len());
}

#[test]
fn retarget_scales_hip_translation_and_aligns_t_pose_to_a_pose() {
    // Tall 2.0m T-pose source skeleton (arms horizontal along +/-X).
    let tall_t = Skeleton::from_world_joints(
        "TallT",
        RigPreset::Humanoid,
        &[
            ("mixamorig:Hips", None, Vec3::new(0.0, 1.0, 0.0)),
            ("mixamorig:Spine", Some(0), Vec3::new(0.0, 1.3, 0.0)),
            ("mixamorig:Spine2", Some(1), Vec3::new(0.0, 1.6, 0.0)),
            ("mixamorig:LeftArm", Some(2), Vec3::new(0.24, 1.66, 0.0)),
            ("mixamorig:LeftForeArm", Some(3), Vec3::new(0.58, 1.66, 0.0)),
            ("mixamorig:LeftHand", Some(4), Vec3::new(0.88, 1.66, 0.0)),
            ("mixamorig:RightArm", Some(2), Vec3::new(-0.24, 1.66, 0.0)),
            (
                "mixamorig:RightForeArm",
                Some(6),
                Vec3::new(-0.58, 1.66, 0.0),
            ),
            ("mixamorig:RightHand", Some(7), Vec3::new(-0.88, 1.66, 0.0)),
            ("mixamorig:LeftUpLeg", Some(0), Vec3::new(0.12, 0.95, 0.0)),
            ("mixamorig:LeftLeg", Some(9), Vec3::new(0.12, 0.50, 0.0)),
            ("mixamorig:LeftFoot", Some(10), Vec3::new(0.12, 0.05, 0.0)),
            ("mixamorig:RightUpLeg", Some(0), Vec3::new(-0.12, 0.95, 0.0)),
            ("mixamorig:RightLeg", Some(12), Vec3::new(-0.12, 0.50, 0.0)),
            ("mixamorig:RightFoot", Some(13), Vec3::new(-0.12, 0.05, 0.0)),
        ],
    )
    .unwrap();

    // Short 1.0m A-pose target skeleton (arms angled down 45 deg).
    let short_a = Skeleton::from_world_joints(
        "ShortA",
        RigPreset::Humanoid,
        &[
            ("Hips", None, Vec3::new(0.0, 0.50, 0.0)),
            ("Spine", Some(0), Vec3::new(0.0, 0.65, 0.0)),
            ("Chest", Some(1), Vec3::new(0.0, 0.80, 0.0)),
            ("UpperArm.L", Some(2), Vec3::new(0.12, 0.83, 0.0)),
            ("LowerArm.L", Some(3), Vec3::new(0.24, 0.71, 0.0)),
            ("Hand.L", Some(4), Vec3::new(0.36, 0.59, 0.0)),
            ("UpperArm.R", Some(2), Vec3::new(-0.12, 0.83, 0.0)),
            ("LowerArm.R", Some(6), Vec3::new(-0.24, 0.71, 0.0)),
            ("Hand.R", Some(7), Vec3::new(-0.36, 0.59, 0.0)),
            ("UpperLeg.L", Some(0), Vec3::new(0.06, 0.48, 0.0)),
            ("LowerLeg.L", Some(9), Vec3::new(0.06, 0.25, 0.0)),
            ("Foot.L", Some(10), Vec3::new(0.06, 0.025, 0.0)),
            ("UpperLeg.R", Some(0), Vec3::new(-0.06, 0.48, 0.0)),
            ("LowerLeg.R", Some(12), Vec3::new(-0.06, 0.25, 0.0)),
            ("Foot.R", Some(13), Vec3::new(-0.06, 0.025, 0.0)),
        ],
    )
    .unwrap();

    // Source clip lowers arms -50 deg from T-pose (natural arms at sides) and hops +0.20m.
    let mut clip = AnimationClip::new("Walk", 1.0, true);
    clip.set_translation_key(0, 0.0, Vec3::new(0.0, 1.0, 0.0), Interpolation::Linear)
        .unwrap();
    clip.set_translation_key(0, 0.5, Vec3::new(0.0, 1.20, 0.20), Interpolation::Linear)
        .unwrap();
    clip.set_translation_key(0, 1.0, Vec3::new(0.0, 1.0, 0.40), Interpolation::Linear)
        .unwrap();
    let arm_down = Quat::from_rotation_z(-50.0f32.to_radians());
    clip.set_rotation_key(3, 0.0, arm_down, Interpolation::Linear)
        .unwrap();
    clip.set_rotation_key(3, 1.0, arm_down, Interpolation::Linear)
        .unwrap();

    let (retargeted, stats) = retarget_clip(
        &tall_t,
        &clip,
        &short_a,
        &RetargetConfig {
            foot_lock: true,
            ground_y: 0.0,
            ..Default::default()
        },
    )
    .unwrap();

    // Hip ratio is ~0.475 / 0.95 = 0.5.
    assert!(
        (stats.hip_scale - 0.5).abs() < 0.05,
        "hip_scale={}",
        stats.hip_scale
    );
    let pose_mid = retargeted.sample(&short_a, 0.5);
    let world_mid = short_a.world_pose_positions(&pose_mid);
    // Left arm should point downward & outward (+X, -Y), NOT inward into torso (-X)!
    let arm_dir = (world_mid[4] - world_mid[3]).normalize();
    assert!(
        arm_dir.x > 0.3 && arm_dir.y < -0.3,
        "retargeted T->A arm direction wrong: {arm_dir:?}"
    );
    // Scaled forward translation near end of clip (t=0.999 before loop wrap) should be ~0.20m.
    let pose_end = retargeted.sample(&short_a, 0.999);
    assert!(
        (pose_end.translations[0].z - 0.20).abs() < 0.05,
        "got z={}",
        pose_end.translations[0].z
    );
    assert!(stats.min_foot_y >= -1e-3);

    // Zero-hip-height source must not divide by zero / produce NaN.
    let mut flat_src = tall_t.clone();
    for j in &mut flat_src.joints {
        j.rest_translation.y = 0.0;
    }
    flat_src.recompute_inverse_bind_matrices().unwrap();
    let (safe_clip, safe_stats) =
        retarget_clip(&flat_src, &clip, &short_a, &RetargetConfig::default()).unwrap();
    assert!(safe_stats.hip_scale.is_finite());
    assert!(safe_clip.sample(&short_a, 0.5).translations[0].is_finite());
}

#[test]
fn morph_weights_animation_channel_samples_linearly() {
    let mut clip = AnimationClip::new("Talk", 1.0, true);
    clip.set_morph_weights_key(0.0, &[0.0, 0.0], Interpolation::Linear)
        .unwrap();
    clip.set_morph_weights_key(0.5, &[1.0, 0.4], Interpolation::Linear)
        .unwrap();
    clip.set_morph_weights_key(1.0, &[0.0, 0.8], Interpolation::Linear)
        .unwrap();
    let w = clip.sample_morph_weights(0.25).unwrap();
    assert!((w[0] - 0.5).abs() < 1e-5);
    assert!((w[1] - 0.2).abs() < 1e-5);
}

#[test]
fn retarget_handles_centimetre_armature_scale_001_without_blowing_up_hips() {
    let mut cm_src = Skeleton {
        name: "ScaledMixamo".to_owned(),
        preset: RigPreset::Humanoid,
        joints: vec![
            Joint {
                name: "Armature".to_owned(),
                parent: None,
                rest_translation: Vec3::ZERO,
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::splat(0.01),
                inverse_bind_matrix: glam::Mat4::IDENTITY,
            },
            Joint {
                name: "mixamorig:Hips".to_owned(),
                parent: Some(0),
                rest_translation: Vec3::new(0.0, 100.0, 0.0),
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::ONE,
                inverse_bind_matrix: glam::Mat4::IDENTITY,
            },
            Joint {
                name: "mixamorig:LeftUpLeg".to_owned(),
                parent: Some(1),
                rest_translation: Vec3::new(10.0, -5.0, 0.0),
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::ONE,
                inverse_bind_matrix: glam::Mat4::IDENTITY,
            },
            Joint {
                name: "mixamorig:LeftFoot".to_owned(),
                parent: Some(2),
                rest_translation: Vec3::new(0.0, -90.0, 0.0),
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::ONE,
                inverse_bind_matrix: glam::Mat4::IDENTITY,
            },
        ],
    };
    cm_src.recompute_inverse_bind_matrices().unwrap();

    let target = Skeleton::from_world_joints(
        "Target",
        RigPreset::Humanoid,
        &[
            ("Hips", None, Vec3::new(0.0, 0.95, 0.0)),
            ("UpperLeg.L", Some(0), Vec3::new(0.10, 0.90, 0.0)),
            ("Foot.L", Some(1), Vec3::new(0.10, 0.05, 0.0)),
        ],
    )
    .unwrap();

    let mut clip = AnimationClip::new("CmWalk", 1.0, false);
    clip.set_translation_key(1, 0.0, Vec3::new(0.0, 100.0, 0.0), Interpolation::Linear)
        .unwrap();
    // +50 cm forward = +0.50 m in world space!
    clip.set_translation_key(1, 1.0, Vec3::new(0.0, 100.0, 50.0), Interpolation::Linear)
        .unwrap();

    let (out, stats) = retarget_clip(
        &cm_src,
        &clip,
        &target,
        &RetargetConfig {
            foot_lock: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!((stats.hip_scale - 0.947).abs() < 0.05);
    let end_p = out.sample(&target, 1.0).translations[0];
    assert!(
        (end_p.z - 0.474).abs() < 0.05,
        "Armature 0.01 scale blew up translation: {end_p:?}"
    );
}
