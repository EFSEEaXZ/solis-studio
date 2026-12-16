//! Unit and integration tests for `solis_rig`: inverse bind matrices, bone-heat auto-skinning
//! without left/right limb sticking, LBS vs DQS twist preservation and keyframe slerp math.

use glam::{Mat4, Quat, Vec3};
use solis_core::scene::Mesh;
use solis_model::{mesh_csg, Blend, Csg, Primitive, Xform};
use solis_rig::{
    auto_skin, generate_clip, generate_starter_clips, skin_mesh, AnimationClip, Interpolation,
    RigPreset, Skeleton, SkinConfig, SkinMode, StarterClip,
};

fn build_humanoid() -> Result<Mesh, String> {
    let prim = |shape: Primitive, at: [f32; 3]| Csg::prim(shape, Xform::at(at));
    let round = |r: f32| Blend::Round { radius: r };

    let pelvis = prim(
        Primitive::RoundedBox {
            size: [0.24, 0.14, 0.16],
            radius: 0.05,
        },
        [0.0, 0.88, 0.0],
    );
    let torso = prim(
        Primitive::Capsule {
            radius: 0.125,
            height: 0.34,
        },
        [0.0, 1.15, 0.0],
    );
    let shoulders = prim(
        Primitive::RoundedBox {
            size: [0.38, 0.12, 0.16],
            radius: 0.05,
        },
        [0.0, 1.34, 0.0],
    );
    let neck = prim(
        Primitive::Cylinder {
            radius: 0.05,
            height: 0.12,
            bevel: 0.0,
        },
        [0.0, 1.46, 0.0],
    );
    let head = prim(Primitive::Sphere { radius: 0.105 }, [0.0, 1.60, 0.01]);

    // Clearly separated legs (+X left, -X right).
    let leg = |side: f32| {
        let thigh = prim(
            Primitive::Capsule {
                radius: 0.068,
                height: 0.34,
            },
            [side * 0.11, 0.64, 0.0],
        );
        let calf = prim(
            Primitive::Capsule {
                radius: 0.052,
                height: 0.34,
            },
            [side * 0.11, 0.28, 0.0],
        );
        let foot = prim(
            Primitive::RoundedBox {
                size: [0.095, 0.075, 0.21],
                radius: 0.025,
            },
            [side * 0.11, 0.045, 0.05],
        );
        thigh.union(calf, round(0.015)).union(foot, round(0.01))
    };

    // Arms in clean A-pose.
    let arm = |side: f32| {
        let u = Csg::prim(
            Primitive::Capsule {
                radius: 0.052,
                height: 0.24,
            },
            Xform {
                translation: [side * 0.28, 1.26, 0.0],
                rotation_deg: [0.0, 0.0, side * 52.0],
                scale: 1.0,
            },
        );
        let l = Csg::prim(
            Primitive::Capsule {
                radius: 0.044,
                height: 0.24,
            },
            Xform {
                translation: [side * 0.45, 1.12, 0.0],
                rotation_deg: [0.0, 0.0, side * 52.0],
                scale: 1.0,
            },
        );
        let h = prim(Primitive::Sphere { radius: 0.05 }, [side * 0.57, 1.02, 0.0]);
        u.union(l, round(0.012)).union(h, round(0.01))
    };

    let csg = pelvis
        .union(torso, round(0.02))
        .union(shoulders, round(0.02))
        .union(neck, round(0.015))
        .union(head, round(0.015))
        .union(leg(1.0), round(0.015))
        .union(leg(-1.0), round(0.015))
        .union(arm(1.0), round(0.015))
        .union(arm(-1.0), round(0.015));

    mesh_csg("Humanoid", &csg, 0.025, 0)
}

fn assert_orthonormal_ibm(skel: &Skeleton) {
    let world = skel.world_rest_transforms();
    for (j, wm) in skel.joints.iter().zip(world.iter()) {
        let prod = *wm * j.inverse_bind_matrix;
        let diff = (prod - Mat4::IDENTITY)
            .to_cols_array()
            .into_iter()
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        assert!(
            diff < 1e-5,
            "joint '{}' world * IBM != I (max err {diff})",
            j.name
        );
        let rot_cols = [
            j.inverse_bind_matrix.x_axis.truncate(),
            j.inverse_bind_matrix.y_axis.truncate(),
            j.inverse_bind_matrix.z_axis.truncate(),
        ];
        for c in rot_cols {
            assert!(
                (c.length() - 1.0).abs() < 1e-5,
                "IBM rotation column not unit length for '{}'",
                j.name
            );
        }
        assert!(rot_cols[0].dot(rot_cols[1]).abs() < 1e-5);
        assert!(rot_cols[1].dot(rot_cols[2]).abs() < 1e-5);
        assert!(rot_cols[0].dot(rot_cols[2]).abs() < 1e-5);
    }
}

#[test]
fn inverse_bind_matrices_and_move_joint_are_exact() {
    let mesh = build_humanoid().unwrap();
    for preset in RigPreset::ALL {
        let mut skel = Skeleton::auto_fit(&mesh, preset).unwrap();
        assert_orthonormal_ibm(&skel);

        // Moving a non-root joint preserves children and updates IBMs accurately.
        let before = skel.world_rest_positions();
        let target_j = 1.min(skel.joints.len() - 1);
        let moved_pos = before[target_j] + Vec3::new(0.03, 0.02, -0.01);
        skel.move_joint(target_j, moved_pos, false).unwrap();
        assert_orthonormal_ibm(&skel);

        let after = skel.world_rest_positions();
        assert!((after[target_j] - moved_pos).length() < 1e-5);
        for c in skel.children_of(target_j) {
            assert!(
                (after[c] - before[c]).length() < 1e-5,
                "child {c} drifted when move_children=false"
            );
        }
    }
}

#[test]
fn bone_heat_skinning_has_unit_sums_and_no_limb_sticking() {
    let mesh = build_humanoid().unwrap();
    let skel = Skeleton::auto_fit(&mesh, RigPreset::Humanoid).unwrap();
    assert_eq!(skel.joints.len(), 21);

    let (weights, stats) = auto_skin(&mesh, &skel, &SkinConfig::default()).unwrap();
    assert!((stats.min_weight_sum - 1.0).abs() < 1e-5);
    assert!((stats.max_weight_sum - 1.0).abs() < 1e-5);
    assert!(
        stats.visible_seeded_ratio > 0.75,
        "visible ratio too low: {}",
        stats.visible_seeded_ratio
    );

    let left_leg_joints: Vec<u16> = ["UpperLeg.L", "LowerLeg.L", "Foot.L", "Toe.L"]
        .iter()
        .map(|n| skel.find_joint(n).unwrap() as u16)
        .collect();
    let right_leg_joints: Vec<u16> = ["UpperLeg.R", "LowerLeg.R", "Foot.R", "Toe.R"]
        .iter()
        .map(|n| skel.find_joint(n).unwrap() as u16)
        .collect();

    let mut left_verts = 0usize;
    let mut right_verts = 0usize;
    let mut max_cross_bleed = 0.0f32;
    for (vi, &p) in mesh.positions.iter().enumerate() {
        let sum: f32 = weights.weights[vi].iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        for &w in &weights.weights[vi] {
            assert!(w.is_finite() && w >= 0.0);
        }
        // Check mid-thigh to foot vertices strictly below the pelvis crotch (y < 0.72).
        if p.y < 0.72 && p.x > 0.03 {
            left_verts += 1;
            let bleed: f32 = weights.joints[vi]
                .iter()
                .zip(weights.weights[vi].iter())
                .filter(|(j, _)| right_leg_joints.contains(j))
                .map(|(_, &w)| w)
                .sum();
            max_cross_bleed = max_cross_bleed.max(bleed);
        } else if p.y < 0.72 && p.x < -0.03 {
            right_verts += 1;
            let bleed: f32 = weights.joints[vi]
                .iter()
                .zip(weights.weights[vi].iter())
                .filter(|(j, _)| left_leg_joints.contains(j))
                .map(|(_, &w)| w)
                .sum();
            max_cross_bleed = max_cross_bleed.max(bleed);
        }
    }
    assert!(left_verts > 50 && right_verts > 50);
    assert!(
        max_cross_bleed < 0.02,
        "left/right leg weights bled across gap: max_cross_bleed={max_cross_bleed}"
    );
}

#[test]
fn dqs_prevents_candy_wrapper_collapse_and_preserves_rest_pose() {
    // Cylinder along Y with radius 0.1, height 1.0, twisted 180 deg between bottom and top.
    let segs = 24usize;
    let rings = 10usize;
    let radius = 0.1f32;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    for r in 0..=rings {
        let y = r as f32 / rings as f32;
        for s in 0..segs {
            let a = s as f32 / segs as f32 * std::f32::consts::TAU;
            let n = Vec3::new(a.cos(), 0.0, a.sin());
            positions.push(Vec3::new(n.x * radius, y, n.z * radius));
            normals.push(n);
        }
    }
    for r in 0..rings {
        for s in 0..segs {
            let s1 = (s + 1) % segs;
            let a = (r * segs + s) as u32;
            let b = (r * segs + s1) as u32;
            let c = ((r + 1) * segs + s) as u32;
            let d = ((r + 1) * segs + s1) as u32;
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    let cyl = Mesh::new("Cyl", positions, Some(normals), indices, 0);
    let skel = Skeleton::from_world_joints(
        "TwistRig",
        RigPreset::Chain,
        &[
            ("Base", None, Vec3::new(0.0, 0.0, 0.0)),
            ("Tip", Some(0), Vec3::new(0.0, 1.0, 0.0)),
        ],
    )
    .unwrap();

    // Smooth linear blend weights along Y (0.5/0.5 at mid-ring y=0.5).
    let mut w_j = Vec::with_capacity(cyl.positions.len());
    let mut w_w = Vec::with_capacity(cyl.positions.len());
    for &p in &cyl.positions {
        let t = p.y.clamp(0.0, 1.0);
        w_j.push([0, 1, 0, 0]);
        w_w.push([1.0 - t, t, 0.0, 0.0]);
    }
    let weights = solis_rig::SkinWeights {
        joints: w_j,
        weights: w_w,
        joint_count: 2,
    };

    // Rest pose must be exact identity for both LBS and DQS.
    let rest_pose = skel.rest_pose();
    for mode in [SkinMode::LinearBlend, SkinMode::DualQuaternion] {
        let out = skin_mesh(&cyl, &skel, &weights, &rest_pose, mode).unwrap();
        let max_err = cyl
            .positions
            .iter()
            .zip(out.positions.iter())
            .map(|(a, b)| (*a - *b).length())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "{mode:?} rest pose drifted by {max_err}");
    }

    // 170-degree twist around Y at the top joint: LBS collapses mid-ring, DQS preserves radius!
    let mut twist = skel.rest_pose();
    twist.rotations[1] = Quat::from_rotation_y(170.0f32.to_radians());
    let lbs = skin_mesh(&cyl, &skel, &weights, &twist, SkinMode::LinearBlend).unwrap();
    let dqs = skin_mesh(&cyl, &skel, &weights, &twist, SkinMode::DualQuaternion).unwrap();

    let mid_start = (rings / 2) * segs;
    let mid_end = mid_start + segs;
    let avg_rad = |m: &Mesh| -> f32 {
        m.positions[mid_start..mid_end]
            .iter()
            .map(|p| (p.x * p.x + p.z * p.z).sqrt())
            .sum::<f32>()
            / segs as f32
    };
    let r_lbs = avg_rad(&lbs);
    let r_dqs = avg_rad(&dqs);
    assert!(
        r_lbs < radius * 0.25,
        "expected LBS candy-wrapper collapse, got r_lbs={r_lbs}"
    );
    assert!(
        (r_dqs - radius).abs() < 1e-4,
        "DQS must preserve full radius {radius}, got {r_dqs}"
    );

    // Normals remain unit-length and radial on DQS.
    for (p, n) in dqs
        .positions
        .iter()
        .zip(dqs.normals.as_ref().unwrap().iter())
    {
        assert!((n.length() - 1.0).abs() < 1e-4);
        let radial = Vec3::new(p.x, 0.0, p.z).normalize();
        assert!(n.dot(radial) > 0.99, "normal deviated: {n:?} vs {radial:?}");
    }
}

#[test]
fn animation_slerp_takes_shortest_path_and_starter_clips_work() {
    let mesh = build_humanoid().unwrap();
    let skel = Skeleton::auto_fit(&mesh, RigPreset::Humanoid).unwrap();

    // Test antipodal quaternion flip: q0 = +20 deg, q1 = -Quat(+40 deg).
    // Shortest path midpoint MUST be +30 deg, NOT -150 deg!
    let mut clip = AnimationClip::new("Shortest", 1.0, false);
    let q0 = Quat::from_rotation_y(20.0f32.to_radians());
    let q1 = -Quat::from_rotation_y(40.0f32.to_radians());
    clip.set_rotation_key(0, 0.0, q0, Interpolation::Linear)
        .unwrap();
    clip.set_rotation_key(0, 1.0, q1, Interpolation::Linear)
        .unwrap();
    let mid = clip.sample(&skel, 0.5).rotations[0];
    let expected = Quat::from_rotation_y(30.0f32.to_radians());
    assert!(
        mid.dot(expected).abs() > 0.9999,
        "slerp took long path: mid={mid:?} expected={expected:?}"
    );

    // Step interpolation holds keyframe 0 until t=1.0.
    let mut step_clip = AnimationClip::new("StepTest", 1.0, false);
    step_clip
        .set_translation_key(0, 0.0, Vec3::ZERO, Interpolation::Step)
        .unwrap();
    step_clip
        .set_translation_key(0, 1.0, Vec3::Y, Interpolation::Step)
        .unwrap();
    assert!((step_clip.sample(&skel, 0.75).translations[0] - Vec3::ZERO).length() < 1e-6);
    assert!((step_clip.sample(&skel, 1.0).translations[0] - Vec3::Y).length() < 1e-6);

    // All 3 starter clips sample cleanly, loop seamlessly, and keep hands clear of torso.
    let clips = generate_starter_clips(&skel);
    assert_eq!(clips.len(), 3);
    let walk = generate_clip(&skel, StarterClip::Walk);
    let p0 = walk.sample(&skel, 0.0);
    let p1 = walk.sample(&skel, walk.duration);
    for (r0, r1) in p0.rotations.iter().zip(p1.rotations.iter()) {
        assert!(r0.dot(*r1).abs() > 0.999, "walk loop mismatch");
    }
    let hl = skel.find_joint("Hand.L").unwrap();
    let hr = skel.find_joint("Hand.R").unwrap();
    for phase in [0.0f32, 0.25, 0.5, 0.75] {
        let wp = skel.world_pose_positions(&walk.sample(&skel, phase * walk.duration));
        assert!(
            wp[hl].x > 0.16,
            "Hand.L clipped torso at phase {phase}: {:?}",
            wp[hl]
        );
        assert!(
            wp[hr].x < -0.16,
            "Hand.R clipped torso at phase {phase}: {:?}",
            wp[hr]
        );
    }
}

#[test]
fn dqs_and_lbs_handle_degenerate_bone_scale_without_panic() {
    let mesh = build_humanoid().unwrap();
    let skel = Skeleton::auto_fit(&mesh, RigPreset::Chain).unwrap();
    let (weights, _) = auto_skin(&mesh, &skel, &SkinConfig::default()).unwrap();
    let mut pose = skel.rest_pose();
    pose.scales[0] = Vec3::ZERO;
    pose.scales[1] = Vec3::new(-1.0, 0.0, 2.0);
    for mode in [SkinMode::LinearBlend, SkinMode::DualQuaternion] {
        let out = skin_mesh(&mesh, &skel, &weights, &pose, mode).unwrap();
        for &p in &out.positions {
            assert!(p.is_finite(), "{mode:?} produced non-finite position {p:?}");
        }
        for &n in out.normals.as_ref().unwrap() {
            assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-3);
        }
    }
}

#[test]
fn rig_2_0_cubic_keys_mirror_blend_bone_edit_and_weight_paint() {
    use solis_rig::{
        blend_clips, blend_poses, mirror_clip, mirror_pose, paint_weights_sphere, WeightBrushMode,
    };

    let mesh = build_humanoid().unwrap();
    let mut skel = Skeleton::auto_fit(&mesh, RigPreset::Humanoid).unwrap();

    // 1. Custom bone edit: add Wing.L -> symmetrize creates Wing.R -> remove Wing.R cleanly.
    let chest = skel.find_joint("Chest").unwrap_or(0);
    let wing_l = skel
        .add_bone(Some(chest), "Wing.L", Vec3::new(0.45, 1.35, -0.15))
        .unwrap();
    let created = skel.symmetrize_bones().unwrap();
    assert_eq!(created, 1);
    let wing_r = skel.find_joint("Wing.R").expect("Wing.R created");
    let pos_r = skel.world_rest_positions()[wing_r];
    assert!((pos_r.x + 0.45).abs() < 1e-4 && (pos_r.y - 1.35).abs() < 1e-4);
    let map = skel.remove_bone(wing_r).unwrap();
    assert_eq!(map[wing_r], None);
    let _ = skel.remove_bone(wing_l).unwrap();

    // 2. Cubic Hermite ease-in-out on 2-key clip & keyframe move/remove.
    let mut clip = AnimationClip::new("CubicTest", 1.0, false);
    clip.set_translation_key(0, 0.0, Vec3::ZERO, Interpolation::Cubic)
        .unwrap();
    clip.set_translation_key(0, 1.0, Vec3::new(1.0, 0.0, 0.0), Interpolation::Cubic)
        .unwrap();
    // Smoothstep at u = 0.25 is 3*(1/16) - 2*(1/64) = 0.15625 (slower ease-in than linear 0.25).
    let p_25 = clip.sample(&skel, 0.25).translations[0].x;
    assert!((p_25 - 0.15625).abs() < 1e-4, "got {p_25}");
    let p_50 = clip.sample(&skel, 0.5).translations[0].x;
    assert!((p_50 - 0.5).abs() < 1e-4);
    let baked = clip.channels[0].bake_linear(30.0);
    assert_eq!(baked.interpolation, Interpolation::Linear);
    assert!(baked.times.len() >= 30);

    // Move key 1.0 -> 2.0 and remove key 0.0.
    assert_eq!(clip.move_keyframe(Some(0), 1.0, 2.0, 1e-3), 1);
    assert!((clip.duration - 2.0).abs() < 1e-4);
    assert_eq!(clip.remove_keyframe(Some(0), None, 0.0, 1e-3), 1);
    assert_eq!(clip.keyframe_times().len(), 1);

    // 3. Mirror pose & mirror clip L <-> R + pose/clip blending.
    let arm_l = skel.find_joint("UpperArm.L").unwrap();
    let arm_r = skel.find_joint("UpperArm.R").unwrap();
    let mut posed = skel.rest_pose();
    posed.rotations[arm_l] = Quat::from_rotation_z(0.6);
    let mirrored = mirror_pose(&skel, &posed);
    assert!(mirrored.rotations[arm_r].angle_between(Quat::from_rotation_z(-0.6)) < 1e-4);
    let blended = blend_poses(&posed, &mirrored, 0.5);
    assert!(blended.rotations[arm_l].is_normalized());

    let wave = generate_clip(&skel, StarterClip::Wave);
    let wave_m = mirror_clip(&skel, &wave);
    assert!(wave_m.name.ends_with("_Mirrored"));
    let idle = generate_clip(&skel, StarterClip::Idle);
    let xfade = blend_clips(&skel, &idle, &wave, "IdleToWave", 0.4, 24.0);
    assert!(!xfade.channels.is_empty());
    assert!((xfade.duration - 0.4).abs() < 1e-4);

    // 4. 3D Weight Paint sphere (Add / Sub / Smooth with Sym X) keeps glTF weight invariants exact.
    let (mut weights, _) = auto_skin(&mesh, &skel, &SkinConfig::default()).unwrap();
    let arm_l_pos = skel.world_rest_positions()[arm_l];
    let hit_add = paint_weights_sphere(
        &mesh,
        &skel,
        &mut weights,
        arm_l,
        arm_l_pos,
        0.18,
        0.7,
        WeightBrushMode::Add,
        true,
    )
    .unwrap();
    assert!(hit_add > 10);
    weights
        .validate(mesh.positions.len(), skel.joints.len())
        .unwrap();

    let hit_smooth = paint_weights_sphere(
        &mesh,
        &skel,
        &mut weights,
        arm_l,
        arm_l_pos,
        0.22,
        0.5,
        WeightBrushMode::Smooth,
        true,
    )
    .unwrap();
    assert!(hit_smooth > 10);
    weights
        .validate(mesh.positions.len(), skel.joints.len())
        .unwrap();

    let hit_sub = paint_weights_sphere(
        &mesh,
        &skel,
        &mut weights,
        arm_l,
        arm_l_pos,
        0.18,
        0.6,
        WeightBrushMode::Subtract,
        false,
    )
    .unwrap();
    assert!(hit_sub > 0);
    weights
        .validate(mesh.positions.len(), skel.joints.len())
        .unwrap();
}
