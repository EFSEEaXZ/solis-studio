use glam::Vec3;
use solis_core::scene::Mesh;
use solis_model::{mesh_csg, Blend, Csg, Primitive, Xform};
use solis_rig::{
    apply_foot_locking_to_clip, clamp_pose_to_ground, default_sockets_for, generate_game_pack,
    socket_world_transform, solve_fabrik, solve_two_bone_ik, FabrikParams, FootLockConfig,
    GameClip, JointConstraint, RigPreset, Skeleton, TwoBoneIkParams,
};

fn small_humanoid() -> Result<Mesh, String> {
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
fn two_bone_ik_accuracy_pole_and_unreachable_extension() {
    let mesh = small_humanoid().unwrap();
    let skel = Skeleton::auto_fit(&mesh, RigPreset::Humanoid).unwrap();
    let u = skel.find_joint("UpperLeg.L").unwrap();
    let l = skel.find_joint("LowerLeg.L").unwrap();
    let f = skel.find_joint("Foot.L").unwrap();

    let rest_pos = skel.world_rest_positions();
    let l1 = (rest_pos[l] - rest_pos[u]).length();
    let l2 = (rest_pos[f] - rest_pos[l]).length();

    // 1. Reachable target with +Z pole: knee must bend forward (+Z) and foot hits target.
    let mut pose = skel.rest_pose();
    let target = rest_pos[f] + Vec3::new(0.0, 0.18, 0.15);
    let pole = rest_pos[u] + Vec3::new(0.0, -0.2, 0.7);
    let res = solve_two_bone_ik(
        &skel,
        &mut pose,
        &TwoBoneIkParams {
            upper: u,
            mid: l,
            end: f,
            target,
            pole_target: Some(pole),
            default_bend_dir: Vec3::Z,
            weight: 1.0,
        },
    )
    .unwrap();
    assert!(res.reached, "expected reachable target, err={}", res.error);
    assert!(res.error < 1e-4, "2-bone IK error too large: {}", res.error);
    let after = skel.world_pose_positions(&pose);
    assert!(
        after[l].z > after[u].z + 0.02,
        "knee must bend forward (+Z): knee={:?} hip={:?}",
        after[l],
        after[u]
    );

    // 2. Unreachable target (target_dist >= L1 + L2): full straight extension, zero NaN.
    let mut stretch_pose = skel.rest_pose();
    let far_target = rest_pos[u] + Vec3::new(0.4, -0.5, 0.6).normalize() * (l1 + l2 + 0.5);
    let res_far = solve_two_bone_ik(
        &skel,
        &mut stretch_pose,
        &TwoBoneIkParams {
            upper: u,
            mid: l,
            end: f,
            target: far_target,
            pole_target: Some(rest_pos[u] + (far_target - rest_pos[u])), // collinear pole!
            default_bend_dir: Vec3::Z,
            weight: 1.0,
        },
    )
    .unwrap();
    for r in &stretch_pose.rotations {
        assert!(r.is_finite() && (r.length() - 1.0).abs() < 1e-4);
    }
    let far_pos = skel.world_pose_positions(&stretch_pose);
    let span = (far_pos[f] - far_pos[u]).length();
    assert!(
        (span - (l1 + l2)).abs() < 1e-3,
        "expected full extension {}, got {span}",
        l1 + l2
    );
    assert!(!res_far.reached);
}

#[test]
fn fabrik_chain_converges_and_respects_cone_constraints() {
    let skel = Skeleton::from_world_joints(
        "Tentacle",
        RigPreset::Chain,
        &[
            ("B0", None, Vec3::new(0.0, 0.0, 0.0)),
            ("B1", Some(0), Vec3::new(0.0, 0.25, 0.0)),
            ("B2", Some(1), Vec3::new(0.0, 0.50, 0.0)),
            ("B3", Some(2), Vec3::new(0.0, 0.75, 0.0)),
            ("B4", Some(3), Vec3::new(0.0, 1.00, 0.0)),
            ("B5", Some(4), Vec3::new(0.0, 1.25, 0.0)),
        ],
    )
    .unwrap();
    let chain = [0, 1, 2, 3, 4, 5];

    // Unconstrained reachable target.
    let mut pose = skel.rest_pose();
    let target = Vec3::new(0.55, 0.85, 0.35);
    let res = solve_fabrik(
        &skel,
        &mut pose,
        &FabrikParams {
            chain: &chain,
            target,
            constraints: &[],
            tolerance: 1e-3,
            max_iterations: 32,
            weight: 1.0,
        },
    )
    .unwrap();
    assert!(res.reached, "FABRIK failed to converge: err={}", res.error);
    assert!(res.error < 1e-3);

    // Constrained cone test: adjacent segment angles must stay <= max_angle_rad + tol.
    let mut c_pose = skel.rest_pose();
    let max_ang = 0.35f32;
    let constraints = [JointConstraint::Cone {
        max_angle_rad: max_ang,
    }; 5];
    let _ = solve_fabrik(
        &skel,
        &mut c_pose,
        &FabrikParams {
            chain: &chain,
            target: Vec3::new(1.0, 0.2, 0.0),
            constraints: &constraints,
            tolerance: 1e-3,
            max_iterations: 32,
            weight: 1.0,
        },
    )
    .unwrap();
    let pos = skel.world_pose_positions(&c_pose);
    for i in 1..5 {
        let d0 = (pos[i] - pos[i - 1]).normalize();
        let d1 = (pos[i + 1] - pos[i]).normalize();
        let ang = d0.dot(d1).clamp(-1.0, 1.0).acos();
        assert!(
            ang <= max_ang + 1e-2,
            "FABRIK segment {i} exceeded cone limit: {ang} > {max_ang}"
        );
    }
}

#[test]
fn foot_lock_prevents_ground_penetration_and_game_pack_bakes_cleanly() {
    let mesh = small_humanoid().unwrap();
    let skel = Skeleton::auto_fit(&mesh, RigPreset::Humanoid).unwrap();
    let fl = skel.find_joint("Foot.L").unwrap();
    let fr = skel.find_joint("Foot.R").unwrap();
    let tl = skel.find_joint("Toe.L").unwrap();
    let tr = skel.find_joint("Toe.R").unwrap();
    let hips = skel.find_joint("Hips").unwrap();

    // Force hips way down so both feet dip well below ground_y = 0.05; clamp must rescue them.
    let mut dipped = skel.rest_pose();
    dipped.translations[hips].y -= 0.25;
    let cfg = FootLockConfig {
        ground_y: 0.05,
        ..Default::default()
    };
    let stats = clamp_pose_to_ground(&skel, &mut dipped, &cfg);
    assert!(stats.clamped_frames > 0);
    let pos = skel.world_pose_positions(&dipped);
    for j in [fl, fr, tl, tr] {
        assert!(
            pos[j].y >= 0.05 - 1e-4,
            "joint {} dipped below ground_y: {}",
            skel.joints[j].name,
            pos[j].y
        );
    }

    // Generate full 5-clip game pack with Foot-Lock on ground_y = 0.0.
    let clips = generate_game_pack(&skel, true, 0.0);
    assert_eq!(clips.len(), 5);
    for expected in GameClip::ALL {
        assert!(clips.iter().any(|c| c.name == expected.label()));
    }
    for clip in &clips {
        if clip.name == "Death" {
            continue;
        }
        for s in 0..=16 {
            let t = clip.duration * (s as f32 / 16.0);
            let p = clip.sample(&skel, t);
            let wp = skel.world_pose_positions(&p);
            for j in [fl, fr, tl, tr] {
                assert!(
                    wp[j].y >= -1e-3,
                    "clip '{}' t={t:.2} joint {} dipped below ground: {}",
                    clip.name,
                    skel.joints[j].name,
                    wp[j].y
                );
            }
        }
    }

    // Also test apply_foot_locking_to_clip directly on a clip with dipping hips.
    let mut bad_clip = clips[2].clone();
    bad_clip
        .set_translation_key(
            hips,
            0.2,
            skel.joints[hips].rest_translation - Vec3::new(0.0, 0.25, 0.0),
            solis_rig::Interpolation::Linear,
        )
        .unwrap();
    let (fixed, lock_stats) = apply_foot_locking_to_clip(
        &skel,
        &bad_clip,
        &FootLockConfig {
            ground_y: 0.0,
            ..Default::default()
        },
        16,
    );
    assert!(lock_stats.min_foot_y >= -1e-3);
    for s in 0..=16 {
        let p = fixed.sample(&skel, fixed.duration * s as f32 / 16.0);
        let wp = skel.world_pose_positions(&p);
        for j in [fl, fr, tl, tr] {
            assert!(wp[j].y >= -1e-3);
        }
    }

    // Sockets track animated joint transforms.
    let sockets = default_sockets_for(&skel);
    assert!(sockets.iter().any(|s| s.name == "hand_r_socket"));
    let hr_sock = sockets.iter().find(|s| s.name == "hand_r_socket").unwrap();
    let attack = clips.iter().find(|c| c.name == "AttackSlash").unwrap();
    let p_wind = attack.sample(&skel, attack.duration * 0.28);
    let p_strike = attack.sample(&skel, attack.duration * 0.48);
    let x_wind = socket_world_transform(hr_sock, &skel, &p_wind, glam::Mat4::IDENTITY).unwrap();
    let x_strike = socket_world_transform(hr_sock, &skel, &p_strike, glam::Mat4::IDENTITY).unwrap();
    assert!(
        (x_wind.position - x_strike.position).length() > 0.2,
        "hand_r_socket did not move across AttackSlash"
    );
}
