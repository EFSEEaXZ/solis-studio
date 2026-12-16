//! IK-baked game animation pack (`Run`, `Jump`, `AttackSlash`, `HitReact`, `Death`).
//! Uses analytical 2-Bone IK, FABRIK spine chains and optional Foot-Locking, baking final
//! posed transforms into standard FK `AnimationClip` keyframes for glTF 2.0 export.

use std::f32::consts::{PI, TAU};

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::anim::{AnimationClip, Interpolation};
use crate::deform::Pose;
use crate::foot_lock::{apply_foot_locking_to_clip, clamp_pose_to_ground, FootLockConfig};
use crate::game_clips_extra::{chain_game_clip, quadruped_game_clip};
use crate::ik::{solve_fabrik, solve_two_bone_ik, FabrikParams, JointConstraint, TwoBoneIkParams};
use crate::skeleton::{RigPreset, Skeleton};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GameClip {
    Run,
    Jump,
    AttackSlash,
    HitReact,
    Death,
}

impl GameClip {
    pub const ALL: [Self; 5] = [
        Self::Run,
        Self::Jump,
        Self::AttackSlash,
        Self::HitReact,
        Self::Death,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Run => "Run",
            Self::Jump => "Jump",
            Self::AttackSlash => "AttackSlash",
            Self::HitReact => "HitReact",
            Self::Death => "Death",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "run" | "sprint" => Some(Self::Run),
            "jump" | "leap" => Some(Self::Jump),
            "attack" | "attackslash" | "attack_slash" | "slash" => Some(Self::AttackSlash),
            "hit" | "hitreact" | "hit_react" => Some(Self::HitReact),
            "death" | "die" => Some(Self::Death),
            _ => None,
        }
    }
}

/// Generates all 5 IK-baked game clips (`Run`, `Jump`, `AttackSlash`, `HitReact`, `Death`).
pub fn generate_game_pack(
    skeleton: &Skeleton,
    foot_lock: bool,
    ground_y: f32,
) -> Vec<AnimationClip> {
    GameClip::ALL
        .into_iter()
        .map(|kind| generate_game_clip(skeleton, kind, foot_lock, ground_y))
        .collect()
}

/// Generates one IK-baked game clip (`Run`, `Jump`, `AttackSlash`, `HitReact`, `Death`).
pub fn generate_game_clip(
    skeleton: &Skeleton,
    kind: GameClip,
    foot_lock: bool,
    ground_y: f32,
) -> AnimationClip {
    match skeleton.preset {
        RigPreset::Humanoid => humanoid_game_clip(skeleton, kind, foot_lock, ground_y),
        RigPreset::Quadruped => quadruped_game_clip(skeleton, kind, foot_lock, ground_y),
        RigPreset::Chain => chain_game_clip(skeleton, kind),
    }
}

fn skeleton_height(skel: &Skeleton) -> f32 {
    let pos = skel.world_rest_positions();
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for p in pos {
        lo = lo.min(p.y);
        hi = hi.max(p.y);
    }
    (hi - lo).max(0.1)
}

fn bake_pose_at(clip: &mut AnimationClip, skel: &Skeleton, t: f32, pose: &Pose) {
    if let Some(hips) = skel.find_joint("Hips") {
        let _ = clip.set_translation_key(hips, t, pose.translations[hips], Interpolation::Linear);
    }
    for (j, &rot) in pose.rotations.iter().enumerate().take(skel.joints.len()) {
        let _ = clip.set_rotation_key(j, t, rot, Interpolation::Linear);
    }
}

fn solve_leg_ik(skel: &Skeleton, pose: &mut Pose, side: &str, target: Vec3, pole_fwd: Vec3) {
    let (u_name, l_name, f_name) = if side == "L" {
        ("UpperLeg.L", "LowerLeg.L", "Foot.L")
    } else {
        ("UpperLeg.R", "LowerLeg.R", "Foot.R")
    };
    let (Some(u), Some(l), Some(f)) = (
        skel.find_joint(u_name),
        skel.find_joint(l_name),
        skel.find_joint(f_name),
    ) else {
        return;
    };
    let p_hip = skel.world_pose_positions(pose)[u];
    let pole = p_hip + pole_fwd * 0.65 + Vec3::new(0.0, -0.25, 0.0);
    let _ = solve_two_bone_ik(
        skel,
        pose,
        &TwoBoneIkParams {
            upper: u,
            mid: l,
            end: f,
            target,
            pole_target: Some(pole),
            default_bend_dir: Vec3::Z,
            weight: 1.0,
        },
    );
}

fn solve_arm_ik(skel: &Skeleton, pose: &mut Pose, side: &str, target: Vec3, pole_offset: Vec3) {
    let (u_name, l_name, h_name) = if side == "L" {
        ("UpperArm.L", "LowerArm.L", "Hand.L")
    } else {
        ("UpperArm.R", "LowerArm.R", "Hand.R")
    };
    let (Some(u), Some(l), Some(h)) = (
        skel.find_joint(u_name),
        skel.find_joint(l_name),
        skel.find_joint(h_name),
    ) else {
        return;
    };
    let p_sh = skel.world_pose_positions(pose)[u];
    let pole = p_sh + pole_offset;
    let _ = solve_two_bone_ik(
        skel,
        pose,
        &TwoBoneIkParams {
            upper: u,
            mid: l,
            end: h,
            target,
            pole_target: Some(pole),
            default_bend_dir: Vec3::NEG_Z,
            weight: 1.0,
        },
    );
}

fn rotate_joint(skel: &Skeleton, pose: &mut Pose, name: &str, delta: Quat) {
    if let Some(j) = skel.find_joint(name) {
        pose.rotations[j] = (skel.joints[j].rest_rotation * delta).normalize();
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn humanoid_game_clip(
    skel: &Skeleton,
    kind: GameClip,
    foot_lock: bool,
    ground_y: f32,
) -> AnimationClip {
    let h = skeleton_height(skel);
    let rest_pos = skel.world_rest_positions();
    let rest_min_y = rest_pos.iter().map(|p| p.y).fold(f32::MAX, f32::min);
    let ankle_l = skel
        .find_joint("Foot.L")
        .map_or(0.06 * h, |j| (rest_pos[j].y - rest_min_y).max(0.04 * h));
    let ankle_r = skel
        .find_joint("Foot.R")
        .map_or(0.06 * h, |j| (rest_pos[j].y - rest_min_y).max(0.04 * h));
    let foot_lx = skel
        .find_joint("Foot.L")
        .map_or(0.08 * h, |j| rest_pos[j].x);
    let foot_rx = skel
        .find_joint("Foot.R")
        .map_or(-0.08 * h, |j| rest_pos[j].x);
    let foot_z0 = skel.find_joint("Foot.L").map_or(0.0, |j| rest_pos[j].z);
    let origin_xz = Vec3::new((foot_lx + foot_rx) * 0.5, ground_y, foot_z0);
    let spine_chain: Vec<usize> = ["Hips", "Spine", "Chest", "Neck", "Head"]
        .iter()
        .filter_map(|n| skel.find_joint(n))
        .collect();
    let fl_cfg = FootLockConfig {
        ground_y,
        ..Default::default()
    };

    let (duration, looping, steps) = match kind {
        GameClip::Run => (0.72, true, 16usize),
        GameClip::Jump => (1.0, false, 20usize),
        GameClip::AttackSlash => (0.85, false, 20usize),
        GameClip::HitReact => (0.55, false, 14usize),
        GameClip::Death => (1.10, false, 20usize),
    };

    let mut clip = AnimationClip::new(kind.label(), duration, looping);

    for step in 0..=steps {
        let ph = step as f32 / steps as f32;
        let t = ph * duration;
        let mut pose = skel.rest_pose();

        match kind {
            GameClip::Run => {
                let ang = ph * TAU;
                let c = ang.cos();
                let s = ang.sin();
                if let Some(hips) = skel.find_joint("Hips") {
                    let bob = -0.028 * h * (2.0 * ang).cos() - 0.015 * h;
                    pose.translations[hips] += Vec3::new(0.012 * h * s, bob, 0.0);
                    pose.rotations[hips] = (skel.joints[hips].rest_rotation
                        * Quat::from_rotation_x(0.14)
                        * Quat::from_rotation_y(0.16 * c))
                    .normalize();
                }
                rotate_joint(
                    skel,
                    &mut pose,
                    "Spine",
                    Quat::from_rotation_x(0.10) * Quat::from_rotation_y(-0.12 * c),
                );
                rotate_joint(
                    skel,
                    &mut pose,
                    "Chest",
                    Quat::from_rotation_x(0.08) * Quat::from_rotation_y(-0.16 * c),
                );
                rotate_joint(
                    skel,
                    &mut pose,
                    "Head",
                    Quat::from_rotation_x(-0.18) * Quat::from_rotation_y(0.10 * c),
                );

                // Legs: stride + high knee lift on swing phase.
                let l_lift = (-s).max(0.0);
                let r_lift = s.max(0.0);
                let l_target = Vec3::new(
                    foot_lx,
                    ground_y + ankle_l + 0.14 * h * l_lift,
                    foot_z0 + 0.22 * h * c,
                );
                let r_target = Vec3::new(
                    foot_rx,
                    ground_y + ankle_r + 0.14 * h * r_lift,
                    foot_z0 - 0.22 * h * c,
                );
                solve_leg_ik(skel, &mut pose, "L", l_target, Vec3::Z);
                solve_leg_ik(skel, &mut pose, "R", r_target, Vec3::Z);

                // Arms: athletic 90-deg pump opposite to legs.
                let l_hand = origin_xz
                    + Vec3::new(
                        0.22 * h,
                        0.66 * h + 0.06 * h * (-c),
                        0.12 * h + 0.18 * h * (-c),
                    );
                let r_hand = origin_xz
                    + Vec3::new(-0.22 * h, 0.66 * h + 0.06 * h * c, 0.12 * h + 0.18 * h * c);
                solve_arm_ik(skel, &mut pose, "L", l_hand, Vec3::new(0.1, -0.2, -0.5));
                solve_arm_ik(skel, &mut pose, "R", r_hand, Vec3::new(-0.1, -0.2, -0.5));
            }
            GameClip::Jump => {
                let crouch = smoothstep(0.0, 0.20, ph) * (1.0 - smoothstep(0.20, 0.34, ph));
                let air = smoothstep(0.24, 0.36, ph) * (1.0 - smoothstep(0.62, 0.74, ph));
                let apex = ((ph - 0.24) / 0.44).clamp(0.0, 1.0);
                let air_arc = if (0.24..=0.68).contains(&ph) {
                    (apex * PI).sin()
                } else {
                    0.0
                };
                let land = smoothstep(0.64, 0.76, ph) * (1.0 - smoothstep(0.76, 1.0, ph));
                let hip_dy = (-0.11 * crouch + 0.32 * air_arc - 0.10 * land) * h;

                if let Some(hips) = skel.find_joint("Hips") {
                    pose.translations[hips].y += hip_dy;
                }
                rotate_joint(
                    skel,
                    &mut pose,
                    "Spine",
                    Quat::from_rotation_x(0.22 * crouch - 0.08 * air + 0.18 * land),
                );
                rotate_joint(
                    skel,
                    &mut pose,
                    "Chest",
                    Quat::from_rotation_x(0.16 * crouch - 0.06 * air + 0.14 * land),
                );

                let foot_air_lift = 0.26 * h * air_arc + 0.04 * h * air;
                let tuck_z = -0.05 * h * air;
                solve_leg_ik(
                    skel,
                    &mut pose,
                    "L",
                    Vec3::new(
                        foot_lx,
                        ground_y + ankle_l + foot_air_lift,
                        foot_z0 + tuck_z,
                    ),
                    Vec3::Z,
                );
                solve_leg_ik(
                    skel,
                    &mut pose,
                    "R",
                    Vec3::new(
                        foot_rx,
                        ground_y + ankle_r + foot_air_lift,
                        foot_z0 + tuck_z,
                    ),
                    Vec3::Z,
                );

                let arm_y = (ground_y + 0.52 * h - 0.10 * crouch * h + 0.48 * air * h)
                    .max(ground_y + 0.2 * h);
                let arm_z = foot_z0 - 0.18 * crouch * h + 0.24 * air * h + 0.08 * land * h;
                solve_arm_ik(
                    skel,
                    &mut pose,
                    "L",
                    Vec3::new(origin_xz.x + 0.24 * h, arm_y, arm_z),
                    Vec3::new(0.15, -0.2, -0.4),
                );
                solve_arm_ik(
                    skel,
                    &mut pose,
                    "R",
                    Vec3::new(origin_xz.x - 0.24 * h, arm_y, arm_z),
                    Vec3::new(-0.15, -0.2, -0.4),
                );
            }
            GameClip::AttackSlash => {
                let wind = smoothstep(0.0, 0.28, ph) * (1.0 - smoothstep(0.28, 0.44, ph));
                let slash = smoothstep(0.28, 0.48, ph) * (1.0 - smoothstep(0.56, 0.85, ph));
                let yaw = -0.58 * wind + 0.72 * slash;
                let lean = 0.10 * wind + 0.24 * slash;

                if let Some(hips) = skel.find_joint("Hips") {
                    pose.translations[hips].y -= (0.04 * wind + 0.06 * slash) * h;
                    pose.rotations[hips] = (skel.joints[hips].rest_rotation
                        * Quat::from_rotation_y(yaw * 0.45))
                    .normalize();
                }
                rotate_joint(
                    skel,
                    &mut pose,
                    "Spine",
                    Quat::from_rotation_y(yaw * 0.35) * Quat::from_rotation_x(lean * 0.5),
                );
                rotate_joint(
                    skel,
                    &mut pose,
                    "Chest",
                    Quat::from_rotation_y(yaw * 0.45) * Quat::from_rotation_x(lean * 0.5),
                );

                // Wide combat stance feet planted cleanly on ground_y.
                solve_leg_ik(
                    skel,
                    &mut pose,
                    "L",
                    Vec3::new(foot_lx + 0.02 * h, ground_y + ankle_l, foot_z0 + 0.11 * h),
                    Vec3::Z,
                );
                solve_leg_ik(
                    skel,
                    &mut pose,
                    "R",
                    Vec3::new(foot_rx - 0.02 * h, ground_y + ankle_r, foot_z0 - 0.10 * h),
                    Vec3::Z,
                );

                // Right hand sweeps from high right backswing diagonally to low front-left strike.
                let guard_r = origin_xz + Vec3::new(-0.20 * h, 0.68 * h, 0.22 * h);
                let wind_r = origin_xz + Vec3::new(-0.28 * h, 0.96 * h, -0.02 * h);
                let strike_r = origin_xz + Vec3::new(0.18 * h, 0.56 * h, 0.36 * h);
                let target_r = if ph < 0.28 {
                    guard_r.lerp(wind_r, smoothstep(0.0, 0.28, ph))
                } else if ph < 0.48 {
                    wind_r.lerp(strike_r, smoothstep(0.28, 0.48, ph))
                } else {
                    strike_r.lerp(guard_r, smoothstep(0.48, 0.85, ph))
                };
                solve_arm_ik(
                    skel,
                    &mut pose,
                    "R",
                    target_r,
                    Vec3::new(-0.35, 0.15, -0.45),
                );
                rotate_joint(
                    skel,
                    &mut pose,
                    "Hand.R",
                    Quat::from_rotation_x(-0.35 * wind + 0.55 * slash)
                        * Quat::from_rotation_z(-0.30 * slash),
                );

                // Left guard arm counter-balances.
                let target_l =
                    origin_xz + Vec3::new(0.24 * h, 0.64 * h, 0.18 * h - 0.14 * h * slash);
                solve_arm_ik(skel, &mut pose, "L", target_l, Vec3::new(0.2, -0.2, -0.4));
            }
            GameClip::HitReact => {
                let recoil = smoothstep(0.0, 0.22, ph) * (1.0 - smoothstep(0.22, 1.0, ph));
                if let Some(hips) = skel.find_joint("Hips") {
                    pose.translations[hips] +=
                        Vec3::new(0.0, -0.04 * h * recoil, -0.05 * h * recoil);
                }
                if spine_chain.len() >= 3 {
                    let head_rest = rest_pos[*spine_chain.last().unwrap_or(&0)];
                    let target_head =
                        head_rest + Vec3::new(0.0, -0.06 * h * recoil, -0.24 * h * recoil);
                    let constraints = vec![
                        JointConstraint::Cone {
                            max_angle_rad: 0.48
                        };
                        spine_chain.len() - 1
                    ];
                    let _ = solve_fabrik(
                        skel,
                        &mut pose,
                        &FabrikParams {
                            chain: &spine_chain,
                            target: target_head,
                            constraints: &constraints,
                            tolerance: 0.005,
                            max_iterations: 16,
                            weight: recoil,
                        },
                    );
                }
                solve_leg_ik(
                    skel,
                    &mut pose,
                    "L",
                    Vec3::new(foot_lx, ground_y + ankle_l, foot_z0 + 0.04 * h),
                    Vec3::Z,
                );
                solve_leg_ik(
                    skel,
                    &mut pose,
                    "R",
                    Vec3::new(foot_rx, ground_y + ankle_r, foot_z0 - 0.04 * h),
                    Vec3::Z,
                );
                solve_arm_ik(
                    skel,
                    &mut pose,
                    "L",
                    origin_xz + Vec3::new(0.32 * h, 0.70 * h + 0.12 * h * recoil, 0.14 * h),
                    Vec3::new(0.2, -0.2, -0.4),
                );
                solve_arm_ik(
                    skel,
                    &mut pose,
                    "R",
                    origin_xz + Vec3::new(-0.32 * h, 0.70 * h + 0.12 * h * recoil, 0.14 * h),
                    Vec3::new(-0.2, -0.2, -0.4),
                );
            }
            GameClip::Death => {
                let buckle = smoothstep(0.0, 0.35, ph);
                let fall = smoothstep(0.30, 0.88, ph);
                if let Some(hips) = skel.find_joint("Hips") {
                    let hip_y0 = rest_pos[hips].y;
                    let target_y = ground_y + 0.10 * h;
                    let drop = (hip_y0 - target_y).max(0.0) * (0.28 * buckle + 0.72 * fall);
                    pose.translations[hips].y -= drop;
                    pose.translations[hips].z -= 0.18 * h * fall;
                    pose.rotations[hips] = (skel.joints[hips].rest_rotation
                        * Quat::from_rotation_x(-1.38 * fall))
                    .normalize();
                }
                rotate_joint(
                    skel,
                    &mut pose,
                    "Spine",
                    Quat::from_rotation_x(0.25 * buckle - 0.15 * fall),
                );
                rotate_joint(
                    skel,
                    &mut pose,
                    "Chest",
                    Quat::from_rotation_x(0.20 * buckle - 0.10 * fall),
                );
                if fall < 0.45 {
                    solve_leg_ik(
                        skel,
                        &mut pose,
                        "L",
                        Vec3::new(foot_lx, ground_y + ankle_l, foot_z0),
                        Vec3::Z,
                    );
                    solve_leg_ik(
                        skel,
                        &mut pose,
                        "R",
                        Vec3::new(foot_rx, ground_y + ankle_r, foot_z0),
                        Vec3::Z,
                    );
                } else {
                    rotate_joint(
                        skel,
                        &mut pose,
                        "LowerLeg.L",
                        Quat::from_rotation_x(0.35 * (1.0 - fall)),
                    );
                    rotate_joint(
                        skel,
                        &mut pose,
                        "LowerLeg.R",
                        Quat::from_rotation_x(0.35 * (1.0 - fall)),
                    );
                }
                rotate_joint(
                    skel,
                    &mut pose,
                    "UpperArm.L",
                    Quat::from_rotation_z(-0.75 * fall),
                );
                rotate_joint(
                    skel,
                    &mut pose,
                    "UpperArm.R",
                    Quat::from_rotation_z(0.75 * fall),
                );
            }
        }

        if foot_lock && kind != GameClip::Death {
            let _ = clamp_pose_to_ground(skel, &mut pose, &fl_cfg);
        }
        bake_pose_at(&mut clip, skel, t, &pose);
    }

    // For stationary-foot combat/react clips, also run stance-phase horizontal lock.
    if foot_lock && matches!(kind, GameClip::AttackSlash | GameClip::HitReact) {
        let (locked, _) = apply_foot_locking_to_clip(skel, &clip, &fl_cfg, steps);
        return locked;
    }
    clip
}
