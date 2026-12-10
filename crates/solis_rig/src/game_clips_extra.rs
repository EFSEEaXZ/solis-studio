//! Quadruped and Chain IK-baked game animation clips.

use std::f32::consts::{PI, TAU};

use glam::{Quat, Vec3};

use crate::anim::{AnimationClip, Interpolation};
use crate::deform::Pose;
use crate::foot_lock::{clamp_pose_to_ground, FootLockConfig};
use crate::game_clips::GameClip;
use crate::ik::{solve_fabrik, FabrikParams, JointConstraint};
use crate::skeleton::Skeleton;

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

fn rotate_joint(skel: &Skeleton, pose: &mut Pose, name: &str, delta: Quat) {
    if let Some(j) = skel.find_joint(name) {
        pose.rotations[j] = (skel.joints[j].rest_rotation * delta).normalize();
    }
}

pub(crate) fn quadruped_game_clip(
    skel: &Skeleton,
    kind: GameClip,
    foot_lock: bool,
    ground_y: f32,
) -> AnimationClip {
    let duration = match kind {
        GameClip::Run => 0.72,
        GameClip::Jump => 1.0,
        GameClip::AttackSlash => 0.85,
        GameClip::HitReact => 0.55,
        GameClip::Death => 1.1,
    };
    let looping = kind == GameClip::Run;
    let mut clip = AnimationClip::new(kind.label(), duration, looping);
    let fl_cfg = FootLockConfig {
        ground_y,
        ..Default::default()
    };
    let steps = 16usize;
    for step in 0..=steps {
        let ph = step as f32 / steps as f32;
        let t = ph * duration;
        let mut pose = skel.rest_pose();
        let ang = ph * TAU;
        match kind {
            GameClip::Run => {
                rotate_joint(
                    skel,
                    &mut pose,
                    "FrontLegUpper.L",
                    Quat::from_rotation_x(0.55 * ang.cos()),
                );
                rotate_joint(
                    skel,
                    &mut pose,
                    "FrontLegUpper.R",
                    Quat::from_rotation_x(0.55 * ang.sin()),
                );
                rotate_joint(
                    skel,
                    &mut pose,
                    "BackLegUpper.L",
                    Quat::from_rotation_x(-0.55 * ang.sin()),
                );
                rotate_joint(
                    skel,
                    &mut pose,
                    "BackLegUpper.R",
                    Quat::from_rotation_x(-0.55 * ang.cos()),
                );
            }
            GameClip::Jump => {
                let arc = (ph * PI).sin();
                if let Some(hips) = skel.find_joint("Hips") {
                    pose.translations[hips].y += 0.25 * skeleton_height(skel) * arc;
                }
            }
            GameClip::AttackSlash => {
                rotate_joint(
                    skel,
                    &mut pose,
                    "Neck",
                    Quat::from_rotation_x(0.35 * (ph * PI).sin()),
                );
            }
            GameClip::HitReact => {
                rotate_joint(
                    skel,
                    &mut pose,
                    "Spine",
                    Quat::from_rotation_y(0.3 * (ph * PI).sin()),
                );
            }
            GameClip::Death => {
                let u = ((ph - 0.1) / 0.8).clamp(0.0, 1.0);
                let fall = u * u * (3.0 - 2.0 * u);
                if let Some(hips) = skel.find_joint("Hips") {
                    pose.rotations[hips] = (skel.joints[hips].rest_rotation
                        * Quat::from_rotation_z(1.4 * fall))
                    .normalize();
                }
            }
        }
        if foot_lock && kind != GameClip::Death {
            let _ = clamp_pose_to_ground(skel, &mut pose, &fl_cfg);
        }
        bake_pose_at(&mut clip, skel, t, &pose);
    }
    clip
}

pub(crate) fn chain_game_clip(skel: &Skeleton, kind: GameClip) -> AnimationClip {
    let duration = 0.8;
    let mut clip = AnimationClip::new(kind.label(), duration, kind == GameClip::Run);
    let chain: Vec<usize> = (0..skel.joints.len()).collect();
    let rest = skel.world_rest_positions();
    let tip_rest = *rest.last().unwrap_or(&Vec3::Y);
    let h = skeleton_height(skel);
    let steps = 16usize;
    for step in 0..=steps {
        let ph = step as f32 / steps as f32;
        let t = ph * duration;
        let mut pose = skel.rest_pose();
        if chain.len() >= 2 {
            let amp = 0.35 * h * (ph * TAU).sin();
            let target = tip_rest + Vec3::new(amp, 0.0, 0.2 * h * (ph * TAU).cos());
            let constraints = vec![
                JointConstraint::Cone {
                    max_angle_rad: 0.65
                };
                chain.len() - 1
            ];
            let _ = solve_fabrik(
                skel,
                &mut pose,
                &FabrikParams {
                    chain: &chain,
                    target,
                    constraints: &constraints,
                    tolerance: 0.005,
                    max_iterations: 16,
                    weight: 1.0,
                },
            );
        }
        bake_pose_at(&mut clip, skel, t, &pose);
    }
    clip
}
