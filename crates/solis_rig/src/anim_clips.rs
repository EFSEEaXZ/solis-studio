//! Procedural starter animation clip generators (`Idle`, `Walk`, `Wave`) for `Humanoid`,
//! `Quadruped` and `Chain` skeletons.

use std::f32::consts::TAU;

use glam::{Quat, Vec3};

use crate::anim::{AnimationClip, Interpolation, StarterClip};
use crate::skeleton::{RigPreset, Skeleton};

/// Generates all three starter clips (`Idle`, `Walk`, `Wave`) for `skeleton`.
pub fn generate_starter_clips(skeleton: &Skeleton) -> Vec<AnimationClip> {
    StarterClip::ALL
        .into_iter()
        .map(|k| generate_clip(skeleton, k))
        .collect()
}

/// Generates one procedural starter clip tailored to `skeleton`'s preset and rest proportions.
pub fn generate_clip(skeleton: &Skeleton, kind: StarterClip) -> AnimationClip {
    match skeleton.preset {
        RigPreset::Humanoid => match kind {
            StarterClip::Idle => humanoid_idle(skeleton),
            StarterClip::Walk => humanoid_walk(skeleton),
            StarterClip::Wave => humanoid_wave(skeleton),
        },
        RigPreset::Quadruped => quadruped_clip(skeleton, kind),
        RigPreset::Chain => chain_clip(skeleton, kind),
    }
}

/// Z-rotation needed to lower a humanoid upper arm from its rest angle (T-pose or A-pose)
/// down to a relaxed walking/idle hang (`target_out_deg` out from vertical).
fn arm_lower_angle(
    skel: &Skeleton,
    upper: &str,
    lower: &str,
    side: f32,
    target_out_deg: f32,
) -> f32 {
    let pos = skel.world_rest_positions();
    let (Some(u), Some(l)) = (skel.find_joint(upper), skel.find_joint(lower)) else {
        return -side * 0.55;
    };
    let d = (pos[l] - pos[u]).try_normalize().unwrap_or(Vec3::X * side);
    let cur_out = (side * d.x).atan2(-d.y).max(0.0);
    let target_out = target_out_deg.to_radians();
    -side * (cur_out - target_out).max(0.0)
}

/// Anatomical elbow flexion hinge axis in rest local space: rotating by `+angle` around
/// this axis bends the forearm cleanly forward toward `+Z` in both T-pose and A-pose.
fn elbow_hinge_axis(skel: &Skeleton, elbow: &str, hand: &str) -> Vec3 {
    let pos = skel.world_rest_positions();
    let (Some(e), Some(h)) = (skel.find_joint(elbow), skel.find_joint(hand)) else {
        return Vec3::NEG_X;
    };
    let dir = (pos[h] - pos[e]).try_normalize().unwrap_or(Vec3::NEG_Y);
    dir.cross(Vec3::Z).try_normalize().unwrap_or(Vec3::NEG_X)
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

fn add_rot(clip: &mut AnimationClip, skel: &Skeleton, name: &str, t: f32, q: Quat) {
    if let Some(j) = skel.find_joint(name) {
        let rest = skel.joints[j].rest_rotation;
        let _ = clip.set_rotation_key(j, t, (rest * q).normalize(), Interpolation::Linear);
    }
}

fn add_pos(clip: &mut AnimationClip, skel: &Skeleton, name: &str, t: f32, delta: Vec3) {
    if let Some(j) = skel.find_joint(name) {
        let rest = skel.joints[j].rest_translation;
        let _ = clip.set_translation_key(j, t, rest + delta, Interpolation::Linear);
    }
}

fn humanoid_idle(skel: &Skeleton) -> AnimationClip {
    let mut clip = AnimationClip::new("Idle", 2.0, true);
    let h = skeleton_height(skel);
    let low_l = arm_lower_angle(skel, "UpperArm.L", "LowerArm.L", 1.0, 22.0);
    let low_r = arm_lower_angle(skel, "UpperArm.R", "LowerArm.R", -1.0, 22.0);
    let hinge_l = elbow_hinge_axis(skel, "LowerArm.L", "Hand.L");
    let hinge_r = elbow_hinge_axis(skel, "LowerArm.R", "Hand.R");

    for step in 0..=8 {
        let phase = step as f32 / 8.0;
        let t = phase * 2.0;
        let s = (phase * TAU).sin();
        let c = (phase * TAU).cos();

        add_pos(
            &mut clip,
            skel,
            "Hips",
            t,
            Vec3::new(0.0, 0.008 * h * s, 0.0),
        );
        add_rot(&mut clip, skel, "Spine", t, Quat::from_rotation_x(0.03 * s));
        add_rot(
            &mut clip,
            skel,
            "Chest",
            t,
            Quat::from_rotation_x(0.04 * s) * Quat::from_rotation_y(0.03 * c),
        );
        add_rot(
            &mut clip,
            skel,
            "Head",
            t,
            Quat::from_rotation_y(-0.06 * c) * Quat::from_rotation_x(-0.03 * s),
        );
        add_rot(
            &mut clip,
            skel,
            "Shoulder.L",
            t,
            Quat::from_rotation_z(0.2 * low_l),
        );
        add_rot(
            &mut clip,
            skel,
            "Shoulder.R",
            t,
            Quat::from_rotation_z(0.2 * low_r),
        );
        add_rot(
            &mut clip,
            skel,
            "UpperArm.L",
            t,
            Quat::from_rotation_z(0.8 * low_l + 0.04 * s),
        );
        add_rot(
            &mut clip,
            skel,
            "UpperArm.R",
            t,
            Quat::from_rotation_z(0.8 * low_r - 0.04 * s),
        );
        add_rot(
            &mut clip,
            skel,
            "LowerArm.L",
            t,
            Quat::from_axis_angle(hinge_l, 0.22),
        );
        add_rot(
            &mut clip,
            skel,
            "LowerArm.R",
            t,
            Quat::from_axis_angle(hinge_r, 0.22),
        );
    }
    clip
}

fn humanoid_walk(skel: &Skeleton) -> AnimationClip {
    let mut clip = AnimationClip::new("Walk", 1.0, true);
    let h = skeleton_height(skel);
    let low_l = arm_lower_angle(skel, "UpperArm.L", "LowerArm.L", 1.0, 22.0);
    let low_r = arm_lower_angle(skel, "UpperArm.R", "LowerArm.R", -1.0, 22.0);
    let hinge_l = elbow_hinge_axis(skel, "LowerArm.L", "Hand.L");
    let hinge_r = elbow_hinge_axis(skel, "LowerArm.R", "Hand.R");

    for step in 0..=8 {
        let phase = step as f32 / 8.0;
        let t = phase;
        let ang = phase * TAU;
        let c = ang.cos();
        let s = ang.sin();

        let bob = -0.022 * h * (2.0 * ang).cos();
        let sway = 0.014 * h * s;
        add_pos(&mut clip, skel, "Hips", t, Vec3::new(sway, bob, 0.0));
        add_rot(
            &mut clip,
            skel,
            "Hips",
            t,
            Quat::from_rotation_y(0.14 * c) * Quat::from_rotation_z(-0.05 * s),
        );
        add_rot(
            &mut clip,
            skel,
            "Spine",
            t,
            Quat::from_rotation_x(0.05) * Quat::from_rotation_y(-0.10 * c),
        );
        add_rot(
            &mut clip,
            skel,
            "Chest",
            t,
            Quat::from_rotation_y(-0.14 * c),
        );
        add_rot(&mut clip, skel, "Head", t, Quat::from_rotation_y(0.08 * c));

        // Left leg: forward (+Z = negative Rx) at t=0, passing bent at t=0.75.
        let l_hip = -0.60 * c;
        let l_knee = (0.14 + 0.72 * (-s).max(0.0)).max(0.08);
        let l_foot = 0.22 * c - 0.12 * (-s).max(0.0);
        add_rot(
            &mut clip,
            skel,
            "UpperLeg.L",
            t,
            Quat::from_rotation_x(l_hip),
        );
        add_rot(
            &mut clip,
            skel,
            "LowerLeg.L",
            t,
            Quat::from_rotation_x(l_knee),
        );
        add_rot(&mut clip, skel, "Foot.L", t, Quat::from_rotation_x(l_foot));

        // Right leg: 180 deg out of phase.
        let r_hip = 0.60 * c;
        let r_knee = (0.14 + 0.72 * s.max(0.0)).max(0.08);
        let r_foot = -0.22 * c - 0.12 * s.max(0.0);
        add_rot(
            &mut clip,
            skel,
            "UpperLeg.R",
            t,
            Quat::from_rotation_x(r_hip),
        );
        add_rot(
            &mut clip,
            skel,
            "LowerLeg.R",
            t,
            Quat::from_rotation_x(r_knee),
        );
        add_rot(&mut clip, skel, "Foot.R", t, Quat::from_rotation_x(r_foot));

        // Share arm lowering across Shoulder (20%) + UpperArm (80%) for smooth deltoid blend,
        // and bend elbows around their exact anatomical hinge axes toward +Z.
        let l_arm_swing = 0.50 * c;
        let r_arm_swing = -0.50 * c;
        add_rot(
            &mut clip,
            skel,
            "Shoulder.L",
            t,
            Quat::from_rotation_z(0.2 * low_l),
        );
        add_rot(
            &mut clip,
            skel,
            "Shoulder.R",
            t,
            Quat::from_rotation_z(0.2 * low_r),
        );
        add_rot(
            &mut clip,
            skel,
            "UpperArm.L",
            t,
            Quat::from_rotation_x(l_arm_swing) * Quat::from_rotation_z(0.8 * low_l),
        );
        add_rot(
            &mut clip,
            skel,
            "UpperArm.R",
            t,
            Quat::from_rotation_x(r_arm_swing) * Quat::from_rotation_z(0.8 * low_r),
        );
        let l_elbow = 0.28 + 0.34 * (-c).max(0.0);
        let r_elbow = 0.28 + 0.34 * c.max(0.0);
        add_rot(
            &mut clip,
            skel,
            "LowerArm.L",
            t,
            Quat::from_axis_angle(hinge_l, l_elbow),
        );
        add_rot(
            &mut clip,
            skel,
            "LowerArm.R",
            t,
            Quat::from_axis_angle(hinge_r, r_elbow),
        );
    }
    clip
}

fn humanoid_wave(skel: &Skeleton) -> AnimationClip {
    let mut clip = AnimationClip::new("Wave", 1.5, true);
    let low_l = arm_lower_angle(skel, "UpperArm.L", "LowerArm.L", 1.0, 22.0);
    let low_r = arm_lower_angle(skel, "UpperArm.R", "LowerArm.R", -1.0, 22.0);
    let hinge_l = elbow_hinge_axis(skel, "LowerArm.L", "Hand.L");
    let raise_r = low_r - 1.85;

    for step in 0..=8 {
        let phase = step as f32 / 8.0;
        let t = phase * 1.5;
        let w = (phase * 2.0 * TAU).sin();
        let sway = (phase * TAU).sin();

        add_rot(
            &mut clip,
            skel,
            "Chest",
            t,
            Quat::from_rotation_z(0.06 + 0.04 * sway),
        );
        add_rot(
            &mut clip,
            skel,
            "Head",
            t,
            Quat::from_rotation_z(-0.08 * sway) * Quat::from_rotation_y(-0.08),
        );
        add_rot(
            &mut clip,
            skel,
            "Shoulder.L",
            t,
            Quat::from_rotation_z(0.2 * low_l),
        );
        add_rot(
            &mut clip,
            skel,
            "UpperArm.L",
            t,
            Quat::from_rotation_z(0.8 * low_l),
        );
        add_rot(
            &mut clip,
            skel,
            "LowerArm.L",
            t,
            Quat::from_axis_angle(hinge_l, 0.22),
        );
        add_rot(
            &mut clip,
            skel,
            "UpperArm.R",
            t,
            Quat::from_rotation_z(raise_r) * Quat::from_rotation_x(-0.22),
        );
        add_rot(
            &mut clip,
            skel,
            "LowerArm.R",
            t,
            Quat::from_rotation_z(-0.45 + 0.42 * w),
        );
        add_rot(
            &mut clip,
            skel,
            "Hand.R",
            t,
            Quat::from_rotation_z(0.25 * w),
        );
    }
    clip
}

fn quadruped_clip(skel: &Skeleton, kind: StarterClip) -> AnimationClip {
    let duration = match kind {
        StarterClip::Idle => 2.0,
        StarterClip::Walk => 1.0,
        StarterClip::Wave => 1.2,
    };
    let mut clip = AnimationClip::new(kind.label(), duration, true);
    let h = skeleton_height(skel);
    let amp = match kind {
        StarterClip::Idle => 0.08,
        StarterClip::Walk => 0.45,
        StarterClip::Wave => 0.35,
    };
    for step in 0..=8 {
        let phase = step as f32 / 8.0;
        let t = phase * duration;
        let c = (phase * TAU).cos();
        let s = (phase * TAU).sin();
        add_pos(
            &mut clip,
            skel,
            "Hips",
            t,
            Vec3::new(0.0, 0.015 * h * s, 0.0),
        );
        add_rot(&mut clip, skel, "Head", t, Quat::from_rotation_x(0.12 * s));
        add_rot(&mut clip, skel, "Tail0", t, Quat::from_rotation_y(0.35 * s));
        add_rot(&mut clip, skel, "Tail1", t, Quat::from_rotation_y(0.45 * c));
        if kind == StarterClip::Walk {
            add_rot(
                &mut clip,
                skel,
                "FrontLegUpper.L",
                t,
                Quat::from_rotation_x(amp * c),
            );
            add_rot(
                &mut clip,
                skel,
                "BackLegUpper.R",
                t,
                Quat::from_rotation_x(amp * c),
            );
            add_rot(
                &mut clip,
                skel,
                "FrontLegUpper.R",
                t,
                Quat::from_rotation_x(-amp * c),
            );
            add_rot(
                &mut clip,
                skel,
                "BackLegUpper.L",
                t,
                Quat::from_rotation_x(-amp * c),
            );
        } else if kind == StarterClip::Wave {
            add_rot(
                &mut clip,
                skel,
                "FrontLegUpper.R",
                t,
                Quat::from_rotation_x(-0.85 + 0.25 * s),
            );
        }
    }
    clip
}

fn chain_clip(skel: &Skeleton, kind: StarterClip) -> AnimationClip {
    let duration = match kind {
        StarterClip::Idle => 2.0,
        StarterClip::Walk => 1.0,
        StarterClip::Wave => 1.2,
    };
    let amp = match kind {
        StarterClip::Idle => 0.12,
        StarterClip::Walk => 0.32,
        StarterClip::Wave => 0.45,
    };
    let mut clip = AnimationClip::new(kind.label(), duration, true);
    for step in 0..=8 {
        let phase = step as f32 / 8.0;
        let t = phase * duration;
        for (j, joint) in skel.joints.iter().enumerate() {
            let lag = j as f32 * 0.65;
            let a = amp * (phase * TAU - lag).sin();
            let q = Quat::from_rotation_z(a);
            let _ = clip.set_rotation_key(
                j,
                t,
                (joint.rest_rotation * q).normalize(),
                Interpolation::Linear,
            );
        }
    }
    clip
}
