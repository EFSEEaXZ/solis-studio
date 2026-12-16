//! Foot-Locking and Ground Clamp: prevents feet from dipping below `ground_y` and pins
//! planted feet during stance phases using 2-Bone IK.

use glam::{Quat, Vec3};

use crate::anim::{AnimationClip, Interpolation};
use crate::deform::Pose;
use crate::ik::{extract_orthonormal_rot, safe_rotation_arc, solve_two_bone_ik, TwoBoneIkParams};
use crate::skeleton::{RigPreset, Skeleton};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FootLockConfig {
    pub ground_y: f32,
    /// Optional vertical offset from `ground_y` to the ankle (`Foot`) joint at flat stance.
    pub ankle_clearance: Option<f32>,
    /// Optional vertical offset from `ground_y` to the `Toe` joint at flat stance.
    pub toe_clearance: Option<f32>,
    /// Height margin above resting ankle height that activates horizontal stance locking.
    pub lock_threshold: f32,
}

impl Default for FootLockConfig {
    fn default() -> Self {
        Self {
            ground_y: 0.0,
            ankle_clearance: None,
            toe_clearance: None,
            lock_threshold: 0.035,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FootLockStats {
    pub min_foot_y: f32,
    pub clamped_frames: usize,
    pub locked_frames: usize,
}

#[derive(Clone, Copy)]
struct LegJoints {
    hips: usize,
    upper: usize,
    lower: usize,
    foot: usize,
    toe: Option<usize>,
    ankle_clear: f32,
    toe_clear: f32,
}

fn find_legs(skel: &Skeleton, cfg: &FootLockConfig) -> Vec<LegJoints> {
    let rest = skel.world_rest_positions();
    let rest_min_y = rest.iter().map(|p| p.y).fold(f32::MAX, f32::min);
    let Some(hips) = skel.find_joint("Hips") else {
        return Vec::new();
    };
    let mut legs = Vec::new();
    let names: &[(&str, &str, &str, Option<&str>)] = match skel.preset {
        RigPreset::Humanoid => &[
            ("UpperLeg.L", "LowerLeg.L", "Foot.L", Some("Toe.L")),
            ("UpperLeg.R", "LowerLeg.R", "Foot.R", Some("Toe.R")),
        ],
        RigPreset::Quadruped => &[
            ("FrontLegUpper.L", "FrontLegLower.L", "FrontFoot.L", None),
            ("FrontLegUpper.R", "FrontLegLower.R", "FrontFoot.R", None),
            ("BackLegUpper.L", "BackLegLower.L", "BackFoot.L", None),
            ("BackLegUpper.R", "BackLegLower.R", "BackFoot.R", None),
        ],
        RigPreset::Chain => &[],
    };
    for &(u, l, f, t) in names {
        let (Some(ui), Some(li), Some(fi)) =
            (skel.find_joint(u), skel.find_joint(l), skel.find_joint(f))
        else {
            continue;
        };
        let ti = t.and_then(|tn| skel.find_joint(tn));
        let default_toe = ti.map_or(0.02, |idx| (rest[idx].y - rest_min_y).max(0.015));
        let default_ankle = (rest[fi].y - rest_min_y).max(default_toe + 0.02);
        legs.push(LegJoints {
            hips,
            upper: ui,
            lower: li,
            foot: fi,
            toe: ti,
            ankle_clear: cfg.ankle_clearance.unwrap_or(default_ankle).max(0.0),
            toe_clear: cfg.toe_clearance.unwrap_or(default_toe).max(0.0),
        });
    }
    legs
}

fn pole_for_leg(skel: &Skeleton, pose: &Pose, leg: &LegJoints) -> Vec3 {
    let world = skel.world_pose_transforms(pose);
    let p_hip = world[leg.upper].transform_point3(Vec3::ZERO);
    let r_hips = extract_orthonormal_rot(world[leg.hips]);
    let fwd = (r_hips * Vec3::Z).try_normalize().unwrap_or(Vec3::Z);
    p_hip + fwd * 0.6 + Vec3::new(0.0, -0.25, 0.0)
}

fn clamp_leg_to_target(
    skel: &Skeleton,
    pose: &mut Pose,
    leg: &LegJoints,
    target_foot: Vec3,
    ground_y: f32,
) {
    let world = skel.world_pose_transforms(pose);
    let p_upper = world[leg.upper].transform_point3(Vec3::ZERO);
    let p_lower = world[leg.lower].transform_point3(Vec3::ZERO);
    let p_foot = world[leg.foot].transform_point3(Vec3::ZERO);
    let max_reach = (p_lower - p_upper).length() + (p_foot - p_lower).length() - 0.01;
    let dist = (target_foot - p_upper).length();
    if dist > max_reach && max_reach > 1e-4 {
        let drop = dist - max_reach;
        pose.translations[leg.hips].y -= drop;
    }

    let pole = pole_for_leg(skel, pose, leg);
    let _ = solve_two_bone_ik(
        skel,
        pose,
        &TwoBoneIkParams {
            upper: leg.upper,
            mid: leg.lower,
            end: leg.foot,
            target: target_foot,
            pole_target: Some(pole),
            default_bend_dir: Vec3::Z,
            weight: 1.0,
        },
    );

    if let Some(toe_idx) = leg.toe {
        let after = skel.world_pose_transforms(pose);
        let p_f = after[leg.foot].transform_point3(Vec3::ZERO);
        let p_t = after[toe_idx].transform_point3(Vec3::ZERO);
        let min_toe_y = ground_y + leg.toe_clear;
        if p_t.y < min_toe_y {
            let cur_ft = p_t - p_f;
            let len = cur_ft.length();
            if len > 1e-4 {
                let mut desired_ft = cur_ft;
                desired_ft.y = (min_toe_y - p_f.y).min(len * 0.98);
                let horiz = (len * len - desired_ft.y * desired_ft.y).max(0.0).sqrt();
                let xz = Vec3::new(cur_ft.x, 0.0, cur_ft.z)
                    .try_normalize()
                    .unwrap_or(Vec3::Z);
                desired_ft.x = xz.x * horiz;
                desired_ft.z = xz.z * horiz;
                let r_lower = extract_orthonormal_rot(after[leg.lower]);
                let r_foot_world = extract_orthonormal_rot(after[leg.foot]);
                let dq = safe_rotation_arc(cur_ft.normalize(), desired_ft.normalize(), Vec3::X);
                let r_new = (dq * r_foot_world).normalize();
                pose.rotations[leg.foot] = (r_lower.inverse() * r_new).normalize();
            }
        }
    }
}

/// Clamps both feet (and toes) of `pose` so no foot dips below `ground_y` + clearance.
pub fn clamp_pose_to_ground(
    skel: &Skeleton,
    pose: &mut Pose,
    cfg: &FootLockConfig,
) -> FootLockStats {
    let legs = find_legs(skel, cfg);
    let mut clamped = 0usize;
    for leg in &legs {
        let pos = skel.world_pose_positions(pose);
        let fy = pos[leg.foot].y;
        let min_fy = cfg.ground_y + leg.ankle_clear;
        let ty = leg.toe.map_or(f32::MAX, |ti| pos[ti].y);
        let min_ty = cfg.ground_y + leg.toe_clear;
        let mut target = pos[leg.foot];
        let mut need = false;
        if fy < min_fy {
            target.y = min_fy;
            need = true;
        } else if ty < min_ty {
            let lift = min_ty - ty;
            target.y = (fy + lift).max(min_fy);
            need = true;
        }
        if need {
            clamp_leg_to_target(skel, pose, leg, target, cfg.ground_y);
            clamped += 1;
        }
    }
    let final_pos = skel.world_pose_positions(pose);
    let min_foot_y = legs
        .iter()
        .flat_map(|l| {
            let fy = final_pos[l.foot].y;
            let ty = l.toe.map_or(fy, |ti| final_pos[ti].y);
            [fy, ty]
        })
        .fold(f32::MAX, f32::min);
    FootLockStats {
        min_foot_y: if legs.is_empty() { 0.0 } else { min_foot_y },
        clamped_frames: clamped,
        locked_frames: 0,
    }
}

/// Evaluates `clip` over `samples` frames, locks planted feet horizontally in stance
/// phases, clamps all feet at/above `ground_y` and bakes solved FK channels back into a clip.
pub fn apply_foot_locking_to_clip(
    skel: &Skeleton,
    clip: &AnimationClip,
    cfg: &FootLockConfig,
    samples: usize,
) -> (AnimationClip, FootLockStats) {
    let legs = find_legs(skel, cfg);
    if legs.is_empty() || samples < 2 || clip.duration <= 1e-6 {
        return (clip.clone(), FootLockStats::default());
    }

    let n = samples.max(8);
    let mut times = Vec::with_capacity(n + 1);
    let mut poses = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let t = (k as f32 / n as f32) * clip.duration;
        let sample_t = if k == n && clip.looping && clip.duration > 1e-4 {
            clip.duration - 1e-5
        } else {
            t
        };
        times.push(t);
        poses.push(clip.sample(skel, sample_t));
    }

    let mut locked_frames = 0usize;
    let mut clamped_frames = 0usize;

    // 1. Detect stance spans per leg (wrapping across loop seam) and compute target anchors.
    let n_frames = poses.len();
    let mut targets: Vec<Vec<Option<Vec3>>> = vec![vec![None; legs.len()]; n_frames];
    for (li, leg) in legs.iter().enumerate() {
        let foot_pos: Vec<Vec3> = poses
            .iter()
            .map(|p| skel.world_pose_positions(p)[leg.foot])
            .collect();
        let stance_h = cfg.ground_y + leg.ankle_clear + cfg.lock_threshold;
        let in_stance: Vec<bool> = foot_pos.iter().map(|p| p.y <= stance_h).collect();

        let mut spans: Vec<Vec<usize>> = Vec::new();
        let mut i = 0usize;
        while i < n_frames {
            if !in_stance[i] {
                i += 1;
                continue;
            }
            let start = i;
            while i < n_frames && in_stance[i] {
                i += 1;
            }
            spans.push((start..i).collect());
        }
        // Merge wrap-around stance spans on looping clips so the seam shares one anchor.
        if clip.looping && spans.len() >= 2 {
            let first_starts_zero = spans.first().and_then(|s| s.first()) == Some(&0);
            let last_ends_end = spans.last().and_then(|s| s.last()) == Some(&(n_frames - 1));
            if first_starts_zero && last_ends_end {
                if let Some(tail) = spans.pop() {
                    if let Some(head) = spans.first_mut() {
                        head.extend(tail);
                    }
                }
            }
        }
        for span in spans {
            if span.len() < 2 {
                continue;
            }
            let mut sum_xz = Vec3::ZERO;
            for &k in &span {
                sum_xz += Vec3::new(foot_pos[k].x, 0.0, foot_pos[k].z);
            }
            let anchor = sum_xz / span.len() as f32;
            for k in span {
                let cur = foot_pos[k];
                targets[k][li] = Some(Vec3::new(
                    anchor.x,
                    cur.y.max(cfg.ground_y + leg.ankle_clear),
                    anchor.z,
                ));
            }
        }
    }

    // Solve all locked legs per frame: apply the max required hip drop once before leg IK
    // so locking a second leg never pulls the first leg off its planted anchor.
    for (k, pose) in poses.iter_mut().enumerate() {
        let world = skel.world_pose_transforms(pose);
        let mut max_drop = 0.0f32;
        for (li, leg) in legs.iter().enumerate() {
            let Some(target_foot) = targets[k][li] else {
                continue;
            };
            let p_upper = world[leg.upper].transform_point3(Vec3::ZERO);
            let p_lower = world[leg.lower].transform_point3(Vec3::ZERO);
            let p_foot = world[leg.foot].transform_point3(Vec3::ZERO);
            let max_reach = (p_lower - p_upper).length() + (p_foot - p_lower).length() - 0.01;
            let dist = (target_foot - p_upper).length();
            if dist > max_reach && max_reach > 1e-4 {
                max_drop = max_drop.max(dist - max_reach);
            }
        }
        if max_drop > 0.0 {
            pose.translations[legs[0].hips].y -= max_drop;
        }
        for (li, leg) in legs.iter().enumerate() {
            if let Some(target_foot) = targets[k][li] {
                clamp_leg_to_target(skel, pose, leg, target_foot, cfg.ground_y);
                locked_frames += 1;
            }
        }
    }

    // 2. Final ground clamp pass across all frames so no foot or toe penetrates `ground_y`.
    let mut min_foot_y = f32::MAX;
    for pose in &mut poses {
        let st = clamp_pose_to_ground(skel, pose, cfg);
        clamped_frames += st.clamped_frames;
        min_foot_y = min_foot_y.min(st.min_foot_y);
    }

    // 3. Re-bake modified joints (`Hips` translation + leg rotations) into a fresh FK clip.
    let mut out = clip.clone();
    let hips = legs[0].hips;
    let mut modified_rot_joints: Vec<usize> = Vec::new();
    for leg in &legs {
        for j in [leg.upper, leg.lower, leg.foot] {
            if !modified_rot_joints.contains(&j) {
                modified_rot_joints.push(j);
            }
        }
    }
    out.channels.retain(|c| {
        !(c.joint == hips && c.target == crate::anim::ChannelTarget::Translation)
            && !(modified_rot_joints.contains(&c.joint)
                && c.target == crate::anim::ChannelTarget::Rotation)
    });

    for (k, &t) in times.iter().enumerate() {
        let pose = &poses[k];
        let _ = out.set_translation_key(hips, t, pose.translations[hips], Interpolation::Linear);
        for &j in &modified_rot_joints {
            let q: Quat = pose.rotations[j];
            let _ = out.set_rotation_key(j, t, q, Interpolation::Linear);
        }
    }

    (
        out,
        FootLockStats {
            min_foot_y,
            clamped_frames,
            locked_frames,
        },
    )
}
