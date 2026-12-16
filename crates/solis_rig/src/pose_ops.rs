//! Pose and clip utilities: smooth pose blending, L/R mirror symmetry for poses & clips,
//! and crossfade transition clip baking.

use std::collections::BTreeSet;

use glam::{Quat, Vec3};

use crate::anim::{AnimChannel, AnimationClip, ChannelTarget, ChannelValues, Interpolation};
use crate::deform::Pose;
use crate::safe_quat;
use crate::skeleton::Skeleton;

/// Returns the mirrored L <-> R counterpart name (`.L`/`.R`, `_L`/`_R`, `Left`/`Right`), if any.
pub fn mirror_joint_name(name: &str) -> Option<String> {
    const SUFFIXES: [(&str, &str); 6] = [
        (".L", ".R"),
        (".R", ".L"),
        ("_L", "_R"),
        ("_R", "_L"),
        (".l", ".r"),
        (".r", ".l"),
    ];
    for (a, b) in SUFFIXES {
        if let Some(stem) = name.strip_suffix(a) {
            return Some(format!("{stem}{b}"));
        }
    }
    const PREFIXES: [(&str, &str); 6] = [
        ("Left", "Right"),
        ("Right", "Left"),
        ("left_", "right_"),
        ("right_", "left_"),
        ("L_", "R_"),
        ("R_", "L_"),
    ];
    for (a, b) in PREFIXES {
        if let Some(rest) = name.strip_prefix(a) {
            return Some(format!("{b}{rest}"));
        }
    }
    if name.contains("Left") {
        return Some(name.replacen("Left", "Right", 1));
    }
    if name.contains("Right") {
        return Some(name.replacen("Right", "Left", 1));
    }
    None
}

/// Finds the mirrored partner joint of `joint` (by name first, else by X-reflected rest position).
pub fn find_mirror_joint(skeleton: &Skeleton, joint: usize) -> Option<usize> {
    let j = skeleton.joints.get(joint)?;
    if let Some(mname) = mirror_joint_name(&j.name) {
        if let Some(idx) = skeleton.find_joint(&mname) {
            return Some(idx);
        }
    }
    let pos = skeleton.world_rest_positions();
    let p = *pos.get(joint)?;
    if p.x.abs() < 1e-3 {
        return Some(joint);
    }
    let target = Vec3::new(-p.x, p.y, p.z);
    let mut best: Option<(f32, usize)> = None;
    for (i, &q) in pos.iter().enumerate() {
        let d2 = q.distance_squared(target);
        if d2 < 0.02 * 0.02 && best.is_none_or(|(bd, _)| d2 < bd) {
            best = Some((d2, i));
        }
    }
    best.map(|(_, i)| i)
}

#[inline]
fn mirror_vec3_x(v: Vec3) -> Vec3 {
    Vec3::new(-v.x, v.y, v.z)
}

#[inline]
fn mirror_quat_x(q: Quat) -> Quat {
    safe_quat(Quat::from_xyzw(q.x, -q.y, -q.z, q.w)).unwrap_or(Quat::IDENTITY)
}

/// Blends two compatible poses (`alpha = 0` -> `a`, `alpha = 1` -> `b`) using shortest-path slerp.
pub fn blend_poses(a: &Pose, b: &Pose, alpha: f32) -> Pose {
    let t = alpha.clamp(0.0, 1.0);
    let n = a.translations.len().min(b.translations.len());
    let mut translations = Vec::with_capacity(n);
    let mut rotations = Vec::with_capacity(n);
    let mut scales = Vec::with_capacity(n);
    for i in 0..n {
        translations.push(a.translations[i].lerp(b.translations[i], t));
        let qa = safe_quat(a.rotations[i]).unwrap_or(Quat::IDENTITY);
        let mut qb = safe_quat(b.rotations[i]).unwrap_or(Quat::IDENTITY);
        if qa.dot(qb) < 0.0 {
            qb = -qb;
        }
        rotations.push(qa.slerp(qb, t).normalize());
        scales.push(a.scales[i].lerp(b.scales[i], t).max(Vec3::splat(1e-4)));
    }
    Pose {
        translations,
        rotations,
        scales,
    }
}

/// Mirrors `pose` across X = 0 (swapping paired L <-> R bones and reflecting local deltas).
pub fn mirror_pose(skeleton: &Skeleton, pose: &Pose) -> Pose {
    let n = skeleton.joints.len();
    let rest = skeleton.rest_pose();
    let mut out = rest.clone();
    for i in 0..n {
        let src = find_mirror_joint(skeleton, i).unwrap_or(i);
        let t_delta = pose.translations[src] - rest.translations[src];
        let r_delta = rest.rotations[src].inverse() * pose.rotations[src];
        out.translations[i] = rest.translations[i] + mirror_vec3_x(t_delta);
        out.rotations[i] = (rest.rotations[i] * mirror_quat_x(r_delta)).normalize();
        out.scales[i] = pose.scales[src];
    }
    out
}

/// Mirrors every joint channel of `clip` across X = 0 (`L <-> R`).
pub fn mirror_clip(skeleton: &Skeleton, clip: &AnimationClip) -> AnimationClip {
    let rest = skeleton.rest_pose();
    let mut channels = Vec::with_capacity(clip.channels.len());
    for ch in &clip.channels {
        if ch.target == ChannelTarget::Weights {
            channels.push(ch.clone());
            continue;
        }
        if ch.joint >= skeleton.joints.len() {
            continue;
        }
        let dst = find_mirror_joint(skeleton, ch.joint).unwrap_or(ch.joint);
        let values = match (&ch.values, ch.target) {
            (ChannelValues::Vec3(vs), ChannelTarget::Translation) => ChannelValues::Vec3(
                vs.iter()
                    .map(|&v| {
                        rest.translations[dst] + mirror_vec3_x(v - rest.translations[ch.joint])
                    })
                    .collect(),
            ),
            (ChannelValues::Vec3(vs), ChannelTarget::Scale) => ChannelValues::Vec3(vs.clone()),
            (ChannelValues::Quat(qs), ChannelTarget::Rotation) => ChannelValues::Quat(
                qs.iter()
                    .map(|&q| {
                        let d = rest.rotations[ch.joint].inverse() * q;
                        (rest.rotations[dst] * mirror_quat_x(d)).normalize()
                    })
                    .collect(),
            ),
            _ => ch.values.clone(),
        };
        channels.push(AnimChannel {
            joint: dst,
            target: ch.target,
            interpolation: ch.interpolation,
            times: ch.times.clone(),
            values,
        });
    }
    AnimationClip {
        name: format!("{}_Mirrored", clip.name),
        duration: clip.duration,
        looping: clip.looping,
        channels,
    }
}

/// Bakes a smooth crossfade transition clip blending `from` into `to` over `duration` seconds.
pub fn blend_clips(
    skeleton: &Skeleton,
    from: &AnimationClip,
    to: &AnimationClip,
    name: impl Into<String>,
    duration: f32,
    fps: f32,
) -> AnimationClip {
    let dur = duration.max(0.05);
    let steps = ((dur * fps.clamp(10.0, 60.0)).ceil() as usize).max(2);
    let mut animated: BTreeSet<usize> = BTreeSet::new();
    for ch in from.channels.iter().chain(to.channels.iter()) {
        if ch.target != ChannelTarget::Weights && ch.joint < skeleton.joints.len() {
            animated.insert(ch.joint);
        }
    }
    let joints: Vec<usize> = animated.into_iter().collect();
    let mut out = AnimationClip::new(name, dur, false);
    for s in 0..=steps {
        let u = s as f32 / steps as f32;
        let t = u * dur;
        let alpha = u * u * (3.0 - 2.0 * u);
        let pa = from.sample(skeleton, t);
        let pb = to.sample(skeleton, t);
        let p = blend_poses(&pa, &pb, alpha);
        let _ = out.set_pose_keyframe(skeleton, t, &p, Some(&joints), Interpolation::Linear);
    }
    out
}
