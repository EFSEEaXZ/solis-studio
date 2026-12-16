//! Cross-proportion, rest-pose-invariant animation retargeting across heterogeneous
//! skeletons (Mixamo, VRM, Unity, Unreal, Solis) with T/A-pose swing alignment, hip height
//! translation scaling and Foot-Lock post-pass.

use std::collections::HashMap;

use glam::{Quat, Vec3};

use crate::anim::{AnimationClip, Interpolation};
use crate::foot_lock::{apply_foot_locking_to_clip, FootLockConfig};
use crate::ik::{extract_orthonormal_rot, safe_rotation_arc};
use crate::skeleton::Skeleton;

#[derive(Debug, Clone)]
pub struct RetargetConfig {
    pub sample_fps: f32,
    pub foot_lock: bool,
    pub ground_y: f32,
    pub align_bind_pose: bool,
    pub bone_overrides: HashMap<String, String>,
}

impl Default for RetargetConfig {
    fn default() -> Self {
        Self {
            sample_fps: 30.0,
            foot_lock: true,
            ground_y: 0.0,
            align_bind_pose: true,
            bone_overrides: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RetargetStats {
    pub mapped_joints: usize,
    pub target_joints: usize,
    pub keyframes: usize,
    pub hip_scale: f32,
    pub min_foot_y: f32,
    pub mappings: Vec<(String, String)>,
}

/// Normalizes Mixamo, VRM, Unity, Unreal and Solis bone names to canonical humanoid tokens.
pub fn normalize_bone_name(raw: &str) -> &'static str {
    let s = raw.trim();
    let stripped = s
        .rsplit_once(':')
        .map_or(s, |(_, tail)| tail)
        .strip_prefix("J_Bip_")
        .unwrap_or_else(|| s.rsplit_once(':').map_or(s, |(_, tail)| tail));

    let lower = stripped.to_ascii_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    let is_left = lower.contains("left") || tokens.contains(&"l");
    let is_right = lower.contains("right") || tokens.contains(&"r");

    let no_side = lower
        .strip_suffix(".l")
        .or_else(|| lower.strip_suffix(".r"))
        .or_else(|| lower.strip_suffix("_l"))
        .or_else(|| lower.strip_suffix("_r"))
        .unwrap_or(&lower);

    let stripped_mixamo = no_side
        .strip_prefix("mixamorig")
        .map(|rest| rest.trim_start_matches(|c: char| c.is_ascii_digit()))
        .unwrap_or(no_side);

    let clean: String = stripped_mixamo
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|tok| {
            !tok.is_empty()
                && !matches!(
                    *tok,
                    "j" | "bip"
                        | "c"
                        | "l"
                        | "r"
                        | "left"
                        | "right"
                        | "def"
                        | "org"
                        | "rig"
                        | "ctrl"
                )
        })
        .collect::<Vec<_>>()
        .concat()
        .replace("left", "")
        .replace("right", "");

    match (clean.as_str(), is_left, is_right) {
        ("hips" | "pelvis" | "root", _, _) => "Hips",
        ("spine" | "spine01" | "spine1", _, _) => "Spine",
        ("chest" | "spine2" | "spine02" | "upperchest" | "spine3" | "spine03", _, _) => "Chest",
        ("neck" | "neck01", _, _) => "Neck",
        ("head", _, _) => "Head",
        ("shoulder" | "clavicle" | "collar", true, false) => "Shoulder.L",
        ("shoulder" | "clavicle" | "collar", false, true) => "Shoulder.R",
        ("upperarm" | "arm" | "uparm", true, false) => "UpperArm.L",
        ("upperarm" | "arm" | "uparm", false, true) => "UpperArm.R",
        ("lowerarm" | "forearm" | "elbow", true, false) => "LowerArm.L",
        ("lowerarm" | "forearm" | "elbow", false, true) => "LowerArm.R",
        ("hand" | "wrist", true, false) => "Hand.L",
        ("hand" | "wrist", false, true) => "Hand.R",
        ("upperleg" | "upleg" | "thigh", true, false) => "UpperLeg.L",
        ("upperleg" | "upleg" | "thigh", false, true) => "UpperLeg.R",
        ("lowerleg" | "leg" | "shin" | "calf" | "knee", true, false) => "LowerLeg.L",
        ("lowerleg" | "leg" | "shin" | "calf" | "knee", false, true) => "LowerLeg.R",
        ("foot" | "ankle", true, false) => "Foot.L",
        ("foot" | "ankle", false, true) => "Foot.R",
        ("toe" | "toebase" | "ball", true, false) => "Toe.L",
        ("toe" | "toebase" | "ball", false, true) => "Toe.R",
        _ => "",
    }
}

/// Maps target joints `(target_idx, source_idx)` using overrides, exact names and normalized names.
pub fn map_skeleton_bones(
    source: &Skeleton,
    target: &Skeleton,
    overrides: &HashMap<String, String>,
) -> Vec<(usize, usize)> {
    let mut src_by_norm: HashMap<&'static str, usize> = HashMap::new();
    for (si, sj) in source.joints.iter().enumerate() {
        let norm = normalize_bone_name(&sj.name);
        if !norm.is_empty() {
            src_by_norm.entry(norm).or_insert(si);
        }
    }

    let mut pairs = Vec::new();
    for (ti, tj) in target.joints.iter().enumerate() {
        if let Some(src_name) = overrides.get(&tj.name) {
            if let Some(si) = source.find_joint(src_name) {
                pairs.push((ti, si));
                continue;
            }
        }
        if let Some(si) = source.find_joint(&tj.name) {
            pairs.push((ti, si));
            continue;
        }
        let t_norm = normalize_bone_name(&tj.name);
        if !t_norm.is_empty() {
            if let Some(&si) = src_by_norm.get(t_norm) {
                pairs.push((ti, si));
            }
        }
    }
    pairs
}

fn rest_bone_directions(skel: &Skeleton, rest_pos: &[Vec3]) -> Vec<Option<Vec3>> {
    let mut dirs = vec![None; skel.joints.len()];
    for (i, _) in skel.joints.iter().enumerate() {
        let kids = skel.children_of(i);
        // Only align single-bone limb/spine segments (skip branching Hips and leaf joints).
        if kids.len() == 1 {
            let d = rest_pos[kids[0]] - rest_pos[i];
            if let Some(unit) = d.try_normalize() {
                if d.length() > 1e-3 {
                    dirs[i] = Some(unit);
                }
            }
        }
    }
    dirs
}

fn hip_height(skel: &Skeleton, rest_pos: &[Vec3], hips_idx: usize) -> f32 {
    let hy = rest_pos[hips_idx].y;
    let min_y = rest_pos.iter().map(|p| p.y).fold(f32::MAX, f32::min);
    let foot_y = ["Toe.L", "Toe.R", "Foot.L", "Foot.R"]
        .iter()
        .filter_map(|nm| {
            skel.find_joint(nm)
                .or_else(|| {
                    skel.joints
                        .iter()
                        .position(|j| normalize_bone_name(&j.name) == *nm)
                })
                .map(|idx| rest_pos[idx].y)
        })
        .fold(f32::MAX, f32::min);
    let base = if foot_y < f32::MAX { foot_y } else { min_y };
    (hy - base).max(0.0)
}

/// Retargets `source_clip` from `source` onto `target` with rest-pose-invariant rotation
/// transfer, T/A-pose bone-direction alignment, proportional `Hips` translation scaling
/// and optional Foot-Locking.
pub fn retarget_clip(
    source: &Skeleton,
    source_clip: &AnimationClip,
    target: &Skeleton,
    cfg: &RetargetConfig,
) -> Result<(AnimationClip, RetargetStats), String> {
    if source.joints.is_empty() || target.joints.is_empty() {
        return Err("cannot retarget with an empty skeleton".to_owned());
    }
    let pairs = map_skeleton_bones(source, target, &cfg.bone_overrides);
    if pairs.is_empty() {
        return Err("no matching bones found between source and target skeletons".to_owned());
    }

    let mut target_to_source: Vec<Option<usize>> = vec![None; target.joints.len()];
    let mut mappings = Vec::with_capacity(pairs.len());
    for &(ti, si) in &pairs {
        target_to_source[ti] = Some(si);
        mappings.push((
            target.joints[ti].name.clone(),
            source.joints[si].name.clone(),
        ));
    }

    let s_rest_w = source.world_rest_transforms();
    let t_rest_w = target.world_rest_transforms();
    let s_rest_pos: Vec<Vec3> = s_rest_w
        .iter()
        .map(|m| m.transform_point3(Vec3::ZERO))
        .collect();
    let t_rest_pos: Vec<Vec3> = t_rest_w
        .iter()
        .map(|m| m.transform_point3(Vec3::ZERO))
        .collect();

    let s_rest_rot: Vec<Quat> = s_rest_w
        .iter()
        .map(|&m| extract_orthonormal_rot(m))
        .collect();
    let t_rest_rot: Vec<Quat> = t_rest_w
        .iter()
        .map(|&m| extract_orthonormal_rot(m))
        .collect();

    let s_dirs = rest_bone_directions(source, &s_rest_pos);
    let t_dirs = rest_bone_directions(target, &t_rest_pos);

    // Precompute T's rest world orientation brought into S's rest bone direction (T-pose <-> A-pose).
    let mut t_bind_rot = t_rest_rot.clone();
    if cfg.align_bind_pose {
        for (ti, opt_si) in target_to_source.iter().enumerate() {
            let Some(si) = *opt_si else {
                continue;
            };
            if target.joints[ti].parent.is_none() {
                continue;
            }
            if let (Some(dt), Some(ds)) = (t_dirs[ti], s_dirs[si]) {
                if dt.dot(ds) > -0.92 {
                    let align = safe_rotation_arc(dt, ds, Vec3::Z);
                    t_bind_rot[ti] = (align * t_rest_rot[ti]).normalize();
                }
            }
        }
    }

    let s_hips = source
        .joints
        .iter()
        .position(|j| normalize_bone_name(&j.name) == "Hips")
        .unwrap_or(0);
    let t_hips = target
        .joints
        .iter()
        .position(|j| normalize_bone_name(&j.name) == "Hips")
        .unwrap_or(0);
    let s_hip_h = hip_height(source, &s_rest_pos, s_hips);
    let t_hip_h = hip_height(target, &t_rest_pos, t_hips);
    let hip_scale = if s_hip_h > 1e-4 {
        (t_hip_h / s_hip_h).clamp(0.1, 10.0)
    } else {
        1.0
    };

    let t_hips_parent_inv = target.joints[t_hips]
        .parent
        .and_then(|p| t_rest_w.get(p))
        .map_or(glam::Mat4::IDENTITY, |m| m.inverse());

    let dur = source_clip.duration.max(0.0);
    let fps = cfg.sample_fps.clamp(5.0, 120.0);
    let steps = if dur <= 1e-5 {
        1
    } else {
        ((dur * fps).ceil() as usize).clamp(4, 300)
    };

    let mut out = AnimationClip::new(&source_clip.name, dur, source_clip.looping);
    let t_rest_pose = target.rest_pose();

    for k in 0..=steps {
        let t = if steps == 0 {
            0.0
        } else {
            (k as f32 / steps as f32) * dur
        };
        let sample_t = if k == steps && source_clip.looping && dur > 1e-4 {
            dur - 1e-5
        } else {
            t
        };
        let s_pose = source_clip.sample(source, sample_t);
        let s_anim_w = source.world_pose_transforms(&s_pose);
        let s_anim_rot: Vec<Quat> = s_anim_w
            .iter()
            .map(|&m| extract_orthonormal_rot(m))
            .collect();

        // Scale world-space Hips displacement by `target_hip_height / source_hip_height`
        // so scaled root Armature nodes (e.g. 0.01 cm->m) never distort translation.
        let s_hips_world = s_anim_w[s_hips].transform_point3(Vec3::ZERO);
        let delta_hips_world = s_hips_world - s_rest_pos[s_hips];
        let desired_t_hips_world = t_rest_pos[t_hips] + delta_hips_world * hip_scale;
        let t_hips_pos = t_hips_parent_inv.transform_point3(desired_t_hips_world);
        out.set_translation_key(t_hips, t, t_hips_pos, Interpolation::Linear)?;

        // Traverse target skeleton in topological parent-first order.
        let mut t_anim_rot = t_rest_rot.clone();
        for ti in 0..target.joints.len() {
            let parent_anim_rot = target.joints[ti]
                .parent
                .map_or(Quat::IDENTITY, |p| t_anim_rot[p]);

            let q_local = if let Some(si) = target_to_source[ti] {
                let delta_world = (s_anim_rot[si] * s_rest_rot[si].inverse()).normalize();
                let desired_world = (delta_world * t_bind_rot[ti]).normalize();
                t_anim_rot[ti] = desired_world;
                (parent_anim_rot.inverse() * desired_world).normalize()
            } else {
                let r = t_rest_pose.rotations[ti];
                t_anim_rot[ti] = (parent_anim_rot * r).normalize();
                r
            };
            out.set_rotation_key(ti, t, q_local, Interpolation::Linear)?;
        }

        if let Some(mw) = source_clip.sample_morph_weights(sample_t) {
            let _ = out.set_morph_weights_key(t, &mw, Interpolation::Linear);
        }
    }

    let mut min_foot_y = 0.0f32;
    if cfg.foot_lock {
        let (locked, fl_stats) = apply_foot_locking_to_clip(
            target,
            &out,
            &FootLockConfig {
                ground_y: cfg.ground_y,
                ..Default::default()
            },
            steps.max(16),
        );
        out = locked;
        min_foot_y = fl_stats.min_foot_y;
    }

    Ok((
        out,
        RetargetStats {
            mapped_joints: pairs.len(),
            target_joints: target.joints.len(),
            keyframes: steps + 1,
            hip_scale,
            min_foot_y,
            mappings,
        },
    ))
}
