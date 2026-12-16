//! Analytical 2-Bone IK with pole target and constrained FABRIK chain solver.

use glam::{Mat3, Mat4, Quat, Vec3};

use crate::deform::Pose;
use crate::safe_quat;
use crate::skeleton::Skeleton;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IkResult {
    pub reached: bool,
    pub error: f32,
    pub iterations: usize,
    pub end_pos: Vec3,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoBoneIkParams {
    pub upper: usize,
    pub mid: usize,
    pub end: usize,
    pub target: Vec3,
    pub pole_target: Option<Vec3>,
    pub default_bend_dir: Vec3,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JointConstraint {
    None,
    Cone {
        max_angle_rad: f32,
    },
    Hinge {
        local_axis: Vec3,
        min_angle_rad: f32,
        max_angle_rad: f32,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct FabrikParams<'a> {
    pub chain: &'a [usize],
    pub target: Vec3,
    pub constraints: &'a [JointConstraint],
    pub tolerance: f32,
    pub max_iterations: usize,
    pub weight: f32,
}

pub(crate) fn extract_orthonormal_rot(m: Mat4) -> Quat {
    let cx = m.x_axis.truncate();
    let cy = m.y_axis.truncate();
    let mut bx = cx.try_normalize().unwrap_or(Vec3::X);
    let by = (cy - bx * bx.dot(cy))
        .try_normalize()
        .unwrap_or_else(|| bx.any_orthonormal_vector());
    let bz = bx.cross(by).try_normalize().unwrap_or(Vec3::Z);
    bx = by.cross(bz).try_normalize().unwrap_or(bx);
    safe_quat(Quat::from_mat3(&Mat3::from_cols(bx, by, bz))).unwrap_or(Quat::IDENTITY)
}

pub(crate) fn safe_rotation_arc(from: Vec3, to: Vec3, fallback_axis: Vec3) -> Quat {
    let Some(a) = from.try_normalize() else {
        return Quat::IDENTITY;
    };
    let Some(b) = to.try_normalize() else {
        return Quat::IDENTITY;
    };
    let d = a.dot(b).clamp(-1.0, 1.0);
    if d > 1.0 - 1e-6 {
        return Quat::IDENTITY;
    }
    if d < -1.0 + 1e-6 {
        let axis = (fallback_axis - a * fallback_axis.dot(a))
            .try_normalize()
            .unwrap_or_else(|| a.any_orthonormal_vector());
        return Quat::from_axis_angle(axis, std::f32::consts::PI);
    }
    let cross = a.cross(b);
    let q = Quat::from_xyzw(cross.x, cross.y, cross.z, 1.0 + d);
    safe_quat(q).unwrap_or(Quat::IDENTITY)
}

fn resolve_bend_dir(
    p_a: Vec3,
    p_b: Vec3,
    dir: Vec3,
    pole_target: Option<Vec3>,
    default_bend: Vec3,
) -> Vec3 {
    let project = |v: Vec3| (v - dir * v.dot(dir)).try_normalize();
    if let Some(pole) = pole_target {
        if let Some(b) = project(pole - p_a) {
            return b;
        }
    }
    if let Some(b) = project(p_b - p_a) {
        return b;
    }
    if let Some(b) = project(default_bend) {
        return b;
    }
    dir.any_orthonormal_vector()
}

/// Analytical 2-Bone IK solver (`upper -> mid -> end`) with pole-target plane alignment
/// and singularity-safe extension clamping (zero NaNs at `target_dist >= L1 + L2`).
pub fn solve_two_bone_ik(
    skeleton: &Skeleton,
    pose: &mut Pose,
    params: &TwoBoneIkParams,
) -> Result<IkResult, String> {
    let n = skeleton.joints.len();
    if params.upper >= n || params.mid >= n || params.end >= n {
        return Err("IK joint index out of range".to_owned());
    }
    if !params.target.is_finite() {
        return Err("IK target must be finite".to_owned());
    }
    if skeleton.joints[params.mid].parent != Some(params.upper)
        || skeleton.joints[params.end].parent != Some(params.mid)
    {
        return Err("2-bone IK requires upper -> mid -> end parent-child chain".to_owned());
    }

    let world = skeleton.world_pose_transforms(pose);
    let rest_world = skeleton.world_rest_transforms();
    let p_a = world[params.upper].transform_point3(Vec3::ZERO);
    let p_b = world[params.mid].transform_point3(Vec3::ZERO);
    let p_c = world[params.end].transform_point3(Vec3::ZERO);

    let l1 = (p_b - p_a).length();
    let l2 = (p_c - p_b).length();
    if l1 < 1e-5 || l2 < 1e-5 {
        return Err("2-bone IK limbs must have non-zero length".to_owned());
    }

    let to_target = params.target - p_a;
    let raw_dist = to_target.length();
    let dir = if raw_dist > 1e-6 {
        to_target / raw_dist
    } else {
        (p_c - p_a).try_normalize().unwrap_or(Vec3::NEG_Y)
    };
    let bend_dir = resolve_bend_dir(p_a, p_b, dir, params.pole_target, params.default_bend_dir);

    let max_reach = l1 + l2;
    let min_reach = (l1 - l2).abs() + 1e-5;
    let (desired_ab, desired_bc, reached) = if raw_dist >= max_reach - 1e-5 {
        (dir * l1, dir * l2, raw_dist <= max_reach + 1e-4)
    } else {
        let d = raw_dist.max(min_reach);
        let cos_a = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
        let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
        let new_b = p_a + dir * (l1 * cos_a) + bend_dir * (l1 * sin_a);
        let new_c = p_a + dir * d;
        (new_b - p_a, new_c - new_b, (d - raw_dist).abs() < 1e-3)
    };

    let old_ra_local = pose.rotations[params.upper];
    let old_rb_local = pose.rotations[params.mid];

    let r_p = match skeleton.joints[params.upper].parent {
        Some(p) => extract_orthonormal_rot(world[p]),
        None => Quat::IDENTITY,
    };
    let r_a_old = extract_orthonormal_rot(world[params.upper]);
    let cur_ab = (p_b - p_a).try_normalize().unwrap_or(dir);
    let dq_a = safe_rotation_arc(cur_ab, desired_ab.normalize(), bend_dir);
    let r_a_aligned = (dq_a * r_a_old).normalize();

    // Align twist around `desired_ab` so the limb's anatomical forward vector faces `bend_dir`.
    let r_a_rest = extract_orthonormal_rot(rest_world[params.upper]);
    let fwd_hint = params.default_bend_dir.try_normalize().unwrap_or(Vec3::Z);
    let ab_unit = desired_ab.normalize();
    let f_dst = (bend_dir - ab_unit * bend_dir.dot(ab_unit)).try_normalize();
    let local_fwd = r_a_rest.inverse() * fwd_hint;
    let cur_fwd = r_a_aligned * local_fwd;
    let f_cur = (cur_fwd - ab_unit * cur_fwd.dot(ab_unit))
        .try_normalize()
        .or_else(|| {
            let alt = r_a_rest.inverse() * fwd_hint.any_orthonormal_vector();
            let v = r_a_aligned * alt;
            (v - ab_unit * v.dot(ab_unit)).try_normalize()
        });
    let q_twist = match (f_cur, f_dst) {
        (Some(fc), Some(fd)) => safe_rotation_arc(fc, fd, ab_unit),
        _ => Quat::IDENTITY,
    };
    let r_a_new = (q_twist * r_a_aligned).normalize();
    let new_ra_local = (r_p.inverse() * r_a_new).normalize();

    let r_b_cur_world = (r_a_new * old_rb_local).normalize();
    let local_bc = pose.translations[params.end] * pose.scales[params.mid].max(Vec3::splat(1e-4));
    let cur_bc_dir = (r_b_cur_world * local_bc)
        .try_normalize()
        .unwrap_or(ab_unit);
    let des_bc_dir = desired_bc.normalize();
    let dq_b = safe_rotation_arc(cur_bc_dir, des_bc_dir, bend_dir.cross(ab_unit));
    let r_b_new = (dq_b * r_b_cur_world).normalize();
    let new_rb_local = (r_a_new.inverse() * r_b_new).normalize();

    let w = params.weight.clamp(0.0, 1.0);
    pose.rotations[params.upper] = slerp_shortest(old_ra_local, new_ra_local, w);
    pose.rotations[params.mid] = slerp_shortest(old_rb_local, new_rb_local, w);

    let after = skeleton.world_pose_positions(pose);
    let end_pos = after[params.end];
    let error = (end_pos - params.target).length();
    Ok(IkResult {
        reached: reached || error < 1e-3,
        error,
        iterations: 1,
        end_pos,
    })
}

fn slerp_shortest(a: Quat, mut b: Quat, t: f32) -> Quat {
    if a.dot(b) < 0.0 {
        b = -b;
    }
    a.slerp(b, t).normalize()
}

fn apply_constraint(
    dir: Vec3,
    ref_dir: Vec3,
    parent_rot: Quat,
    constraint: JointConstraint,
) -> Vec3 {
    match constraint {
        JointConstraint::None => dir,
        JointConstraint::Cone { max_angle_rad } => {
            let max_a = max_angle_rad.clamp(0.01, std::f32::consts::PI);
            let d = dir.dot(ref_dir).clamp(-1.0, 1.0);
            let ang = d.acos();
            if ang <= max_a {
                return dir;
            }
            let ortho = (dir - ref_dir * d)
                .try_normalize()
                .unwrap_or_else(|| ref_dir.any_orthonormal_vector());
            (ref_dir * max_a.cos() + ortho * max_a.sin()).normalize()
        }
        JointConstraint::Hinge {
            local_axis,
            min_angle_rad,
            max_angle_rad,
        } => {
            let axis = (parent_rot * local_axis).try_normalize().unwrap_or(Vec3::X);
            let proj = (dir - axis * dir.dot(axis))
                .try_normalize()
                .unwrap_or(ref_dir);
            let ref_proj = (ref_dir - axis * ref_dir.dot(axis))
                .try_normalize()
                .unwrap_or(proj);
            let sin_a = axis.dot(ref_proj.cross(proj));
            let cos_a = ref_proj.dot(proj).clamp(-1.0, 1.0);
            let ang = sin_a.atan2(cos_a);
            let lo = min_angle_rad.min(max_angle_rad);
            let hi = min_angle_rad.max(max_angle_rad);
            let clamped = ang.clamp(lo, hi);
            (Quat::from_axis_angle(axis, clamped) * ref_proj).normalize()
        }
    }
}

/// FABRIK iterative solver for arbitrary-length bone chains with optional cone/hinge
/// angular constraints. Updates `pose.rotations` for `chain[0..chain.len()-1]`.
pub fn solve_fabrik(
    skeleton: &Skeleton,
    pose: &mut Pose,
    params: &FabrikParams<'_>,
) -> Result<IkResult, String> {
    let m = params.chain.len();
    if m < 2 {
        return Err("FABRIK chain needs at least 2 joints".to_owned());
    }
    if !params.target.is_finite() {
        return Err("FABRIK target must be finite".to_owned());
    }
    let n = skeleton.joints.len();
    for (k, &ji) in params.chain.iter().enumerate() {
        if ji >= n {
            return Err(format!("FABRIK joint {ji} out of range"));
        }
        if k > 0 && skeleton.joints[ji].parent != Some(params.chain[k - 1]) {
            return Err("FABRIK chain joints must form a contiguous parent-child path".to_owned());
        }
    }

    let world = skeleton.world_pose_transforms(pose);
    let mut p: Vec<Vec3> = params
        .chain
        .iter()
        .map(|&ji| world[ji].transform_point3(Vec3::ZERO))
        .collect();
    let mut lengths = Vec::with_capacity(m - 1);
    let mut initial_dirs = Vec::with_capacity(m - 1);
    for i in 0..m - 1 {
        let seg = p[i + 1] - p[i];
        let len = seg.length();
        if len < 1e-6 {
            return Err("FABRIK chain contains zero-length bone".to_owned());
        }
        lengths.push(len);
        initial_dirs.push(seg / len);
    }

    let origin = p[0];
    let total_len: f32 = lengths.iter().sum();
    let root_parent_rot = match skeleton.joints[params.chain[0]].parent {
        Some(pj) => extract_orthonormal_rot(world[pj]),
        None => Quat::IDENTITY,
    };
    // Keep the root constraint cone anchored to the rest bone orientation in parent space
    // rather than the current posed bone direction so repeated calls do not drift.
    let root_rest_dir = (root_parent_rot
        * skeleton.joints[params.chain[0]].rest_rotation
        * skeleton.joints[params.chain[1]].rest_translation)
        .try_normalize()
        .unwrap_or(initial_dirs[0]);
    let tol = params.tolerance.max(1e-4);
    let max_iter = params.max_iterations.clamp(1, 128);
    let mut iters = 0usize;

    if (params.target - origin).length() >= total_len - 1e-5 {
        let dir = (params.target - origin)
            .try_normalize()
            .unwrap_or(root_rest_dir);
        let mut ref_d = root_rest_dir;
        let mut acc_rot = root_parent_rot;
        for i in 0..m - 1 {
            let c = params
                .constraints
                .get(i)
                .copied()
                .unwrap_or(JointConstraint::None);
            let d = apply_constraint(dir, ref_d, acc_rot, c);
            p[i + 1] = p[i] + d * lengths[i];
            acc_rot = safe_rotation_arc(ref_d, d, Vec3::Z) * acc_rot;
            ref_d = d;
        }
        iters = 1;
    } else {
        for it in 0..max_iter {
            iters = it + 1;
            if (p[m - 1] - params.target).length() <= tol {
                break;
            }
            // Forward pass (tip -> root).
            p[m - 1] = params.target;
            for i in (0..m - 1).rev() {
                let d = (p[i] - p[i + 1])
                    .try_normalize()
                    .unwrap_or(-initial_dirs[i]);
                p[i] = p[i + 1] + d * lengths[i];
            }
            // Backward pass (root -> tip) with angular constraints.
            p[0] = origin;
            let mut ref_d = root_rest_dir;
            let mut acc_rot = root_parent_rot;
            for i in 0..m - 1 {
                let raw_d = (p[i + 1] - p[i]).try_normalize().unwrap_or(ref_d);
                let c = params
                    .constraints
                    .get(i)
                    .copied()
                    .unwrap_or(JointConstraint::None);
                let d = apply_constraint(raw_d, ref_d, acc_rot, c);
                p[i + 1] = p[i] + d * lengths[i];
                acc_rot = safe_rotation_arc(ref_d, d, Vec3::Z) * acc_rot;
                ref_d = d;
            }
        }
    }

    let w = params.weight.clamp(0.0, 1.0);
    let mut parent_world_rot = root_parent_rot;
    for i in 0..m - 1 {
        let j = params.chain[i];
        let child = params.chain[i + 1];
        let old_local = pose.rotations[j];
        let r_cur_world = (parent_world_rot * old_local).normalize();
        let local_vec = pose.translations[child] * pose.scales[j].max(Vec3::splat(1e-4));
        let cur_dir = (r_cur_world * local_vec)
            .try_normalize()
            .unwrap_or(initial_dirs[i]);
        let des_dir = (p[i + 1] - p[i]).try_normalize().unwrap_or(cur_dir);
        let dq = safe_rotation_arc(cur_dir, des_dir, Vec3::Z);
        let r_new_world = (dq * r_cur_world).normalize();
        let new_local = (parent_world_rot.inverse() * r_new_world).normalize();
        let blended = slerp_shortest(old_local, new_local, w);
        pose.rotations[j] = blended;
        parent_world_rot = (parent_world_rot * blended).normalize();
    }

    let after = skeleton.world_pose_positions(pose);
    let end_pos = after[params.chain[m - 1]];
    let error = (end_pos - params.target).length();
    Ok(IkResult {
        reached: error <= tol,
        error,
        iterations: iters,
        end_pos,
    })
}
