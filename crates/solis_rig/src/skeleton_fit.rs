//! Geometry-aware auto-fit builders for `Humanoid` (21 joints), `Quadruped` (19 joints) and
//! `Chain` (6 joints) skeletons.

use glam::Vec3;

use crate::skeleton::{RigPreset, Skeleton};

fn band_mean<F: Fn(Vec3) -> bool>(
    pts: &[Vec3],
    lo_y: f32,
    h: f32,
    y0: f32,
    y1: f32,
    pred: F,
) -> Option<Vec3> {
    let mut sum = Vec3::ZERO;
    let mut count = 0u32;
    let ya = lo_y + y0 * h;
    let yb = lo_y + y1 * h;
    for &p in pts {
        if p.y >= ya && p.y <= yb && pred(p) {
            sum += p;
            count += 1;
        }
    }
    (count > 0).then(|| sum / count as f32)
}

pub(crate) fn fit_humanoid(
    name: &str,
    pts: &[Vec3],
    lo: Vec3,
    hi: Vec3,
) -> Result<Skeleton, String> {
    let size = hi - lo;
    let h = size.y.max(1e-4);
    let w = size.x.max(1e-4);
    let cx = 0.5 * (lo.x + hi.x);
    let cz = 0.5 * (lo.z + hi.z);

    let torso_z =
        band_mean(pts, lo.y, h, 0.48, 0.78, |p| (p.x - cx).abs() < 0.16 * w).map_or(cz, |c| c.z);
    let head_c = band_mean(pts, lo.y, h, 0.85, 0.99, |p| (p.x - cx).abs() < 0.25 * w)
        .unwrap_or(Vec3::new(cx, lo.y + 0.91 * h, torso_z));
    let neck_c = band_mean(pts, lo.y, h, 0.79, 0.85, |p| (p.x - cx).abs() < 0.18 * w)
        .unwrap_or(Vec3::new(cx, lo.y + 0.82 * h, 0.5 * (torso_z + head_c.z)));

    let hips = Vec3::new(cx, lo.y + 0.50 * h, torso_z);
    let spine = Vec3::new(cx, lo.y + 0.61 * h, torso_z);
    let chest = Vec3::new(cx, lo.y + 0.73 * h, torso_z);
    let neck = Vec3::new(cx, lo.y + 0.82 * h, neck_c.z);
    let head = Vec3::new(cx, lo.y + 0.89 * h, head_c.z);

    let fit_arm = |side: f32| -> (Vec3, Vec3, Vec3, Vec3) {
        let mut max_dx = 0.0f32;
        for &p in pts {
            let yn = (p.y - lo.y) / h;
            let dx = side * (p.x - cx);
            if (0.36..=0.88).contains(&yn) && dx > max_dx {
                max_dx = dx;
            }
        }
        let reach = max_dx.max(0.28 * h);
        let sh_dx = (0.075 * h).min(0.25 * reach);
        let ua_dx = (0.14 * h).clamp(0.22 * reach, 0.38 * reach);
        let el_dx = (0.58 * reach).max(ua_dx + 0.05 * h);
        let ha_dx = (0.88 * reach).max(el_dx + 0.05 * h);

        let arm_at = |target_dx: f32, fallback_y: f32| -> Vec3 {
            let band = (0.09 * reach).max(0.025 * h);
            let mut sum = Vec3::ZERO;
            let mut n = 0u32;
            for &p in pts {
                let yn = (p.y - lo.y) / h;
                let dx = side * (p.x - cx);
                if (0.35..=0.88).contains(&yn) && (dx - target_dx).abs() <= band {
                    sum += p;
                    n += 1;
                }
            }
            if n > 0 {
                let c = sum / n as f32;
                Vec3::new(cx + side * target_dx, c.y, c.z)
            } else {
                Vec3::new(cx + side * target_dx, fallback_y, torso_z)
            }
        };

        let shoulder = Vec3::new(cx + side * sh_dx, lo.y + 0.77 * h, torso_z);
        let upper_arm = arm_at(ua_dx, lo.y + 0.76 * h);
        let lower_arm = arm_at(el_dx, lo.y + 0.65 * h);
        let hand = arm_at(ha_dx, lo.y + 0.54 * h);
        (shoulder, upper_arm, lower_arm, hand)
    };

    let fit_leg = |side: f32| -> (Vec3, Vec3, Vec3, Vec3) {
        let min_sep = 0.015 * h;
        let def_x = cx + side * 0.075 * h;
        let leg_at = |y0: f32, y1: f32, y_target: f32, fallback_x: f32| -> Vec3 {
            let c = band_mean(pts, lo.y, h, y0, y1, |p| side * (p.x - cx) > min_sep);
            match c {
                Some(v) => Vec3::new(v.x, lo.y + y_target * h, v.z),
                None => Vec3::new(fallback_x, lo.y + y_target * h, torso_z),
            }
        };
        let upper_leg = leg_at(0.38, 0.48, 0.47, def_x);
        let lower_leg = leg_at(0.22, 0.30, 0.26, upper_leg.x);
        let foot = leg_at(0.05, 0.12, 0.065, lower_leg.x);

        let mut toe_z = foot.z + 0.07 * h;
        let mut max_fz = f32::MIN;
        for &p in pts {
            let yn = (p.y - lo.y) / h;
            if yn <= 0.08 && side * (p.x - cx) > min_sep && p.z > max_fz {
                max_fz = p.z;
            }
        }
        if max_fz > foot.z + 0.02 * h {
            toe_z = (max_fz - 0.015 * h).max(foot.z + 0.04 * h);
        }
        let toe = Vec3::new(foot.x, lo.y + 0.025 * h, toe_z);
        (upper_leg, lower_leg, foot, toe)
    };

    let (sh_l, ua_l, la_l, ha_l) = fit_arm(1.0);
    let (sh_r, ua_r, la_r, ha_r) = fit_arm(-1.0);
    let (ul_l, ll_l, ft_l, to_l) = fit_leg(1.0);
    let (ul_r, ll_r, ft_r, to_r) = fit_leg(-1.0);

    let specs: [(&str, Option<usize>, Vec3); 21] = [
        ("Hips", None, hips),
        ("Spine", Some(0), spine),
        ("Chest", Some(1), chest),
        ("Neck", Some(2), neck),
        ("Head", Some(3), head),
        ("Shoulder.L", Some(2), sh_l),
        ("UpperArm.L", Some(5), ua_l),
        ("LowerArm.L", Some(6), la_l),
        ("Hand.L", Some(7), ha_l),
        ("Shoulder.R", Some(2), sh_r),
        ("UpperArm.R", Some(9), ua_r),
        ("LowerArm.R", Some(10), la_r),
        ("Hand.R", Some(11), ha_r),
        ("UpperLeg.L", Some(0), ul_l),
        ("LowerLeg.L", Some(13), ll_l),
        ("Foot.L", Some(14), ft_l),
        ("Toe.L", Some(15), to_l),
        ("UpperLeg.R", Some(0), ul_r),
        ("LowerLeg.R", Some(17), ll_r),
        ("Foot.R", Some(18), ft_r),
        ("Toe.R", Some(19), to_r),
    ];
    Skeleton::from_world_joints(format!("{name}_HumanoidRig"), RigPreset::Humanoid, &specs)
}

pub(crate) fn fit_quadruped(
    name: &str,
    pts: &[Vec3],
    lo: Vec3,
    hi: Vec3,
) -> Result<Skeleton, String> {
    let size = hi - lo;
    let h = size.y.max(1e-4);
    let len = size.z.max(1e-4);
    let w = size.x.max(1e-4);
    let cx = 0.5 * (lo.x + hi.x);
    let leg_x = (0.22 * w).max(0.05 * len);

    let back_z = lo.z + 0.24 * len;
    let mid_z = lo.z + 0.50 * len;
    let front_z = lo.z + 0.74 * len;
    let spine_y = band_mean(pts, lo.y, h, 0.45, 0.85, |p| (p.x - cx).abs() < 0.3 * w)
        .map_or(lo.y + 0.62 * h, |c| c.y);

    let hips = Vec3::new(cx, spine_y, back_z);
    let spine = Vec3::new(cx, spine_y + 0.02 * h, mid_z);
    let chest = Vec3::new(cx, spine_y + 0.04 * h, front_z);
    let neck = Vec3::new(cx, lo.y + 0.76 * h, lo.z + 0.84 * len);
    let head = Vec3::new(cx, lo.y + 0.86 * h, lo.z + 0.94 * len);
    let tail0 = Vec3::new(cx, spine_y - 0.02 * h, lo.z + 0.14 * len);
    let tail1 = Vec3::new(cx, spine_y - 0.10 * h, lo.z + 0.04 * len);

    let leg = |side: f32, z: f32| -> (Vec3, Vec3, Vec3) {
        let x = cx + side * leg_x;
        (
            Vec3::new(x, spine_y - 0.06 * h, z),
            Vec3::new(x, lo.y + 0.28 * h, z),
            Vec3::new(x, lo.y + 0.04 * h, z + 0.03 * len),
        )
    };
    let (fl_u, fl_l, fl_f) = leg(1.0, front_z);
    let (fr_u, fr_l, fr_f) = leg(-1.0, front_z);
    let (bl_u, bl_l, bl_f) = leg(1.0, back_z);
    let (br_u, br_l, br_f) = leg(-1.0, back_z);

    let specs: [(&str, Option<usize>, Vec3); 19] = [
        ("Hips", None, hips),
        ("Spine", Some(0), spine),
        ("Chest", Some(1), chest),
        ("Neck", Some(2), neck),
        ("Head", Some(3), head),
        ("Tail0", Some(0), tail0),
        ("Tail1", Some(5), tail1),
        ("FrontLegUpper.L", Some(2), fl_u),
        ("FrontLegLower.L", Some(7), fl_l),
        ("FrontFoot.L", Some(8), fl_f),
        ("FrontLegUpper.R", Some(2), fr_u),
        ("FrontLegLower.R", Some(10), fr_l),
        ("FrontFoot.R", Some(11), fr_f),
        ("BackLegUpper.L", Some(0), bl_u),
        ("BackLegLower.L", Some(13), bl_l),
        ("BackFoot.L", Some(14), bl_f),
        ("BackLegUpper.R", Some(0), br_u),
        ("BackLegLower.R", Some(16), br_l),
        ("BackFoot.R", Some(17), br_f),
    ];
    Skeleton::from_world_joints(format!("{name}_QuadrupedRig"), RigPreset::Quadruped, &specs)
}

pub(crate) fn fit_chain(
    name: &str,
    pts: &[Vec3],
    lo: Vec3,
    hi: Vec3,
    count: usize,
) -> Result<Skeleton, String> {
    let size = hi - lo;
    let center = 0.5 * (lo + hi);
    let axis = if size.y >= size.x && size.y >= size.z {
        1
    } else if size.x >= size.z {
        0
    } else {
        2
    };
    let count = count.max(2);
    let a_lo = lo.to_array()[axis];
    let a_len = size.to_array()[axis].max(1e-4);
    let mut positions = Vec::with_capacity(count);
    let mut names = Vec::with_capacity(count);

    for i in 0..count {
        let t = (i as f32 + 0.5) / count as f32;
        let t0 = i as f32 / count as f32;
        let t1 = (i + 1) as f32 / count as f32;
        let mut sum = Vec3::ZERO;
        let mut n = 0u32;
        for &p in pts {
            let v = (p.to_array()[axis] - a_lo) / a_len;
            if v >= t0 && v <= t1 {
                sum += p;
                n += 1;
            }
        }
        let mut pos = if n > 0 { sum / n as f32 } else { center };
        let mut arr = pos.to_array();
        arr[axis] = a_lo + t * a_len;
        pos = Vec3::from(arr);
        positions.push(pos);
        names.push(format!("Bone_{i}"));
    }

    let specs: Vec<(&str, Option<usize>, Vec3)> = (0..count)
        .map(|i| (names[i].as_str(), i.checked_sub(1), positions[i]))
        .collect();
    Skeleton::from_world_joints(format!("{name}_ChainRig"), RigPreset::Chain, &specs)
}
