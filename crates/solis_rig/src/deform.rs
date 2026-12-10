//! Skeletal pose evaluation and mesh deformation: Linear Blend Skinning (LBS) and Dual
//! Quaternion Skinning (DQS) for volume-preserving joint twists.

use glam::{Mat3, Mat4, Quat, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use solis_core::scene::Mesh;

use crate::morph::MorphSet;
use crate::safe_quat;
use crate::skeleton::Skeleton;
use crate::skin::SkinWeights;

/// Skinning algorithm used to deform vertices and normals.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SkinMode {
    /// Classic Linear Blend Skinning (fast, standard glTF reference).
    LinearBlend,
    /// Dual Quaternion Skinning (Kavan et al. 2008: preserves volume under twist).
    #[default]
    DualQuaternion,
}

impl SkinMode {
    pub const ALL: [Self; 2] = [Self::DualQuaternion, Self::LinearBlend];

    pub fn label(self) -> &'static str {
        match self {
            Self::LinearBlend => "LBS",
            Self::DualQuaternion => "DQS",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lbs" | "linear" | "linear_blend" => Some(Self::LinearBlend),
            "dqs" | "dual_quat" | "dual_quaternion" => Some(Self::DualQuaternion),
            _ => None,
        }
    }
}

/// Local TRS transforms for every joint in a [`Skeleton`].
#[derive(Debug, Clone, PartialEq)]
pub struct Pose {
    pub translations: Vec<Vec3>,
    pub rotations: Vec<Quat>,
    pub scales: Vec<Vec3>,
}

impl Skeleton {
    /// Returns the rest pose (copied from each joint's rest TRS).
    pub fn rest_pose(&self) -> Pose {
        Pose {
            translations: self.joints.iter().map(|j| j.rest_translation).collect(),
            rotations: self
                .joints
                .iter()
                .map(|j| safe_quat(j.rest_rotation).unwrap_or(Quat::IDENTITY))
                .collect(),
            scales: self.joints.iter().map(|j| j.rest_scale).collect(),
        }
    }

    /// Evaluates world-space transforms of every joint in `pose`.
    pub fn world_pose_transforms(&self, pose: &Pose) -> Vec<Mat4> {
        let mut world = Vec::with_capacity(self.joints.len());
        for (i, j) in self.joints.iter().enumerate() {
            let t = pose
                .translations
                .get(i)
                .copied()
                .unwrap_or(j.rest_translation);
            let r = pose
                .rotations
                .get(i)
                .copied()
                .and_then(safe_quat)
                .unwrap_or(j.rest_rotation);
            let s = pose
                .scales
                .get(i)
                .copied()
                .unwrap_or(j.rest_scale)
                .max(Vec3::splat(1e-4));
            let local = Mat4::from_scale_rotation_translation(s, r, t);
            let wm = match j.parent.and_then(|p| world.get(p).copied()) {
                Some(pm) => pm * local,
                None => local,
            };
            world.push(wm);
        }
        world
    }

    /// World-space joint positions in `pose`.
    pub fn world_pose_positions(&self, pose: &Pose) -> Vec<Vec3> {
        self.world_pose_transforms(pose)
            .into_iter()
            .map(|m| m.transform_point3(Vec3::ZERO))
            .collect()
    }

    /// Skinning matrices `M_world[j] * inverse_bind_matrix[j]` for every joint.
    pub fn skin_matrices(&self, pose: &Pose) -> Vec<Mat4> {
        let world = self.world_pose_transforms(pose);
        world
            .iter()
            .zip(self.joints.iter())
            .map(|(&wm, j)| wm * j.inverse_bind_matrix)
            .collect()
    }
}

/// Dual quaternion `(real, dual)` plus extracted per-joint scale for DQS.
#[derive(Debug, Clone, Copy)]
struct DualQuat {
    real: Vec4,
    dual: Vec4,
    scale: Vec3,
}

/// Panic-free decomposition of an arbitrary skinning matrix into `(real, dual, scale)`.
/// Handles degenerate, zero-scale or reflected matrices without triggering `glam_assert!`.
fn mat4_to_dual_quat(m: Mat4) -> DualQuat {
    let trans = m.w_axis.truncate();
    let cx = m.x_axis.truncate();
    let cy = m.y_axis.truncate();
    let cz = m.z_axis.truncate();
    let sx = cx.length();
    let sy = cy.length();
    let sz = cz.length();

    let mut q = if sx > 1e-6 && sy > 1e-6 && sz > 1e-6 {
        let mut bx = cx / sx;
        let by_raw = cy / sy;
        let by = (by_raw - bx * bx.dot(by_raw))
            .try_normalize()
            .unwrap_or_else(|| fallback_tangent(bx));
        let bz = bx.cross(by).try_normalize().unwrap_or(Vec3::Z);
        bx = by.cross(bz).try_normalize().unwrap_or(bx);
        safe_quat(Quat::from_mat3(&Mat3::from_cols(bx, by, bz))).unwrap_or(Quat::IDENTITY)
    } else {
        Quat::IDENTITY
    };
    if !q.is_finite() {
        q = Quat::IDENTITY;
    }

    let r = Vec4::new(q.x, q.y, q.z, q.w);
    let tq = Quat::from_xyzw(trans.x, trans.y, trans.z, 0.0);
    let dq = tq * q;
    let d = 0.5 * Vec4::new(dq.x, dq.y, dq.z, dq.w);
    let scale = Vec3::new(sx, sy, sz).max(Vec3::splat(1e-4));
    DualQuat {
        real: r,
        dual: d,
        scale,
    }
}

fn normal_matrix(m: Mat3) -> Mat3 {
    let det = m.determinant();
    if det.is_finite() && det.abs() > 1e-8 {
        m.inverse().transpose()
    } else {
        m
    }
}

fn deform_vertex_lbs(
    pos: Vec3,
    norm: Vec3,
    tang: Option<Vec4>,
    joints: [u16; 4],
    weights: [f32; 4],
    mats: &[Mat4],
) -> (Vec3, Vec3, Option<Vec4>) {
    let mut blended = Mat4::ZERO;
    for k in 0..4 {
        let w = weights[k];
        if w <= 0.0 {
            continue;
        }
        if let Some(&m) = mats.get(joints[k] as usize) {
            blended += m * w;
        }
    }
    let p = blended.transform_point3(pos);
    let lin = Mat3::from_mat4(blended);
    let n = (normal_matrix(lin) * norm)
        .try_normalize()
        .or_else(|| (lin * norm).try_normalize())
        .unwrap_or(norm);
    let t = tang.map(|tv| {
        let dir = lin * tv.truncate();
        let ortho = (dir - n * n.dot(dir))
            .try_normalize()
            .unwrap_or_else(|| fallback_tangent(n));
        Vec4::new(ortho.x, ortho.y, ortho.z, tv.w)
    });
    (p, n, t)
}

fn deform_vertex_dqs(
    pos: Vec3,
    norm: Vec3,
    tang: Option<Vec4>,
    joints: [u16; 4],
    weights: [f32; 4],
    dqs: &[DualQuat],
) -> (Vec3, Vec3, Option<Vec4>) {
    let mut ref_r: Option<Vec4> = None;
    let mut sum_r = Vec4::ZERO;
    let mut sum_d = Vec4::ZERO;
    let mut sum_s = Vec3::ZERO;
    let mut w_total = 0.0f32;

    for k in 0..4 {
        let w = weights[k];
        if w <= 0.0 {
            continue;
        }
        let Some(&dq) = dqs.get(joints[k] as usize) else {
            continue;
        };
        let sign = match ref_r {
            Some(rr) if dq.real.dot(rr) < 0.0 => -1.0,
            Some(_) => 1.0,
            None => {
                ref_r = Some(dq.real);
                1.0
            }
        };
        sum_r += dq.real * (w * sign);
        sum_d += dq.dual * (w * sign);
        sum_s += dq.scale * w;
        w_total += w;
    }

    let len = sum_r.length();
    if len < 1e-8 || w_total < 1e-8 {
        return (pos, norm, tang);
    }
    let inv_len = 1.0 / len;
    let q0 = sum_r * inv_len;
    let qe = sum_d * inv_len - q0 * (q0.dot(sum_d * inv_len));

    let rot = Quat::from_xyzw(q0.x, q0.y, q0.z, q0.w);
    let dual_q = Quat::from_xyzw(qe.x, qe.y, qe.z, qe.w);
    let tq = dual_q * rot.conjugate();
    let trans = Vec3::new(tq.x, tq.y, tq.z) * 2.0;
    let scale = (sum_s / w_total).max(Vec3::splat(1e-4));

    let p = rot * (pos * scale) + trans;
    let n = (rot * (norm / scale)).try_normalize().unwrap_or(norm);
    let t = tang.map(|tv| {
        let dir = rot * (tv.truncate() * scale);
        let ortho = (dir - n * n.dot(dir))
            .try_normalize()
            .unwrap_or_else(|| fallback_tangent(n));
        Vec4::new(ortho.x, ortho.y, ortho.z, tv.w)
    });
    (p, n, t)
}

fn fallback_tangent(n: Vec3) -> Vec3 {
    let up = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    up.cross(n).try_normalize().unwrap_or(Vec3::X)
}

fn validate_skin_inputs(
    rest: &Mesh,
    skeleton: &Skeleton,
    weights: &SkinWeights,
) -> Result<(), String> {
    if weights.joints.len() != rest.positions.len() || weights.weights.len() != rest.positions.len()
    {
        return Err(format!(
            "skin weights count ({}) does not match mesh vertices ({})",
            weights.joints.len(),
            rest.positions.len()
        ));
    }
    if skeleton.joints.is_empty() {
        return Err("skeleton has no joints".to_owned());
    }
    Ok(())
}

/// Computes smooth fallback vertex normals when `rest.normals` is `None`.
fn smooth_rest_normals(rest: &Mesh) -> Vec<Vec3> {
    if let Some(ns) = &rest.normals {
        if ns.len() == rest.positions.len() {
            return ns
                .iter()
                .map(|n| n.try_normalize().unwrap_or(Vec3::Y))
                .collect();
        }
    }
    let mut acc = vec![Vec3::ZERO; rest.positions.len()];
    for tri in rest.indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| i as usize);
        if a < acc.len() && b < acc.len() && c < acc.len() {
            let fn_ = (rest.positions[b] - rest.positions[a])
                .cross(rest.positions[c] - rest.positions[a]);
            acc[a] += fn_;
            acc[b] += fn_;
            acc[c] += fn_;
        }
    }
    acc.into_iter()
        .map(|n| n.try_normalize().unwrap_or(Vec3::Y))
        .collect()
}

/// Deforms `rest` mesh into a new [`Mesh`] using `skeleton`, `weights`, `pose` and `mode`.
pub fn skin_mesh(
    rest: &Mesh,
    skeleton: &Skeleton,
    weights: &SkinWeights,
    pose: &Pose,
    mode: SkinMode,
) -> Result<Mesh, String> {
    skin_mesh_with_morphs(rest, None, None, skeleton, weights, pose, mode)
}

/// Applies `morphs` (pre-skinning per glTF 2.0 order) and then deforms `rest` by `skeleton`.
pub fn skin_mesh_with_morphs(
    rest: &Mesh,
    morphs: Option<&MorphSet>,
    morph_weights: Option<&[f32]>,
    skeleton: &Skeleton,
    weights: &SkinWeights,
    pose: &Pose,
    mode: SkinMode,
) -> Result<Mesh, String> {
    validate_skin_inputs(rest, skeleton, weights)?;
    let mats = skeleton.skin_matrices(pose);
    let dqs: Vec<DualQuat> = if mode == SkinMode::DualQuaternion {
        mats.iter().copied().map(mat4_to_dual_quat).collect()
    } else {
        Vec::new()
    };
    let rest_norms = smooth_rest_normals(rest);
    let n = rest.positions.len();

    let (base_pos, base_norm) = if let Some(ms) = morphs.filter(|m| !m.targets.is_empty()) {
        let mut mp = vec![Vec3::ZERO; n];
        let mut mn = vec![Vec3::Y; n];
        ms.apply_to_buffers(
            &rest.positions,
            &rest_norms,
            morph_weights,
            &mut mp,
            &mut mn,
        )?;
        (mp, mn)
    } else {
        (rest.positions.clone(), rest_norms)
    };

    let mut positions = Vec::with_capacity(n);
    let mut normals = Vec::with_capacity(n);
    let mut tangents = rest.tangents.as_ref().map(|_| Vec::with_capacity(n));

    for i in 0..n {
        let p0 = base_pos[i];
        let n0 = base_norm[i];
        let t0 = rest.tangents.as_ref().and_then(|ts| ts.get(i).copied());
        let (p, nm, tg) = match mode {
            SkinMode::LinearBlend => {
                deform_vertex_lbs(p0, n0, t0, weights.joints[i], weights.weights[i], &mats)
            }
            SkinMode::DualQuaternion => {
                deform_vertex_dqs(p0, n0, t0, weights.joints[i], weights.weights[i], &dqs)
            }
        };
        positions.push(p);
        normals.push(nm);
        if let (Some(out_t), Some(tv)) = (&mut tangents, tg) {
            out_t.push(tv);
        }
    }

    Ok(Mesh {
        name: rest.name.clone(),
        positions,
        normals: Some(normals),
        uvs: rest.uvs.clone(),
        tangents,
        indices: rest.indices.clone(),
        material: rest.material,
    })
}

/// Deforms `rest` directly into packed world-space GPU deform vertices (`[px,py,pz,0,nx,ny,nz,0]`)
/// for zero-rebuild `solis_gpu::DeformRefit` updates.
pub fn skin_to_deform_verts(
    rest: &Mesh,
    skeleton: &Skeleton,
    weights: &SkinWeights,
    pose: &Pose,
    mode: SkinMode,
    world_xform: Mat4,
    out: &mut Vec<[f32; 8]>,
) -> Result<(), String> {
    skin_to_deform_verts_with_morphs(
        rest,
        None,
        None,
        skeleton,
        weights,
        pose,
        mode,
        world_xform,
        out,
    )
}

/// Morphs then skins `rest` into packed world-space GPU deform vertices.
#[allow(clippy::too_many_arguments)]
pub fn skin_to_deform_verts_with_morphs(
    rest: &Mesh,
    morphs: Option<&MorphSet>,
    morph_weights: Option<&[f32]>,
    skeleton: &Skeleton,
    weights: &SkinWeights,
    pose: &Pose,
    mode: SkinMode,
    world_xform: Mat4,
    out: &mut Vec<[f32; 8]>,
) -> Result<(), String> {
    validate_skin_inputs(rest, skeleton, weights)?;
    let mats = skeleton.skin_matrices(pose);
    let dqs: Vec<DualQuat> = if mode == SkinMode::DualQuaternion {
        mats.iter().copied().map(mat4_to_dual_quat).collect()
    } else {
        Vec::new()
    };
    let rest_norms = smooth_rest_normals(rest);
    let n = rest.positions.len();
    let (base_pos, base_norm) = if let Some(ms) = morphs.filter(|m| !m.targets.is_empty()) {
        let mut mp = vec![Vec3::ZERO; n];
        let mut mn = vec![Vec3::Y; n];
        ms.apply_to_buffers(
            &rest.positions,
            &rest_norms,
            morph_weights,
            &mut mp,
            &mut mn,
        )?;
        (mp, mn)
    } else {
        (rest.positions.clone(), rest_norms)
    };
    let norm_m = normal_matrix(Mat3::from_mat4(world_xform));
    out.clear();
    out.reserve(n);

    for i in 0..n {
        let p0 = base_pos[i];
        let n0 = base_norm[i];
        let (p, nm, _) = match mode {
            SkinMode::LinearBlend => {
                deform_vertex_lbs(p0, n0, None, weights.joints[i], weights.weights[i], &mats)
            }
            SkinMode::DualQuaternion => {
                deform_vertex_dqs(p0, n0, None, weights.joints[i], weights.weights[i], &dqs)
            }
        };
        let wp = world_xform.transform_point3(p);
        let wn = (norm_m * nm).try_normalize().unwrap_or(Vec3::Y);
        out.push([wp.x, wp.y, wp.z, 0.0, wn.x, wn.y, wn.z, 0.0]);
    }
    Ok(())
}
