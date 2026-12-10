//! Named attachment sockets on skeleton bones (`hand_r_socket`, `hand_l_socket`,
//! `head_socket`, `back_socket`) with local TRS offsets.

use glam::{Mat3, Mat4, Quat, Vec3};
use solis_core::graph::Transform;

use crate::deform::Pose;
use crate::skeleton::{RigPreset, Skeleton};

#[derive(Debug, Clone, PartialEq)]
pub struct AttachmentSocket {
    pub name: String,
    pub joint: usize,
    pub local_offset: Transform,
}

impl AttachmentSocket {
    /// World/model-space matrix of this socket for a posed skeleton with `rig_world`.
    pub fn world_matrix(&self, world_joints: &[Mat4], rig_world: Mat4) -> Option<Mat4> {
        let jm = *world_joints.get(self.joint)?;
        Some(rig_world * jm * self.local_offset.matrix())
    }
}

/// Decomposes a rigid/scaled 4x4 matrix into a `Transform` (`position`, XYZ Euler deg, `scale`).
pub fn decompose_matrix_to_transform(m: Mat4) -> Transform {
    let pos = m.w_axis.truncate();
    let cx = m.x_axis.truncate();
    let cy = m.y_axis.truncate();
    let cz = m.z_axis.truncate();
    let sx = cx.length().max(1e-4);
    let sy = cy.length().max(1e-4);
    let sz = cz.length().max(1e-4);
    let mut bx = cx / sx;
    let by = (cy / sy - bx * bx.dot(cy / sy))
        .try_normalize()
        .unwrap_or(Vec3::Y);
    let bz = bx.cross(by).try_normalize().unwrap_or(Vec3::Z);
    bx = by.cross(bz).try_normalize().unwrap_or(bx);
    let rot = Quat::from_mat3(&Mat3::from_cols(bx, by, bz)).normalize();
    let mut t = Transform {
        position: pos,
        rotation_deg: Vec3::ZERO,
        scale: Vec3::new(sx, sy, sz),
    };
    t.set_rotation(rot);
    t
}

/// Computes the world-space [`Transform`] of `socket` on `skeleton` in `pose`.
pub fn socket_world_transform(
    socket: &AttachmentSocket,
    skeleton: &Skeleton,
    pose: &Pose,
    rig_world: Mat4,
) -> Option<Transform> {
    let world_joints = skeleton.world_pose_transforms(pose);
    let m = socket.world_matrix(&world_joints, rig_world)?;
    Some(decompose_matrix_to_transform(m))
}

/// Default game sockets for `Humanoid` (or fallback tip socket for `Quadruped`/`Chain`).
pub fn default_sockets_for(skeleton: &Skeleton) -> Vec<AttachmentSocket> {
    let mut out = Vec::new();
    let mut push_if = |name: &str, joint_name: &str, offset: Vec3, rot_deg: Vec3| {
        if let Some(joint) = skeleton.find_joint(joint_name) {
            out.push(AttachmentSocket {
                name: name.to_owned(),
                joint,
                local_offset: Transform {
                    position: offset,
                    rotation_deg: rot_deg,
                    scale: Vec3::ONE,
                },
            });
        }
    };
    match skeleton.preset {
        RigPreset::Humanoid => {
            push_if("hand_r_socket", "Hand.R", Vec3::ZERO, Vec3::ZERO);
            push_if("hand_l_socket", "Hand.L", Vec3::ZERO, Vec3::ZERO);
            push_if("head_socket", "Head", Vec3::new(0.0, 0.12, 0.0), Vec3::ZERO);
            push_if(
                "back_socket",
                "Chest",
                Vec3::new(0.0, 0.02, -0.14),
                Vec3::new(0.0, 180.0, 0.0),
            );
        }
        RigPreset::Quadruped => {
            push_if(
                "head_socket",
                "Head",
                Vec3::new(0.0, 0.08, 0.05),
                Vec3::ZERO,
            );
            push_if(
                "back_socket",
                "Chest",
                Vec3::new(0.0, 0.12, 0.0),
                Vec3::ZERO,
            );
        }
        RigPreset::Chain => {
            if !skeleton.joints.is_empty() {
                out.push(AttachmentSocket {
                    name: "tip_socket".to_owned(),
                    joint: skeleton.joints.len() - 1,
                    local_offset: Transform::default(),
                });
            }
        }
    }
    out
}
