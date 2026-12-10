//! solis_rig: Skeleton rigging, bone-heat auto-skinning, LBS/DQS deformation, IK solvers,
//! Foot-Locking, attachment sockets and keyframe animation for Solis Studio.

pub mod anim;
mod anim_clips;
pub mod deform;
pub mod foot_lock;
pub mod game_clips;
mod game_clips_extra;
pub mod ik;
pub mod skeleton;
mod skeleton_fit;
pub mod skin;
pub mod socket;

pub use anim::{
    AnimChannel, AnimationClip, ChannelTarget, ChannelValues, Interpolation, StarterClip,
};
pub use anim_clips::{generate_clip, generate_starter_clips};
pub use deform::{skin_mesh, skin_to_deform_verts, Pose, SkinMode};
pub use foot_lock::{
    apply_foot_locking_to_clip, clamp_pose_to_ground, FootLockConfig, FootLockStats,
};
pub use game_clips::{generate_game_clip, generate_game_pack, GameClip};
pub use ik::{
    solve_fabrik, solve_two_bone_ik, FabrikParams, IkResult, JointConstraint, TwoBoneIkParams,
};
pub use skeleton::{BoneSegment, Joint, RigPreset, Skeleton};
pub use skin::{auto_skin, bone_color, SkinConfig, SkinStats, SkinWeights};
pub use socket::{
    decompose_matrix_to_transform, default_sockets_for, socket_world_transform, AttachmentSocket,
};

pub(crate) fn safe_quat(q: glam::Quat) -> Option<glam::Quat> {
    let len = q.length();
    (len.is_finite() && len > 1e-6).then(|| q / len)
}
