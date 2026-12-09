//! solis_rig: Skeleton rigging, bone-heat auto-skinning, LBS/DQS deformation and keyframe
//! animation for Solis Studio.

pub mod anim;
mod anim_clips;
pub mod deform;
pub mod skeleton;
mod skeleton_fit;
pub mod skin;

pub use anim::{
    AnimChannel, AnimationClip, ChannelTarget, ChannelValues, Interpolation, StarterClip,
};
pub use anim_clips::{generate_clip, generate_starter_clips};
pub use deform::{skin_mesh, skin_to_deform_verts, Pose, SkinMode};
pub use skeleton::{BoneSegment, Joint, RigPreset, Skeleton};
pub use skin::{auto_skin, bone_color, SkinConfig, SkinStats, SkinWeights};

pub(crate) fn safe_quat(q: glam::Quat) -> Option<glam::Quat> {
    let len = q.length();
    (len.is_finite() && len > 1e-6).then(|| q / len)
}
