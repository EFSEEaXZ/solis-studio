//! Keyframe animation clips (`translation`, `rotation` with shortest-path `slerp`, `scale`,
//! `Linear` and `Step` interpolation).

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::deform::Pose;
use crate::safe_quat;
use crate::skeleton::Skeleton;

/// Keyframe interpolation mode matching glTF 2.0 (`LINEAR`, `STEP`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Interpolation {
    #[default]
    Linear,
    Step,
}

impl Interpolation {
    pub fn gltf_name(self) -> &'static str {
        match self {
            Self::Linear => "LINEAR",
            Self::Step => "STEP",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "linear" => Some(Self::Linear),
            "step" => Some(Self::Step),
            _ => None,
        }
    }
}

/// Joint property driven by an [`AnimChannel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChannelTarget {
    Translation,
    Rotation,
    Scale,
    Weights,
}

impl ChannelTarget {
    pub fn gltf_path(self) -> &'static str {
        match self {
            Self::Translation => "translation",
            Self::Rotation => "rotation",
            Self::Scale => "scale",
            Self::Weights => "weights",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "translation" | "pos" | "position" => Some(Self::Translation),
            "rotation" | "rot" => Some(Self::Rotation),
            "scale" => Some(Self::Scale),
            "weights" | "morph" | "morph_weights" => Some(Self::Weights),
            _ => None,
        }
    }
}

/// Built-in procedural starter clips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StarterClip {
    Idle,
    Walk,
    Wave,
}

impl StarterClip {
    pub const ALL: [Self; 3] = [Self::Idle, Self::Walk, Self::Wave];

    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Walk => "Walk",
            Self::Wave => "Wave",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "idle" => Some(Self::Idle),
            "walk" | "run" => Some(Self::Walk),
            "wave" | "action" => Some(Self::Wave),
            _ => None,
        }
    }
}

/// Typed keyframe payload aligned with `AnimChannel::times`.
#[derive(Debug, Clone, PartialEq)]
pub enum ChannelValues {
    Vec3(Vec<Vec3>),
    Quat(Vec<Quat>),
    Weights { stride: usize, data: Vec<f32> },
}

impl ChannelValues {
    pub fn len(&self) -> usize {
        match self {
            Self::Vec3(v) => v.len(),
            Self::Quat(v) => v.len(),
            Self::Weights { stride, data } => data.len() / (*stride).max(1),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Keyframe track targeting one joint and one TRS property.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimChannel {
    pub joint: usize,
    pub target: ChannelTarget,
    pub interpolation: Interpolation,
    pub times: Vec<f32>,
    pub values: ChannelValues,
}

impl AnimChannel {
    fn sample_vec3(&self, t: f32) -> Option<Vec3> {
        let ChannelValues::Vec3(vals) = &self.values else {
            return None;
        };
        let (i0, i1, u) = bracket(&self.times, t)?;
        let v0 = vals.get(i0).copied()?;
        if self.interpolation == Interpolation::Step || i0 == i1 {
            return Some(v0);
        }
        let v1 = vals.get(i1).copied().unwrap_or(v0);
        Some(v0.lerp(v1, u))
    }

    fn sample_quat(&self, t: f32) -> Option<Quat> {
        let ChannelValues::Quat(vals) = &self.values else {
            return None;
        };
        let (i0, i1, u) = bracket(&self.times, t)?;
        let q0 = vals
            .get(i0)
            .copied()
            .and_then(safe_quat)
            .unwrap_or(Quat::IDENTITY);
        if self.interpolation == Interpolation::Step || i0 == i1 {
            return Some(q0);
        }
        let mut q1 = vals.get(i1).copied().and_then(safe_quat).unwrap_or(q0);
        if q0.dot(q1) < 0.0 {
            q1 = -q1;
        }
        Some(q0.slerp(q1, u).normalize())
    }

    pub fn sample_weights(&self, t: f32) -> Option<Vec<f32>> {
        let ChannelValues::Weights { stride, data } = &self.values else {
            return None;
        };
        let s = (*stride).max(1);
        let (i0, i1, u) = bracket(&self.times, t)?;
        let base0 = i0 * s;
        let w0 = data.get(base0..base0 + s)?;
        if self.interpolation == Interpolation::Step || i0 == i1 {
            return Some(w0.to_vec());
        }
        let base1 = i1 * s;
        let w1 = data.get(base1..base1 + s).unwrap_or(w0);
        Some(
            w0.iter()
                .zip(w1.iter())
                .map(|(&a, &b)| a + (b - a) * u)
                .collect(),
        )
    }
}

fn bracket(times: &[f32], t: f32) -> Option<(usize, usize, f32)> {
    let n = times.len();
    if n == 0 {
        return None;
    }
    if n == 1 || t <= times[0] {
        return Some((0, 0, 0.0));
    }
    if t >= times[n - 1] {
        return Some((n - 1, n - 1, 0.0));
    }
    let idx = times.partition_point(|&kt| kt <= t);
    let i0 = idx.saturating_sub(1);
    let i1 = idx.min(n - 1);
    let dt = times[i1] - times[i0];
    let u = if dt > 1e-7 {
        ((t - times[i0]) / dt).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Some((i0, i1, u))
}

/// Complete keyframe animation clip.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    pub looping: bool,
    pub channels: Vec<AnimChannel>,
}

impl AnimationClip {
    pub fn new(name: impl Into<String>, duration: f32, looping: bool) -> Self {
        Self {
            name: name.into(),
            duration: duration.max(0.0),
            looping,
            channels: Vec::new(),
        }
    }

    /// Evaluates this clip on `skeleton` at `time` (seconds), returning a full [`Pose`].
    pub fn sample(&self, skeleton: &Skeleton, time: f32) -> Pose {
        let mut pose = skeleton.rest_pose();
        let t = if !time.is_finite() {
            0.0
        } else if self.looping && self.duration > 1e-6 {
            time.rem_euclid(self.duration)
        } else {
            time.clamp(0.0, self.duration.max(0.0))
        };

        for ch in &self.channels {
            if ch.joint >= skeleton.joints.len() {
                continue;
            }
            match ch.target {
                ChannelTarget::Translation => {
                    if let Some(v) = ch.sample_vec3(t) {
                        pose.translations[ch.joint] = v;
                    }
                }
                ChannelTarget::Rotation => {
                    if let Some(q) = ch.sample_quat(t) {
                        pose.rotations[ch.joint] = q;
                    }
                }
                ChannelTarget::Scale => {
                    if let Some(s) = ch.sample_vec3(t) {
                        pose.scales[ch.joint] = s.max(Vec3::splat(1e-4));
                    }
                }
                ChannelTarget::Weights => {}
            }
        }
        pose
    }

    /// Evaluates morph target weights at `time` (seconds), if this clip drives `Weights`.
    pub fn sample_morph_weights(&self, time: f32) -> Option<Vec<f32>> {
        let t = if !time.is_finite() {
            0.0
        } else if self.looping && self.duration > 1e-6 {
            time.rem_euclid(self.duration)
        } else {
            time.clamp(0.0, self.duration.max(0.0))
        };
        self.channels
            .iter()
            .find(|c| c.target == ChannelTarget::Weights)
            .and_then(|c| c.sample_weights(t))
    }

    fn channel_mut(
        &mut self,
        joint: usize,
        target: ChannelTarget,
        interp: Interpolation,
    ) -> &mut AnimChannel {
        if let Some(idx) = self
            .channels
            .iter()
            .position(|c| c.joint == joint && c.target == target)
        {
            self.channels[idx].interpolation = interp;
            return &mut self.channels[idx];
        }
        let values = match target {
            ChannelTarget::Rotation => ChannelValues::Quat(Vec::new()),
            ChannelTarget::Translation | ChannelTarget::Scale => ChannelValues::Vec3(Vec::new()),
            ChannelTarget::Weights => ChannelValues::Weights {
                stride: 1,
                data: Vec::new(),
            },
        };
        self.channels.push(AnimChannel {
            joint,
            target,
            interpolation: interp,
            times: Vec::new(),
            values,
        });
        let last = self.channels.len() - 1;
        &mut self.channels[last]
    }

    /// Inserts or replaces a morph weight vector keyframe at `time` (seconds).
    pub fn set_morph_weights_key(
        &mut self,
        time: f32,
        weights: &[f32],
        interp: Interpolation,
    ) -> Result<(), String> {
        if !time.is_finite() || time < 0.0 || weights.is_empty() {
            return Err(
                "morph weights keyframe requires non-empty weights and finite time >= 0".to_owned(),
            );
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err("morph weights must be finite".to_owned());
        }
        let stride = weights.len();
        if let Some(idx) = self
            .channels
            .iter()
            .position(|c| c.target == ChannelTarget::Weights)
        {
            let ch = &mut self.channels[idx];
            ch.interpolation = interp;
            if let ChannelValues::Weights { stride: s, data } = &mut ch.values {
                if *s != stride {
                    *s = stride;
                    ch.times.clear();
                    data.clear();
                }
                if let Some(i) = ch.times.iter().position(|&t| (t - time).abs() < 1e-5) {
                    ch.times[i] = time;
                    data[i * stride..(i + 1) * stride].copy_from_slice(weights);
                } else {
                    let pos = ch.times.partition_point(|&t| t < time);
                    ch.times.insert(pos, time);
                    data.splice(pos * stride..pos * stride, weights.iter().copied());
                }
            }
        } else {
            self.channels.push(AnimChannel {
                joint: 0,
                target: ChannelTarget::Weights,
                interpolation: interp,
                times: vec![time],
                values: ChannelValues::Weights {
                    stride,
                    data: weights.to_vec(),
                },
            });
        }
        self.duration = self.duration.max(time);
        Ok(())
    }

    /// Inserts or replaces a translation keyframe at `time` (seconds).
    pub fn set_translation_key(
        &mut self,
        joint: usize,
        time: f32,
        value: Vec3,
        interp: Interpolation,
    ) -> Result<(), String> {
        if !time.is_finite() || time < 0.0 || !value.is_finite() {
            return Err("keyframe time and translation must be finite (time >= 0)".to_owned());
        }
        let ch = self.channel_mut(joint, ChannelTarget::Translation, interp);
        insert_vec3_key(ch, time, value);
        self.duration = self.duration.max(time);
        Ok(())
    }

    /// Inserts or replaces a rotation keyframe at `time` (seconds).
    pub fn set_rotation_key(
        &mut self,
        joint: usize,
        time: f32,
        value: Quat,
        interp: Interpolation,
    ) -> Result<(), String> {
        let Some(q) = safe_quat(value) else {
            return Err("keyframe rotation quaternion must be non-zero and finite".to_owned());
        };
        if !time.is_finite() || time < 0.0 {
            return Err("keyframe time must be finite and >= 0".to_owned());
        }
        let ch = self.channel_mut(joint, ChannelTarget::Rotation, interp);
        insert_quat_key(ch, time, q);
        self.duration = self.duration.max(time);
        Ok(())
    }

    /// Inserts or replaces a scale keyframe at `time` (seconds).
    pub fn set_scale_key(
        &mut self,
        joint: usize,
        time: f32,
        value: Vec3,
        interp: Interpolation,
    ) -> Result<(), String> {
        if !time.is_finite() || time < 0.0 || !value.is_finite() {
            return Err("keyframe time and scale must be finite (time >= 0)".to_owned());
        }
        let safe = value.max(Vec3::splat(1e-4));
        let ch = self.channel_mut(joint, ChannelTarget::Scale, interp);
        insert_vec3_key(ch, time, safe);
        self.duration = self.duration.max(time);
        Ok(())
    }
}

fn insert_vec3_key(ch: &mut AnimChannel, time: f32, value: Vec3) {
    let ChannelValues::Vec3(vals) = &mut ch.values else {
        return;
    };
    if let Some(i) = ch.times.iter().position(|&t| (t - time).abs() < 1e-5) {
        ch.times[i] = time;
        vals[i] = value;
        return;
    }
    let idx = ch.times.partition_point(|&t| t < time);
    ch.times.insert(idx, time);
    vals.insert(idx, value);
}

fn insert_quat_key(ch: &mut AnimChannel, time: f32, value: Quat) {
    let ChannelValues::Quat(vals) = &mut ch.values else {
        return;
    };
    if let Some(i) = ch.times.iter().position(|&t| (t - time).abs() < 1e-5) {
        ch.times[i] = time;
        vals[i] = value;
        return;
    }
    let idx = ch.times.partition_point(|&t| t < time);
    ch.times.insert(idx, time);
    vals.insert(idx, value);
}
