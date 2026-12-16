//! Keyframe animation clips (`translation`, `rotation` with shortest-path `slerp`, `scale`,
//! `Linear` and `Step` interpolation).

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::deform::Pose;
use crate::safe_quat;
use crate::skeleton::Skeleton;

/// Keyframe interpolation mode (`Linear`, `Cubic` Catmull-Rom / ease, `Step`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Interpolation {
    #[default]
    Linear,
    Cubic,
    Step,
}

impl Interpolation {
    pub const ALL: [Self; 3] = [Self::Linear, Self::Cubic, Self::Step];

    pub fn label(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::Cubic => "Cubic",
            Self::Step => "Step",
        }
    }

    pub fn gltf_name(self) -> &'static str {
        match self {
            Self::Linear | Self::Cubic => "LINEAR",
            Self::Step => "STEP",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "linear" => Some(Self::Linear),
            "cubic" | "smooth" | "ease" | "cubicspline" => Some(Self::Cubic),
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

fn hermite_basis(u: f32) -> (f32, f32, f32, f32) {
    let u2 = u * u;
    let u3 = u2 * u;
    (
        2.0 * u3 - 3.0 * u2 + 1.0,
        u3 - 2.0 * u2 + u,
        -2.0 * u3 + 3.0 * u2,
        u3 - u2,
    )
}

fn catmull_tangent_f32(times: &[f32], vals: &[f32], k: usize, dt: f32) -> f32 {
    if k == 0 || k + 1 >= vals.len() {
        return 0.0;
    }
    let span = (times[k + 1] - times[k - 1]).max(1e-6);
    ((vals[k + 1] - vals[k - 1]) / span) * dt
}

fn catmull_tangent_vec3(times: &[f32], vals: &[Vec3], k: usize, dt: f32) -> Vec3 {
    if k == 0 || k + 1 >= vals.len() {
        return Vec3::ZERO;
    }
    let span = (times[k + 1] - times[k - 1]).max(1e-6);
    ((vals[k + 1] - vals[k - 1]) / span) * dt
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
        if self.interpolation == Interpolation::Cubic {
            let dt = (self.times[i1] - self.times[i0]).max(1e-6);
            let m0 = catmull_tangent_vec3(&self.times, vals, i0, dt);
            let m1 = catmull_tangent_vec3(&self.times, vals, i1, dt);
            let (h00, h10, h01, h11) = hermite_basis(u);
            return Some(v0 * h00 + m0 * h10 + v1 * h01 + m1 * h11);
        }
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
        if self.interpolation == Interpolation::Cubic {
            // Smooth C1 Catmull-Rom Hermite on hemisphere-aligned quaternions (reduces to
            // exact cubic ease-in-out on 2-key segments).
            let dt = (self.times[i1] - self.times[i0]).max(1e-6);
            let to_v4 = |q: Quat| glam::Vec4::new(q.x, q.y, q.z, q.w);
            let align = |q: Quat, ref_q: Quat| {
                let nq = safe_quat(q).unwrap_or(ref_q);
                if nq.dot(ref_q) < 0.0 {
                    -nq
                } else {
                    nq
                }
            };
            let v0 = to_v4(q0);
            let v1 = to_v4(q1);
            let m0 = if i0 > 0 {
                let qp = align(vals[i0 - 1], q0);
                let span = (self.times[i1] - self.times[i0 - 1]).max(1e-6);
                ((v1 - to_v4(qp)) / span) * dt
            } else {
                glam::Vec4::ZERO
            };
            let m1 = if i1 + 1 < vals.len() {
                let qn = align(vals[i1 + 1], q1);
                let span = (self.times[i1 + 1] - self.times[i0]).max(1e-6);
                ((to_v4(qn) - v0) / span) * dt
            } else {
                glam::Vec4::ZERO
            };
            let (h00, h10, h01, h11) = hermite_basis(u);
            let res = v0 * h00 + m0 * h10 + v1 * h01 + m1 * h11;
            let q = Quat::from_xyzw(res.x, res.y, res.z, res.w);
            return Some(safe_quat(q).unwrap_or_else(|| q0.slerp(q1, u).normalize()));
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
        if self.interpolation == Interpolation::Cubic {
            let dt = (self.times[i1] - self.times[i0]).max(1e-6);
            let (h00, h10, h01, h11) = hermite_basis(u);
            let nkeys = self.times.len();
            let mut lane = Vec::with_capacity(nkeys);
            let mut out = Vec::with_capacity(s);
            for m in 0..s {
                lane.clear();
                for k in 0..nkeys {
                    lane.push(data.get(k * s + m).copied().unwrap_or(0.0));
                }
                let m0 = catmull_tangent_f32(&self.times, &lane, i0, dt);
                let m1 = catmull_tangent_f32(&self.times, &lane, i1, dt);
                let v = w0[m] * h00 + m0 * h10 + w1[m] * h01 + m1 * h11;
                out.push(v.clamp(0.0, 1.0));
            }
            return Some(out);
        }
        Some(
            w0.iter()
                .zip(w1.iter())
                .map(|(&a, &b)| a + (b - a) * u)
                .collect(),
        )
    }

    /// Resamples a `Cubic` channel at `fps` into an exact `Linear` channel for universal glTF 2.0 playback.
    pub fn bake_linear(&self, fps: f32) -> Self {
        if self.interpolation != Interpolation::Cubic || self.times.len() < 2 {
            return self.clone();
        }
        let t0 = self.times[0];
        let t1 = *self.times.last().unwrap_or(&t0);
        let span = (t1 - t0).max(0.0);
        if span <= 1e-6 {
            let mut c = self.clone();
            c.interpolation = Interpolation::Linear;
            return c;
        }
        let steps = ((span * fps.clamp(10.0, 60.0)).ceil() as usize).max(2);
        let mut times = Vec::with_capacity(steps + 1);
        for k in 0..=steps {
            let u = k as f32 / steps as f32;
            times.push(t0 + span * u);
        }
        let values = match &self.values {
            ChannelValues::Vec3(_) => ChannelValues::Vec3(
                times
                    .iter()
                    .map(|&t| self.sample_vec3(t).unwrap_or(Vec3::ZERO))
                    .collect(),
            ),
            ChannelValues::Quat(_) => ChannelValues::Quat(
                times
                    .iter()
                    .map(|&t| self.sample_quat(t).unwrap_or(Quat::IDENTITY))
                    .collect(),
            ),
            ChannelValues::Weights { stride, .. } => {
                let s = (*stride).max(1);
                let mut data = Vec::with_capacity(times.len() * s);
                for &t in &times {
                    if let Some(w) = self.sample_weights(t) {
                        data.extend_from_slice(&w);
                    } else {
                        data.extend(std::iter::repeat_n(0.0, s));
                    }
                }
                ChannelValues::Weights { stride: s, data }
            }
        };
        Self {
            joint: self.joint,
            target: self.target,
            interpolation: Interpolation::Linear,
            times,
            values,
        }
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

    /// Sorted, deduplicated keyframe timestamps across all channels in this clip.
    pub fn keyframe_times(&self) -> Vec<f32> {
        let mut ts: Vec<f32> = self
            .channels
            .iter()
            .flat_map(|c| c.times.iter().copied())
            .filter(|t| t.is_finite())
            .collect();
        dedup_sorted_times(&mut ts);
        ts
    }

    /// Sorted, deduplicated keyframe timestamps belonging to `joint`.
    pub fn joint_keyframe_times(&self, joint: usize) -> Vec<f32> {
        let mut ts: Vec<f32> = self
            .channels
            .iter()
            .filter(|c| c.target != ChannelTarget::Weights && c.joint == joint)
            .flat_map(|c| c.times.iter().copied())
            .filter(|t| t.is_finite())
            .collect();
        dedup_sorted_times(&mut ts);
        ts
    }

    /// Inserts TRS keyframes from `pose` at `time` for `joints` (or all non-rest / all joints).
    pub fn set_pose_keyframe(
        &mut self,
        skeleton: &Skeleton,
        time: f32,
        pose: &Pose,
        joints: Option<&[usize]>,
        interp: Interpolation,
    ) -> Result<usize, String> {
        if !time.is_finite() || time < 0.0 {
            return Err("keyframe time must be finite and >= 0".to_owned());
        }
        let rest = skeleton.rest_pose();
        let targets: Vec<usize> = match joints {
            Some(js) if !js.is_empty() => js
                .iter()
                .copied()
                .filter(|&j| j < skeleton.joints.len())
                .collect(),
            _ => {
                let mut changed: Vec<usize> = (0..skeleton.joints.len())
                    .filter(|&j| {
                        pose.translations[j].distance_squared(rest.translations[j]) > 1e-8
                            || pose.rotations[j].dot(rest.rotations[j]).abs() < 1.0 - 1e-6
                            || pose.scales[j].distance_squared(rest.scales[j]) > 1e-8
                    })
                    .collect();
                if changed.is_empty() {
                    changed = (0..skeleton.joints.len()).collect();
                }
                changed
            }
        };
        let mut count = 0usize;
        for j in targets {
            let t_changed = pose.translations[j].distance_squared(rest.translations[j]) > 1e-8
                || self
                    .channels
                    .iter()
                    .any(|c| c.joint == j && c.target == ChannelTarget::Translation);
            let s_changed = pose.scales[j].distance_squared(rest.scales[j]) > 1e-8
                || self
                    .channels
                    .iter()
                    .any(|c| c.joint == j && c.target == ChannelTarget::Scale);
            self.set_rotation_key(j, time, pose.rotations[j], interp)?;
            if t_changed {
                self.set_translation_key(j, time, pose.translations[j], interp)?;
            }
            if s_changed {
                self.set_scale_key(j, time, pose.scales[j], interp)?;
            }
            count += 1;
        }
        Ok(count)
    }

    /// Deletes keyframes matching `time` (within `tol`) on `joint` (or all joints when `None`).
    pub fn remove_keyframe(
        &mut self,
        joint: Option<usize>,
        target: Option<ChannelTarget>,
        time: f32,
        tol: f32,
    ) -> usize {
        let eps = tol.max(1e-5);
        let mut removed = 0usize;
        for ch in &mut self.channels {
            if let Some(j) = joint {
                if ch.target == ChannelTarget::Weights || ch.joint != j {
                    continue;
                }
            }
            if let Some(tg) = target {
                if ch.target != tg {
                    continue;
                }
            }
            let mut k = 0usize;
            while k < ch.times.len() {
                if (ch.times[k] - time).abs() <= eps {
                    ch.times.remove(k);
                    match &mut ch.values {
                        ChannelValues::Vec3(v) => {
                            if k < v.len() {
                                v.remove(k);
                            }
                        }
                        ChannelValues::Quat(q) => {
                            if k < q.len() {
                                q.remove(k);
                            }
                        }
                        ChannelValues::Weights { stride, data } => {
                            let s = (*stride).max(1);
                            let start = k * s;
                            let end = (start + s).min(data.len());
                            if start < end {
                                data.drain(start..end);
                            }
                        }
                    }
                    removed += 1;
                } else {
                    k += 1;
                }
            }
        }
        self.channels.retain(|c| !c.times.is_empty());
        removed
    }

    /// Retimes keyframes at `old_time` (within `tol`) to `new_time` (preserving chronological order).
    pub fn move_keyframe(
        &mut self,
        joint: Option<usize>,
        old_time: f32,
        new_time: f32,
        tol: f32,
    ) -> usize {
        if !new_time.is_finite() || new_time < 0.0 {
            return 0;
        }
        let eps = tol.max(1e-5);
        let mut moved = 0usize;
        for ch in &mut self.channels {
            if let Some(j) = joint {
                if ch.target == ChannelTarget::Weights || ch.joint != j {
                    continue;
                }
            }
            let Some(pos) = ch.times.iter().position(|&t| (t - old_time).abs() <= eps) else {
                continue;
            };
            ch.times[pos] = new_time;
            sort_channel_keys(ch);
            moved += 1;
        }
        if moved > 0 {
            self.duration = self.duration.max(new_time);
        }
        moved
    }

    /// Updates interpolation mode across all channels of this clip.
    pub fn set_interpolation(&mut self, interp: Interpolation) {
        for ch in &mut self.channels {
            ch.interpolation = interp;
        }
    }

    /// Remaps joint indices after a skeleton bone deletion (`map[old] == None` drops the channel).
    pub fn remap_joints(&mut self, map: &[Option<usize>]) {
        self.channels.retain_mut(|ch| {
            if ch.target == ChannelTarget::Weights {
                return true;
            }
            if let Some(nj) = map.get(ch.joint).copied().flatten() {
                ch.joint = nj;
                true
            } else {
                false
            }
        });
    }
}

fn dedup_sorted_times(ts: &mut Vec<f32>) {
    ts.sort_by(f32::total_cmp);
    ts.dedup_by(|a, b| (*a - *b).abs() <= 1e-4);
}

fn sort_channel_keys(ch: &mut AnimChannel) {
    let n = ch.times.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| ch.times[a].total_cmp(&ch.times[b]));
    ch.times = order.iter().map(|&i| ch.times[i]).collect();
    match &mut ch.values {
        ChannelValues::Vec3(v) => {
            *v = order.iter().map(|&i| v[i]).collect();
        }
        ChannelValues::Quat(q) => {
            *q = order.iter().map(|&i| q[i]).collect();
        }
        ChannelValues::Weights { stride, data } => {
            let s = (*stride).max(1);
            let mut next = Vec::with_capacity(data.len());
            for &i in &order {
                let start = i * s;
                if start + s <= data.len() {
                    next.extend_from_slice(&data[start..start + s]);
                }
            }
            *data = next;
        }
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
