//! Morph targets (facial blendshapes) with UV-seam-welded deltas, 8 procedural facial
//! expressions (`Blink_L`, `Blink_R`, `JawOpen`, `Smile`, `Frown`, `BrowsUp`, `BrowsAngry`,
//! `MouthO`) and emotion presets.

use std::collections::HashMap;

use glam::Vec3;
use serde::{Deserialize, Serialize};
use solis_core::scene::Mesh;

use crate::skeleton::Skeleton;

pub const FACIAL_TARGET_NAMES: [&str; 8] = [
    "Blink_L",
    "Blink_R",
    "JawOpen",
    "Smile",
    "Frown",
    "BrowsUp",
    "BrowsAngry",
    "MouthO",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EmotionPreset {
    Neutral,
    Smile,
    Talk,
    Angry,
    Blink,
}

impl EmotionPreset {
    pub const ALL: [Self; 5] = [
        Self::Neutral,
        Self::Smile,
        Self::Talk,
        Self::Angry,
        Self::Blink,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Neutral => "Neutral",
            Self::Smile => "Smile",
            Self::Talk => "Talk",
            Self::Angry => "Angry",
            Self::Blink => "Blink",
        }
    }

    pub fn weights(self) -> [(&'static str, f32); 8] {
        match self {
            Self::Neutral => [
                ("Blink_L", 0.0),
                ("Blink_R", 0.0),
                ("JawOpen", 0.0),
                ("Smile", 0.0),
                ("Frown", 0.0),
                ("BrowsUp", 0.0),
                ("BrowsAngry", 0.0),
                ("MouthO", 0.0),
            ],
            Self::Smile => [
                ("Blink_L", 0.35),
                ("Blink_R", 0.35),
                ("JawOpen", 0.05),
                ("Smile", 0.95),
                ("Frown", 0.0),
                ("BrowsUp", 0.35),
                ("BrowsAngry", 0.0),
                ("MouthO", 0.0),
            ],
            Self::Talk => [
                ("Blink_L", 0.0),
                ("Blink_R", 0.0),
                ("JawOpen", 0.72),
                ("Smile", 0.15),
                ("Frown", 0.0),
                ("BrowsUp", 0.25),
                ("BrowsAngry", 0.0),
                ("MouthO", 0.75),
            ],
            Self::Angry => [
                ("Blink_L", 0.15),
                ("Blink_R", 0.15),
                ("JawOpen", 0.18),
                ("Smile", 0.0),
                ("Frown", 0.90),
                ("BrowsUp", 0.0),
                ("BrowsAngry", 1.0),
                ("MouthO", 0.0),
            ],
            Self::Blink => [
                ("Blink_L", 1.0),
                ("Blink_R", 1.0),
                ("JawOpen", 0.0),
                ("Smile", 0.20),
                ("Frown", 0.0),
                ("BrowsUp", 0.0),
                ("BrowsAngry", 0.0),
                ("MouthO", 0.0),
            ],
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MorphTarget {
    pub name: String,
    pub position_deltas: Vec<Vec3>,
    pub normal_deltas: Vec<Vec3>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct MorphSet {
    pub targets: Vec<MorphTarget>,
    pub weights: Vec<f32>,
}

impl MorphSet {
    pub fn new(targets: Vec<MorphTarget>) -> Self {
        let weights = vec![0.0; targets.len()];
        Self { targets, weights }
    }

    pub fn find_target(&self, name: &str) -> Option<usize> {
        self.targets
            .iter()
            .position(|t| t.name == name)
            .or_else(|| {
                self.targets
                    .iter()
                    .position(|t| t.name.eq_ignore_ascii_case(name))
            })
    }

    pub fn validate(&self, vertex_count: usize) -> Result<(), String> {
        for t in &self.targets {
            if t.position_deltas.len() != vertex_count || t.normal_deltas.len() != vertex_count {
                return Err(format!(
                    "morph target '{}' delta count ({}/{}) differs from mesh vertices ({vertex_count})",
                    t.name,
                    t.position_deltas.len(),
                    t.normal_deltas.len()
                ));
            }
        }
        Ok(())
    }

    /// Applies weighted morph position and normal deltas into `out_pos` and `out_norm`.
    pub fn apply_to_buffers(
        &self,
        base_pos: &[Vec3],
        base_norm: &[Vec3],
        weights_override: Option<&[f32]>,
        out_pos: &mut [Vec3],
        out_norm: &mut [Vec3],
    ) -> Result<(), String> {
        let n = base_pos.len();
        if base_norm.len() != n || out_pos.len() != n || out_norm.len() != n {
            return Err("morph buffer length mismatch".to_owned());
        }
        self.validate(n)?;
        out_pos.copy_from_slice(base_pos);
        out_norm.copy_from_slice(base_norm);

        let w_slice = weights_override.unwrap_or(&self.weights);
        let mut any_active = false;
        for (ti, target) in self.targets.iter().enumerate() {
            let w = w_slice.get(ti).copied().unwrap_or(0.0).clamp(-1.0, 2.0);
            if !w.is_finite() || w.abs() <= 1e-6 {
                continue;
            }
            any_active = true;
            for i in 0..n {
                out_pos[i] += target.position_deltas[i] * w;
                out_norm[i] += target.normal_deltas[i] * w;
            }
        }
        if any_active {
            for (i, nrm) in out_norm.iter_mut().enumerate() {
                *nrm = nrm.try_normalize().unwrap_or(base_norm[i]);
            }
        }
        Ok(())
    }

    /// Returns a copy of `mesh` deformed by the current (or overridden) morph weights.
    pub fn apply_to_mesh(
        &self,
        mesh: &Mesh,
        weights_override: Option<&[f32]>,
    ) -> Result<Mesh, String> {
        let n = mesh.positions.len();
        let base_norm = match &mesh.normals {
            Some(ns) if ns.len() == n => ns.clone(),
            _ => welded_smooth_normals(
                &mesh.positions,
                &mesh.indices,
                &weld_groups(&mesh.positions).0,
            ),
        };
        let mut out_pos = vec![Vec3::ZERO; n];
        let mut out_norm = vec![Vec3::Y; n];
        self.apply_to_buffers(
            &mesh.positions,
            &base_norm,
            weights_override,
            &mut out_pos,
            &mut out_norm,
        )?;
        Ok(Mesh {
            name: mesh.name.clone(),
            positions: out_pos,
            normals: Some(out_norm),
            uvs: mesh.uvs.clone(),
            tangents: mesh.tangents.clone(),
            indices: mesh.indices.clone(),
            material: mesh.material,
        })
    }
}

fn quantize_pos(p: Vec3) -> [i64; 3] {
    [
        (p.x * 100_000.0).round() as i64,
        (p.y * 100_000.0).round() as i64,
        (p.z * 100_000.0).round() as i64,
    ]
}

/// Groups coincident vertices across UV seams so morph deltas never split seams.
fn weld_groups(positions: &[Vec3]) -> (Vec<usize>, Vec<Vec3>) {
    let mut map: HashMap<[i64; 3], usize> = HashMap::new();
    let mut vert_group = Vec::with_capacity(positions.len());
    let mut group_pos = Vec::new();
    for &p in positions {
        let key = quantize_pos(p);
        let gid = match map.get(&key) {
            Some(&id) => id,
            None => {
                let id = group_pos.len();
                group_pos.push(p);
                map.insert(key, id);
                id
            }
        };
        vert_group.push(gid);
    }
    (vert_group, group_pos)
}

fn welded_smooth_normals(positions: &[Vec3], indices: &[u32], vert_group: &[usize]) -> Vec<Vec3> {
    let n_groups = vert_group.iter().copied().max().map_or(0, |m| m + 1);
    let mut g_acc = vec![Vec3::ZERO; n_groups];
    for tri in indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| i as usize);
        if a < positions.len() && b < positions.len() && c < positions.len() {
            let fn_ = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
            g_acc[vert_group[a]] += fn_;
            g_acc[vert_group[b]] += fn_;
            g_acc[vert_group[c]] += fn_;
        }
    }
    let g_norm: Vec<Vec3> = g_acc
        .into_iter()
        .map(|n| n.try_normalize().unwrap_or(Vec3::Y))
        .collect();
    vert_group.iter().map(|&g| g_norm[g]).collect()
}

fn estimate_head_frame(positions: &[Vec3], skeleton: &Skeleton) -> (Vec3, f32) {
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for &p in positions {
        if p.is_finite() {
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    let total_h = (hi.y - lo.y).max(1e-3);
    let rest_pos = skeleton.world_rest_positions();
    let head_joint = skeleton
        .find_joint("Head")
        .and_then(|i| rest_pos.get(i).copied());
    let neck_joint = skeleton
        .find_joint("Neck")
        .and_then(|i| rest_pos.get(i).copied());

    let y_cut = match (head_joint, neck_joint) {
        (Some(h), Some(n)) => 0.5 * (h.y + n.y),
        (Some(h), None) => h.y - 0.08 * total_h,
        _ => lo.y + 0.84 * total_h,
    };

    let mut h_lo = Vec3::splat(f32::MAX);
    let mut h_hi = Vec3::splat(f32::MIN);
    let mut count = 0usize;
    for &p in positions {
        if p.y >= y_cut {
            h_lo = h_lo.min(p);
            h_hi = h_hi.max(p);
            count += 1;
        }
    }
    if count < 4 {
        let c = 0.5 * (lo + hi);
        let r = (0.5 * (hi - lo).max_element()).max(0.05);
        return (c, r);
    }
    let center = Vec3::new(
        0.5 * (h_lo.x + h_hi.x),
        0.5 * (h_lo.y + h_hi.y),
        0.5 * (h_lo.z + h_hi.z),
    );
    let extent = h_hi - h_lo;
    let radius = (0.5 * extent.x.max(extent.y).max(extent.z)).max(0.05);
    (center, radius)
}

#[inline]
fn gauss(d2: f32, sigma: f32) -> f32 {
    (-d2 / (2.0 * sigma * sigma).max(1e-6)).exp()
}

fn eval_facial_delta(kind: &str, p: Vec3, head_c: Vec3, r: f32) -> Vec3 {
    let q = (p - head_c) / r;
    // Only deform front/side hemisphere of the head so back of skull stays untouched.
    let front_mask = ((q.z + 0.15) / 0.55).clamp(0.0, 1.0);
    if front_mask <= 0.0 || q.y < -1.35 || q.y > 1.35 || q.x.abs() > 1.35 {
        return Vec3::ZERO;
    }

    let delta = match kind {
        "Blink_L" | "Blink_R" => {
            let side = if kind == "Blink_L" { 1.0 } else { -1.0 };
            let eye = Vec3::new(side * 0.34, 0.14, 0.72);
            let d = (q - eye) / Vec3::new(0.24, 0.18, 0.36);
            let w = gauss(d.length_squared(), 0.75) * front_mask;
            let upper = ((q.y - eye.y + 0.08) / 0.18).clamp(-0.35, 1.0);
            Vec3::new(0.0, -0.22 * upper * w, 0.04 * w)
        }
        "JawOpen" => {
            let jaw_w = ((-q.y - 0.10) / 0.45).clamp(0.0, 1.0);
            let side_w = gauss((q.x / 0.65).powi(2), 0.9);
            let w = jaw_w * jaw_w * side_w * front_mask;
            Vec3::new(0.0, -0.34 * w, -0.10 * w)
        }
        "Smile" => {
            let side = if q.x >= 0.0 { 1.0 } else { -1.0 };
            let corner = Vec3::new(side * 0.30, -0.30, 0.72);
            let d = (q - corner) / Vec3::new(0.24, 0.22, 0.36);
            let w = gauss(d.length_squared(), 0.85) * front_mask;
            Vec3::new(side * 0.16 * w, 0.20 * w, -0.06 * w)
        }
        "Frown" => {
            let side = if q.x >= 0.0 { 1.0 } else { -1.0 };
            let corner = Vec3::new(side * 0.28, -0.32, 0.72);
            let d = (q - corner) / Vec3::new(0.24, 0.22, 0.36);
            let w = gauss(d.length_squared(), 0.85) * front_mask;
            Vec3::new(-side * 0.10 * w, -0.22 * w, 0.03 * w)
        }
        "BrowsUp" => {
            let brow = Vec3::new(q.x.clamp(-0.5, 0.5), 0.36, 0.74);
            let d = (q - brow) / Vec3::new(0.32, 0.20, 0.35);
            let w = gauss(d.length_squared(), 0.85) * front_mask;
            Vec3::new(0.0, 0.20 * w, 0.06 * w)
        }
        "BrowsAngry" => {
            let side = if q.x >= 0.0 { 1.0 } else { -1.0 };
            let inner = Vec3::new(side * 0.18, 0.30, 0.76);
            let d = (q - inner) / Vec3::new(0.22, 0.18, 0.35);
            let w = gauss(d.length_squared(), 0.85) * front_mask;
            Vec3::new(-side * 0.12 * w, -0.20 * w, 0.08 * w)
        }
        "MouthO" => {
            let mouth_c = Vec3::new(0.0, -0.34, 0.76);
            let d = (q - mouth_c) / Vec3::new(0.32, 0.26, 0.36);
            let w = gauss(d.length_squared(), 0.85) * front_mask;
            let dy = q.y - mouth_c.y;
            let pucker_x = -q.x * 0.28 * w;
            let open_y = if dy < 0.0 { -0.14 * w } else { 0.06 * w };
            Vec3::new(pucker_x, open_y, 0.16 * w)
        }
        _ => Vec3::ZERO,
    };
    delta * r
}

/// Generates 8 UV-seam-welded procedural facial blendshapes (`Blink_L`, `Blink_R`, `JawOpen`,
/// `Smile`, `Frown`, `BrowsUp`, `BrowsAngry`, `MouthO`) tailored to `mesh` and `skeleton`.
pub fn generate_facial_blendshapes(mesh: &Mesh, skeleton: &Skeleton) -> Result<MorphSet, String> {
    if mesh.positions.is_empty() || mesh.indices.len() < 3 {
        return Err("cannot generate blendshapes for empty mesh".to_owned());
    }
    let (head_c, head_r) = estimate_head_frame(&mesh.positions, skeleton);
    let (vert_group, group_pos) = weld_groups(&mesh.positions);
    let base_norms = welded_smooth_normals(&mesh.positions, &mesh.indices, &vert_group);

    let mut targets = Vec::with_capacity(FACIAL_TARGET_NAMES.len());
    for name in FACIAL_TARGET_NAMES {
        let group_deltas: Vec<Vec3> = group_pos
            .iter()
            .map(|&p| eval_facial_delta(name, p, head_c, head_r))
            .collect();
        let position_deltas: Vec<Vec3> = vert_group.iter().map(|&g| group_deltas[g]).collect();
        let morphed_pos: Vec<Vec3> = mesh
            .positions
            .iter()
            .zip(position_deltas.iter())
            .map(|(&p, &d)| p + d)
            .collect();
        let morphed_norms = welded_smooth_normals(&morphed_pos, &mesh.indices, &vert_group);
        let normal_deltas: Vec<Vec3> = morphed_norms
            .iter()
            .zip(base_norms.iter())
            .map(|(&mn, &bn)| mn - bn)
            .collect();
        targets.push(MorphTarget {
            name: name.to_owned(),
            position_deltas,
            normal_deltas,
        });
    }

    Ok(MorphSet::new(targets))
}
