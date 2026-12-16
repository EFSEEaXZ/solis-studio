//! Skeleton hierarchy, inverse bind matrices and joint editing.

use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use solis_core::scene::Mesh;

use crate::safe_quat;
use crate::skeleton_fit::{fit_chain, fit_humanoid, fit_quadruped};

/// Built-in skeleton topology presets for `Skeleton::auto_fit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RigPreset {
    Humanoid,
    Quadruped,
    Chain,
}

impl RigPreset {
    pub const ALL: [Self; 3] = [Self::Humanoid, Self::Quadruped, Self::Chain];

    pub fn label(self) -> &'static str {
        match self {
            Self::Humanoid => "Humanoid",
            Self::Quadruped => "Quadruped",
            Self::Chain => "Chain",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "humanoid" | "biped" | "human" => Some(Self::Humanoid),
            "quadruped" | "animal" | "dog" | "horse" => Some(Self::Quadruped),
            "chain" | "tentacle" | "tail" | "rope" => Some(Self::Chain),
            _ => None,
        }
    }
}

/// One joint in a topological parent-first skeleton hierarchy (`parent < index`).
#[derive(Debug, Clone, PartialEq)]
pub struct Joint {
    pub name: String,
    pub parent: Option<usize>,
    pub rest_translation: Vec3,
    pub rest_rotation: Quat,
    pub rest_scale: Vec3,
    pub inverse_bind_matrix: Mat4,
}

impl Joint {
    /// Local rest TRS matrix of this joint.
    pub fn rest_local_matrix(&self) -> Mat4 {
        let scale = self.rest_scale.max(Vec3::splat(1e-4));
        let rot = safe_quat(self.rest_rotation).unwrap_or(Quat::IDENTITY);
        Mat4::from_scale_rotation_translation(scale, rot, self.rest_translation)
    }
}

/// Hierarchical skeleton stored in the mesh's local space (Y-up, right-handed, metres).
#[derive(Debug, Clone, PartialEq)]
pub struct Skeleton {
    pub name: String,
    pub preset: RigPreset,
    pub joints: Vec<Joint>,
}

/// A bone segment `(joint_index, start, end)` used for skinning and visualization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoneSegment {
    pub joint: usize,
    pub start: Vec3,
    pub end: Vec3,
}

impl Skeleton {
    /// Builds a skeleton from parent-first world-space rest joint positions.
    pub fn from_world_joints(
        name: impl Into<String>,
        preset: RigPreset,
        specs: &[(&str, Option<usize>, Vec3)],
    ) -> Result<Self, String> {
        if specs.is_empty() {
            return Err("skeleton must have at least one joint".to_owned());
        }
        let mut joints = Vec::with_capacity(specs.len());
        for (i, &(jname, parent, wpos)) in specs.iter().enumerate() {
            if !wpos.is_finite() {
                return Err(format!("joint '{jname}' has non-finite position"));
            }
            let local_t = match parent {
                Some(p) if p < i => wpos - specs[p].2,
                Some(p) => {
                    return Err(format!(
                        "joint '{jname}' ({i}) parent {p} must precede child"
                    ))
                }
                None => wpos,
            };
            joints.push(Joint {
                name: jname.to_owned(),
                parent,
                rest_translation: local_t,
                rest_rotation: Quat::IDENTITY,
                rest_scale: Vec3::ONE,
                inverse_bind_matrix: Mat4::IDENTITY,
            });
        }
        let mut skel = Self {
            name: name.into(),
            preset,
            joints,
        };
        skel.recompute_inverse_bind_matrices()?;
        Ok(skel)
    }

    /// Recomputes every joint's `inverse_bind_matrix` from its rest TRS hierarchy.
    pub fn recompute_inverse_bind_matrices(&mut self) -> Result<(), String> {
        let world = self.world_rest_transforms();
        for (j, wm) in self.joints.iter_mut().zip(world.iter()) {
            let det = wm.determinant();
            if !det.is_finite() || det.abs() < 1e-12 {
                return Err(format!("joint '{}' has singular rest transform", j.name));
            }
            j.inverse_bind_matrix = wm.inverse();
        }
        Ok(())
    }

    /// World-space rest matrices of all joints (topological single pass).
    pub fn world_rest_transforms(&self) -> Vec<Mat4> {
        let mut world = Vec::with_capacity(self.joints.len());
        for j in &self.joints {
            let local = j.rest_local_matrix();
            let wm = match j.parent.and_then(|p| world.get(p).copied()) {
                Some(pm) => pm * local,
                None => local,
            };
            world.push(wm);
        }
        world
    }

    /// World-space rest positions of all joints.
    pub fn world_rest_positions(&self) -> Vec<Vec3> {
        self.world_rest_transforms()
            .into_iter()
            .map(|m| m.transform_point3(Vec3::ZERO))
            .collect()
    }

    /// Direct child joint indices of `joint`.
    pub fn children_of(&self, joint: usize) -> Vec<usize> {
        self.joints
            .iter()
            .enumerate()
            .filter_map(|(i, j)| (j.parent == Some(joint)).then_some(i))
            .collect()
    }

    /// Looks up a joint index by exact name (case-insensitive fallback).
    pub fn find_joint(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name).or_else(|| {
            self.joints
                .iter()
                .position(|j| j.name.eq_ignore_ascii_case(name))
        })
    }

    /// Moves `joint` to `new_world_pos` in rest space while keeping all other joints fixed
    /// (unless `move_children` is true, in which case its subtree translates with it).
    pub fn move_joint(
        &mut self,
        joint: usize,
        new_world_pos: Vec3,
        move_children: bool,
    ) -> Result<(), String> {
        if joint >= self.joints.len() {
            return Err(format!("joint index {joint} out of range"));
        }
        if !new_world_pos.is_finite() {
            return Err("joint position must be finite".to_owned());
        }
        let world = self.world_rest_transforms();
        let parent_inv = match self.joints[joint].parent {
            Some(p) => world[p].inverse(),
            None => Mat4::IDENTITY,
        };
        let old_child_world: Vec<(usize, Vec3)> = if move_children {
            Vec::new()
        } else {
            self.children_of(joint)
                .into_iter()
                .map(|c| (c, world[c].transform_point3(Vec3::ZERO)))
                .collect()
        };
        self.joints[joint].rest_translation = parent_inv.transform_point3(new_world_pos);
        if !old_child_world.is_empty() {
            let new_world = self.world_rest_transforms();
            let joint_inv = new_world[joint].inverse();
            for (c, c_wpos) in old_child_world {
                self.joints[c].rest_translation = joint_inv.transform_point3(c_wpos);
            }
        }
        self.recompute_inverse_bind_matrices()
    }

    /// Appends a new bone under `parent` at `world_pos` (recomputes inverse bind matrices).
    pub fn add_bone(
        &mut self,
        parent: Option<usize>,
        name: impl Into<String>,
        world_pos: Vec3,
    ) -> Result<usize, String> {
        if !world_pos.is_finite() {
            return Err("bone position must be finite".to_owned());
        }
        let world = self.world_rest_transforms();
        let parent_inv = match parent {
            Some(p) => world
                .get(p)
                .ok_or_else(|| format!("parent joint {p} out of range"))?
                .inverse(),
            None => Mat4::IDENTITY,
        };
        let base = name.into();
        let mut final_name = base.clone();
        let mut suffix = 1u32;
        while self.find_joint(&final_name).is_some() {
            final_name = format!("{base}.{suffix:03}");
            suffix += 1;
        }
        let idx = self.joints.len();
        self.joints.push(Joint {
            name: final_name,
            parent,
            rest_translation: parent_inv.transform_point3(world_pos),
            rest_rotation: Quat::IDENTITY,
            rest_scale: Vec3::ONE,
            inverse_bind_matrix: Mat4::IDENTITY,
        });
        self.recompute_inverse_bind_matrices()?;
        Ok(idx)
    }

    /// Removes `joint`, reparenting its direct children to `joint.parent` while preserving
    /// their world rest positions. Returns the old-to-new joint index map.
    pub fn remove_bone(&mut self, joint: usize) -> Result<Vec<Option<usize>>, String> {
        if self.joints.len() <= 1 {
            return Err("skeleton must keep at least one joint".to_owned());
        }
        if joint >= self.joints.len() {
            return Err(format!("joint {joint} out of range"));
        }
        let old_world = self.world_rest_transforms();
        let new_parent = self.joints[joint].parent;
        let children = self.children_of(joint);
        let parent_inv = match new_parent {
            Some(p) => old_world[p].inverse(),
            None => Mat4::IDENTITY,
        };
        for c in children {
            let cw = old_world[c].transform_point3(Vec3::ZERO);
            self.joints[c].parent = new_parent;
            self.joints[c].rest_translation = parent_inv.transform_point3(cw);
        }
        let old_len = self.joints.len();
        self.joints.remove(joint);
        let mut map = Vec::with_capacity(old_len);
        for i in 0..old_len {
            if i == joint {
                map.push(None);
            } else if i < joint {
                map.push(Some(i));
            } else {
                map.push(Some(i - 1));
            }
        }
        for j in &mut self.joints {
            j.parent = j.parent.and_then(|p| map[p]);
        }
        self.recompute_inverse_bind_matrices()?;
        Ok(map)
    }

    /// Renames `joint`.
    pub fn rename_bone(&mut self, joint: usize, name: impl Into<String>) -> Result<(), String> {
        let nm = name.into();
        let trimmed = nm.trim();
        if trimmed.is_empty() {
            return Err("bone name cannot be empty".to_owned());
        }
        let j = self
            .joints
            .get_mut(joint)
            .ok_or_else(|| format!("joint {joint} out of range"))?;
        j.name = trimmed.to_owned();
        Ok(())
    }

    /// Mirrors all unmatched `.L` / `_L` / `Left` bones across X = 0 into `.R` counterparts.
    /// Returns the number of newly created mirror bones.
    pub fn symmetrize_bones(&mut self) -> Result<usize, String> {
        let mut added = 0usize;
        let orig_len = self.joints.len();
        for i in 0..orig_len {
            let name = self.joints[i].name.clone();
            let Some(mname) = crate::pose_ops::mirror_joint_name(&name) else {
                continue;
            };
            if self.find_joint(&mname).is_some() {
                continue;
            }
            let pos = self.world_rest_positions()[i];
            let mirror_pos = Vec3::new(-pos.x, pos.y, pos.z);
            let mirror_parent = self.joints[i].parent.map(|p| {
                let pname = &self.joints[p].name;
                crate::pose_ops::mirror_joint_name(pname)
                    .and_then(|mp| self.find_joint(&mp))
                    .unwrap_or(p)
            });
            self.add_bone(mirror_parent, mname, mirror_pos)?;
            added += 1;
        }
        Ok(added)
    }

    /// Bone segments for auto-skinning and viewport overlay. Each parent->child edge is
    /// owned by `parent`; leaf joints receive a short virtual tip segment along parent->leaf.
    pub fn bone_segments(&self, bounds_hint: Option<(Vec3, Vec3)>) -> Vec<BoneSegment> {
        let pos = self.world_rest_positions();
        let mut has_child = vec![false; self.joints.len()];
        let mut segs = Vec::with_capacity(self.joints.len() + 4);
        for (i, j) in self.joints.iter().enumerate() {
            if let Some(p) = j.parent {
                has_child[p] = true;
                segs.push(BoneSegment {
                    joint: p,
                    start: pos[p],
                    end: pos[i],
                });
            }
        }
        for (i, j) in self.joints.iter().enumerate() {
            if has_child[i] {
                continue;
            }
            let (dir, len) = match j.parent {
                Some(p) => {
                    let d = pos[i] - pos[p];
                    let l = d.length();
                    (d.try_normalize().unwrap_or(Vec3::Y), (l * 0.45).max(1e-3))
                }
                None => (Vec3::Y, 0.05),
            };
            let mut end = pos[i] + dir * len;
            if let Some((lo, hi)) = bounds_hint {
                end = end.clamp(lo, hi);
            }
            segs.push(BoneSegment {
                joint: i,
                start: pos[i],
                end,
            });
        }
        segs
    }

    /// Automatically fits a skeleton preset to the geometry and proportions of `mesh`.
    pub fn auto_fit(mesh: &Mesh, preset: RigPreset) -> Result<Self, String> {
        if mesh.positions.is_empty() {
            return Err(format!("mesh '{}' has no vertices", mesh.name));
        }
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for &p in &mesh.positions {
            if p.is_finite() {
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        let size = hi - lo;
        if !size.is_finite() || size.max_element() < 1e-5 {
            return Err(format!("mesh '{}' has degenerate bounds", mesh.name));
        }
        match preset {
            RigPreset::Humanoid => fit_humanoid(&mesh.name, &mesh.positions, lo, hi),
            RigPreset::Quadruped => fit_quadruped(&mesh.name, &mesh.positions, lo, hi),
            RigPreset::Chain => fit_chain(&mesh.name, &mesh.positions, lo, hi, 6),
        }
    }
}
