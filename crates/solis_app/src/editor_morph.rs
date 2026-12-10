//! Facial blendshape generation, morph weight posing/keyframing, external `.glb` animation
//! import, cross-proportion retargeting and character `.glb` export on [`Editor`].

use std::collections::HashMap;
use std::path::Path;

use solis_rig::{
    generate_facial_blendshapes, import_glb_animations, retarget_clip, skin_mesh_with_morphs,
    EmotionPreset, Interpolation, RetargetConfig, RetargetStats,
};

use super::Editor;

impl Editor {
    fn rebuild_node_deformed_mesh(
        &mut self,
        node: usize,
        asset: super::rig::RigAsset,
    ) -> Result<(), String> {
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let mw = asset.effective_morph_weights();
        let mesh = if let Some(w) = &asset.weights {
            let pose = asset.effective_pose(
                self.rig.foot_lock,
                self.local_ground_y(node, self.rig.ground_y),
            );
            skin_mesh_with_morphs(
                &rest,
                asset.morphs.as_ref(),
                mw.as_deref(),
                &asset.skeleton,
                w,
                &pose,
                asset.skin_mode,
            )?
        } else if let Some(ms) = &asset.morphs {
            ms.apply_to_mesh(&rest, mw.as_deref())?
        } else {
            rest
        };
        self.commit_rig_update(node, mesh, asset);
        Ok(())
    }

    /// Generates 8 procedural facial blendshapes (`Blink_L`, `Blink_R`, `JawOpen`, `Smile`,
    /// `Frown`, `BrowsUp`, `BrowsAngry`, `MouthO`) on a rigged `node`. One undo step.
    pub fn generate_node_blendshapes(&mut self, node: usize) -> Result<Vec<String>, String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig (run auto_rig first)".to_owned())?
            .clone();
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let morphs = generate_facial_blendshapes(&rest, &asset.skeleton)?;
        let names: Vec<String> = morphs.targets.iter().map(|t| t.name.clone()).collect();
        asset.morphs = Some(morphs);
        self.rebuild_node_deformed_mesh(node, asset)?;
        Ok(names)
    }

    /// Updates morph target weights on `node`, optionally writes a keyframe into `clip_idx`
    /// at `key_time`, and re-evaluates `morph -> skinning`. One undo step.
    pub fn set_node_morph_weights(
        &mut self,
        node: usize,
        updates: &[(String, f32)],
        clear_others: bool,
        key_clip: Option<(usize, f32)>,
    ) -> Result<Vec<f32>, String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let ms = asset
            .morphs
            .as_mut()
            .ok_or_else(|| "node has no blendshapes (run generate_blendshapes first)".to_owned())?;
        if clear_others {
            ms.weights.fill(0.0);
        }
        for (name, val) in updates {
            let idx = ms
                .find_target(name)
                .ok_or_else(|| format!("unknown morph target '{name}'"))?;
            if !val.is_finite() {
                return Err(format!("morph weight for '{name}' must be finite"));
            }
            ms.weights[idx] = val.clamp(-1.0, 2.0);
        }
        let out_weights = ms.weights.clone();
        if let Some((ci, kt)) = key_clip {
            let clip = asset
                .clips
                .get_mut(ci)
                .ok_or_else(|| format!("clip {ci} out of range"))?;
            clip.set_morph_weights_key(kt, &out_weights, Interpolation::Linear)?;
            asset.active_clip = ci;
            asset.time = kt.max(0.0);
            asset.custom_pose = None;
        }
        self.rebuild_node_deformed_mesh(node, asset)?;
        Ok(out_weights)
    }

    /// Applies an [`EmotionPreset`] to `node`. One undo step.
    pub fn apply_node_emotion(
        &mut self,
        node: usize,
        preset: EmotionPreset,
    ) -> Result<Vec<f32>, String> {
        let updates: Vec<(String, f32)> = preset
            .weights()
            .into_iter()
            .map(|(n, v)| (n.to_owned(), v))
            .collect();
        self.set_node_morph_weights(node, &updates, true, None)
    }

    /// Imports an external `.glb` skeleton and animation clips into `RigState::imported_rig`.
    pub fn import_glb_clips(&mut self, path: &Path) -> Result<Vec<String>, String> {
        let imported = import_glb_animations(path)?;
        if imported.clips.is_empty() {
            return Err("imported .glb contains no animation clips".to_owned());
        }
        let names: Vec<String> = imported.clips.iter().map(|c| c.name.clone()).collect();
        self.rig.imported_rig = Some((imported.skeleton, imported.clips));
        self.rig.selected_imported_clip = 0;
        Ok(names)
    }

    /// Retargets an imported `.glb` clip onto `node`'s skeleton with rest-pose-invariant
    /// rotation transfer, hip-height translation scaling and Foot-Locking. One undo step.
    pub fn retarget_node_clip(
        &mut self,
        node: usize,
        clip_name: Option<&str>,
        overrides: HashMap<String, String>,
        foot_lock: bool,
        ground_y: f32,
        out_name: Option<&str>,
    ) -> Result<(String, RetargetStats), String> {
        let (src_skel, src_clips) = self
            .rig
            .imported_rig
            .as_ref()
            .ok_or_else(|| {
                "no imported .glb animations (run import_glb_animations first)".to_owned()
            })?
            .clone();
        let src_clip = match clip_name {
            Some(nm) => src_clips
                .iter()
                .find(|c| c.name == nm || c.name.eq_ignore_ascii_case(nm))
                .ok_or_else(|| format!("imported clip '{nm}' not found"))?,
            None => src_clips
                .get(self.rig.selected_imported_clip)
                .or_else(|| src_clips.first())
                .ok_or_else(|| "no imported clips available".to_owned())?,
        };

        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "target node has no rig (run auto_rig first)".to_owned())?
            .clone();
        let local_gy = self.local_ground_y(node, ground_y);
        let (mut retargeted, stats) = retarget_clip(
            &src_skel,
            src_clip,
            &asset.skeleton,
            &RetargetConfig {
                foot_lock,
                ground_y: local_gy,
                bone_overrides: overrides,
                ..Default::default()
            },
        )?;
        if let Some(custom_nm) = out_name.map(str::trim).filter(|s| !s.is_empty()) {
            retargeted.name = custom_nm.to_owned();
        }
        let final_name = retargeted.name.clone();
        let idx = if let Some(pos) = asset.clips.iter().position(|c| c.name == final_name) {
            asset.clips[pos] = retargeted;
            pos
        } else {
            asset.clips.push(retargeted);
            asset.clips.len() - 1
        };
        asset.active_clip = idx;
        asset.time = 0.0;
        asset.custom_pose = None;
        self.rig.foot_lock = foot_lock;
        self.rig.ground_y = ground_y;

        self.rebuild_node_deformed_mesh(node, asset)?;
        Ok((final_name, stats))
    }

    /// Exports `node` as a full game-ready character `.glb` (mesh + morph targets + PBR maps +
    /// skin + animations including `path: "weights"` + sockets + `-colonly` colliders).
    pub fn export_character_glb(
        &self,
        node: usize,
        path: &Path,
        aspect: f32,
    ) -> Result<usize, String> {
        self.export_game_prefab(node, path, true, true, true, aspect)
    }
}
