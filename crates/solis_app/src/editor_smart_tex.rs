//! Smart Material state and GPU procedural PBR texturing operations on [`Editor`].

use std::collections::HashMap;
use std::path::Path;

use solis_core::graph::Transform;
use solis_gamedev::{
    bake_smart_textures, export_animated_glb, export_game_glb, MaterialStack, SmartPbrMaps,
    SmartPreset, SmartTexConfig, SmartTexStats,
};
use solis_gpu::GpuContext;

use super::Editor;

/// Inspector settings and per-node Smart Material stacks / baked PBR outputs.
#[derive(Debug, Clone)]
pub struct SmartTexState {
    pub preset: SmartPreset,
    pub edge_wear: f32,
    pub dirt: f32,
    pub grunge: f32,
    pub resolution: u32,
    pub margin_px: u32,
    pub status: Option<String>,
    /// Deferred UI bake request: `(node_idx, apply_to_viewport)`.
    pub pending_bake: Option<(usize, bool)>,
    /// Per-node active Smart Material stack.
    pub stacks: HashMap<usize, MaterialStack>,
    /// Most recent smart PBR maps keyed by `(node_idx, base_tex_slot)`.
    pub baked_pbr: HashMap<(usize, u32), SmartPbrMaps>,
    /// Last baked maps per node even before viewport application.
    pub latest_pbr: HashMap<usize, SmartPbrMaps>,
    pub last_stats: Option<SmartTexStats>,
}

impl Default for SmartTexState {
    fn default() -> Self {
        Self {
            preset: SmartPreset::WornSteel,
            edge_wear: 1.0,
            dirt: 1.0,
            grunge: 1.0,
            resolution: 1024,
            margin_px: 4,
            status: None,
            pending_bake: None,
            stacks: HashMap::new(),
            baked_pbr: HashMap::new(),
            latest_pbr: HashMap::new(),
            last_stats: None,
        }
    }
}

impl Editor {
    /// Applies a Smart Material preset with optional wear/dirt/grunge multipliers to `node`.
    pub fn apply_smart_material(
        &mut self,
        node: usize,
        preset: SmartPreset,
        edge_wear: f32,
        dirt: f32,
        grunge: f32,
    ) -> Result<MaterialStack, String> {
        if node >= self.graph.nodes.len() {
            return Err(format!("no node {node}"));
        }
        let mut stack = preset.build_stack();
        stack.apply_knobs(edge_wear, dirt, grunge);
        self.smart_tex.preset = preset;
        self.smart_tex.edge_wear = edge_wear;
        self.smart_tex.dirt = dirt;
        self.smart_tex.grunge = grunge;
        self.smart_tex.latest_pbr.remove(&node);
        self.smart_tex.stacks.insert(node, stack.clone());
        Ok(stack)
    }

    /// Replaces the Smart Material layer stack for `node`.
    pub fn set_smart_material_layers(
        &mut self,
        node: usize,
        stack: MaterialStack,
    ) -> Result<(), String> {
        if node >= self.graph.nodes.len() {
            return Err(format!("no node {node}"));
        }
        if stack.layers.is_empty() {
            return Err("material stack must have at least one layer".to_owned());
        }
        self.smart_tex.latest_pbr.remove(&node);
        self.smart_tex.stacks.insert(node, stack);
        Ok(())
    }

    /// Generates GPU Smart PBR textures for `node` using its cached baked maps (if present)
    /// or neutral defaults. When `apply_to_viewport` is true, attaches all 4 glTF 2.0 maps
    /// to the node's Principled material in one undo step.
    pub fn bake_smart_textures_node(
        &mut self,
        ctx: &GpuContext,
        node: usize,
        cfg: &SmartTexConfig,
        apply_to_viewport: bool,
    ) -> Result<SmartTexStats, String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?
            .clone();
        let mesh = self
            .graph
            .meshes
            .get(n.mesh)
            .ok_or_else(|| "node uses a missing mesh".to_owned())?
            .clone();
        if mesh.uvs.is_none() {
            return Err(
                "mesh must have UVs before baking smart textures (run unwrap_uv)".to_owned(),
            );
        }

        let stack = self
            .smart_tex
            .stacks
            .get(&node)
            .cloned()
            .unwrap_or_else(|| {
                let mut s = self.smart_tex.preset.build_stack();
                s.apply_knobs(
                    self.smart_tex.edge_wear,
                    self.smart_tex.dirt,
                    self.smart_tex.grunge,
                );
                s
            });

        // Look up cached high-to-low baked maps only when they match the current mesh slot
        // and the bake was not undone (normal_tex points to either the raw bake or a prior Smart PBR).
        let mat_ref = self.graph.materials.get(n.material as usize);
        let baked_maps = mat_ref
            .and_then(|m| m.normal_tex)
            .and_then(|slot| self.gamedev.baked.get(&(node, slot)))
            .or_else(|| {
                let has_smart_on_node = mat_ref
                    .and_then(|m| m.base_tex)
                    .is_some_and(|slot| self.smart_tex.baked_pbr.contains_key(&(node, slot)));
                if has_smart_on_node {
                    self.gamedev.baked_by_mesh.get(&n.mesh)
                } else {
                    None
                }
            })
            .cloned();

        let pbr = bake_smart_textures(ctx, &mesh, baked_maps.as_ref(), &stack, cfg)
            .map_err(|e| format!("{e:#}"))?;
        let stats = pbr.stats;
        self.smart_tex.latest_pbr.insert(node, pbr.clone());
        self.smart_tex.last_stats = Some(stats);

        if apply_to_viewport {
            self.apply_smart_pbr_to_viewport(node, pbr)?;
        }
        Ok(stats)
    }

    /// Attaches already-baked `SmartPbrMaps` to `node`'s Principled material (one undo step).
    pub fn apply_smart_pbr_to_viewport(
        &mut self,
        node: usize,
        pbr: SmartPbrMaps,
    ) -> Result<u32, String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?
            .clone();
        let before = self.graph.edit_state();
        let tex_offset = self.graph.textures.len() as u32;
        self.graph.textures.extend(pbr.as_textures());

        let mat_idx = if self.graph.material_users(n.material) > 1 {
            let mut m = self
                .graph
                .materials
                .get(n.material as usize)
                .cloned()
                .ok_or_else(|| "node has no material".to_owned())?;
            m.name = self.unique_material_name(&format!("{}_SmartPBR", n.name));
            let id = self.graph.materials.len() as u32;
            self.graph.materials.push(m);
            self.graph.nodes[node].material = id;
            id as usize
        } else {
            n.material as usize
        };

        if let Some(m) = self.graph.materials.get_mut(mat_idx) {
            pbr.apply_to_material(m, tex_offset);
        }

        self.smart_tex.baked_pbr.insert((node, tex_offset), pbr);
        self.textures_dirty = true;
        self.commit_step(before);
        Ok(tex_offset)
    }

    /// Exports `node` with its Smart PBR textures as a single `.glb`. If `node` has a rig
    /// with skin weights, exports the full animated `.glb` (`skins` + `animations` + PBR).
    pub fn export_textured_glb_node(
        &self,
        node: usize,
        path: &Path,
        save_maps_dir: Option<&Path>,
        aspect: f32,
    ) -> Result<(usize, bool), String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?;
        let mat = self
            .graph
            .materials
            .get(n.material as usize)
            .ok_or_else(|| "node has no material".to_owned())?;

        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }

        let (bytes, animated) = if let Some(asset) = self.rig.assets.get(&n.mesh) {
            if let Some(weights) = &asset.weights {
                let rest_mesh = self
                    .graph
                    .meshes
                    .get(asset.rest_mesh)
                    .ok_or_else(|| "rest mesh missing".to_owned())?;
                let b = export_animated_glb(
                    rest_mesh,
                    mat,
                    &self.graph.textures,
                    &asset.skeleton,
                    weights,
                    &asset.clips,
                    Transform::default(),
                    Some((&self.graph.camera, aspect)),
                )?;
                (b, true)
            } else {
                let mesh = self
                    .graph
                    .meshes
                    .get(n.mesh)
                    .ok_or_else(|| "node uses a missing mesh".to_owned())?;
                let b = export_game_glb(
                    mesh,
                    mat,
                    &self.graph.textures,
                    Transform::default(),
                    Some((&self.graph.camera, aspect)),
                )?;
                (b, false)
            }
        } else {
            let mesh = self
                .graph
                .meshes
                .get(n.mesh)
                .ok_or_else(|| "node uses a missing mesh".to_owned())?;
            let b = export_game_glb(
                mesh,
                mat,
                &self.graph.textures,
                Transform::default(),
                Some((&self.graph.camera, aspect)),
            )?;
            (b, false)
        };

        std::fs::write(path, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;

        if let Some(dir) = save_maps_dir {
            if let Some(pbr) = mat
                .base_tex
                .and_then(|slot| self.smart_tex.baked_pbr.get(&(node, slot)))
            {
                pbr.save_pngs(dir).map_err(|e| format!("{e:#}"))?;
            }
        }
        Ok((bytes.len(), animated))
    }

    /// Executes any deferred UI Smart Texture bake before syncing GPU buffers.
    pub(super) fn flush_pending_smart_tex(&mut self, ctx: &GpuContext) {
        let Some((node, apply)) = self.smart_tex.pending_bake.take() else {
            return;
        };
        let cfg = SmartTexConfig {
            width: self.smart_tex.resolution,
            height: self.smart_tex.resolution,
            margin_px: self.smart_tex.margin_px,
        };
        self.smart_tex.status = Some(
            match self.bake_smart_textures_node(ctx, node, &cfg, apply) {
                Ok(st) => format!(
                    "smart PBR {}x{} ({} layers, {:.0} ms)",
                    st.width, st.height, st.layers, st.elapsed_ms
                ),
                Err(e) => format!("error: {e}"),
            },
        );
    }
}
