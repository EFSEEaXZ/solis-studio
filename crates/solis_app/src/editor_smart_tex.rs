//! Smart Material state and GPU procedural PBR texturing operations on [`Editor`].

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use solis_core::geometry::ray_triangle;
use solis_core::glam::Vec2;
use solis_core::graph::Transform;
use solis_gamedev::{
    bake_smart_textures_with, export_animated_glb, export_engine_pack, export_game_glb,
    EngineTarget, MaterialStack, PaintMask, SmartPbrMaps, SmartPreset, SmartTexConfig,
    SmartTexStats,
};
use solis_gpu::GpuContext;

use super::Editor;
use crate::gizmo::View;

/// Inspector settings and per-node Smart Material stacks / baked PBR outputs.
#[derive(Debug, Clone)]
pub struct SmartTexState {
    pub preset: SmartPreset,
    pub edge_wear: f32,
    pub dirt: f32,
    pub grunge: f32,
    pub resolution: u32,
    pub margin_px: u32,
    pub active_layer: usize,
    pub paint_active: bool,
    pub paint_radius: f32,
    pub paint_strength: f32,
    pub paint_erase: bool,
    pub engine_target: EngineTarget,
    pub pack_dir: String,
    pub status: Option<String>,
    /// Deferred UI bake request: `(node_idx, apply_to_viewport)`.
    pub pending_bake: Option<(usize, bool)>,
    /// Deferred fast live re-bake after a 3D mask brush stroke (updates textures in place).
    pub pending_paint_bake: Option<usize>,
    /// Per-node active Smart Material stack.
    pub stacks: HashMap<usize, MaterialStack>,
    /// Per-`(mesh_slot, layer_idx)` hand-painted UV masks (R8).
    pub paint_masks: BTreeMap<(usize, usize), PaintMask>,
    /// Most recent smart PBR maps keyed by `(node_idx, base_tex_slot)`.
    pub baked_pbr: HashMap<(usize, u32), SmartPbrMaps>,
    /// Last baked maps per node even before viewport application.
    pub latest_pbr: HashMap<usize, SmartPbrMaps>,
    pub last_stats: Option<SmartTexStats>,
    pub tex_gen: u64,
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
            active_layer: 1,
            paint_active: false,
            paint_radius: 0.045,
            paint_strength: 0.75,
            paint_erase: false,
            engine_target: EngineTarget::GltfGodot,
            pack_dir: "export_textures".to_owned(),
            status: None,
            pending_bake: None,
            pending_paint_bake: None,
            stacks: HashMap::new(),
            paint_masks: BTreeMap::new(),
            baked_pbr: HashMap::new(),
            latest_pbr: HashMap::new(),
            last_stats: None,
            tex_gen: 0,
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

        let layer_masks: BTreeMap<usize, PaintMask> = self
            .smart_tex
            .paint_masks
            .iter()
            .filter(|(&(ms, _), _)| ms == n.mesh)
            .map(|(&(_, li), mask)| (li, mask.clone()))
            .collect();
        let masks_opt = (!layer_masks.is_empty()).then_some(&layer_masks);

        let pipes = self.ensure_bake_pipes(ctx)?;
        let pbr = bake_smart_textures_with(
            ctx,
            &pipes,
            &mesh,
            baked_maps.as_ref(),
            &stack,
            masks_opt,
            cfg,
        )
        .map_err(|e| format!("{e:#}"))?;
        let stats = pbr.stats;
        self.smart_tex.latest_pbr.insert(node, pbr.clone());
        self.smart_tex.last_stats = Some(stats);
        self.smart_tex.tex_gen = self.smart_tex.tex_gen.wrapping_add(1);

        if apply_to_viewport {
            self.apply_smart_pbr_to_viewport(node, pbr)?;
        }
        Ok(stats)
    }

    /// Stamps a 3D brush dab onto the active Smart Material layer's UV mask at viewport pixel `cursor`.
    /// Returns true if the ray hit the selected node.
    pub fn paint_mask_at(&mut self, view: &View, cursor: Vec2, erase_override: bool) -> bool {
        if !self.smart_tex.paint_active {
            return false;
        }
        let Some(sel) = self.selected.filter(|&i| i < self.graph.nodes.len()) else {
            return false;
        };
        let mesh_slot = self.graph.nodes[sel].mesh;
        let xf = self.graph.nodes[sel].transform.matrix();
        let Some(mesh) = self.graph.meshes.get(mesh_slot) else {
            return false;
        };
        let Some(uvs) = &mesh.uvs else {
            return false;
        };
        let (ro, rd) = view.ray(cursor.x, cursor.y);
        let mut best_t = f32::INFINITY;
        let mut best_uv = None;
        for tri in mesh.indices.as_chunks::<3>().0 {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let p0 = xf.transform_point3(mesh.positions[i0]);
            let p1 = xf.transform_point3(mesh.positions[i1]);
            let p2 = xf.transform_point3(mesh.positions[i2]);
            if let Some((t, u, v)) = ray_triangle(ro, rd, p0, p1 - p0, p2 - p0, best_t) {
                best_t = t;
                let w = 1.0 - u - v;
                best_uv = Some(uvs[i0] * w + uvs[i1] * u + uvs[i2] * v);
            }
        }
        let Some(uv) = best_uv else {
            return false;
        };

        // Ensure node has a Smart Material stack so painting shows up immediately.
        if !self.smart_tex.stacks.contains_key(&sel) {
            let _ = self.apply_smart_material(
                sel,
                self.smart_tex.preset,
                self.smart_tex.edge_wear,
                self.smart_tex.dirt,
                self.smart_tex.grunge,
            );
        }
        let max_layer = self
            .smart_tex
            .stacks
            .get(&sel)
            .map_or(0, |s| s.layers.len().saturating_sub(1));
        let layer_idx = self.smart_tex.active_layer.min(max_layer);
        let mask = self
            .smart_tex
            .paint_masks
            .entry((mesh_slot, layer_idx))
            .or_insert_with(|| PaintMask::new_filled(256, 255));
        let erase = self.smart_tex.paint_erase ^ erase_override;
        mask.stamp_uv(
            uv,
            self.smart_tex.paint_radius,
            self.smart_tex.paint_strength,
            if erase { 0.0 } else { 1.0 },
        );
        self.smart_tex.tex_gen = self.smart_tex.tex_gen.wrapping_add(1);
        self.smart_tex.pending_paint_bake = Some(sel);
        true
    }

    /// Exports engine-packed PBR PNGs (glTF/Godot, Unity URP, Unreal Engine) for `node`.
    pub fn export_engine_pack_node(
        &self,
        node: usize,
        target: EngineTarget,
        dir: &Path,
    ) -> Result<Vec<PathBuf>, String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?;
        let mat = self.graph.materials.get(n.material as usize);
        let pbr = self
            .smart_tex
            .latest_pbr
            .get(&node)
            .or_else(|| {
                mat.and_then(|m| m.base_tex)
                    .and_then(|s| self.smart_tex.baked_pbr.get(&(node, s)))
            })
            .ok_or("bake Smart PBR textures before exporting an engine texture pack")?;
        let baked = self.gamedev.baked_by_mesh.get(&n.mesh);
        export_engine_pack(pbr, baked, target, dir, &n.name).map_err(|e| format!("{e:#}"))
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

    /// Executes any deferred UI Smart Texture or live 3D paint mask bake before syncing GPU buffers.
    pub(super) fn flush_pending_smart_tex(&mut self, ctx: &GpuContext) {
        if let Some(node) = self.smart_tex.pending_paint_bake.take() {
            // Fast interactive preview resolution while brushing, updating existing texture slots in place.
            let preview_res = self.smart_tex.resolution.min(512);
            let cfg = SmartTexConfig {
                width: preview_res,
                height: preview_res,
                margin_px: self.smart_tex.margin_px.min(4),
            };
            if self
                .bake_smart_textures_node(ctx, node, &cfg, false)
                .is_ok()
            {
                if let Some(pbr) = self.smart_tex.latest_pbr.get(&node).cloned() {
                    let reused = self.update_smart_pbr_in_place(node, &pbr);
                    if !reused {
                        let _ = self.apply_smart_pbr_to_viewport(node, pbr);
                    }
                }
            }
        }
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

    /// Overwrites an already-bound node's Smart PBR texture slots in place during live painting.
    fn update_smart_pbr_in_place(&mut self, node: usize, pbr: &SmartPbrMaps) -> bool {
        let Some(n) = self.graph.nodes.get(node) else {
            return false;
        };
        let Some(m) = self.graph.materials.get(n.material as usize) else {
            return false;
        };
        let (Some(b), Some(mr), Some(nm), Some(ao)) =
            (m.base_tex, m.mr_tex, m.normal_tex, m.ao_tex)
        else {
            return false;
        };
        if !self.smart_tex.baked_pbr.contains_key(&(node, b)) {
            return false;
        }
        let slots = [b as usize, mr as usize, nm as usize, ao as usize];
        if slots.iter().any(|&s| s >= self.graph.textures.len()) {
            return false;
        }
        let [t0, t1, t2, t3] = pbr.as_textures();
        self.graph.textures[slots[0]] = t0;
        self.graph.textures[slots[1]] = t1;
        self.graph.textures[slots[2]] = t2;
        self.graph.textures[slots[3]] = t3;
        self.smart_tex.baked_pbr.insert((node, b), pbr.clone());
        self.textures_dirty = true;
        true
    }
}
