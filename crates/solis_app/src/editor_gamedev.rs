//! Game-ready asset pipeline state and operations on [`Editor`]: QEM decimation, LOD
//! generation, Auto-UV unwrapping, GPU map baking (Normal / AO / Curvature) and `.glb`
//! export. Every graph mutation uses `commit_step` so `Ctrl+Z` / `Ctrl+Y` stays unified.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use solis_core::graph::{transform_mesh, Node, Transform};
use solis_core::scene::{MaterialKind, Mesh};
use solis_gamedev::{
    bake_maps, decimate, export_game_glb, generate_lods, unwrap_uv, BakeConfig, BakeStats,
    BakedMaps, DecimateConfig, DecimateStats, UvConfig, UvStats,
};
use solis_gpu::GpuContext;
use solis_phys::{ColliderKind, CollisionProxy, DecomposeStats};

use super::Editor;

/// Inspector widget settings and cached high-poly / bake links for Studio.
#[derive(Debug, Clone)]
pub struct GameDevState {
    pub target_tris: u32,
    pub preserve_boundaries: bool,
    pub sharp_angle_deg: f32,
    pub texture_size: u32,
    pub margin_px: u32,
    pub angle_limit_deg: f32,
    /// 0.0 means automatic (`0.035 * diag`).
    pub cage_offset: f32,
    pub ao_samples: u32,
    pub export_path: String,
    pub status: Option<String>,
    /// Deferred UI bake request executed on the next `Editor::sync` with the GPU context.
    pub pending_bake: Option<usize>,
    /// Maps a derived low-poly / UV-unwrapped mesh slot back to its original high-poly mesh
    /// slot (mesh indices are append-only, so undo / sculpt / CSG edits never pick a stale mesh).
    pub high_source: HashMap<usize, usize>,
    /// Most recent baked maps keyed by `(node, normal_tex_slot)` so undone bakes are never exported.
    pub baked: HashMap<(usize, u32), BakedMaps>,
    /// Maps each append-only mesh slot to its high-to-low baked maps for Smart PBR re-bakes.
    pub baked_by_mesh: HashMap<usize, BakedMaps>,
    pub last_decimate: Option<DecimateStats>,
    pub last_uv: Option<UvStats>,
    pub last_bake: Option<BakeStats>,
    /// Game collision proxies keyed by append-only mesh slot (so Ctrl+Z reverts cleanly).
    pub colliders: BTreeMap<usize, Vec<CollisionProxy>>,
    pub collider_kind: ColliderKind,
    pub collider_hulls: u32,
    pub collider_max_verts: u32,
    pub show_colliders: bool,
    pub last_colliders: Option<DecomposeStats>,
}

impl Default for GameDevState {
    fn default() -> Self {
        Self {
            target_tris: 3000,
            preserve_boundaries: true,
            sharp_angle_deg: 45.0,
            texture_size: 1024,
            margin_px: 4,
            angle_limit_deg: 52.0,
            cage_offset: 0.0,
            ao_samples: 64,
            export_path: "game_asset.glb".to_owned(),
            status: None,
            pending_bake: None,
            high_source: HashMap::new(),
            baked: HashMap::new(),
            baked_by_mesh: HashMap::new(),
            last_decimate: None,
            last_uv: None,
            last_bake: None,
            colliders: BTreeMap::new(),
            collider_kind: ColliderKind::MultiHull,
            collider_hulls: 8,
            collider_max_verts: 32,
            show_colliders: false,
            last_colliders: None,
        }
    }
}

impl Editor {
    fn push_plain_mesh(&mut self, mesh: Mesh) -> usize {
        self.graph.meshes.push(mesh);
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        self.graph.meshes.len() - 1
    }

    /// Decimates `node` in place using QEM; optionally also creates hidden LOD sibling nodes
    /// (e.g. `[4000, 1500, 500]`). One undo step.
    pub fn decimate_node(
        &mut self,
        node: usize,
        cfg: &DecimateConfig,
        lods: Option<&[usize]>,
    ) -> Result<(DecimateStats, Vec<usize>), String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?
            .clone();
        // Follow lineage only if `n.mesh` was already produced by our pipeline; if the user
        // undid and replaced the mesh (e.g. sculpt or CSG boolean), `n.mesh` IS the new high-poly!
        let src_mesh_idx = self
            .gamedev
            .high_source
            .get(&n.mesh)
            .copied()
            .unwrap_or(n.mesh);
        let src_mesh = self
            .graph
            .meshes
            .get(n.mesh)
            .ok_or_else(|| "node uses a missing mesh".to_owned())?
            .clone();

        let (low_mesh, stats) = decimate(&src_mesh, cfg)?;
        let lod_meshes = match lods {
            Some(targets) if !targets.is_empty() => Some(generate_lods(&src_mesh, targets, cfg)?),
            _ => None,
        };

        let before = self.graph.edit_state();
        let new_mesh_idx = self.push_plain_mesh(low_mesh);
        self.gamedev.high_source.insert(new_mesh_idx, src_mesh_idx);
        self.graph.nodes[node].mesh = new_mesh_idx;

        let mut lod_nodes = Vec::new();
        if let Some(levels) = lod_meshes {
            for lvl in levels {
                let mut m = lvl.mesh;
                m.material = n.material;
                let name = self.unique_name(&m.name);
                m.name.clone_from(&name);
                let mi = self.push_plain_mesh(m);
                self.gamedev.high_source.insert(mi, src_mesh_idx);
                let lod_idx = self.graph.nodes.len();
                self.graph.nodes.push(Node {
                    name,
                    mesh: mi,
                    material: n.material,
                    transform: n.transform,
                    visible: false,
                    physics: Default::default(),
                });
                lod_nodes.push(lod_idx);
            }
        }
        self.gamedev.last_decimate = Some(stats);
        self.commit_step(before);
        Ok((stats, lod_nodes))
    }

    /// Unwraps `node` into [0, 1]^2 with MikkTSpace tangents. One undo step.
    pub fn unwrap_node_uv(&mut self, node: usize, cfg: &UvConfig) -> Result<UvStats, String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?;
        let src = self
            .graph
            .meshes
            .get(n.mesh)
            .ok_or_else(|| "node uses a missing mesh".to_owned())?
            .clone();
        let (unwrapped, stats) = unwrap_uv(&src, cfg)?;

        let before = self.graph.edit_state();
        let prev_mesh_idx = self.graph.nodes[node].mesh;
        let mi = self.push_plain_mesh(unwrapped);
        if let Some(&hi) = self.gamedev.high_source.get(&prev_mesh_idx) {
            self.gamedev.high_source.insert(mi, hi);
        }
        self.graph.nodes[node].mesh = mi;
        self.gamedev.last_uv = Some(stats);
        self.commit_step(before);
        Ok(stats)
    }

    /// Bakes Tangent-Space Normal, AO and Curvature from `high_node` (or the remembered
    /// pre-decimation mesh of `low_node`) onto `low_node` on the GPU. Attaches Normal + AO
    /// textures to a dedicated Principled material on `low_node`. One undo step.
    pub fn bake_node_maps(
        &mut self,
        ctx: &GpuContext,
        low_node: usize,
        high_node: Option<usize>,
        cfg: &BakeConfig,
    ) -> Result<BakeStats, String> {
        let low_n = self
            .graph
            .nodes
            .get(low_node)
            .ok_or_else(|| format!("no node {low_node}"))?
            .clone();
        let low_mesh = self
            .graph
            .meshes
            .get(low_n.mesh)
            .ok_or_else(|| "low-poly node uses a missing mesh".to_owned())?
            .clone();

        let high_mesh = match high_node {
            Some(hi) => {
                let hi_n = self
                    .graph
                    .nodes
                    .get(hi)
                    .ok_or_else(|| format!("no high-poly node {hi}"))?;
                let raw = self
                    .graph
                    .meshes
                    .get(hi_n.mesh)
                    .ok_or_else(|| "high-poly node uses a missing mesh".to_owned())?;
                if hi_n.transform == low_n.transform {
                    raw.clone()
                } else {
                    let to_low = low_n.transform.matrix().inverse() * hi_n.transform.matrix();
                    transform_mesh(raw, to_low)
                }
            }
            None => {
                let src_idx = self
                    .gamedev
                    .high_source
                    .get(&low_n.mesh)
                    .copied()
                    .unwrap_or(low_n.mesh);
                self.graph
                    .meshes
                    .get(src_idx)
                    .ok_or_else(|| "source high-poly mesh missing".to_owned())?
                    .clone()
            }
        };

        let baked = bake_maps(ctx, &high_mesh, &low_mesh, cfg).map_err(|e| format!("{e:#}"))?;
        let stats = baked.stats;

        let before = self.graph.edit_state();
        let normal_slot = self.graph.textures.len() as u32;
        self.graph.textures.push(baked.normal.clone());
        let ao_slot = self.graph.textures.len() as u32;
        self.graph.textures.push(baked.ao.clone());

        // Clone material if shared with another node so baking doesn't affect other objects.
        let mat_idx = if self.graph.material_users(low_n.material) > 1 {
            let mut m = self
                .graph
                .materials
                .get(low_n.material as usize)
                .cloned()
                .ok_or_else(|| "node has no material".to_owned())?;
            m.name = self.unique_material_name(&format!("{}_Baked", low_n.name));
            let id = self.graph.materials.len() as u32;
            self.graph.materials.push(m);
            self.graph.nodes[low_node].material = id;
            id as usize
        } else {
            low_n.material as usize
        };

        if let Some(m) = self.graph.materials.get_mut(mat_idx) {
            m.kind = MaterialKind::Principled;
            m.normal_tex = Some(normal_slot);
            m.normal_scale = 1.0;
            m.ao_tex = Some(ao_slot);
        }

        self.gamedev.baked_by_mesh.insert(low_n.mesh, baked.clone());
        self.gamedev.baked.insert((low_node, normal_slot), baked);
        self.gamedev.last_bake = Some(stats);
        self.textures_dirty = true;
        self.commit_step(before);
        Ok(stats)
    }

    /// Exports `node` as a self-contained game-ready `.glb` (with UV, TANGENT, embedded PNG
    /// Normal + AO textures). Optionally writes PNG maps to `save_maps_dir` and sibling LODs.
    pub fn export_game_asset(
        &self,
        node: usize,
        path: &Path,
        save_maps_dir: Option<&Path>,
        include_lods: bool,
        aspect: f32,
    ) -> Result<(usize, Vec<String>), String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?;
        let mesh = self
            .graph
            .meshes
            .get(n.mesh)
            .ok_or_else(|| "node uses a missing mesh".to_owned())?;
        let mat = self
            .graph
            .materials
            .get(n.material as usize)
            .ok_or_else(|| "node has no material".to_owned())?;

        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        let bytes = export_game_glb(
            mesh,
            mat,
            &self.graph.textures,
            Transform::default(),
            Some((&self.graph.camera, aspect)),
        )?;
        std::fs::write(path, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;

        let mut extras = Vec::new();
        if let (Some(dir), Some(norm_slot)) = (save_maps_dir, mat.normal_tex) {
            if let Some(baked) = self.gamedev.baked.get(&(node, norm_slot)) {
                baked.save_pngs(dir).map_err(|e| format!("{e:#}"))?;
                extras.push(dir.display().to_string());
            }
        }
        if include_lods {
            let prefix = format!("{}_LOD", n.name);
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("asset");
            let parent = path.parent().unwrap_or_else(|| Path::new("."));
            for (li, ln) in self.graph.nodes.iter().enumerate() {
                if li != node && ln.name.starts_with(&prefix) {
                    if let (Some(lm), Some(lmat)) = (
                        self.graph.meshes.get(ln.mesh),
                        self.graph.materials.get(ln.material as usize),
                    ) {
                        let suffix = &ln.name[n.name.len()..];
                        let out_p = parent.join(format!("{stem}{suffix}.glb"));
                        let lb = export_game_glb(
                            lm,
                            lmat,
                            &self.graph.textures,
                            Transform::default(),
                            None,
                        )?;
                        std::fs::write(&out_p, &lb)
                            .map_err(|e| format!("{}: {e}", out_p.display()))?;
                        extras.push(out_p.display().to_string());
                    }
                }
            }
        }
        Ok((bytes.len(), extras))
    }

    /// Executes any UI-triggered pending GPU bake before syncing buffers to the tracer.
    pub(super) fn flush_pending_bake(&mut self, ctx: &GpuContext) {
        let Some(node) = self.gamedev.pending_bake.take() else {
            return;
        };
        let cfg = BakeConfig {
            width: self.gamedev.texture_size,
            height: self.gamedev.texture_size,
            cage_offset: (self.gamedev.cage_offset > 0.0).then_some(self.gamedev.cage_offset),
            ao_samples: self.gamedev.ao_samples,
            margin_px: self.gamedev.margin_px,
            ..Default::default()
        };
        self.gamedev.status = Some(match self.bake_node_maps(ctx, node, None, &cfg) {
            Ok(st) => format!(
                "baked {}x{} ({:.0} ms, {:.0}% UV)",
                st.width,
                st.height,
                st.elapsed_ms,
                st.coverage * 100.0
            ),
            Err(e) => format!("error: {e}"),
        });
    }
}
