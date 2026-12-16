//! Game-ready asset pipeline state and operations on [`Editor`]: QEM decimation, LOD
//! generation, Auto-UV unwrapping, GPU map baking (Normal / AO / Curvature) and `.glb`
//! export. Every graph mutation uses `commit_step` so `Ctrl+Z` / `Ctrl+Y` stays unified.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use egui::{Color32, Pos2, Stroke};
use solis_core::glam::{Vec2, Vec3};
use solis_core::graph::{transform_mesh, Node, Transform};
use solis_core::history::EditState;
use solis_core::scene::{MaterialKind, Mesh};
use solis_gamedev::{
    bake_maps_with, compute_smooth_normals, compute_tangents, decimate, export_game_glb,
    generate_lods, transform_uv_island, unwrap_uv_with_seams, uv_islands, BakeConfig, BakeStats,
    BakedMaps, DecimateConfig, DecimateStats, EngineTarget, SmartPreset, SmartTexConfig, UvConfig,
    UvStats,
};
use solis_gpu::GpuContext;
use solis_phys::{ColliderKind, CollisionProxy, DecomposeConfig, DecomposeStats};

use super::Editor;
use crate::gizmo::View;

/// One-click end-to-end game asset presets (retopo + LODs + UV + Bake + Smart PBR + Colliders).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum AssetProfile {
    #[default]
    Prop,
    Hero,
    Environment,
    Mobile,
}

impl AssetProfile {
    pub const ALL: [Self; 4] = [Self::Prop, Self::Hero, Self::Environment, Self::Mobile];

    pub fn label(self) -> &'static str {
        match self {
            Self::Prop => "Prop",
            Self::Hero => "Hero",
            Self::Environment => "Environment",
            Self::Mobile => "Mobile",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Prop => "prop",
            Self::Hero => "hero",
            Self::Environment => "environment",
            Self::Mobile => "mobile",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "prop" => Some(Self::Prop),
            "hero" | "character" => Some(Self::Hero),
            "environment" | "env" => Some(Self::Environment),
            "mobile" | "low" => Some(Self::Mobile),
            _ => None,
        }
    }

    pub fn spec(self) -> ProfileSpec {
        match self {
            Self::Prop => ProfileSpec {
                target_tris: 2500,
                lods: &[2500, 1000, 400],
                resolution: 1024,
                margin_px: 4,
                ao_samples: 48,
                preset: SmartPreset::WornSteel,
                collider_kind: ColliderKind::MultiHull,
                collider_hulls: 6,
            },
            Self::Hero => ProfileSpec {
                target_tris: 8000,
                lods: &[8000, 3500, 1200],
                resolution: 2048,
                margin_px: 6,
                ao_samples: 64,
                preset: SmartPreset::PaintedArmor,
                collider_kind: ColliderKind::MultiHull,
                collider_hulls: 10,
            },
            Self::Environment => ProfileSpec {
                target_tris: 4000,
                lods: &[4000, 1600, 600],
                resolution: 1024,
                margin_px: 4,
                ao_samples: 32,
                preset: SmartPreset::MossyStone,
                collider_kind: ColliderKind::ConvexHull,
                collider_hulls: 4,
            },
            Self::Mobile => ProfileSpec {
                target_tris: 800,
                lods: &[800, 350],
                resolution: 512,
                margin_px: 2,
                ao_samples: 24,
                preset: SmartPreset::StylizedWood,
                collider_kind: ColliderKind::Box,
                collider_hulls: 2,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ProfileSpec {
    pub target_tris: usize,
    pub lods: &'static [usize],
    pub resolution: u32,
    pub margin_px: u32,
    pub ao_samples: u32,
    pub preset: SmartPreset,
    pub collider_kind: ColliderKind,
    pub collider_hulls: usize,
}

#[derive(Debug, Clone)]
pub struct PipelineReport {
    pub profile: AssetProfile,
    pub output_tris: usize,
    pub lod_count: usize,
    pub uv_islands: usize,
    pub resolution: u32,
    pub hull_count: usize,
    pub glb_bytes: Option<usize>,
    pub pack_files: usize,
}

/// Inspector widget settings and cached high-poly / bake links for Studio.
#[derive(Debug, Clone)]
pub struct GameDevState {
    pub target_tris: u32,
    pub preserve_boundaries: bool,
    pub sharp_angle_deg: f32,
    pub texture_size: u32,
    pub margin_px: u32,
    pub angle_limit_deg: f32,
    /// Optional explicit High-Poly source node (`None` = auto pre-decimation mesh).
    pub high_node: Option<usize>,
    /// 0.0 means automatic (`0.035 * diag`).
    pub cage_offset: f32,
    /// 0.0 means automatic (`0.045 * diag`).
    pub max_ray_dist: f32,
    /// 0.0 means automatic (`0.25 * diag`).
    pub ao_radius: f32,
    /// 0.0 means automatic (`0.085 * diag`).
    pub curvature_strength: f32,
    pub ao_samples: u32,
    pub supersample: u32,
    pub bake_height: bool,
    pub bake_thickness: bool,
    pub bake_bent_normal: bool,
    pub bake_position: bool,
    pub bake_color_id: bool,
    pub show_cage: bool,
    pub profile: AssetProfile,
    pub export_path: String,
    pub status: Option<String>,
    /// Deferred UI bake request executed on the next `Editor::sync` with the GPU context.
    pub pending_bake: Option<usize>,
    /// Deferred 1-click asset pipeline `(node, profile, aspect)`.
    pub pending_pipeline: Option<(usize, AssetProfile, f32)>,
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
    pub uv_viewer: crate::uv_viewer::UvViewerState,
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
            high_node: None,
            cage_offset: 0.0,
            max_ray_dist: 0.0,
            ao_radius: 0.0,
            curvature_strength: 0.0,
            ao_samples: 64,
            supersample: 2,
            bake_height: false,
            bake_thickness: false,
            bake_bent_normal: false,
            bake_position: false,
            bake_color_id: false,
            show_cage: false,
            profile: AssetProfile::Prop,
            export_path: "game_asset.glb".to_owned(),
            status: None,
            pending_bake: None,
            pending_pipeline: None,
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
            uv_viewer: Default::default(),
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

    /// Unwraps `node` into [0, 1]^2 with MikkTSpace tangents (respecting marked 3D UV seams if any).
    pub fn unwrap_node_uv(&mut self, node: usize, cfg: &UvConfig) -> Result<UvStats, String> {
        self.unwrap_node_uv_with_seams(node, cfg, false)
    }

    /// Seam-aware UV unwrap for `node`; when `seams_only` is true, charts split strictly along
    /// user-marked 3D seam edges instead of normal-angle thresholds. One undo step.
    pub fn unwrap_node_uv_with_seams(
        &mut self,
        node: usize,
        cfg: &UvConfig,
        seams_only: bool,
    ) -> Result<UvStats, String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?;
        let prev_mesh_idx = n.mesh;
        let src = self
            .graph
            .meshes
            .get(prev_mesh_idx)
            .ok_or_else(|| "node uses a missing mesh".to_owned())?
            .clone();
        let seams = self.poly_seam_segments(node);
        let strict = seams_only && !seams.is_empty();
        let (unwrapped, stats) = unwrap_uv_with_seams(&src, cfg, &seams, strict)?;

        let before = self.graph.edit_state();
        let mi = self.push_plain_mesh(unwrapped);
        self.carry_mesh_metadata(prev_mesh_idx, mi);
        self.graph.nodes[node].mesh = mi;
        self.gamedev.last_uv = Some(stats);
        self.smart_tex.tex_gen = self.smart_tex.tex_gen.wrapping_add(1);
        self.commit_step(before);
        Ok(stats)
    }

    fn carry_mesh_metadata(&mut self, prev: usize, next: usize) {
        if let Some(&hi) = self.gamedev.high_source.get(&prev) {
            self.gamedev.high_source.insert(next, hi);
        }
        if let Some(pm) = self.poly.meshes.get(&prev).cloned() {
            self.poly.meshes.insert(next, pm);
        }
        if let Some(mods) = self.poly.modifiers.get(&prev).cloned() {
            self.poly.modifiers.insert(next, mods);
        }
    }

    /// Translates, rotates (`rot_rad`) and scales UV island `island_idx` on `node`. One undo step.
    pub fn transform_node_uv_island(
        &mut self,
        node: usize,
        island_idx: usize,
        delta: Vec2,
        rot_rad: f32,
        scale: f32,
    ) -> Result<usize, String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?;
        let prev_mesh_idx = n.mesh;
        let mut mesh = self
            .graph
            .meshes
            .get(prev_mesh_idx)
            .ok_or_else(|| "node uses a missing mesh".to_owned())?
            .clone();
        let islands = uv_islands(&mesh);
        let verts = islands
            .get(island_idx)
            .ok_or_else(|| format!("UV island {island_idx} out of range ({})", islands.len()))?;
        transform_uv_island(&mut mesh, verts, delta, rot_rad, scale)?;
        let count = verts.len();
        let before = self.graph.edit_state();
        let mi = self.push_plain_mesh(mesh);
        self.carry_mesh_metadata(prev_mesh_idx, mi);
        self.graph.nodes[node].mesh = mi;
        self.smart_tex.tex_gen = self.smart_tex.tex_gen.wrapping_add(1);
        self.commit_step(before);
        Ok(count)
    }

    /// Starts an interactive UV-island drag on a fresh working mesh slot (no history until finish).
    pub(crate) fn begin_uv_island_drag(
        &mut self,
        node: usize,
        island_verts: Vec<usize>,
    ) -> Option<(usize, Vec<Vec2>, Vec<usize>, EditState)> {
        let prev = self.graph.nodes.get(node)?.mesh;
        let mesh = self.graph.meshes.get(prev)?.clone();
        let base_uvs = mesh.uvs.clone()?;
        let before = self.graph.edit_state();
        let slot = self.push_plain_mesh(mesh);
        self.carry_mesh_metadata(prev, slot);
        self.graph.nodes[node].mesh = slot;
        Some((slot, base_uvs, island_verts, before))
    }

    /// Updates a live UV-island drag without allocating a new mesh slot.
    pub(crate) fn update_uv_island_drag(
        &mut self,
        slot: usize,
        base_uvs: &[Vec2],
        island_verts: &[usize],
        delta: Vec2,
    ) {
        if let Some(uvs) = self.graph.meshes.get_mut(slot).and_then(|m| m.uvs.as_mut()) {
            for &v in island_verts {
                if let (Some(dst), Some(&src)) = (uvs.get_mut(v), base_uvs.get(v)) {
                    *dst = src + delta;
                }
            }
            self.mark_geometry_dirty();
        }
    }

    /// Finalizes a live UV-island drag: recomputes tangents and records one undo step.
    pub(crate) fn finish_uv_island_drag(&mut self, slot: usize, before: EditState) {
        if let Some(m) = self.graph.meshes.get_mut(slot) {
            let _ = compute_tangents(m);
        }
        self.smart_tex.tex_gen = self.smart_tex.tex_gen.wrapping_add(1);
        self.commit_step(before);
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

        let (high_mesh, high_albedo) = match high_node {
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
                let col = self
                    .graph
                    .materials
                    .get(hi_n.material as usize)
                    .map(|m| m.albedo.to_array());
                let m = if hi_n.transform == low_n.transform {
                    raw.clone()
                } else {
                    let to_low = low_n.transform.matrix().inverse() * hi_n.transform.matrix();
                    transform_mesh(raw, to_low)
                };
                (m, col)
            }
            None => {
                let src_idx = self
                    .gamedev
                    .high_source
                    .get(&low_n.mesh)
                    .copied()
                    .unwrap_or(low_n.mesh);
                let m = self
                    .graph
                    .meshes
                    .get(src_idx)
                    .ok_or_else(|| "source high-poly mesh missing".to_owned())?
                    .clone();
                let col = self
                    .graph
                    .materials
                    .get(low_n.material as usize)
                    .map(|m| m.albedo.to_array());
                (m, col)
            }
        };

        let tri_colors = high_albedo.map(|c| vec![c; high_mesh.indices.len() / 3]);
        let pipes = self.ensure_bake_pipes(ctx)?;
        let baked = bake_maps_with(
            ctx,
            &pipes,
            &high_mesh,
            &low_mesh,
            tri_colors.as_deref(),
            cfg,
        )
        .map_err(|e| format!("{e:#}"))?;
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
        self.smart_tex.tex_gen = self.smart_tex.tex_gen.wrapping_add(1);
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

    /// Draws translucent cyan 3D baking cage wireframe (`p + n * cage_offset`) over `node`.
    pub(super) fn draw_cage_overlay(
        &self,
        painter: &egui::Painter,
        view: &View,
        node: usize,
        ppp: f32,
    ) {
        let Some(n) = self.graph.nodes.get(node) else {
            return;
        };
        let Some(m) = self.graph.meshes.get(n.mesh) else {
            return;
        };
        if m.positions.is_empty() || m.indices.len() < 3 {
            return;
        }
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for &p in &m.positions {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let diag = (hi - lo).length().max(1e-4);
        let cage_off = if self.gamedev.cage_offset > 0.0 {
            self.gamedev.cage_offset
        } else {
            diag * 0.035
        };
        let smooth_n;
        let normals: &[Vec3] = match &m.normals {
            Some(ns) if ns.len() == m.positions.len() => ns,
            _ => {
                smooth_n = compute_smooth_normals(&m.positions, &m.indices);
                &smooth_n
            }
        };
        let xf = n.transform.matrix();
        let proj: Vec<Option<Pos2>> = m
            .positions
            .iter()
            .zip(normals.iter())
            .map(|(&p, &vn)| {
                let cp = xf.transform_point3(p + vn.normalize_or(Vec3::Y) * cage_off);
                view.project(cp).map(|s| Pos2::new(s.x / ppp, s.y / ppp))
            })
            .collect();
        let stroke = Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(64, 224, 238, 120));
        let n_tris = m.indices.len() / 3;
        let step = (n_tris / 5000).max(1);
        for ti in (0..n_tris).step_by(step) {
            let a = m.indices[ti * 3] as usize;
            let b = m.indices[ti * 3 + 1] as usize;
            let c = m.indices[ti * 3 + 2] as usize;
            if let (Some(pa), Some(pb), Some(pc)) = (proj[a], proj[b], proj[c]) {
                painter.line_segment([pa, pb], stroke);
                painter.line_segment([pb, pc], stroke);
                painter.line_segment([pc, pa], stroke);
            }
        }
    }

    /// Runs the 1-click end-to-end game asset pipeline: Decimate + LODs -> Auto-UV -> GPU Bake
    /// -> Smart PBR -> Colliders -> optional `.glb` and Engine Texture Pack export.
    #[allow(clippy::too_many_arguments)]
    pub fn run_asset_pipeline(
        &mut self,
        ctx: &GpuContext,
        node: usize,
        profile: AssetProfile,
        export_glb_path: Option<&Path>,
        engine_pack_dir: Option<&Path>,
        engine_target: EngineTarget,
        aspect: f32,
    ) -> Result<PipelineReport, String> {
        let spec = profile.spec();
        let dec_cfg = DecimateConfig {
            target_tris: spec.target_tris,
            preserve_boundaries: self.gamedev.preserve_boundaries,
            sharp_angle_deg: self.gamedev.sharp_angle_deg,
            ..Default::default()
        };
        let (dec_st, lod_nodes) = self.decimate_node(node, &dec_cfg, Some(spec.lods))?;
        let uv_st = self.unwrap_node_uv(
            node,
            &UvConfig {
                texture_size: spec.resolution,
                margin_px: spec.margin_px,
                angle_limit_deg: self.gamedev.angle_limit_deg,
            },
        )?;
        let bake_cfg = BakeConfig {
            width: spec.resolution,
            height: spec.resolution,
            ao_samples: spec.ao_samples,
            margin_px: spec.margin_px,
            supersample: self.gamedev.supersample.clamp(1, 2),
            bake_height: self.gamedev.bake_height,
            bake_thickness: self.gamedev.bake_thickness,
            bake_bent_normal: self.gamedev.bake_bent_normal,
            bake_position: self.gamedev.bake_position,
            bake_color_id: self.gamedev.bake_color_id,
            ..Default::default()
        };
        self.bake_node_maps(ctx, node, None, &bake_cfg)?;
        if !self.smart_tex.stacks.contains_key(&node) {
            self.apply_smart_material(
                node,
                spec.preset,
                self.smart_tex.edge_wear,
                self.smart_tex.dirt,
                self.smart_tex.grunge,
            )?;
        }
        self.bake_smart_textures_node(
            ctx,
            node,
            &SmartTexConfig {
                width: spec.resolution,
                height: spec.resolution,
                margin_px: spec.margin_px,
            },
            true,
        )?;
        let col_st = self.generate_node_colliders(
            node,
            &DecomposeConfig {
                kind: spec.collider_kind,
                max_hulls: spec.collider_hulls,
                max_verts_per_hull: self.gamedev.collider_max_verts.clamp(8, 128) as usize,
                ..Default::default()
            },
        )?;
        let glb_bytes = match export_glb_path {
            Some(p) => Some(self.export_game_asset(node, p, None, true, aspect)?.0),
            None => None,
        };
        let pack_files = match engine_pack_dir {
            Some(dir) => self
                .export_engine_pack_node(node, engine_target, dir)?
                .len(),
            None => 0,
        };
        Ok(PipelineReport {
            profile,
            output_tris: dec_st.output_tris,
            lod_count: lod_nodes.len(),
            uv_islands: uv_st.islands,
            resolution: spec.resolution,
            hull_count: col_st.hull_count,
            glb_bytes,
            pack_files,
        })
    }

    pub(super) fn flush_pending_pipeline(&mut self, ctx: &GpuContext) {
        let Some((node, profile, aspect)) = self.gamedev.pending_pipeline.take() else {
            return;
        };
        let glb = Path::new(&self.gamedev.export_path).to_path_buf();
        let pack_dir = Path::new(&self.smart_tex.pack_dir).to_path_buf();
        let target = self.smart_tex.engine_target;
        self.gamedev.status = Some(
            match self.run_asset_pipeline(
                ctx,
                node,
                profile,
                Some(&glb),
                Some(&pack_dir),
                target,
                aspect,
            ) {
                Ok(r) => format!(
                    "{}: {} tris, {} LODs, {} UV, {} hulls, {} pack PNGs",
                    r.profile.label(),
                    r.output_tris,
                    r.lod_count,
                    r.uv_islands,
                    r.hull_count,
                    r.pack_files
                ),
                Err(e) => format!("pipeline error: {e}"),
            },
        );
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
            max_ray_dist: (self.gamedev.max_ray_dist > 0.0).then_some(self.gamedev.max_ray_dist),
            ao_samples: self.gamedev.ao_samples,
            ao_radius: (self.gamedev.ao_radius > 0.0).then_some(self.gamedev.ao_radius),
            curvature_strength: (self.gamedev.curvature_strength > 0.0)
                .then_some(self.gamedev.curvature_strength),
            supersample: self.gamedev.supersample.clamp(1, 2),
            margin_px: self.gamedev.margin_px,
            bake_height: self.gamedev.bake_height,
            bake_thickness: self.gamedev.bake_thickness,
            bake_bent_normal: self.gamedev.bake_bent_normal,
            bake_position: self.gamedev.bake_position,
            bake_color_id: self.gamedev.bake_color_id,
            ..Default::default()
        };
        let hi = self.gamedev.high_node;
        self.gamedev.status = Some(match self.bake_node_maps(ctx, node, hi, &cfg) {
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
