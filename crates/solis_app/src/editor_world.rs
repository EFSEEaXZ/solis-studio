//! Procedural World & Level Kit state and operations on [`Editor`] with full Undo/Redo:
//! terrain generation, hydraulic/thermal erosion, Poisson prop scattering, modular blockouts
//! and `.glb` export with `EXT_mesh_gpu_instancing`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use solis_core::graph::{Node, Transform};
use solis_core::scene::{Material, Mesh};
use solis_gamedev::{export_world_glb, WorldGlbInput, WorldPropGroup, WorldStaticMesh};
use solis_phys::CollisionProxy;
use solis_world::{
    bake_terrain_pbr, build_starter_prop, erode_heightfield, generate_level_blockout,
    scatter_on_terrain, BiomePreset, BlockoutConfig, BlockoutPreset, ErosionConfig, ErosionStats,
    Heightfield, PropKind, ScatterConfig, SplatChannel, TerrainConfig, TerrainPbrMaps,
    TerrainTexConfig,
};

use super::Editor;

#[derive(Debug, Clone)]
pub struct WorldState {
    pub biome: BiomePreset,
    pub seed: u64,
    pub terrain_res: u32,
    pub terrain_size: f32,
    pub height_scale: f32,
    pub tex_res: u32,
    pub hydraulic_drops: u32,
    pub thermal_iters: u32,
    pub talus_angle_deg: f32,
    pub scatter_kind: PropKind,
    pub scatter_count: u32,
    pub scatter_min_dist: f32,
    pub scatter_max_slope: f32,
    pub blockout_preset: BlockoutPreset,
    pub blockout_tiles: u32,
    pub blockout_tile_size: f32,
    pub use_gpu_instancing: bool,
    pub export_path: String,
    pub status: Option<String>,
    /// Keyed by append-only mesh slot so Undo/Redo restores the matching terrain & maps.
    pub heightfields: HashMap<usize, Heightfield>,
    pub maps_by_mesh: HashMap<usize, TerrainPbrMaps>,
    /// Append-only mesh slots of scattered prop prototypes (grouped for GPU instancing).
    pub prop_proto_meshes: HashSet<usize>,
    /// Blockout `-colonly` proxies keyed by the `BlockoutFloor` mesh slot.
    pub blockout_colliders: BTreeMap<usize, Vec<CollisionProxy>>,
    /// Exclusion rectangles keyed by `BlockoutFloor` mesh slot.
    pub blockout_exclusions: HashMap<usize, [f32; 4]>,
}

impl Default for WorldState {
    fn default() -> Self {
        Self {
            biome: BiomePreset::Alpine,
            seed: 42,
            terrain_res: 128,
            terrain_size: 64.0,
            height_scale: 15.0,
            tex_res: 512,
            hydraulic_drops: 45_000,
            thermal_iters: 24,
            talus_angle_deg: 36.0,
            scatter_kind: PropKind::Boulder,
            scatter_count: 75,
            scatter_min_dist: 2.6,
            scatter_max_slope: 32.0,
            blockout_preset: BlockoutPreset::Arena,
            blockout_tiles: 7,
            blockout_tile_size: 2.2,
            use_gpu_instancing: true,
            export_path: "world_level.glb".to_owned(),
            status: None,
            heightfields: HashMap::new(),
            maps_by_mesh: HashMap::new(),
            prop_proto_meshes: HashSet::new(),
            blockout_colliders: BTreeMap::new(),
            blockout_exclusions: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TerrainGenStats {
    pub node: usize,
    pub vertices: usize,
    pub triangles: usize,
    pub min_height: f32,
    pub max_height: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct ScatterStats {
    pub spawned: usize,
    pub prototype_mesh: usize,
    pub min_distance: f32,
    pub max_slope_deg: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct BlockoutStats {
    pub meshes: usize,
    pub colliders: usize,
    pub base_y: f32,
    pub center_xz: [f32; 2],
}

impl Editor {
    fn push_world_mesh(&mut self, mesh: Mesh) -> usize {
        self.graph.meshes.push(mesh);
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        self.graph.meshes.len() - 1
    }

    pub fn active_terrain_node(&self) -> Option<usize> {
        self.graph
            .nodes
            .iter()
            .position(|n| n.visible && self.world.heightfields.contains_key(&n.mesh))
            .or_else(|| {
                self.graph
                    .nodes
                    .iter()
                    .position(|n| self.world.heightfields.contains_key(&n.mesh))
            })
    }

    pub fn active_heightfield(&self) -> Option<&Heightfield> {
        let ti = self.active_terrain_node()?;
        let mi = self.graph.nodes[ti].mesh;
        self.world.heightfields.get(&mi)
    }

    pub fn active_terrain_maps(&self) -> Option<&TerrainPbrMaps> {
        let ti = self.active_terrain_node()?;
        let mi = self.graph.nodes[ti].mesh;
        self.world.maps_by_mesh.get(&mi)
    }

    fn active_exclusions(&self) -> Vec<[f32; 4]> {
        self.graph
            .nodes
            .iter()
            .filter(|n| n.visible)
            .filter_map(|n| self.world.blockout_exclusions.get(&n.mesh).copied())
            .collect()
    }

    fn apply_terrain_mesh(
        &mut self,
        hf: Heightfield,
        tex_res: u32,
        tile_scale: f32,
    ) -> Result<TerrainGenStats, String> {
        let maps = bake_terrain_pbr(
            &hf,
            &TerrainTexConfig {
                width: tex_res.clamp(32, 2048),
                height: tex_res.clamp(32, 2048),
                tile_scale,
                ..Default::default()
            },
        );
        let before = self.graph.edit_state();
        let tex_off = self.graph.textures.len() as u32;
        self.graph.textures.extend(maps.as_textures());

        let mut mat = Material::principled("TerrainMat", solis_core::glam::Vec3::ONE, 0.0, 0.88);
        maps.apply_to_material(&mut mat, tex_off);
        mat.name = self.unique_material_name("TerrainMat");
        let mat_id = self.graph.materials.len() as u32;
        self.graph.materials.push(mat);

        let mesh = hf.to_mesh("Terrain", 1, mat_id);
        let verts = mesh.positions.len();
        let tris = mesh.indices.len() / 3;
        let (min_height, max_height) = hf.min_max_height();
        let mesh_idx = self.push_world_mesh(mesh);

        self.world.heightfields.insert(mesh_idx, hf);
        self.world.maps_by_mesh.insert(mesh_idx, maps);

        let node_idx = if let Some(existing) = self.active_terrain_node() {
            self.graph.nodes[existing].mesh = mesh_idx;
            self.graph.nodes[existing].material = mat_id;
            self.graph.nodes[existing].transform = Transform::default();
            self.graph.nodes[existing].visible = true;
            existing
        } else {
            let name = self.unique_name("Terrain");
            let idx = self.graph.nodes.len();
            self.graph.nodes.push(Node {
                name,
                mesh: mesh_idx,
                material: mat_id,
                transform: Transform::default(),
                visible: true,
                physics: Default::default(),
            });
            idx
        };

        self.textures_dirty = true;
        self.commit_step(before);
        Ok(TerrainGenStats {
            node: node_idx,
            vertices: verts,
            triangles: tris,
            min_height,
            max_height,
        })
    }

    /// Generates a new procedural terrain and updates/creates the `Terrain` node. One undo step.
    pub fn generate_terrain(
        &mut self,
        cfg: &TerrainConfig,
        tex_res: u32,
    ) -> Result<TerrainGenStats, String> {
        let hf = Heightfield::generate(cfg);
        self.world.biome = cfg.preset;
        self.world.seed = cfg.seed;
        self.world.terrain_res = cfg.width as u32;
        self.world.terrain_size = cfg.size_xz[0];
        self.world.height_scale = cfg.height_scale;
        self.world.tex_res = tex_res;
        self.apply_terrain_mesh(hf, tex_res, 16.0)
    }

    /// Runs hydraulic + thermal erosion on the active terrain and re-bakes splatmap/PBR textures.
    /// One undo step.
    pub fn erode_terrain(
        &mut self,
        cfg: &ErosionConfig,
        tex_res: u32,
    ) -> Result<ErosionStats, String> {
        let mut hf = self
            .active_heightfield()
            .cloned()
            .ok_or_else(|| "no terrain in scene (run generate_terrain first)".to_owned())?;
        let stats = erode_heightfield(&mut hf, cfg);
        self.apply_terrain_mesh(hf, tex_res, 16.0)?;
        Ok(stats)
    }

    /// Scatters either a starter [`PropKind`] or an existing scene `custom_node` over the active
    /// terrain using Bridson Poisson-disk sampling. One undo step.
    pub fn scatter_world_props(
        &mut self,
        kind: Option<PropKind>,
        custom_node: Option<usize>,
        mut cfg: ScatterConfig,
    ) -> Result<ScatterStats, String> {
        let hf = self
            .active_heightfield()
            .cloned()
            .ok_or_else(|| "no terrain in scene (run generate_terrain first)".to_owned())?;
        let splat = self.active_terrain_maps().map(|m| m.splatmap.clone());

        cfg.exclude_rects.extend(self.active_exclusions());
        // Avoid overlapping already scattered props in the scene.
        for n in self.graph.nodes.iter().filter(|n| n.visible) {
            if self.world.prop_proto_meshes.contains(&n.mesh) {
                cfg.existing_xz
                    .push([n.transform.position.x, n.transform.position.z]);
            }
        }

        let before = self.graph.edit_state();
        let (proto_mesh_idx, mat_id, base_name, radius, min_y) = if let Some(cn) = custom_node {
            let n = self
                .graph
                .nodes
                .get(cn)
                .ok_or_else(|| format!("no node {cn}"))?
                .clone();
            let mesh = self
                .graph
                .meshes
                .get(n.mesh)
                .ok_or_else(|| "custom prop mesh missing".to_owned())?;
            let (mut lo, mut hi) = (
                solis_core::glam::Vec3::splat(f32::MAX),
                solis_core::glam::Vec3::splat(f32::MIN),
            );
            for &p in &mesh.positions {
                lo = lo.min(p);
                hi = hi.max(p);
            }
            let r = 0.5 * (hi.x - lo.x).max(hi.z - lo.z).max(0.2);
            (n.mesh, n.material, n.name, r, lo.y)
        } else {
            let pk = kind.unwrap_or(self.world.scatter_kind);
            let mut asset = build_starter_prop(pk, cfg.seed);
            let tex_off = self.graph.textures.len() as u32;
            self.graph.textures.append(&mut asset.textures);
            if asset.material.base_tex.is_some() {
                asset.material.base_tex = Some(tex_off);
            }
            asset.material.name = self.unique_material_name(&asset.material.name);
            let mat_id = self.graph.materials.len() as u32;
            self.graph.materials.push(asset.material);
            asset.mesh.material = mat_id;
            let name = asset.mesh.name.clone();
            let mi = self.push_world_mesh(asset.mesh);
            (mi, mat_id, name, asset.footprint_radius, 0.0)
        };

        cfg.footprint_radius = cfg.footprint_radius.max(radius);
        cfg.mesh_min_y = min_y;
        let instances = scatter_on_terrain(&hf, splat.as_ref(), &cfg);
        self.world.prop_proto_meshes.insert(proto_mesh_idx);

        for (k, inst) in instances.iter().enumerate() {
            let name = self.unique_name(&format!("{base_name}_{k}"));
            self.graph.nodes.push(Node {
                name,
                mesh: proto_mesh_idx,
                material: mat_id,
                transform: inst.transform,
                visible: true,
                physics: Default::default(),
            });
        }

        self.textures_dirty = true;
        self.commit_step(before);
        Ok(ScatterStats {
            spawned: instances.len(),
            prototype_mesh: proto_mesh_idx,
            min_distance: cfg.min_distance,
            max_slope_deg: cfg.max_slope_deg,
        })
    }

    /// Generates a modular level blockout on the terrain (optionally flattening a plateau pad)
    /// along with `-colonly` colliders. One undo step.
    pub fn generate_world_blockout(
        &mut self,
        mut cfg: BlockoutConfig,
        flatten_pad: bool,
        auto_place: bool,
    ) -> Result<BlockoutStats, String> {
        let mut terrain_hf = self.active_heightfield().cloned();
        if let Some(ref mut hf) = terrain_hf {
            let pad_r = 0.5 * cfg.grid_size[0].max(cfg.grid_size[1]) as f32 * cfg.tile_size + 1.5;
            if auto_place {
                cfg.center_xz = hf.find_best_plateau(pad_r);
            }
            if flatten_pad {
                cfg.base_y = hf.flatten_pad(cfg.center_xz, pad_r, 4.5);
            } else {
                cfg.base_y = hf.sample_surface(cfg.center_xz[0], cfg.center_xz[1]).0;
            }
        }

        let before = self.graph.edit_state();

        // If terrain pad was flattened, commit the updated terrain mesh inside the same undo step.
        if let Some(hf) = terrain_hf.filter(|_| flatten_pad) {
            let maps = bake_terrain_pbr(
                &hf,
                &TerrainTexConfig {
                    width: self.world.tex_res.clamp(32, 2048),
                    height: self.world.tex_res.clamp(32, 2048),
                    tile_scale: 16.0,
                    ..Default::default()
                },
            );
            let tex_off = self.graph.textures.len() as u32;
            self.graph.textures.extend(maps.as_textures());
            let mut tmat =
                Material::principled("TerrainMat", solis_core::glam::Vec3::ONE, 0.0, 0.88);
            maps.apply_to_material(&mut tmat, tex_off);
            tmat.name = self.unique_material_name("TerrainMat");
            let tmat_id = self.graph.materials.len() as u32;
            self.graph.materials.push(tmat);
            let tmesh = hf.to_mesh("Terrain", 1, tmat_id);
            let tmesh_idx = self.push_world_mesh(tmesh);
            self.world.heightfields.insert(tmesh_idx, hf);
            self.world.maps_by_mesh.insert(tmesh_idx, maps);
            if let Some(ti) = self.active_terrain_node() {
                self.graph.nodes[ti].mesh = tmesh_idx;
                self.graph.nodes[ti].material = tmat_id;
            }
        }

        let out = generate_level_blockout(&cfg, 0);
        let btex_slot = self.graph.textures.len() as u32;
        self.graph.textures.push(out.texture);
        let mut bmat = out.material;
        bmat.name = self.unique_material_name("BlockoutStoneMat");
        bmat.base_tex = Some(btex_slot);
        let bmat_id = self.graph.materials.len() as u32;
        self.graph.materials.push(bmat);

        let col_count = out.colliders.len();
        let mesh_count = out.meshes.len();
        let mut floor_mesh_idx = None;
        for mut m in out.meshes {
            m.material = bmat_id;
            let name = self.unique_name(&m.name);
            m.name.clone_from(&name);
            let mi = self.push_world_mesh(m);
            if floor_mesh_idx.is_none() {
                floor_mesh_idx = Some(mi);
            }
            self.graph.nodes.push(Node {
                name,
                mesh: mi,
                material: bmat_id,
                transform: Transform::default(),
                visible: true,
                physics: Default::default(),
            });
        }
        if let Some(fmi) = floor_mesh_idx {
            self.world.blockout_colliders.insert(fmi, out.colliders);
            self.world
                .blockout_exclusions
                .insert(fmi, out.exclusion_rect);
        }

        self.textures_dirty = true;
        self.commit_step(before);
        Ok(BlockoutStats {
            meshes: mesh_count,
            colliders: col_count,
            base_y: cfg.base_y,
            center_xz: cfg.center_xz,
        })
    }

    /// Exports visible world geometry, instanced props (`EXT_mesh_gpu_instancing`) and
    /// active `-colonly` colliders into a self-contained `.glb`.
    pub fn export_world_glb_file(
        &self,
        path: &Path,
        use_gpu_instancing: bool,
        include_colliders: bool,
        save_maps_dir: Option<&Path>,
        aspect: f32,
    ) -> Result<(usize, usize, usize), String> {
        let mut static_meshes = Vec::new();
        let mut prop_buckets: BTreeMap<usize, (String, u32, Vec<Transform>)> = BTreeMap::new();
        let mut colliders: Vec<CollisionProxy> = Vec::new();

        for n in self.graph.nodes.iter().filter(|n| n.visible) {
            let Some(mesh) = self.graph.meshes.get(n.mesh) else {
                continue;
            };
            let Some(mat) = self.graph.materials.get(n.material as usize) else {
                continue;
            };
            if self.world.prop_proto_meshes.contains(&n.mesh) {
                let entry = prop_buckets
                    .entry(n.mesh)
                    .or_insert_with(|| (mesh.name.clone(), n.material, Vec::new()));
                entry.2.push(n.transform);
            } else {
                static_meshes.push(WorldStaticMesh {
                    name: n.name.clone(),
                    mesh,
                    material: mat,
                    transform: n.transform,
                });
                if include_colliders {
                    if let Some(cols) = self.world.blockout_colliders.get(&n.mesh) {
                        colliders.extend(cols.iter().cloned());
                    }
                }
            }
        }

        let mut prop_groups = Vec::with_capacity(prop_buckets.len());
        let mut total_instances = 0usize;
        for (mi, (name, mat_id, instances)) in prop_buckets {
            if let (Some(mesh), Some(mat)) = (
                self.graph.meshes.get(mi),
                self.graph.materials.get(mat_id as usize),
            ) {
                total_instances += instances.len();
                prop_groups.push(WorldPropGroup {
                    name,
                    mesh,
                    material: mat,
                    instances,
                });
            }
        }

        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        let bytes = export_world_glb(&WorldGlbInput {
            static_meshes,
            prop_groups,
            colliders: &colliders,
            textures: &self.graph.textures,
            camera: Some((&self.graph.camera, aspect)),
            use_gpu_instancing,
        })?;
        std::fs::write(path, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;

        if let (Some(dir), Some(maps)) = (save_maps_dir, self.active_terrain_maps()) {
            maps.save_pngs(dir).map_err(|e| format!("{e:#}"))?;
        }
        Ok((bytes.len(), total_instances, colliders.len()))
    }
}

pub fn parse_splat_channel(s: &str) -> Option<SplatChannel> {
    SplatChannel::parse(s)
}
