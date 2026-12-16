//! Editor side of project files and imports: build an editor from a loaded project (fresh
//! history) and merge an imported glTF scene into the graph as one undo step.

use solis_core::glam::Vec3;
use solis_core::graph::{SceneGraph, Transform};
use solis_core::scene::Scene;
use solis_model::Csg;

use super::Editor;
use crate::project::{PhysicsWorldV6, ProjectExtras};

impl Editor {
    /// Collects all v6 subsystem metadata for `.solis` project saving.
    pub fn export_project_extras(&self) -> ProjectExtras {
        let pw = PhysicsWorldV6::from_sim(
            self.phys.gravity,
            self.phys.substeps,
            self.phys.cloth_substeps,
            self.phys.wind,
        );
        let live_slots: std::collections::HashSet<usize> =
            self.graph.nodes.iter().map(|n| n.mesh).collect();
        let poly_meshes = self
            .poly
            .meshes
            .iter()
            .filter(|(slot, _)| live_slots.contains(slot))
            .map(|(&s, pm)| (s, pm.clone()))
            .collect();
        let poly_modifiers = self
            .poly
            .modifiers
            .iter()
            .filter(|(slot, ms)| live_slots.contains(slot) && !ms.is_empty())
            .map(|(&s, ms)| (s, ms.clone()))
            .collect();
        let paint_canvases = self
            .tex_paint
            .canvases
            .iter()
            .filter(|(slot, _)| live_slots.contains(slot))
            .map(|(&s, c)| (s, c.clone()))
            .collect();
        let render2 = (!self.render2.is_default()).then(|| self.render2.clone());
        ProjectExtras {
            physics_world: (!pw.is_default()).then_some(pw),
            hair: self.hair.export_grooms(),
            rigs: self.rig.assets.clone(),
            smart_stacks: self.smart_tex.stacks.clone(),
            gamedev_high_source: self.gamedev.high_source.clone(),
            gamedev_colliders: self.gamedev.colliders.clone(),
            world_heightfields: self.world.heightfields.clone(),
            world_prop_protos: self.world.prop_proto_meshes.clone(),
            world_blockout_colliders: self.world.blockout_colliders.clone(),
            world_blockout_exclusions: self.world.blockout_exclusions.clone(),
            poly_meshes,
            poly_modifiers,
            paint_canvases,
            render2,
        }
    }

    /// Restores v6 subsystem metadata after loading a `.solis` project.
    pub fn import_project_extras(&mut self, ex: ProjectExtras) {
        if let Some(pw) = ex.physics_world {
            self.phys.gravity = Vec3::from(pw.gravity);
            self.phys.substeps = pw.substeps.clamp(1, 16);
            self.phys.cloth_substeps = pw.cloth_substeps.clamp(1, 64);
            self.phys.wind = solis_phys::xpbd::Wind {
                direction: Vec3::from(pw.wind_dir),
                strength: pw.wind_strength.max(0.0),
                turbulence: pw.wind_turbulence.clamp(0.0, 2.0),
            };
        }
        self.hair.import_grooms(ex.hair);
        self.rig.assets = ex.rigs;
        self.smart_tex.stacks = ex.smart_stacks;
        self.gamedev.high_source = ex.gamedev_high_source;
        self.gamedev.colliders = ex.gamedev_colliders;
        self.world.heightfields = ex.world_heightfields;
        self.world.prop_proto_meshes = ex.world_prop_protos;
        self.world.blockout_colliders = ex.world_blockout_colliders;
        self.world.blockout_exclusions = ex.world_blockout_exclusions;
        self.poly.meshes = ex.poly_meshes;
        self.poly.modifiers = ex.poly_modifiers;
        self.tex_paint.canvases = ex.paint_canvases;
        if let Some(r2) = ex.render2 {
            self.render2 = r2;
        }
    }
    /// CSG of every mesh (aligned with `graph.meshes`, `None` for imported meshes).
    pub fn mesh_csg(&self) -> Vec<Option<Csg>> {
        let mut out = self.mesh_csg.clone();
        out.resize(self.graph.meshes.len(), None);
        out
    }

    /// Editor over a loaded graph: no selection, empty history.
    pub fn from_graph(graph: SceneGraph, mut mesh_csg: Vec<Option<Csg>>) -> Self {
        let mut ed = Self::new(Scene {
            meshes: Vec::new(),
            materials: Vec::new(),
            camera: graph.camera,
            environment: graph.environment,
            textures: Vec::new(),
        });
        mesh_csg.resize(graph.meshes.len(), None);
        ed.mesh_csg = mesh_csg;
        ed.graph = graph;
        ed
    }

    /// Appends every mesh of `scene` as a new node (materials and textures appended with
    /// their indices shifted), selects the first one; one undo step. Returns the new nodes.
    pub fn import_scene(&mut self, scene: Scene) -> std::ops::Range<usize> {
        let before = self.graph.edit_state();
        let tex_off = self.graph.textures.len() as u32;
        let mat_off = self.graph.materials.len() as u32;
        for mut m in scene.materials {
            for t in [
                &mut m.base_tex,
                &mut m.mr_tex,
                &mut m.normal_tex,
                &mut m.ao_tex,
            ] {
                *t = t.map(|i| i + tex_off);
            }
            self.graph.materials.push(m);
        }
        self.graph.textures.extend(scene.textures);
        let local = SceneGraph::from_scene(Scene {
            meshes: scene.meshes,
            materials: Vec::new(),
            camera: scene.camera,
            environment: scene.environment,
            textures: Vec::new(),
        });
        if self.graph.materials.len() as u32 == mat_off {
            let m = solis_core::scene::Material::principled("Imported", Vec3::splat(0.8), 0.0, 0.5);
            self.graph.materials.push(m);
        }
        let last_mat = self.graph.materials.len() as u32 - 1;
        let first = self.graph.nodes.len();
        for node in &local.nodes {
            let Some(mut mesh) = local.meshes.get(node.mesh).cloned() else {
                continue;
            };
            mesh.material = (node.material + mat_off).min(last_mat);
            let name = if self.graph.nodes.iter().any(|n| n.name == node.name) {
                self.unique_name(&node.name)
            } else {
                node.name.clone()
            };
            let t: Transform = node.transform;
            let index = self.graph.add_mesh(mesh, t);
            if let Some(n) = self.graph.nodes.get_mut(index) {
                n.name = name;
            }
        }
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        let end = self.graph.nodes.len();
        if end > first {
            self.selected = Some(first);
        }
        self.commit_step(before);
        first..end
    }
}
