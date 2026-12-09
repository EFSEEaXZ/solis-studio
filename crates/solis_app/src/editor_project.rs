//! Editor side of project files and imports: build an editor from a loaded project (fresh
//! history) and merge an imported glTF scene into the graph as one undo step.

use solis_core::glam::Vec3;
use solis_core::graph::{SceneGraph, Transform};
use solis_core::scene::Scene;
use solis_model::Csg;

use super::Editor;

impl Editor {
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
