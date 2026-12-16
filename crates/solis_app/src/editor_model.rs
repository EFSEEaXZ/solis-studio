//! Modelling operations of the editor: add a parametric primitive, apply a boolean between
//! two modelled objects, export the scene as .glb. Each operation is one undo step; the CSG
//! of every mesh made here is kept (meshes are append-only, so undo stays consistent).

use solis_core::glam::{Quat, Vec3};
use solis_core::graph::Transform;
use solis_core::scene::Material;
use solis_model::{mesh_csg, Blend, Csg, Primitive, Xform};

use super::Editor;

/// Grid cells across the largest extent of a modelled object.
const CELLS_ACROSS: f32 = 160.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoolOp {
    Union,
    Subtract,
    Intersect,
}

impl BoolOp {
    pub const ALL: [BoolOp; 3] = [Self::Union, Self::Subtract, Self::Intersect];

    pub fn label(self) -> &'static str {
        match self {
            Self::Union => "Union",
            Self::Subtract => "Subtract",
            Self::Intersect => "Intersect",
        }
    }
}

/// Primitive kinds offered by the UI, with a default shape of overall size `s`.
pub const KINDS: [&str; 7] = [
    "Box",
    "RoundedBox",
    "Cylinder",
    "Sphere",
    "Capsule",
    "Torus",
    "Cone",
];

pub fn default_shape(kind: &str, s: f32) -> Option<Primitive> {
    let h = s * 0.5;
    Some(match kind.to_ascii_lowercase().as_str() {
        "box" | "cube" => Primitive::Box { size: [s; 3] },
        "roundedbox" | "rounded_box" => Primitive::RoundedBox {
            size: [s; 3],
            radius: s * 0.1,
        },
        "cylinder" => Primitive::Cylinder {
            radius: h,
            height: s,
            bevel: s * 0.05,
        },
        "sphere" => Primitive::Sphere { radius: h },
        "capsule" => Primitive::Capsule {
            radius: s * 0.25,
            height: h,
        },
        "torus" => Primitive::Torus {
            major: s * 0.35,
            minor: s * 0.12,
        },
        "cone" => Primitive::Cone {
            radius: h,
            height: s,
            top_radius: 0.0,
        },
        _ => return None,
    })
}

/// Non-destructive unary CSG modifiers exposed in Studio and live MCP.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CsgMod {
    Mirror { axis: usize },
    Array { count: u32, offset: [f32; 3] },
    Radial { count: u32, axis: usize },
    Round { radius: f32 },
    Shell { thickness: f32 },
    Pop,
}

pub fn cell_for_density(csg: &Csg, cells_across: f32) -> f32 {
    let b = csg.bounds();
    let cells = cells_across.clamp(24.0, 512.0);
    ((b.max - b.min).max_element() / cells).max(2.5e-4)
}

pub fn cell_for(csg: &Csg) -> f32 {
    cell_for_density(csg, CELLS_ACROSS)
}

fn uniform(t: &Transform) -> Result<f32, String> {
    let s = t.clamped_scale();
    if (s.x - s.y).abs() > 1e-4 * s.x || (s.x - s.z).abs() > 1e-4 * s.x {
        return Err("booleans need a uniform scale on both objects".to_owned());
    }
    Ok(s.x)
}

/// Tool transform expressed in the target's local space.
fn relative(target: &Transform, tool: &Transform) -> Result<Xform, String> {
    let (sa, sb) = (uniform(target)?, uniform(tool)?);
    let qa_inv: Quat = target.rotation().inverse();
    let mut r = Transform::default();
    r.set_rotation(qa_inv * tool.rotation());
    let t: Vec3 = qa_inv * (tool.position - target.position) / sa;
    Ok(Xform {
        translation: t.to_array(),
        rotation_deg: r.rotation_deg.to_array(),
        scale: sb / sa,
    })
}

/// `base.001`, `base.002`, ... : the first name not in `taken` (Blender style).
fn unique<'a>(base: &str, taken: impl Iterator<Item = &'a str> + Clone) -> String {
    (1..)
        .map(|i| format!("{base}.{i:03}"))
        .find(|n| taken.clone().all(|x| x != n))
        .unwrap_or_else(|| base.to_owned())
}

impl Editor {
    pub fn node_csg(&self, node: usize) -> Option<&Csg> {
        let mesh = self.graph.nodes.get(node)?.mesh;
        self.mesh_csg.get(mesh)?.as_ref()
    }

    pub(crate) fn unique_name(&self, base: &str) -> String {
        unique(base, self.graph.nodes.iter().map(|x| x.name.as_str()))
    }

    pub(crate) fn unique_material_name(&self, base: &str) -> String {
        unique(base, self.graph.materials.iter().map(|m| m.name.as_str()))
    }

    fn push_mesh(&mut self, mesh: solis_core::scene::Mesh, csg: Csg) -> usize {
        self.graph.meshes.push(mesh);
        self.mesh_csg.resize(self.graph.meshes.len() - 1, None);
        self.mesh_csg.push(Some(csg));
        self.graph.meshes.len() - 1
    }

    /// Adds a primitive with its own material at `at`; returns the new node.
    pub fn add_primitive(
        &mut self,
        kind: &str,
        shape: Primitive,
        at: Vec3,
    ) -> Result<usize, String> {
        self.add_csg(kind, Csg::prim(shape, Xform::default()), at)
    }

    /// Adds any CSG tree (local space, centred near the origin) as a new object at `at`.
    pub fn add_csg(&mut self, kind: &str, csg: Csg, at: Vec3) -> Result<usize, String> {
        let name = self.unique_name(kind);
        let before = self.graph.edit_state();
        let material = self.graph.materials.len() as u32;
        let mesh = mesh_csg(&name, &csg, cell_for(&csg), material)?;
        let mesh = self.push_mesh(mesh, csg);
        let mat_name = unique(
            "Material",
            self.graph.materials.iter().map(|m| m.name.as_str()),
        );
        self.graph
            .materials
            .push(Material::principled(&mat_name, Vec3::splat(0.8), 0.0, 0.4));
        self.graph.nodes.push(solis_core::graph::Node {
            name,
            mesh,
            material,
            transform: Transform::at(at),
            visible: true,
            physics: Default::default(),
        });
        let node = self.graph.nodes.len() - 1;
        self.selected = Some(node);
        self.commit_step(before);
        Ok(node)
    }

    /// Replaces `target` by `target op tool` (in the target's local space) and hides `tool`.
    pub fn boolean(
        &mut self,
        target: usize,
        tool: usize,
        op: BoolOp,
        blend: Blend,
    ) -> Result<(), String> {
        if target == tool {
            return Err("pick two different objects".to_owned());
        }
        let (a, b) = match (self.node_csg(target), self.node_csg(tool)) {
            (Some(a), Some(b)) => (a.clone(), b.clone()),
            _ => {
                return Err(
                    "booleans work on objects made in Studio (primitives or booleans)".to_owned(),
                )
            }
        };
        let (ta, tb) = (
            self.graph.nodes[target].transform,
            self.graph.nodes[tool].transform,
        );
        let b = b.transformed(relative(&ta, &tb)?);
        let csg = match op {
            BoolOp::Union => a.union(b, blend),
            BoolOp::Subtract => a.subtract(b, blend),
            BoolOp::Intersect => a.intersect(b, blend),
        };
        let name = self.graph.nodes[target].name.clone();
        let material = self.graph.nodes[target].material;
        let mesh = mesh_csg(&name, &csg, cell_for(&csg), material)?;
        let before = self.graph.edit_state();
        let mesh = self.push_mesh(mesh, csg);
        self.graph.nodes[target].mesh = mesh;
        self.graph.nodes[tool].visible = false;
        self.selected = Some(target);
        self.commit_step(before);
        Ok(())
    }

    /// Wraps `node`'s CSG in a modifier (`Mirror`, `Array`, `Radial`, `Round`, `Shell`) or
    /// pops the outermost unary modifier (`Pop`), re-meshing cleanly in one undo step.
    pub fn apply_csg_modifier(&mut self, node: usize, modifier: CsgMod) -> Result<(), String> {
        let base = self
            .node_csg(node)
            .ok_or_else(|| "modifiers work on CSG objects made in Studio".to_owned())?
            .clone();
        let next = match modifier {
            CsgMod::Mirror { axis } => base.mirrored(axis.min(2)),
            CsgMod::Array { count, offset } => base.array(count.clamp(2, 32), offset),
            CsgMod::Radial { count, axis } => base.radial(count.clamp(2, 32), axis.min(2)),
            CsgMod::Round { radius } => base.rounded(radius.clamp(0.0, 1.0)),
            CsgMod::Shell { thickness } => base.shell(thickness.clamp(1e-4, 1.0)),
            CsgMod::Pop => base.pop_modifier().ok_or_else(|| {
                "no unary modifier to pop at the root of this CSG tree".to_owned()
            })?,
        };
        self.replace_node_csg(node, next, CELLS_ACROSS)
    }

    /// Re-meshes a CSG-backed node with a new CSG tree or surface-nets resolution (`cells_across`).
    pub fn replace_node_csg(
        &mut self,
        node: usize,
        csg: Csg,
        cells_across: f32,
    ) -> Result<(), String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?;
        let name = n.name.clone();
        let material = n.material;
        let mesh = mesh_csg(&name, &csg, cell_for_density(&csg, cells_across), material)?;
        let before = self.graph.edit_state();
        let slot = self.push_mesh(mesh, csg);
        self.graph.nodes[node].mesh = slot;
        self.selected = Some(node);
        self.commit_step(before);
        Ok(())
    }

    /// Adds a revolved 2D profile (`Csg::Lathe`) at `at`; one undo step.
    pub fn add_lathe(
        &mut self,
        name: &str,
        profile: Vec<[f32; 2]>,
        bevel: f32,
        at: Vec3,
    ) -> Result<usize, String> {
        if profile.len() < 3 {
            return Err("lathe profile needs at least 3 points".to_owned());
        }
        self.add_csg(name, Csg::lathe(profile, bevel), at)
    }

    /// Adds an extruded 2D polygon (`Csg::Extrude`) at `at`; one undo step.
    pub fn add_extrude(
        &mut self,
        name: &str,
        profile: Vec<[f32; 2]>,
        height: f32,
        bevel: f32,
        at: Vec3,
    ) -> Result<usize, String> {
        if profile.len() < 3 {
            return Err("extrude profile needs at least 3 points".to_owned());
        }
        self.add_csg(name, Csg::extrude(profile, height, bevel), at)
    }

    /// Writes the visible scene as .glb (with tangents and embedded PNG textures); returns bytes.
    pub fn export_glb(&self, path: &std::path::Path, aspect: f32) -> Result<usize, String> {
        let bytes = solis_gamedev::export_scene_glb(&self.graph, aspect)?;
        std::fs::write(path, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(bytes.len())
    }
}

/// Sharp / Round / Chamfer by name.
pub fn blend_from(kind: &str, radius: f32) -> Blend {
    match kind.to_ascii_lowercase().as_str() {
        "round" | "fillet" => Blend::Round { radius },
        "chamfer" => Blend::Chamfer { radius },
        _ => Blend::Sharp,
    }
}
