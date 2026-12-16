//! Solis Studio project files (`.solis`): versioned JSON with a `"format": "solis"`,
//! `"version": 5` header (versions 1 to 4 still load: no physics, no cloth / soft body, no
//! fluid settings, no sculpt volumes).
//!
//! Geometry is always embedded (base64 little-endian arrays, textures as base64 PNG), so a
//! project reopens exactly even when the source .glb moved or was edited, and imported
//! meshes need no re-parsing. Meshes modelled in Studio additionally keep their CSG tree
//! (`csg`), so booleans keep working after a reload, and sculpted meshes their sparse
//! volume (`sculpt`, quantised i16 bricks), so sculpting continues after a reload. The scene graph is flat (no parents),
//! like [`SceneGraph`]. File paths (the HDRI) are stored relative to the .solis file when
//! they live below its folder, absolute otherwise.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use solis_core::glam::Vec3;
use solis_core::graph::{Node, SceneGraph, Transform};
use solis_core::scene::{Mesh, Texture};
use solis_model::Csg;
use solis_sculpt::Volume;

use crate::orbit::Orbit;

#[path = "project_codec.rs"]
mod codec;
#[path = "project_fluid.rs"]
mod fluid;
#[path = "project_physics.rs"]
mod physics;
#[path = "project_schema.rs"]
mod schema;
#[path = "project_v6.rs"]
pub mod v6;

use schema::{CameraV1, FileV1, GeometryV1, Header, MaterialV1, MeshV1, NodeV1, TextureV1};
pub use v6::{PhysicsWorldV6, ProjectExtras};

pub const FORMAT: &str = "solis";
pub const VERSION: u32 = 6;
pub const EXTENSION: &str = "solis";

/// HDRI environment and background colour.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Environment {
    /// Absolute in memory; relative to the .solis file on disk when possible.
    pub hdri: Option<PathBuf>,
    pub strength: f32,
    pub rotation_deg: f32,
    /// Constant background radiance used when there is no HDRI.
    pub color: [f32; 3],
}

/// Display / denoiser settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Render {
    pub exposure: f32,
    /// `standard` | `aces` | `agx`.
    pub tonemap: String,
    pub denoise: bool,
    pub denoise_iterations: u32,
}

/// Everything a `.solis` file restores.
#[derive(Debug, Clone, PartialEq)]
pub struct Project {
    /// `graph.camera` is derived from `orbit` on load.
    pub graph: SceneGraph,
    /// CSG of each mesh made in Studio (aligned with `graph.meshes`).
    pub mesh_csg: Vec<Option<Csg>>,
    /// Sculpt volume of each sculpted mesh (aligned with `graph.meshes`).
    pub mesh_sculpt: Vec<Option<Volume>>,
    pub orbit: Orbit,
    pub env: Environment,
    pub render: Render,
    pub extras: ProjectExtras,
}

/// What a file dropped on the window does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropKind {
    /// `.glb` / `.gltf`: imported as new objects.
    Model,
    /// `.hdr` / `.exr`: becomes the HDRI environment.
    Environment,
    /// `.solis`: opened as the project.
    Project,
    Unsupported,
}

pub fn classify(path: &Path) -> DropKind {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "glb" | "gltf" => DropKind::Model,
        "hdr" | "exr" => DropKind::Environment,
        EXTENSION => DropKind::Project,
        _ => DropKind::Unsupported,
    }
}

/// `path` relative to `base` when it lies below it (with `/` separators), else unchanged.
pub fn relative_to(path: &Path, base: &Path) -> PathBuf {
    match path.strip_prefix(base) {
        Ok(rel) if !rel.as_os_str().is_empty() => rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/")
            .into(),
        _ => path.to_path_buf(),
    }
}

fn base_dir(file: &Path) -> PathBuf {
    let dir = file.parent().unwrap_or(Path::new(""));
    std::path::absolute(dir).unwrap_or_else(|_| dir.to_path_buf())
}

fn encode_mesh(m: &Mesh, csg: Option<&Csg>, sculpt: Option<&Volume>) -> MeshV1 {
    MeshV1 {
        name: m.name.clone(),
        material: m.material,
        csg: csg.cloned(),
        sculpt: sculpt.map(|v| codec::encode(&v.to_bytes())),
        geometry: GeometryV1 {
            vertex_count: m.positions.len(),
            positions: codec::vec3s(&m.positions),
            normals: m.normals.as_deref().map(codec::vec3s),
            uvs: m.uvs.as_deref().map(codec::vec2s),
            tangents: m.tangents.as_deref().map(codec::vec4s),
            indices: codec::u32s(&m.indices),
        },
    }
}

fn decode_mesh(m: MeshV1) -> Result<(Mesh, Option<Csg>, Option<Volume>)> {
    let g = &m.geometry;
    let positions = codec::read_vec3s(&g.positions)?;
    let n = positions.len();
    if n != g.vertex_count {
        bail!(
            "mesh '{}': {n} positions, expected {}",
            m.name,
            g.vertex_count
        );
    }
    let check = |what: &str, len: usize| -> Result<()> {
        if len != n {
            bail!("mesh '{}': {len} {what} for {n} vertices", m.name);
        }
        Ok(())
    };
    let normals = g.normals.as_deref().map(codec::read_vec3s).transpose()?;
    let uvs = g.uvs.as_deref().map(codec::read_vec2s).transpose()?;
    let tangents = g.tangents.as_deref().map(codec::read_vec4s).transpose()?;
    check("normals", normals.as_ref().map_or(n, Vec::len))?;
    check("uvs", uvs.as_ref().map_or(n, Vec::len))?;
    check("tangents", tangents.as_ref().map_or(n, Vec::len))?;
    let indices = codec::read_u32s(&g.indices)?;
    if !indices.len().is_multiple_of(3) || indices.iter().any(|&i| i as usize >= n) {
        bail!("mesh '{}': invalid triangle indices", m.name);
    }
    let sculpt = m
        .sculpt
        .as_deref()
        .map(|s| {
            Volume::from_bytes(&codec::decode(s)?)
                .map_err(|e| anyhow::anyhow!("mesh '{}': sculpt volume: {e}", m.name))
        })
        .transpose()?;
    let mesh = Mesh {
        name: m.name,
        positions,
        normals,
        uvs,
        tangents,
        indices,
        material: m.material,
    };
    Ok((mesh, m.csg, sculpt))
}

fn encode_texture(t: &Texture) -> Result<TextureV1> {
    Ok(TextureV1 {
        name: t.name.clone(),
        srgb: t.srgb,
        png: codec::png(t.width, t.height, &t.rgba8)
            .with_context(|| format!("texture '{}'", t.name))?,
    })
}

fn decode_texture(t: TextureV1) -> Result<Texture> {
    let (width, height, rgba8) =
        codec::read_png(&t.png).with_context(|| format!("texture '{}'", t.name))?;
    Ok(Texture {
        name: t.name,
        width,
        height,
        srgb: t.srgb,
        rgba8,
    })
}

/// Serialises `p` as `.solis` JSON; `file` is where it will be written (for relative paths).
pub fn to_json(p: &Project, file: &Path) -> Result<String> {
    let base = base_dir(file);
    let mut env = p.env.clone();
    env.hdri = env.hdri.map(|h| relative_to(&h, &base));
    let g = &p.graph;
    let doc = FileV1 {
        format: FORMAT.to_owned(),
        version: VERSION,
        generator: format!("Solis Studio {}", env!("CARGO_PKG_VERSION")),
        camera: CameraV1 {
            target: p.orbit.target.to_array(),
            distance: p.orbit.distance,
            yaw_rad: p.orbit.yaw,
            pitch_rad: p.orbit.pitch,
            fov_deg: p.orbit.vfov_deg,
        },
        environment: env,
        render: p.render.clone(),
        materials: g.materials.iter().map(MaterialV1::from).collect(),
        textures: g
            .textures
            .iter()
            .map(encode_texture)
            .collect::<Result<_>>()?,
        meshes: g
            .meshes
            .iter()
            .enumerate()
            .map(|(i, m)| {
                encode_mesh(
                    m,
                    p.mesh_csg.get(i).and_then(Option::as_ref),
                    p.mesh_sculpt.get(i).and_then(Option::as_ref),
                )
            })
            .collect(),
        nodes: g.nodes.iter().map(NodeV1::from).collect(),
        v6: v6::encode(&p.extras),
    };
    serde_json::to_string_pretty(&doc).context("cannot serialise project")
}

/// Parses `.solis` JSON; relative paths resolve against the folder of `file`.
pub fn from_json(text: &str, file: &Path) -> Result<Project> {
    let header: Header = serde_json::from_str(text).context("not a .solis project (bad JSON)")?;
    if header.format != FORMAT {
        bail!("not a .solis project (format '{}')", header.format);
    }
    if !(1..=VERSION).contains(&header.version) {
        bail!(
            "unsupported .solis version {} (this build reads versions 1 to {VERSION})",
            header.version
        );
    }
    let doc: FileV1 = serde_json::from_str(text).context("malformed .solis project")?;
    let textures = doc
        .textures
        .into_iter()
        .map(decode_texture)
        .collect::<Result<Vec<_>>>()?;
    let materials = doc
        .materials
        .into_iter()
        .map(|m| m.into_material(textures.len()))
        .collect::<Result<Vec<_>>>()?;
    let mut meshes = Vec::with_capacity(doc.meshes.len());
    let mut mesh_csg = Vec::with_capacity(doc.meshes.len());
    let mut mesh_sculpt = Vec::with_capacity(doc.meshes.len());
    for m in doc.meshes {
        let (mesh, csg, sculpt) = decode_mesh(m)?;
        meshes.push(mesh);
        mesh_csg.push(csg);
        mesh_sculpt.push(sculpt);
    }
    let nodes = doc
        .nodes
        .into_iter()
        .map(|n| n.into_node(meshes.len(), materials.len()))
        .collect::<Result<Vec<Node>>>()?;
    let c = &doc.camera;
    let orbit = Orbit {
        target: Vec3::from(c.target),
        yaw: c.yaw_rad,
        pitch: c.pitch_rad,
        distance: c.distance,
        vfov_deg: c.fov_deg,
        ortho: false,
    };
    if !(orbit.target.is_finite() && orbit.distance.is_finite() && orbit.distance > 0.0) {
        bail!("invalid camera");
    }
    let base = base_dir(file);
    let mut env = doc.environment;
    env.hdri = env
        .hdri
        .map(|h| if h.is_relative() { base.join(h) } else { h });
    let extras = v6::decode(doc.v6, meshes.len(), nodes.len())?;
    let graph = SceneGraph {
        meshes,
        nodes,
        materials,
        textures,
        camera: orbit.camera(),
        environment: Vec3::from(env.color),
    };
    Ok(Project {
        graph,
        mesh_csg,
        mesh_sculpt,
        orbit,
        env,
        render: doc.render,
        extras,
    })
}

/// Writes `p` to `path` (via a temporary file, so a failed save keeps the old project).
pub fn save(p: &Project, path: &Path) -> Result<()> {
    let json = to_json(p, path)?;
    let tmp = path.with_extension("solis.tmp");
    std::fs::write(&tmp, json).with_context(|| format!("cannot write {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("cannot write {}", path.display()))
}

pub fn load(path: &Path) -> Result<Project> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
    from_json(&text, path).with_context(|| format!("cannot open {}", path.display()))
}

impl From<&Node> for NodeV1 {
    fn from(n: &Node) -> Self {
        Self {
            name: n.name.clone(),
            mesh: n.mesh,
            material: n.material,
            position: n.transform.position.to_array(),
            rotation_deg: n.transform.rotation_deg.to_array(),
            scale: n.transform.scale.to_array(),
            visible: n.visible,
            physics: physics::encode(&n.physics),
        }
    }
}

impl NodeV1 {
    fn into_node(self, meshes: usize, materials: usize) -> Result<Node> {
        if self.mesh >= meshes || self.material as usize >= materials {
            bail!("node '{}' references a missing mesh or material", self.name);
        }
        let transform = Transform {
            position: Vec3::from(self.position),
            rotation_deg: Vec3::from(self.rotation_deg),
            scale: Vec3::from(self.scale),
        };
        if !transform.is_finite() {
            bail!("node '{}' has a non-finite transform", self.name);
        }
        let physics = physics::decode(self.physics, &self.name, materials)?;
        Ok(Node {
            name: self.name,
            mesh: self.mesh,
            material: self.material,
            transform,
            visible: self.visible,
            physics,
        })
    }
}

#[cfg(test)]
#[path = "project_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "project_fluid_tests.rs"]
mod fluid_tests;
