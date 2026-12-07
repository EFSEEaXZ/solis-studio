//! Renderer-agnostic scene description (Y-up, right-handed, metres, CCW front faces).

use std::fmt;

use glam::{Vec2, Vec3, Vec4};

use crate::geometry::Aabb;
pub use crate::material::{Material, MaterialKind, Texture};

/// Indexed triangle mesh. `normals: Some` means smooth shading.
/// `tangents` are MikkTSpace xyz + handedness w (glTF TANGENT convention).
#[derive(Debug, Clone, PartialEq)]
pub struct Mesh {
    pub name: String,
    pub positions: Vec<Vec3>,
    pub normals: Option<Vec<Vec3>>,
    pub uvs: Option<Vec<Vec2>>,
    pub tangents: Option<Vec<Vec4>>,
    pub indices: Vec<u32>,
    pub material: u32,
}

impl Mesh {
    /// Mesh without UVs or tangents.
    pub fn new(
        name: &str,
        positions: Vec<Vec3>,
        normals: Option<Vec<Vec3>>,
        indices: Vec<u32>,
        material: u32,
    ) -> Self {
        Self {
            name: name.to_owned(),
            positions,
            normals,
            uvs: None,
            tangents: None,
            indices,
            material,
        }
    }
}

/// Pinhole camera with a vertical field of view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub vfov_deg: f32,
}

impl Camera {
    /// Orthonormal `(right, up, forward)` basis.
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let forward = (self.target - self.position)
            .try_normalize()
            .unwrap_or(Vec3::NEG_Z);
        let right = forward.cross(self.up).try_normalize().unwrap_or(Vec3::X);
        let up = right.cross(forward);
        (right, up, forward)
    }
}

/// Per-corner shading attributes kept out of the BVH / intersection data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriAttrs {
    pub uv: [Vec2; 3],
    /// xyz tangent, w handedness; all zero when the mesh has no tangents.
    pub tangent: [Vec4; 3],
}

/// Flattened world-space triangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangle {
    pub v: [Vec3; 3],
    pub n: [Vec3; 3],
    pub material: u32,
}

impl Triangle {
    /// Unnormalised geometric normal (CCW winding).
    pub fn face_normal(&self) -> Vec3 {
        (self.v[1] - self.v[0]).cross(self.v[2] - self.v[0])
    }

    pub fn area(&self) -> f32 {
        0.5 * self.face_normal().length()
    }

    pub fn centroid(&self) -> Vec3 {
        (self.v[0] + self.v[1] + self.v[2]) / 3.0
    }

    pub fn bounds(&self) -> Aabb {
        let mut b = Aabb::EMPTY;
        for p in self.v {
            b.grow(p);
        }
        b
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum SceneError {
    Empty,
    MaterialOutOfRange { mesh: String, material: u32 },
    IndexOutOfRange { mesh: String, index: u32 },
    IndexCount { mesh: String },
    NormalCount { mesh: String },
    AttributeCount { mesh: String },
    TextureOutOfRange { material: String, texture: u32 },
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "scene has no renderable triangles"),
            Self::MaterialOutOfRange { mesh, material } => {
                write!(f, "mesh '{mesh}' uses missing material {material}")
            }
            Self::IndexOutOfRange { mesh, index } => {
                write!(f, "mesh '{mesh}' references missing vertex {index}")
            }
            Self::IndexCount { mesh } => {
                write!(f, "mesh '{mesh}' index count is not a multiple of 3")
            }
            Self::NormalCount { mesh } => {
                write!(f, "mesh '{mesh}' normal count differs from position count")
            }
            Self::AttributeCount { mesh } => {
                write!(
                    f,
                    "mesh '{mesh}' uv/tangent count differs from position count"
                )
            }
            Self::TextureOutOfRange { material, texture } => {
                write!(f, "material '{material}' uses missing texture {texture}")
            }
        }
    }
}

impl std::error::Error for SceneError {}

#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    pub meshes: Vec<Mesh>,
    pub materials: Vec<Material>,
    pub camera: Camera,
    /// Constant background radiance.
    pub environment: Vec3,
    pub textures: Vec<Texture>,
}

impl Scene {
    /// Validates and flattens all meshes. Degenerate triangles are dropped.
    pub fn triangles(&self) -> Result<Vec<Triangle>, SceneError> {
        Ok(self.flatten()?.0)
    }

    /// Like [`Scene::triangles`], plus the matching per-triangle shading attributes.
    pub fn flatten(&self) -> Result<(Vec<Triangle>, Vec<TriAttrs>), SceneError> {
        self.validate_textures()?;
        let (out, attrs) = self.flatten_geometry()?;
        if out.is_empty() {
            return Err(SceneError::Empty);
        }
        Ok((out, attrs))
    }

    /// Mesh validation and flattening only: no texture check, an empty result is not an
    /// error (the editor can hide every object).
    pub fn flatten_geometry(&self) -> Result<(Vec<Triangle>, Vec<TriAttrs>), SceneError> {
        let mut out = Vec::new();
        let mut attrs = Vec::new();
        for mesh in &self.meshes {
            self.validate_mesh(mesh)?;
            for tri in mesh.indices.as_chunks::<3>().0 {
                let mut v = [Vec3::ZERO; 3];
                for (slot, &i) in v.iter_mut().zip(tri) {
                    *slot = *mesh.positions.get(i as usize).ok_or_else(|| {
                        SceneError::IndexOutOfRange {
                            mesh: mesh.name.clone(),
                            index: i,
                        }
                    })?;
                }
                let Some(face) = (v[1] - v[0]).cross(v[2] - v[0]).try_normalize() else {
                    continue;
                };
                let mut n = [face; 3];
                if let Some(normals) = &mesh.normals {
                    for (slot, &i) in n.iter_mut().zip(tri) {
                        if let Some(sn) = normals.get(i as usize).and_then(|x| x.try_normalize()) {
                            *slot = sn;
                        }
                    }
                }
                let mut a = TriAttrs {
                    uv: [Vec2::ZERO; 3],
                    tangent: [Vec4::ZERO; 3],
                };
                for (c, &k) in tri.iter().enumerate() {
                    let k = k as usize;
                    if let Some(uv) = mesh.uvs.as_ref().and_then(|u| u.get(k)) {
                        a.uv[c] = *uv;
                    }
                    if let Some(t) = mesh.tangents.as_ref().and_then(|t| t.get(k)) {
                        a.tangent[c] = *t;
                    }
                }
                out.push(Triangle {
                    v,
                    n,
                    material: mesh.material,
                });
                attrs.push(a);
            }
        }
        Ok((out, attrs))
    }

    fn validate_textures(&self) -> Result<(), SceneError> {
        for m in &self.materials {
            if let Some(t) = m.textures().find(|&t| t as usize >= self.textures.len()) {
                return Err(SceneError::TextureOutOfRange {
                    material: m.name.clone(),
                    texture: t,
                });
            }
        }
        Ok(())
    }

    fn validate_mesh(&self, mesh: &Mesh) -> Result<(), SceneError> {
        if mesh.material as usize >= self.materials.len() {
            return Err(SceneError::MaterialOutOfRange {
                mesh: mesh.name.clone(),
                material: mesh.material,
            });
        }
        if !mesh.indices.len().is_multiple_of(3) {
            return Err(SceneError::IndexCount {
                mesh: mesh.name.clone(),
            });
        }
        if let Some(n) = &mesh.normals {
            if n.len() != mesh.positions.len() {
                return Err(SceneError::NormalCount {
                    mesh: mesh.name.clone(),
                });
            }
        }
        let n = mesh.positions.len();
        let uv_bad = mesh.uvs.as_ref().is_some_and(|u| u.len() != n);
        let t_bad = mesh.tangents.as_ref().is_some_and(|t| t.len() != n);
        if uv_bad || t_bad {
            return Err(SceneError::AttributeCount {
                mesh: mesh.name.clone(),
            });
        }
        Ok(())
    }
}
