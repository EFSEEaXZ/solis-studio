//! Editable scene graph for Solis Studio. Every node has a name, a TRS transform, a
//! visibility flag and a material, and points at a mesh stored in local space (centred on
//! its bounds). [`SceneGraph::bake`] flattens the visible nodes back into a world-space
//! [`Scene`] for the tracer; meshes are append-only so node indices into them stay valid.

use glam::{EulerRot, Mat3, Mat4, Quat, Vec3, Vec4};

use crate::geometry::Aabb;
use crate::physics_props::PhysicsProps;
use crate::scene::{Camera, Material, Mesh, Scene, Texture, Triangle};

/// Smallest scale per axis: keeps the matrix invertible and the winding unflipped.
pub const MIN_SCALE: f32 = 1e-3;

/// Position, Euler XYZ rotation in degrees (Blender default mode) and per-axis scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub position: Vec3,
    pub rotation_deg: Vec3,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation_deg: Vec3::ZERO,
            scale: Vec3::ONE,
        }
    }
}

impl Transform {
    pub fn at(position: Vec3) -> Self {
        Self {
            position,
            ..Self::default()
        }
    }

    /// Blender XYZ Euler: X is applied first, i.e. R = Rz * Ry * Rx.
    pub fn rotation(&self) -> Quat {
        let r = self.rotation_deg * (std::f32::consts::PI / 180.0);
        Quat::from_euler(EulerRot::ZYX, r.z, r.y, r.x)
    }

    /// Stores `q` back as XYZ Euler degrees.
    pub fn set_rotation(&mut self, q: Quat) {
        let (z, y, x) = q.normalize().to_euler(EulerRot::ZYX);
        self.rotation_deg = Vec3::new(x, y, z) * (180.0 / std::f32::consts::PI);
    }

    pub fn clamped_scale(&self) -> Vec3 {
        self.scale.max(Vec3::splat(MIN_SCALE))
    }

    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.clamped_scale(), self.rotation(), self.position)
    }

    pub fn is_finite(&self) -> bool {
        self.position.is_finite() && self.rotation_deg.is_finite() && self.scale.is_finite()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub name: String,
    pub mesh: usize,
    pub material: u32,
    pub transform: Transform,
    pub visible: bool,
    pub physics: PhysicsProps,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SceneGraph {
    /// Local-space meshes (append-only).
    pub meshes: Vec<Mesh>,
    pub nodes: Vec<Node>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    pub camera: Camera,
    pub environment: Vec3,
}

fn mesh_bounds(m: &Mesh) -> Aabb {
    let mut b = Aabb::EMPTY;
    for &p in &m.positions {
        b.grow(p);
    }
    b
}

/// `mesh` with `m` applied (normals by the inverse transpose, tangents by the linear part).
pub fn transform_mesh(mesh: &Mesh, m: Mat4) -> Mesh {
    let linear = Mat3::from_mat4(m);
    let normal_m = linear.inverse().transpose();
    let positions = mesh
        .positions
        .iter()
        .map(|&p| m.transform_point3(p))
        .collect();
    let normals = mesh.normals.as_ref().map(|ns| {
        ns.iter()
            .map(|&n| (normal_m * n).try_normalize().unwrap_or(n))
            .collect()
    });
    let tangents = mesh.tangents.as_ref().map(|ts| {
        ts.iter()
            .map(|t| {
                let v = (linear * t.truncate())
                    .try_normalize()
                    .unwrap_or(Vec3::ZERO);
                Vec4::new(v.x, v.y, v.z, t.w)
            })
            .collect()
    });
    Mesh {
        name: mesh.name.clone(),
        positions,
        normals,
        uvs: mesh.uvs.clone(),
        tangents,
        indices: mesh.indices.clone(),
        material: mesh.material,
    }
}

impl SceneGraph {
    /// One node per mesh; each mesh is re-centred on its bounds and the node is placed there.
    pub fn from_scene(scene: Scene) -> Self {
        let mut meshes = Vec::with_capacity(scene.meshes.len());
        let mut nodes = Vec::with_capacity(scene.meshes.len());
        for mut mesh in scene.meshes {
            let b = mesh_bounds(&mesh);
            let centre = if b.is_valid() {
                (b.min + b.max) * 0.5
            } else {
                Vec3::ZERO
            };
            for p in &mut mesh.positions {
                *p -= centre;
            }
            nodes.push(Node {
                name: mesh.name.clone(),
                mesh: meshes.len(),
                material: mesh.material,
                transform: Transform::at(centre),
                visible: true,
                physics: PhysicsProps::default(),
            });
            meshes.push(mesh);
        }
        Self {
            meshes,
            nodes,
            materials: scene.materials,
            textures: scene.textures,
            camera: scene.camera,
            environment: scene.environment,
        }
    }

    /// Appends a local-space mesh and a visible node using it; returns the node index.
    pub fn add_mesh(&mut self, mesh: Mesh, transform: Transform) -> usize {
        let node = Node {
            name: mesh.name.clone(),
            mesh: self.meshes.len(),
            material: mesh.material,
            transform,
            visible: true,
            physics: PhysicsProps::default(),
        };
        self.meshes.push(mesh);
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// World-space copy of the node's mesh with the node's material.
    pub fn world_mesh(&self, node: usize) -> Option<Mesh> {
        let n = self.nodes.get(node)?;
        let mesh = self.meshes.get(n.mesh)?;
        let mut out = transform_mesh(mesh, n.transform.matrix());
        out.name.clone_from(&n.name);
        out.material = n.material;
        Some(out)
    }

    /// World-space triangles of one node (degenerate ones dropped, flat normals).
    pub fn world_triangles(&self, node: usize) -> Vec<Triangle> {
        let Some(mesh) = self.world_mesh(node) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(mesh.indices.len() / 3);
        for tri in mesh.indices.as_chunks::<3>().0 {
            let get = |i: u32| mesh.positions.get(i as usize).copied();
            let (Some(a), Some(b), Some(c)) = (get(tri[0]), get(tri[1]), get(tri[2])) else {
                continue;
            };
            let Some(face) = (b - a).cross(c - a).try_normalize() else {
                continue;
            };
            out.push(Triangle {
                v: [a, b, c],
                n: [face; 3],
                material: mesh.material,
            });
        }
        out
    }

    /// Local bounds of the node's mesh.
    pub fn local_bounds(&self, node: usize) -> Option<Aabb> {
        let n = self.nodes.get(node)?;
        let b = mesh_bounds(self.meshes.get(n.mesh)?);
        b.is_valid().then_some(b)
    }

    /// The 8 world-space corners of the node's oriented bounding box.
    pub fn box_corners(&self, node: usize) -> Option<[Vec3; 8]> {
        let b = self.local_bounds(node)?;
        let m = self.nodes.get(node)?.transform.matrix();
        let mut out = [Vec3::ZERO; 8];
        for (i, c) in out.iter_mut().enumerate() {
            let pick = |bit: usize, lo: f32, hi: f32| if i & bit == 0 { lo } else { hi };
            let local = Vec3::new(
                pick(1, b.min.x, b.max.x),
                pick(2, b.min.y, b.max.y),
                pick(4, b.min.z, b.max.z),
            );
            *c = m.transform_point3(local);
        }
        Some(out)
    }

    /// Visible nodes as a world-space scene (textures cloned).
    pub fn bake(&self) -> Scene {
        Scene {
            textures: self.textures.clone(),
            ..self.bake_geometry()
        }
    }

    /// Like [`SceneGraph::bake`] without textures: for GPU geometry updates, which keep the
    /// texture atlas that is already uploaded.
    pub fn bake_geometry(&self) -> Scene {
        let meshes = (0..self.nodes.len())
            .filter(|&i| self.nodes[i].visible)
            .filter_map(|i| self.world_mesh(i))
            .collect();
        Scene {
            meshes,
            materials: self.materials.clone(),
            camera: self.camera,
            environment: self.environment,
            textures: Vec::new(),
        }
    }

    /// Number of nodes that use material `m`.
    pub fn material_users(&self, m: u32) -> usize {
        self.nodes.iter().filter(|n| n.material == m).count()
    }
}
