//! glTF 2.0 / .glb loader (pure Rust `gltf` crate): node hierarchy, smooth normals,
//! UVs, MikkTSpace tangents, metallic-roughness materials with textures, emissive
//! strength, transmission, IOR, volume attenuation and the first perspective camera.
//! glTF is Y-up right-handed metres, the same convention as [`Scene`].

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
use gltf::image::Format;

use crate::geometry::Aabb;
use crate::scene::{Camera, Material, Mesh, Scene, Texture};

#[derive(Debug)]
pub struct GltfError(pub String);

impl fmt::Display for GltfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "glTF: {}", self.0)
    }
}

impl std::error::Error for GltfError {}

fn err(msg: impl Into<String>) -> GltfError {
    GltfError(msg.into())
}

struct Loader<'a> {
    buffers: &'a [gltf::buffer::Data],
    images: &'a [gltf::image::Data],
    textures: Vec<Texture>,
    /// (image index, srgb) -> texture slot
    tex_slots: HashMap<(usize, bool), u32>,
    meshes: Vec<Mesh>,
    camera: Option<Camera>,
    default_material: u32,
}

/// Converts any 8/16/32-bit glTF image to RGBA8 (16-bit keeps the high byte).
fn to_rgba8(img: &gltf::image::Data) -> Result<Vec<u8>, GltfError> {
    let px = img.pixels.as_slice();
    let n = img.width as usize * img.height as usize;
    let (channels, bytes) = match img.format {
        Format::R8 => (1, 1),
        Format::R8G8 => (2, 1),
        Format::R8G8B8 => (3, 1),
        Format::R8G8B8A8 => (4, 1),
        Format::R16 => (1, 2),
        Format::R16G16 => (2, 2),
        Format::R16G16B16 => (3, 2),
        Format::R16G16B16A16 => (4, 2),
        other => return Err(err(format!("unsupported image format {other:?}"))),
    };
    if px.len() < n * channels * bytes {
        return Err(err("image data shorter than width * height"));
    }
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let base = i * channels * bytes;
        // Little-endian 16-bit: high byte is the second one.
        let ch = |c: usize| px[base + c * bytes + bytes - 1];
        let rgba = match channels {
            1 => [ch(0), ch(0), ch(0), 255],
            2 => [ch(0), ch(0), ch(0), ch(1)],
            3 => [ch(0), ch(1), ch(2), 255],
            _ => [ch(0), ch(1), ch(2), ch(3)],
        };
        out.extend_from_slice(&rgba);
    }
    Ok(out)
}

impl Loader<'_> {
    fn texture(&mut self, tex: gltf::Texture<'_>, srgb: bool) -> Result<u32, GltfError> {
        let image = tex.source().index();
        if let Some(&slot) = self.tex_slots.get(&(image, srgb)) {
            return Ok(slot);
        }
        let data = self
            .images
            .get(image)
            .ok_or_else(|| err(format!("missing image {image}")))?;
        let slot = self.textures.len() as u32;
        self.textures.push(Texture {
            name: tex.source().name().unwrap_or("image").to_owned(),
            width: data.width,
            height: data.height,
            srgb,
            rgba8: to_rgba8(data)?,
        });
        self.tex_slots.insert((image, srgb), slot);
        Ok(slot)
    }

    fn material(&mut self, m: &gltf::Material<'_>) -> Result<Material, GltfError> {
        let pbr = m.pbr_metallic_roughness();
        let [r, g, b, _] = pbr.base_color_factor();
        let mut out = Material::principled(
            m.name().unwrap_or("material"),
            Vec3::new(r, g, b),
            pbr.metallic_factor(),
            pbr.roughness_factor(),
        );
        if let Some(info) = pbr.base_color_texture() {
            out.base_tex = Some(self.texture(info.texture(), true)?);
        }
        if let Some(info) = pbr.metallic_roughness_texture() {
            out.mr_tex = Some(self.texture(info.texture(), false)?);
        }
        if let Some(nt) = m.normal_texture() {
            out.normal_tex = Some(self.texture(nt.texture(), false)?);
            out.normal_scale = nt.scale();
        }
        if let Some(ot) = m.occlusion_texture() {
            out.ao_tex = Some(self.texture(ot.texture(), false)?);
        }
        let strength = m.emissive_strength().unwrap_or(1.0);
        out.emission = Vec3::from(m.emissive_factor()) * strength;
        out.two_sided_emission = true;
        out.ior = m.ior().unwrap_or(1.5).max(1.0);
        out.transmission = m.transmission().map_or(0.0, |t| t.transmission_factor());
        if let Some(v) = m.volume() {
            let d = v.attenuation_distance();
            if d.is_finite() && d > 0.0 && v.thickness_factor() > 0.0 {
                let c = Vec3::from(v.attenuation_color()).max(Vec3::splat(1e-6));
                out.absorption = -Vec3::new(c.x.ln(), c.y.ln(), c.z.ln()) / d;
            }
        }
        Ok(out)
    }

    fn primitive(
        &mut self,
        prim: &gltf::Primitive<'_>,
        world: Mat4,
        name: &str,
    ) -> Result<(), GltfError> {
        if prim.mode() != gltf::mesh::Mode::Triangles {
            return Ok(());
        }
        let buffers = self.buffers;
        let reader = prim.reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()));
        let Some(pos) = reader.read_positions() else {
            return Ok(());
        };
        let normal_m = Mat3::from_mat4(world).inverse().transpose();
        let linear = Mat3::from_mat4(world);
        let flip = linear.determinant() < 0.0;
        let positions: Vec<Vec3> = pos.map(|p| world.transform_point3(Vec3::from(p))).collect();
        let normals = reader.read_normals().map(|it| {
            it.map(|n| (normal_m * Vec3::from(n)).normalize_or_zero())
                .collect::<Vec<_>>()
        });
        let uvs = reader
            .read_tex_coords(0)
            .map(|t| t.into_f32().map(Vec2::from).collect::<Vec<_>>());
        let tangents = reader.read_tangents().map(|it| {
            it.map(|t| {
                let xyz = (linear * Vec3::new(t[0], t[1], t[2])).normalize_or_zero();
                let w = if flip { -t[3] } else { t[3] };
                Vec4::new(xyz.x, xyz.y, xyz.z, w)
            })
            .collect::<Vec<_>>()
        });
        let mut indices: Vec<u32> = match reader.read_indices() {
            Some(i) => i.into_u32().collect(),
            None => (0..positions.len() as u32).collect(),
        };
        if flip {
            for tri in indices.as_chunks_mut::<3>().0 {
                tri.swap(1, 2);
            }
        }
        let material = prim
            .material()
            .index()
            .map_or(self.default_material, |i| i as u32);
        self.meshes.push(Mesh {
            name: name.to_owned(),
            positions,
            normals,
            uvs,
            tangents,
            indices,
            material,
        });
        Ok(())
    }

    fn node(&mut self, node: &gltf::Node<'_>, parent: Mat4) -> Result<(), GltfError> {
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        if let Some(mesh) = node.mesh() {
            let name = node.name().or(mesh.name()).unwrap_or("mesh").to_owned();
            for prim in mesh.primitives() {
                self.primitive(&prim, world, &name)?;
            }
        }
        if let (None, Some(cam)) = (self.camera, node.camera()) {
            if let gltf::camera::Projection::Perspective(p) = cam.projection() {
                let position = world.transform_point3(Vec3::ZERO);
                let forward = world.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
                self.camera = Some(Camera {
                    position,
                    target: position + forward,
                    up: world.transform_vector3(Vec3::Y).normalize_or_zero(),
                    vfov_deg: p.yfov().to_degrees(),
                });
            }
        }
        for child in node.children() {
            self.node(&child, world)?;
        }
        Ok(())
    }
}

/// Camera looking at the scene bounds from +z when the file has no camera.
fn framing_camera(meshes: &[Mesh]) -> Camera {
    let mut b = Aabb::EMPTY;
    for p in meshes.iter().flat_map(|m| m.positions.iter()) {
        b.grow(*p);
    }
    let c = if b.is_valid() {
        (b.min + b.max) * 0.5
    } else {
        Vec3::ZERO
    };
    let r = (b.extent().length() * 0.5).max(1e-3);
    Camera {
        position: c + Vec3::new(0.0, 0.0, r * 2.8),
        target: c,
        up: Vec3::Y,
        vfov_deg: 40.0,
    }
}

/// Loads a `.glb` / `.gltf` file into a [`Scene`] (black environment).
pub fn load_gltf(path: &Path) -> Result<Scene, GltfError> {
    let (doc, buffers, images) =
        gltf::import(path).map_err(|e| err(format!("{}: {e}", path.display())))?;
    build_scene(&doc, &buffers, &images)
}

/// Loads a self-contained binary glTF held in memory (embedded demo scenes).
pub fn load_glb_bytes(bytes: &[u8]) -> Result<Scene, GltfError> {
    let (doc, buffers, images) = gltf::import_slice(bytes).map_err(|e| err(format!("glb: {e}")))?;
    build_scene(&doc, &buffers, &images)
}

fn build_scene(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
) -> Result<Scene, GltfError> {
    let mut loader = Loader {
        buffers,
        images,
        textures: Vec::new(),
        tex_slots: HashMap::new(),
        meshes: Vec::new(),
        camera: None,
        default_material: doc.materials().len() as u32,
    };
    let mut materials = Vec::new();
    for m in doc.materials() {
        let mat = loader.material(&m)?;
        materials.push(mat);
    }
    materials.push(Material::principled("default", Vec3::splat(0.8), 0.0, 0.5));
    let scene = doc
        .default_scene()
        .or_else(|| doc.scenes().next())
        .ok_or_else(|| err("file has no scene"))?;
    for node in scene.nodes() {
        loader.node(&node, Mat4::IDENTITY)?;
    }
    if loader.meshes.is_empty() {
        return Err(err("scene has no triangle meshes"));
    }
    let camera = loader
        .camera
        .unwrap_or_else(|| framing_camera(&loader.meshes));
    Ok(Scene {
        meshes: loader.meshes,
        materials,
        camera,
        environment: Vec3::ZERO,
        textures: loader.textures,
    })
}
