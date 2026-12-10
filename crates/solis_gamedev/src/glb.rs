//! Game-ready binary glTF 2.0 (`.glb`) exporter: writes POSITION, NORMAL, TEXCOORD_0,
//! MikkTSpace TANGENT, JOINTS_0, WEIGHTS_0, u32 indices, Principled PBR materials,
//! embedded PNG textures, skins (`inverseBindMatrices` column-major) and animations.

use std::collections::HashMap;
use std::io::Cursor;

use glam::{Mat3, Quat, Vec3};
use serde_json::{json, Map, Value};
use solis_core::graph::{SceneGraph, Transform};
use solis_core::scene::{Camera, Material, MaterialKind, Mesh, Texture};
use solis_rig::{MorphSet, SkinWeights};

pub use crate::glb_anim::export_animated_glb;

const USHORT: u32 = 5123;
const UINT: u32 = 5125;
const FLOAT: u32 = 5126;
const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;
const LINEAR: u32 = 9729;
const LINEAR_MIPMAP_LINEAR: u32 = 9987;
const REPEAT: u32 = 10497;

#[derive(Default)]
pub(crate) struct GlbBuilder {
    pub(crate) bin: Vec<u8>,
    pub(crate) views: Vec<Value>,
    pub(crate) accessors: Vec<Value>,
    pub(crate) images: Vec<Value>,
    pub(crate) textures: Vec<Value>,
    pub(crate) skins: Vec<Value>,
    pub(crate) animations: Vec<Value>,
    tex_map: HashMap<u32, usize>,
}

impl GlbBuilder {
    pub(crate) fn push_view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let offset = self.bin.len();
        self.bin.extend_from_slice(bytes);
        let mut v = json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": bytes.len(),
        });
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        self.views.push(v);
        self.views.len() - 1
    }

    pub(crate) fn floats_raw(
        &mut self,
        data: &[f32],
        comps: usize,
        kind: &str,
        bounds: bool,
        target: Option<u32>,
    ) -> usize {
        let bytes: Vec<u8> = data
            .iter()
            .flat_map(|&f| {
                let clean = if f.is_finite() {
                    if f == 0.0 {
                        0.0
                    } else {
                        f
                    }
                } else {
                    0.0
                };
                clean.to_le_bytes()
            })
            .collect();
        let view = self.push_view(&bytes, target);
        let mut acc = json!({
            "bufferView": view,
            "componentType": FLOAT,
            "count": data.len() / comps,
            "type": kind,
        });
        if bounds && !data.is_empty() {
            let (mut lo, mut hi) = (vec![f32::MAX; comps], vec![f32::MIN; comps]);
            for v in data.chunks_exact(comps) {
                for c in 0..comps {
                    let x = if v[c].is_finite() {
                        if v[c] == 0.0 {
                            0.0
                        } else {
                            v[c]
                        }
                    } else {
                        0.0
                    };
                    lo[c] = lo[c].min(x);
                    hi[c] = hi[c].max(x);
                }
            }
            acc["min"] = json!(lo);
            acc["max"] = json!(hi);
        }
        self.accessors.push(acc);
        self.accessors.len() - 1
    }

    fn floats(&mut self, data: &[f32], comps: usize, kind: &str, bounds: bool) -> usize {
        self.floats_raw(data, comps, kind, bounds, Some(ARRAY_BUFFER))
    }

    fn joints_u16(&mut self, data: &[[u16; 4]]) -> usize {
        let bytes: Vec<u8> = data
            .iter()
            .flat_map(|q| q.iter().flat_map(|j| j.to_le_bytes()))
            .collect();
        let view = self.push_view(&bytes, Some(ARRAY_BUFFER));
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": USHORT,
            "count": data.len(),
            "type": "VEC4",
        }));
        self.accessors.len() - 1
    }

    fn indices(&mut self, idx: &[u32]) -> usize {
        let bytes: Vec<u8> = idx.iter().flat_map(|i| i.to_le_bytes()).collect();
        let view = self.push_view(&bytes, Some(ELEMENT_ARRAY_BUFFER));
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": UINT,
            "count": idx.len(),
            "type": "SCALAR",
        }));
        self.accessors.len() - 1
    }

    fn embed_texture(&mut self, slot: u32, textures: &[Texture]) -> Result<usize, String> {
        if let Some(&idx) = self.tex_map.get(&slot) {
            return Ok(idx);
        }
        let tex = textures
            .get(slot as usize)
            .ok_or_else(|| format!("material references missing texture {slot}"))?;
        let img = image::RgbaImage::from_raw(tex.width, tex.height, tex.rgba8.clone())
            .ok_or_else(|| format!("texture '{}' dimensions mismatch", tex.name))?;
        let mut png_bytes = Cursor::new(Vec::new());
        img.write_to(&mut png_bytes, image::ImageFormat::Png)
            .map_err(|e| format!("PNG encode failed for '{}': {e}", tex.name))?;
        let bv = self.push_view(png_bytes.get_ref(), None);
        let img_idx = self.images.len();
        self.images.push(json!({
            "name": tex.name,
            "bufferView": bv,
            "mimeType": "image/png",
        }));
        let tex_idx = self.textures.len();
        self.textures.push(json!({
            "name": tex.name,
            "sampler": 0,
            "source": img_idx,
        }));
        self.tex_map.insert(slot, tex_idx);
        Ok(tex_idx)
    }

    pub(crate) fn mesh(
        &mut self,
        m: &Mesh,
        material: usize,
        skin: Option<&SkinWeights>,
    ) -> Result<Value, String> {
        self.mesh_with_morphs(m, material, skin, None)
    }

    pub(crate) fn mesh_with_morphs(
        &mut self,
        m: &Mesh,
        material: usize,
        skin: Option<&SkinWeights>,
        morphs: Option<&MorphSet>,
    ) -> Result<Value, String> {
        if m.positions.is_empty() || m.indices.is_empty() {
            return Err(format!("mesh '{}' is empty", m.name));
        }
        let flat3 = |v: &[Vec3]| v.iter().flat_map(|p| p.to_array()).collect::<Vec<f32>>();
        let mut attrs = Map::new();
        attrs.insert(
            "POSITION".to_owned(),
            json!(self.floats(&flat3(&m.positions), 3, "VEC3", true)),
        );
        if let Some(n) = &m.normals {
            if n.len() == m.positions.len() {
                let unit: Vec<Vec3> = n
                    .iter()
                    .map(|v| v.try_normalize().unwrap_or(Vec3::Y))
                    .collect();
                attrs.insert(
                    "NORMAL".to_owned(),
                    json!(self.floats(&flat3(&unit), 3, "VEC3", false)),
                );
            }
        }
        if let Some(uv) = &m.uvs {
            if uv.len() == m.positions.len() {
                let data: Vec<f32> = uv.iter().flat_map(|t| t.to_array()).collect();
                attrs.insert(
                    "TEXCOORD_0".to_owned(),
                    json!(self.floats(&data, 2, "VEC2", false)),
                );
            }
        }
        if let Some(t) = &m.tangents {
            if t.len() == m.positions.len() {
                let data: Vec<f32> = t.iter().flat_map(|v| v.to_array()).collect();
                attrs.insert(
                    "TANGENT".to_owned(),
                    json!(self.floats(&data, 4, "VEC4", false)),
                );
            }
        }
        if let Some(sw) = skin {
            sw.validate(m.positions.len(), sw.joint_count)?;
            attrs.insert("JOINTS_0".to_owned(), json!(self.joints_u16(&sw.joints)));
            let w_data: Vec<f32> = sw.weights.iter().flat_map(|w| *w).collect();
            attrs.insert(
                "WEIGHTS_0".to_owned(),
                json!(self.floats(&w_data, 4, "VEC4", false)),
            );
        }
        let ind = self.indices(&m.indices);
        let mut prim = json!({
            "attributes": attrs,
            "indices": ind,
            "material": material,
            "mode": 4,
        });

        let mut mesh_obj = Map::new();
        mesh_obj.insert("name".to_owned(), json!(m.name));

        if let Some(ms) = morphs.filter(|ms| !ms.targets.is_empty()) {
            ms.validate(m.positions.len())?;
            let mut targets_json = Vec::with_capacity(ms.targets.len());
            let mut target_names = Vec::with_capacity(ms.targets.len());
            let mut weights_out = Vec::with_capacity(ms.targets.len());

            for (ti, t) in ms.targets.iter().enumerate() {
                let p_acc = self.floats(&flat3(&t.position_deltas), 3, "VEC3", true);
                let n_acc = self.floats(&flat3(&t.normal_deltas), 3, "VEC3", false);
                targets_json.push(json!({
                    "POSITION": p_acc,
                    "NORMAL": n_acc,
                }));
                target_names.push(t.name.clone());
                let w = ms.weights.get(ti).copied().unwrap_or(0.0);
                weights_out.push(if w.is_finite() { w } else { 0.0 });
            }
            prim["targets"] = json!(targets_json);
            mesh_obj.insert("weights".to_owned(), json!(weights_out));
            mesh_obj.insert("extras".to_owned(), json!({ "targetNames": target_names }));
        }

        mesh_obj.insert("primitives".to_owned(), json!([prim]));
        Ok(Value::Object(mesh_obj))
    }

    pub(crate) fn material(
        &mut self,
        m: &Material,
        textures: &[Texture],
        used_ext: &mut Vec<&'static str>,
    ) -> Result<Value, String> {
        let (metallic, rough, transmission, ior) = match m.kind {
            MaterialKind::Principled => (m.metallic, m.roughness, m.transmission, m.ior),
            MaterialKind::Diffuse => (0.0, 1.0, 0.0, 1.5),
            MaterialKind::Mirror => (1.0, 0.0, 0.0, 1.5),
            MaterialKind::Glass => (0.0, 0.0, 1.0, m.ior),
            MaterialKind::Hair => (0.0, m.hair.roughness.max(0.35), 0.0, m.ior),
        };
        let b = m.albedo;
        let mut pbr = json!({
            "baseColorFactor": [b.x, b.y, b.z, 1.0],
            "metallicFactor": metallic,
            "roughnessFactor": rough,
        });
        if let Some(slot) = m.base_tex {
            let idx = self.embed_texture(slot, textures)?;
            pbr["baseColorTexture"] = json!({ "index": idx });
        }
        if let Some(slot) = m.mr_tex {
            let idx = self.embed_texture(slot, textures)?;
            pbr["metallicRoughnessTexture"] = json!({ "index": idx });
        }

        let peak = m.emission.max_element().max(0.0);
        let scale = peak.max(1.0);
        let mut mat = json!({
            "name": m.name,
            "pbrMetallicRoughness": pbr,
        });
        if peak > 0.0 {
            mat["emissiveFactor"] = json!((m.emission / scale).to_array());
        }
        if let Some(slot) = m.normal_tex {
            let idx = self.embed_texture(slot, textures)?;
            mat["normalTexture"] = json!({ "index": idx, "scale": m.normal_scale });
        }
        if let Some(slot) = m.ao_tex {
            let idx = self.embed_texture(slot, textures)?;
            mat["occlusionTexture"] = json!({ "index": idx, "strength": 1.0 });
        }

        let mut ext = Map::new();
        if (ior - 1.5).abs() > 1e-4 {
            ext.insert("KHR_materials_ior".to_owned(), json!({ "ior": ior }));
            if !used_ext.contains(&"KHR_materials_ior") {
                used_ext.push("KHR_materials_ior");
            }
        }
        if transmission > 0.0 {
            ext.insert(
                "KHR_materials_transmission".to_owned(),
                json!({ "transmissionFactor": transmission }),
            );
            if !used_ext.contains(&"KHR_materials_transmission") {
                used_ext.push("KHR_materials_transmission");
            }
        }
        if peak > 1.0 {
            ext.insert(
                "KHR_materials_emissive_strength".to_owned(),
                json!({ "emissiveStrength": peak }),
            );
            if !used_ext.contains(&"KHR_materials_emissive_strength") {
                used_ext.push("KHR_materials_emissive_strength");
            }
        }
        if !ext.is_empty() {
            mat["extensions"] = Value::Object(ext);
        }
        Ok(mat)
    }

    pub(crate) fn finish(
        mut self,
        mut all_nodes: Vec<Value>,
        mut root_nodes: Vec<usize>,
        meshes: Vec<Value>,
        materials: Vec<Value>,
        camera: Option<(&Camera, f32)>,
        used_ext: Vec<&'static str>,
    ) -> Result<Vec<u8>, String> {
        let mut doc = Map::new();
        doc.insert(
            "asset".to_owned(),
            json!({ "version": "2.0", "generator": "Solis Studio (solis_gamedev)" }),
        );
        if !used_ext.is_empty() {
            doc.insert("extensionsUsed".to_owned(), json!(used_ext));
        }
        if let Some((cam, aspect)) = camera {
            let (r, u, f) = cam.basis();
            let q = Quat::from_mat3(&Mat3::from_cols(r, u, -f)).normalize();
            root_nodes.push(all_nodes.len());
            all_nodes.push(json!({
                "name": "Camera",
                "camera": 0,
                "translation": cam.position.to_array(),
                "rotation": q.to_array(),
            }));
            doc.insert(
                "cameras".to_owned(),
                json!([{
                    "type": "perspective",
                    "perspective": {
                        "yfov": cam.vfov_deg.to_radians(),
                        "aspectRatio": aspect.max(0.1),
                        "znear": 0.001,
                    }
                }]),
            );
        }
        doc.insert("scene".to_owned(), json!(0));
        doc.insert("scenes".to_owned(), json!([{ "nodes": root_nodes }]));
        doc.insert("nodes".to_owned(), json!(all_nodes));
        doc.insert("meshes".to_owned(), json!(meshes));
        doc.insert("materials".to_owned(), json!(materials));
        if !self.skins.is_empty() {
            doc.insert("skins".to_owned(), json!(self.skins));
        }
        if !self.animations.is_empty() {
            doc.insert("animations".to_owned(), json!(self.animations));
        }
        if !self.textures.is_empty() {
            doc.insert(
                "samplers".to_owned(),
                json!([{
                    "magFilter": LINEAR,
                    "minFilter": LINEAR_MIPMAP_LINEAR,
                    "wrapS": REPEAT,
                    "wrapT": REPEAT,
                }]),
            );
            doc.insert("textures".to_owned(), json!(self.textures));
            doc.insert("images".to_owned(), json!(self.images));
        }
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        doc.insert("accessors".to_owned(), json!(self.accessors));
        doc.insert("bufferViews".to_owned(), json!(self.views));
        doc.insert(
            "buffers".to_owned(),
            json!([{ "byteLength": self.bin.len() }]),
        );

        let mut js = serde_json::to_vec(&Value::Object(doc)).map_err(|e| e.to_string())?;
        while !js.len().is_multiple_of(4) {
            js.push(b' ');
        }
        let bin = self.bin;
        let total = 12 + 8 + js.len() + 8 + bin.len();
        let u32_len = |n: usize| u32::try_from(n).map_err(|_| "glb larger than 4 GiB".to_owned());
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&u32_len(total)?.to_le_bytes());
        out.extend_from_slice(&u32_len(js.len())?.to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&js);
        out.extend_from_slice(&u32_len(bin.len())?.to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin);
        Ok(out)
    }
}

/// Exports a single game-ready asset (mesh + UVs + MikkTSpace tangents + embedded PNG maps).
pub fn export_game_glb(
    mesh: &Mesh,
    material: &Material,
    textures: &[Texture],
    transform: Transform,
    camera: Option<(&Camera, f32)>,
) -> Result<Vec<u8>, String> {
    let mut b = GlbBuilder::default();
    let mut used_ext = Vec::new();
    let mat_json = b.material(material, textures, &mut used_ext)?;
    let mesh_json = b.mesh(mesh, 0, None)?;
    let node_json = json!({
        "name": mesh.name,
        "mesh": 0,
        "translation": transform.position.to_array(),
        "rotation": transform.rotation().normalize().to_array(),
        "scale": transform.clamped_scale().to_array(),
    });
    b.finish(
        vec![node_json],
        vec![0],
        vec![mesh_json],
        vec![mat_json],
        camera,
        used_ext,
    )
}

/// Exports all visible nodes of a [`SceneGraph`] with tangents and embedded PNG textures.
pub fn export_scene_glb(graph: &SceneGraph, aspect: f32) -> Result<Vec<u8>, String> {
    let mut b = GlbBuilder::default();
    let mut used_ext = Vec::new();
    let mut mat_remap: HashMap<u32, usize> = HashMap::new();
    let mut materials = Vec::new();
    let mut meshes = Vec::new();
    let mut nodes = Vec::new();

    for n in graph.nodes.iter().filter(|n| n.visible) {
        let mesh = graph.meshes.get(n.mesh).ok_or("node uses a missing mesh")?;
        if mesh.indices.is_empty() {
            continue;
        }
        let mat_idx = match mat_remap.get(&n.material) {
            Some(&i) => i,
            None => {
                let m = graph
                    .materials
                    .get(n.material as usize)
                    .ok_or("node uses a missing material")?;
                let i = materials.len();
                materials.push(b.material(m, &graph.textures, &mut used_ext)?);
                mat_remap.insert(n.material, i);
                i
            }
        };
        meshes.push(b.mesh(mesh, mat_idx, None)?);
        let t = &n.transform;
        nodes.push(json!({
            "name": n.name,
            "mesh": meshes.len() - 1,
            "translation": t.position.to_array(),
            "rotation": t.rotation().normalize().to_array(),
            "scale": t.clamped_scale().to_array(),
        }));
    }
    if meshes.is_empty() {
        return Err("nothing visible to export".to_owned());
    }
    let root_nodes: Vec<usize> = (0..nodes.len()).collect();
    b.finish(
        nodes,
        root_nodes,
        meshes,
        materials,
        Some((&graph.camera, aspect)),
        used_ext,
    )
}
