//! Binary glTF 2.0 (.glb) writer for a [`SceneGraph`]: one glTF node per visible scene node
//! (local mesh + TRS), POSITION / NORMAL / TEXCOORD_0 / u32 indices, Principled factors with
//! KHR_materials_transmission / ior / emissive_strength, and the camera. Textures are not
//! written (factors only).

use glam::{Mat3, Quat, Vec3};
use serde_json::{json, Value};
use solis_core::graph::SceneGraph;
use solis_core::scene::{Camera, Material, MaterialKind, Mesh};

const FLOAT: u32 = 5126;
const UINT: u32 = 5125;
const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;

#[derive(Default)]
struct Builder {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Builder {
    fn push(&mut self, bytes: &[u8], target: u32) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let offset = self.bin.len();
        self.bin.extend_from_slice(bytes);
        self.views.push(json!({
            "buffer": 0, "byteOffset": offset, "byteLength": bytes.len(), "target": target
        }));
        self.views.len() - 1
    }

    fn floats(&mut self, data: &[f32], comps: usize, kind: &str, bounds: bool) -> usize {
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let view = self.push(&bytes, ARRAY_BUFFER);
        let mut acc = json!({
            "bufferView": view, "componentType": FLOAT, "count": data.len() / comps, "type": kind
        });
        if bounds {
            let (mut lo, mut hi) = (vec![f32::MAX; comps], vec![f32::MIN; comps]);
            for v in data.chunks(comps) {
                for c in 0..comps {
                    lo[c] = lo[c].min(v[c]);
                    hi[c] = hi[c].max(v[c]);
                }
            }
            acc["min"] = json!(lo);
            acc["max"] = json!(hi);
        }
        self.accessors.push(acc);
        self.accessors.len() - 1
    }

    fn indices(&mut self, idx: &[u32]) -> usize {
        let bytes: Vec<u8> = idx.iter().flat_map(|i| i.to_le_bytes()).collect();
        let view = self.push(&bytes, ELEMENT_ARRAY_BUFFER);
        self.accessors.push(json!({
            "bufferView": view, "componentType": UINT, "count": idx.len(), "type": "SCALAR"
        }));
        self.accessors.len() - 1
    }

    fn mesh(&mut self, m: &Mesh, material: u32) -> Value {
        let flat = |v: &[Vec3]| v.iter().flat_map(|p| p.to_array()).collect::<Vec<f32>>();
        let mut attrs = json!({ "POSITION": self.floats(&flat(&m.positions), 3, "VEC3", true) });
        if let Some(n) = &m.normals {
            attrs["NORMAL"] = json!(self.floats(&flat(n), 3, "VEC3", false));
        }
        if let Some(uv) = &m.uvs {
            let data: Vec<f32> = uv.iter().flat_map(|t| t.to_array()).collect();
            attrs["TEXCOORD_0"] = json!(self.floats(&data, 2, "VEC2", false));
        }
        let ind = self.indices(&m.indices);
        json!({ "name": m.name, "primitives": [{
            "attributes": attrs, "indices": ind, "material": material, "mode": 4
        }]})
    }
}

fn material_json(m: &Material) -> Value {
    let (metallic, rough, transmission, ior) = match m.kind {
        MaterialKind::Principled => (m.metallic, m.roughness, m.transmission, m.ior),
        MaterialKind::Diffuse => (0.0, 1.0, 0.0, 1.5),
        MaterialKind::Mirror => (1.0, 0.0, 0.0, 1.5),
        MaterialKind::Glass => (0.0, 0.0, 1.0, m.ior),
        // glTF has no fibre BSDF: hair tubes export as a rough dielectric in the display colour.
        MaterialKind::Hair => (0.0, m.hair.roughness.max(0.35), 0.0, m.ior),
    };
    let peak = m.emission.max_element().max(0.0);
    let scale = peak.max(1.0);
    let mut ext = json!({ "KHR_materials_ior": { "ior": ior } });
    if transmission > 0.0 {
        ext["KHR_materials_transmission"] = json!({ "transmissionFactor": transmission });
    }
    if peak > 1.0 {
        ext["KHR_materials_emissive_strength"] = json!({ "emissiveStrength": peak });
    }
    let b = m.albedo;
    json!({
        "name": m.name,
        "pbrMetallicRoughness": {
            "baseColorFactor": [b.x, b.y, b.z, 1.0],
            "metallicFactor": metallic,
            "roughnessFactor": rough
        },
        "emissiveFactor": (m.emission / scale).to_array(),
        "extensions": ext
    })
}

fn camera_node(cam: &Camera) -> Value {
    let (r, u, f) = cam.basis();
    let q = Quat::from_mat3(&Mat3::from_cols(r, u, -f)).normalize();
    json!({
        "name": "Camera", "camera": 0,
        "translation": cam.position.to_array(), "rotation": q.to_array()
    })
}

/// Serialises the visible nodes of `graph` as a .glb byte stream.
pub fn export_glb(graph: &SceneGraph, aspect: f32) -> Result<Vec<u8>, String> {
    let mut b = Builder::default();
    let (mut meshes, mut nodes) = (Vec::new(), Vec::new());
    for n in graph.nodes.iter().filter(|n| n.visible) {
        let mesh = graph.meshes.get(n.mesh).ok_or("node uses a missing mesh")?;
        if mesh.indices.is_empty() {
            continue;
        }
        meshes.push(b.mesh(mesh, n.material));
        let t = &n.transform;
        nodes.push(json!({
            "name": n.name, "mesh": meshes.len() - 1,
            "translation": t.position.to_array(),
            "rotation": t.rotation().normalize().to_array(),
            "scale": t.clamped_scale().to_array()
        }));
    }
    if meshes.is_empty() {
        return Err("nothing visible to export".to_owned());
    }
    nodes.push(camera_node(&graph.camera));
    let cam = graph.camera;
    let doc = json!({
        "asset": { "version": "2.0", "generator": "Solis Studio (solis_model)" },
        "extensionsUsed": ["KHR_materials_ior", "KHR_materials_transmission",
                           "KHR_materials_emissive_strength"],
        "scene": 0,
        "scenes": [{ "nodes": (0..nodes.len()).collect::<Vec<_>>() }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": graph.materials.iter().map(material_json).collect::<Vec<_>>(),
        "cameras": [{ "type": "perspective", "perspective": {
            "yfov": cam.vfov_deg.to_radians(), "aspectRatio": aspect, "znear": 0.001
        }}],
        "accessors": b.accessors,
        "bufferViews": b.views,
        "buffers": [{ "byteLength": b.bin.len() }]
    });
    let mut js = serde_json::to_vec(&doc).map_err(|e| e.to_string())?;
    while !js.len().is_multiple_of(4) {
        js.push(b' ');
    }
    let mut bin = b.bin;
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let total = 12 + 8 + js.len() + 8 + bin.len();
    let len = |n: usize| u32::try_from(n).map_err(|_| "glb larger than 4 GiB".to_owned());
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&len(total)?.to_le_bytes());
    out.extend_from_slice(&len(js.len())?.to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&js);
    out.extend_from_slice(&len(bin.len())?.to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    Ok(out)
}
