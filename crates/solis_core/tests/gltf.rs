//! glTF loader: hierarchy transforms, mirrored winding, materials and camera,
//! using a hand-built .gltf with an embedded base64 buffer.

use std::path::PathBuf;

use solis_core::glam::Vec3;
use solis_core::gltf_load::load_gltf;
use solis_core::scene::MaterialKind;

fn b64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in data.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                out.push(T[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn write_fixture() -> std::io::Result<PathBuf> {
    let mut buf = Vec::new();
    for f in [0.0f32, 0., 0., 1., 0., 0., 0., 1., 0.] {
        buf.extend_from_slice(&f.to_le_bytes());
    }
    for _ in 0..3 {
        for f in [0.0f32, 0., 1.] {
            buf.extend_from_slice(&f.to_le_bytes());
        }
    }
    for f in [0.0f32, 0., 1., 0., 0., 1.] {
        buf.extend_from_slice(&f.to_le_bytes());
    }
    for i in [0u16, 1, 2, 0] {
        buf.extend_from_slice(&i.to_le_bytes());
    }
    let json = serde_json::json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_materials_emissive_strength", "KHR_materials_transmission", "KHR_materials_ior"],
        "scene": 0,
        "scenes": [{"nodes": [0, 2, 3]}],
        "nodes": [
            {"translation": [0.0, 1.0, 0.0], "scale": [2.0, 2.0, 2.0], "children": [1]},
            {"translation": [1.0, 0.0, 0.0], "mesh": 0},
            {"translation": [0.0, 0.0, 5.0], "camera": 0},
            {"translation": [0.0, -3.0, 0.0], "scale": [-1.0, 1.0, 1.0], "mesh": 0}
        ],
        "cameras": [{"type": "perspective", "perspective": {"yfov": 0.7, "znear": 0.01}}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
            "indices": 3, "material": 0
        }]}],
        "materials": [{
            "name": "lamp",
            "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.25, 1.0, 1.0], "metallicFactor": 0.2, "roughnessFactor": 0.3},
            "emissiveFactor": [1.0, 0.5, 0.25],
            "extensions": {
                "KHR_materials_emissive_strength": {"emissiveStrength": 4.0},
                "KHR_materials_transmission": {"transmissionFactor": 0.5},
                "KHR_materials_ior": {"ior": 1.45}
            }
        }],
        "buffers": [{"byteLength": buf.len(), "uri": format!("data:application/octet-stream;base64,{}", b64(&buf))}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 36},
            {"buffer": 0, "byteOffset": 72, "byteLength": 24},
            {"buffer": 0, "byteOffset": 96, "byteLength": 6}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"}
        ]
    });
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("solis_fixture_{}_{}.gltf", std::process::id(), seq));
    std::fs::write(&path, json.to_string())?;
    Ok(path)
}

#[test]
fn loads_hierarchy_materials_and_camera() {
    let path = write_fixture().unwrap();
    let scene = load_gltf(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(scene.meshes.len(), 2);
    let m = &scene.meshes[0];
    // world = T(0,1,0) S(2) * T(1,0,0): origin -> (2, 1, 0), (1,0,0) -> (4, 1, 0).
    assert!((m.positions[0] - Vec3::new(2.0, 1.0, 0.0)).length() < 1e-5);
    assert!((m.positions[1] - Vec3::new(4.0, 1.0, 0.0)).length() < 1e-5);
    assert_eq!(m.uvs.as_ref().map(Vec::len), Some(3));

    let mat = &scene.materials[0];
    assert_eq!(mat.kind, MaterialKind::Principled);
    assert!((mat.emission - Vec3::new(4.0, 2.0, 1.0)).length() < 1e-5);
    assert!(mat.two_sided_emission);
    assert!((mat.transmission - 0.5).abs() < 1e-6);
    assert!((mat.ior - 1.45).abs() < 1e-6);
    assert!((mat.metallic - 0.2).abs() < 1e-6 && (mat.roughness - 0.3).abs() < 1e-6);
    // The default material for primitives without one is appended last.
    assert_eq!(scene.materials.len(), 2);

    assert!((scene.camera.position - Vec3::new(0.0, 0.0, 5.0)).length() < 1e-5);
    assert!((scene.camera.vfov_deg - 0.7f32.to_degrees()).abs() < 1e-4);
    assert!((scene.camera.target - Vec3::new(0.0, 0.0, 4.0)).length() < 1e-5);
}

#[test]
fn mirrored_node_keeps_ccw_front_faces() {
    let path = write_fixture().unwrap();
    let scene = load_gltf(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let tris = scene.triangles().unwrap();
    assert_eq!(tris.len(), 2);
    for t in &tris {
        let face = t.face_normal().normalize();
        assert!(
            face.dot(t.n[0]) > 0.99,
            "winding disagrees with normal: {face:?} vs {:?}",
            t.n[0]
        );
    }
}

#[test]
fn missing_file_is_an_error() {
    assert!(load_gltf(std::path::Path::new("does/not/exist.glb")).is_err());
}
