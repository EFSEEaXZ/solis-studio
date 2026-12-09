//! Unit and integration tests for `solis_gamedev`: WGSL validation, QEM decimation,
//! LOD chain, Auto-UV non-overlap, MikkTSpace normal-map sign proof, GPU baking and `.glb` round-trip.

use std::collections::HashMap;

use glam::{Vec2, Vec3, Vec4};
use solis_core::gltf_load::load_glb_bytes;
use solis_core::graph::Transform;
use solis_core::scene::{Material, Mesh};
use solis_gamedev::{
    bake_maps, count_uv_overlaps, decimate, export_game_glb, generate_lods, unwrap_uv, BakeConfig,
    DecimateConfig, UvConfig,
};
use solis_gpu::GpuContext;
use solis_model::{mesh_csg, Blend, Csg, Primitive, Xform};

fn validate_wgsl(name: &str, src: &str) {
    let module = match naga::front::wgsl::parse_str(src) {
        Ok(m) => m,
        Err(e) => panic!("{name}: {}", e.emit_to_string(src)),
    };
    let mut v = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    if let Err(e) = v.validate(&module) {
        panic!("{name}: {}", e.emit_to_string(src));
    }
}

#[test]
fn shaders_are_valid_wgsl() {
    validate_wgsl("bake.wgsl", solis_gamedev::bake::BAKE_SHADER);
    validate_wgsl("dilate.wgsl", solis_gamedev::bake::DILATE_SHADER);
}

fn csg_part() -> Result<Mesh, String> {
    let body = Csg::prim(
        Primitive::RoundedBox {
            size: [0.22, 0.16, 0.18],
            radius: 0.02,
        },
        Xform::default(),
    );
    let bore = Csg::prim(
        Primitive::Cylinder {
            radius: 0.045,
            height: 0.3,
            bevel: 0.0,
        },
        Xform::at([0.0, 0.0, 0.0]),
    );
    let boss = Csg::prim(
        Primitive::Sphere { radius: 0.065 },
        Xform::at([0.07, 0.06, 0.0]),
    );
    let csg = body
        .union(boss, Blend::Round { radius: 0.01 })
        .subtract(bore, Blend::Chamfer { radius: 0.005 });
    mesh_csg("part", &csg, 0.0045, 0)
}

fn assert_clean_mesh(m: &Mesh) {
    assert!(!m.positions.is_empty());
    assert!(m.indices.len() >= 12 && m.indices.len().is_multiple_of(3));
    for &p in &m.positions {
        assert!(p.is_finite(), "non-finite position {p:?}");
    }
    if let Some(ns) = &m.normals {
        assert_eq!(ns.len(), m.positions.len());
        for &n in ns {
            assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-3);
        }
    }
    let mut edges: HashMap<(u32, u32), usize> = HashMap::new();
    for tri in m.indices.as_chunks::<3>().0 {
        let [a, b, c] = *tri;
        assert!(a != b && b != c && c != a, "degenerate index tri");
        let area = 0.5
            * (m.positions[b as usize] - m.positions[a as usize])
                .cross(m.positions[c as usize] - m.positions[a as usize])
                .length();
        assert!(area > 1e-12, "zero-area triangle {area}");
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let k = if u < v { (u, v) } else { (v, u) };
            *edges.entry(k).or_insert(0) += 1;
        }
    }
    let non_manifold = edges.values().filter(|&&c| c > 2).count();
    assert_eq!(non_manifold, 0, "found {non_manifold} non-manifold edges");
}

#[test]
fn qem_decimate_and_lods_are_clean_and_manifold() {
    let hi = csg_part().unwrap();
    let hi_tris = hi.indices.len() / 3;
    assert!(hi_tris > 6000, "expected high-poly CSG, got {hi_tris}");

    let cfg = DecimateConfig {
        target_tris: 1500,
        ..Default::default()
    };
    let (low, stats) = decimate(&hi, &cfg).unwrap();
    assert_clean_mesh(&low);
    assert!(
        (1400..=1550).contains(&stats.output_tris),
        "unexpected target tris: {}",
        stats.output_tris
    );

    let lods = generate_lods(&hi, &[4000, 1500, 500], &DecimateConfig::default()).unwrap();
    assert_eq!(lods.len(), 3);
    for lod in &lods {
        assert_clean_mesh(&lod.mesh);
    }
    assert!(lods[0].stats.output_tris > lods[1].stats.output_tris);
    assert!(lods[1].stats.output_tris > lods[2].stats.output_tris);
    assert!(lods[2].stats.output_tris <= 550);
}

#[test]
fn qem_preserves_open_grid_boundary() {
    // Open 12x12 planar grid in XZ with a central bump.
    let n = 12usize;
    let mut pos = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let x = i as f32 / n as f32 - 0.5;
            let z = j as f32 / n as f32 - 0.5;
            let r = (x * x + z * z).sqrt();
            let y = (0.15 - r).max(0.0) * 0.4;
            pos.push(Vec3::new(x, y, z));
        }
    }
    let mut idx = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let a = (j * (n + 1) + i) as u32;
            let b = a + 1;
            let c = a + (n + 1) as u32;
            let d = c + 1;
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    let grid = Mesh::new("grid", pos, None, idx, 0);
    let (dec, _) = decimate(
        &grid,
        &DecimateConfig {
            target_tris: 80,
            preserve_boundaries: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_clean_mesh(&dec);
    let (mut min_x, mut max_x) = (f32::MAX, f32::MIN);
    let (mut min_z, mut max_z) = (f32::MAX, f32::MIN);
    for p in &dec.positions {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_z = min_z.min(p.z);
        max_z = max_z.max(p.z);
    }
    assert!((min_x - (-0.5)).abs() < 1e-3 && (max_x - 0.5).abs() < 1e-3);
    assert!((min_z - (-0.5)).abs() < 1e-3 && (max_z - 0.5).abs() < 1e-3);
}

#[test]
fn auto_uv_has_zero_overlaps_and_valid_tangents() {
    let hi = csg_part().unwrap();
    let (low, _) = decimate(
        &hi,
        &DecimateConfig {
            target_tris: 1200,
            ..Default::default()
        },
    )
    .unwrap();
    let (uv_mesh, stats) = unwrap_uv(
        &low,
        &UvConfig {
            texture_size: 512,
            margin_px: 4,
            angle_limit_deg: 52.0,
        },
    )
    .unwrap();

    assert!(stats.islands >= 1);
    assert!(stats.coverage > 0.25, "low UV coverage: {}", stats.coverage);
    let uvs = uv_mesh.uvs.as_ref().unwrap();
    for &u in uvs {
        assert!(
            u.is_finite() && u.x > 0.0 && u.x < 1.0 && u.y > 0.0 && u.y < 1.0,
            "UV out of bounds: {u:?}"
        );
    }
    assert_eq!(count_uv_overlaps(&uv_mesh), 0, "UV triangles overlap!");

    let tangents = uv_mesh.tangents.as_ref().unwrap();
    let normals = uv_mesh.normals.as_ref().unwrap();
    assert_eq!(tangents.len(), uv_mesh.positions.len());
    for (&t, &n) in tangents.iter().zip(normals.iter()) {
        assert!(t.is_finite());
        assert!((t.truncate().length() - 1.0).abs() < 1e-3);
        assert!(t.truncate().dot(n).abs() < 1e-3);
        assert!(t.w == 1.0 || t.w == -1.0);
    }
}

#[test]
fn gpu_bake_normal_sign_matches_trace_wgsl_and_glb_roundtrips() {
    let Ok(ctx) = GpuContext::headless() else {
        eprintln!("skipping GPU bake test: no GPU adapter");
        return;
    };

    // Flat quad in XY facing +Z with glTF top-left UVs.
    let mut low = Mesh {
        name: "quad".to_owned(),
        positions: vec![
            Vec3::new(-0.5, 0.5, 0.0),
            Vec3::new(-0.5, -0.5, 0.0),
            Vec3::new(0.5, -0.5, 0.0),
            Vec3::new(0.5, 0.5, 0.0),
        ],
        normals: Some(vec![Vec3::Z; 4]),
        uvs: Some(vec![
            Vec2::new(0.1, 0.1),
            Vec2::new(0.1, 0.9),
            Vec2::new(0.9, 0.9),
            Vec2::new(0.9, 0.1),
        ]),
        tangents: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
    };
    solis_gamedev::compute_tangents(&mut low).unwrap();
    // Verify MikkTSpace tangent on +Z quad with top-left UVs: T = +X, B = +Y => w = +1.
    let t0 = low.tangents.as_ref().unwrap()[0];
    assert!(
        (t0 - Vec4::new(1.0, 0.0, 0.0, 1.0)).length() < 1e-4,
        "t0={t0:?}"
    );

    // High-poly quad with known tilted normal (tilted +X and +Y).
    let target_n = Vec3::new(0.3, 0.4, 0.8660254).normalize();
    let high = Mesh {
        name: "quad_hi".to_owned(),
        positions: low.positions.clone(),
        normals: Some(vec![target_n; 4]),
        uvs: None,
        tangents: None,
        indices: low.indices.clone(),
        material: 0,
    };

    let baked = bake_maps(
        &ctx,
        &high,
        &low,
        &BakeConfig {
            width: 128,
            height: 128,
            ao_samples: 16,
            supersample: 1,
            margin_px: 4,
            ..Default::default()
        },
    )
    .unwrap();

    // Sample center pixel (64, 64) and reconstruct world normal using exact trace.wgsl math.
    let off = (64 * 128 + 64) * 4;
    let rgb = [
        baked.normal.rgba8[off] as f32 / 255.0 * 2.0 - 1.0,
        baked.normal.rgba8[off + 1] as f32 / 255.0 * 2.0 - 1.0,
        baked.normal.rgba8[off + 2] as f32 / 255.0 * 2.0 - 1.0,
    ];
    let n = Vec3::Z;
    let t = (t0.truncate() - n * n.dot(t0.truncate())).normalize();
    let b = n.cross(t) * if t0.w >= 0.0 { 1.0 } else { -1.0 };
    let reconstructed = (t * rgb[0] + b * rgb[1] + n * rgb[2]).normalize();
    assert!(
        reconstructed.dot(target_n) > 0.998,
        "reconstructed {reconstructed:?} vs target {target_n:?} (rgb={rgb:?})"
    );
    // Open flat plane should have AO near 1.0 and curvature near 0.5.
    let ao_val = baked.ao.rgba8[off] as f32 / 255.0;
    let curv_val = baked.curvature.rgba8[off] as f32 / 255.0;
    assert!(ao_val > 0.95, "flat plane AO={ao_val}");
    assert!(
        (curv_val - 0.5).abs() < 0.05,
        "flat plane curvature={curv_val}"
    );

    // Export .glb with embedded Normal + AO PNGs and round-trip via gltf + solis_core!
    let mut mat = Material::principled("BakedMat", Vec3::splat(0.7), 0.0, 0.5);
    mat.normal_tex = Some(0);
    mat.ao_tex = Some(1);
    let bytes = export_game_glb(
        &low,
        &mat,
        &[baked.normal.clone(), baked.ao.clone()],
        Transform::default(),
        None,
    )
    .unwrap();

    let (doc, _, images) = gltf::import_slice(&bytes).unwrap();
    assert_eq!(doc.meshes().count(), 1);
    assert_eq!(images.len(), 2);
    let scene = load_glb_bytes(&bytes).unwrap();
    assert_eq!(scene.meshes.len(), 1);
    assert_eq!(scene.textures.len(), 2);
    assert!(scene.meshes[0].uvs.is_some());
    assert!(scene.meshes[0].tangents.is_some());
    assert!(scene.materials[0].normal_tex.is_some());
    assert!(scene.materials[0].ao_tex.is_some());
}
