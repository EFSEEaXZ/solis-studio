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
    validate_wgsl("smart_tex.wgsl", solis_gamedev::smart_tex::SMART_TEX_SHADER);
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

#[test]
fn extra_baked_maps_paint_mask_and_engine_packs_work() {
    let Ok(ctx) = GpuContext::headless() else {
        return;
    };
    let pipes = solis_gamedev::GpuBakePipelines::new(&ctx).unwrap();
    let hi = csg_part().unwrap();
    let (low_raw, _) = decimate(
        &hi,
        &DecimateConfig {
            target_tris: 400,
            ..Default::default()
        },
    )
    .unwrap();
    let (low, _) = unwrap_uv(
        &low_raw,
        &UvConfig {
            texture_size: 128,
            margin_px: 2,
            angle_limit_deg: 52.0,
        },
    )
    .unwrap();

    // Bake all 5 extra maps + custom per-triangle high-poly ID color (bright red).
    let tri_colors = vec![[0.9, 0.2, 0.1]; hi.indices.len() / 3];
    let baked = solis_gamedev::bake_maps_with(
        &ctx,
        &pipes,
        &hi,
        &low,
        Some(&tri_colors),
        &BakeConfig {
            width: 128,
            height: 128,
            ao_samples: 8,
            supersample: 1,
            margin_px: 2,
            bake_height: true,
            bake_thickness: true,
            bake_bent_normal: true,
            bake_position: true,
            bake_color_id: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(baked.height.is_some());
    assert!(baked.thickness.is_some());
    assert!(baked.bent_normal.is_some());
    assert!(baked.position.is_some());
    let cid = baked.color_id.as_ref().unwrap();
    // Verify high-poly red ID color transferred cleanly.
    let avg_r = cid
        .rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| f32::from(p[0]))
        .sum::<f32>()
        / (cid.rgba8.len() / 4) as f32;
    let avg_b = cid
        .rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| f32::from(p[2]))
        .sum::<f32>()
        / (cid.rgba8.len() / 4) as f32;
    assert!(
        avg_r > avg_b + 80.0,
        "color ID transfer failed: r={avg_r} b={avg_b}"
    );

    // Test 3D paint mask modulation on a 2-layer Smart Material.
    let mut stack = solis_gamedev::SmartPreset::WornSteel.build_stack();
    stack.layers[1].mask.kind = solis_gamedev::MaskKind::Constant;
    stack.layers[1].albedo = [0.95, 0.05, 0.05];
    let mut mask = solis_gamedev::PaintMask::new_filled(64, 0);
    mask.stamp_uv(Vec2::new(0.5, 0.5), 0.3, 1.0, 1.0);
    let mut masks = std::collections::BTreeMap::new();
    masks.insert(1, mask);
    let pbr = solis_gamedev::bake_smart_textures_with(
        &ctx,
        &pipes,
        &low,
        Some(&baked),
        &stack,
        Some(&masks),
        &solis_gamedev::SmartTexConfig {
            width: 128,
            height: 128,
            margin_px: 2,
        },
    )
    .unwrap();

    // Test all 3 engine texture export presets (Godot, Unity URP, Unreal).
    let tmp = std::env::temp_dir().join("solis_test_engine_packs");
    let _ = std::fs::remove_dir_all(&tmp);
    for target in solis_gamedev::EngineTarget::ALL {
        let dir = tmp.join(target.name());
        let files =
            solis_gamedev::export_engine_pack(&pbr, Some(&baked), target, &dir, "part").unwrap();
        assert!(files.len() >= 8, "expected PBR + extra maps for {target:?}");
        for f in &files {
            assert!(f.exists(), "missing exported file {}", f.display());
        }
    }
    // Verify Unreal Normal_DX actually inverted green compared to Godot Normal_GL.
    let gl = image::open(tmp.join("godot/part_Normal_GL.png"))
        .unwrap()
        .to_rgba8();
    let dx = image::open(tmp.join("unreal/part_Normal_DX.png"))
        .unwrap()
        .to_rgba8();
    assert_eq!(
        gl.get_pixel(64, 64)[1] as u16 + dx.get_pixel(64, 64)[1] as u16,
        255
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn seam_aware_uv_splits_along_marked_seams_and_transforms_islands() {
    // 2x1 flat plane: without seams -> 1 island; with a vertical seam down x=0 -> 2 islands!
    let mut pm = solis_model::PolyMesh::plane([2.0, 1.0], [2, 1]);
    let center_edge = pm
        .edges()
        .into_iter()
        .find(|&[a, b]| {
            pm.vertices[a as usize].x.abs() < 1e-4 && pm.vertices[b as usize].x.abs() < 1e-4
        })
        .unwrap();
    pm.mark_seams(&[center_edge], true);
    let mesh = pm.to_mesh("plane", 0);
    let cfg = UvConfig {
        texture_size: 256,
        margin_px: 4,
        angle_limit_deg: 52.0,
    };
    let (_, plain_stats) = solis_gamedev::unwrap_uv_with_seams(&mesh, &cfg, &[], true).unwrap();
    assert_eq!(plain_stats.islands, 1);

    let (mut cut_mesh, seam_stats) =
        solis_gamedev::unwrap_uv_with_seams(&mesh, &cfg, &pm.seam_segments(), true).unwrap();
    assert_eq!(
        seam_stats.islands, 2,
        "marked seam must split plane into 2 islands"
    );
    assert_eq!(count_uv_overlaps(&cut_mesh), 0);

    let islands = solis_gamedev::uv_islands(&cut_mesh);
    assert_eq!(islands.len(), 2);
    let before_uv = cut_mesh.uvs.as_ref().unwrap()[islands[0][0]];
    solis_gamedev::transform_uv_island(
        &mut cut_mesh,
        &islands[0],
        Vec2::new(0.05, -0.03),
        std::f32::consts::FRAC_PI_2,
        0.9,
    )
    .unwrap();
    let after_uv = cut_mesh.uvs.as_ref().unwrap()[islands[0][0]];
    assert!((after_uv - before_uv).length() > 1e-3);
    assert!(cut_mesh.tangents.is_some());
}

#[test]
fn paint_canvas_3d_stamps_symmetry_island_fill_and_height_normal() {
    use solis_gamedev::{PaintBlend, PaintBrush, PaintCanvas, StampKind};

    let raw = solis_model::PolyMesh::cube(Vec3::splat(1.0)).to_mesh("PaintCube", 0);
    let (mesh, _) = unwrap_uv(
        &raw,
        &UvConfig {
            texture_size: 256,
            margin_px: 4,
            angle_limit_deg: 52.0,
        },
    )
    .unwrap();

    let mut canvas = PaintCanvas::new_uniform(256, [0.5, 0.5, 0.5], 0.0, 0.5);
    let brush = PaintBrush {
        color: [0.9, 0.15, 0.1],
        metallic: 0.95,
        roughness: 0.15,
        height: 0.9,
        paint_color: true,
        paint_metallic: true,
        paint_roughness: true,
        paint_height: true,
        radius: 0.22,
        hardness: 0.5,
        strength: 1.0,
        blend: PaintBlend::Normal,
        stamp: StampKind::Bolt,
        angle_rad: 0.0,
        sym_x: true,
    };

    // Paint a Bolt stamp on the +Y face offset in +X with SymX -> paints both +X and -X!
    let painted = canvas.paint_3d_dab(&mesh, Vec3::new(0.22, 0.5, 0.0), Vec3::Y, &brush);
    assert!(painted > 100, "expected painted texels, got {painted}");

    // Every stamp kind works without panic and produces valid PBR maps + height-derived normals.
    for st in StampKind::ALL {
        let mut b = brush;
        b.stamp = st;
        let _ = canvas.paint_3d_dab(&mesh, Vec3::new(0.0, 0.5, 0.2), Vec3::Y, &b);
    }

    let filled = canvas.fill_uv_island(&mesh, Some(0), &brush).unwrap();
    assert!(filled > 50);

    let [col, mr, nrm, ao] = canvas.to_textures("PaintCube", None, 3.0);
    assert_eq!(col.width, 256);
    assert_eq!(mr.width, 256);
    assert_eq!(nrm.width, 256);
    assert_eq!(ao.width, 256);
    // Height stamp must perturb tangent-space normals away from flat (128, 128, 255).
    let perturbed = nrm
        .rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| (i32::from(px[0]) - 128).abs() > 4 || (i32::from(px[1]) - 128).abs() > 4)
        .count();
    assert!(
        perturbed > 20,
        "expected height-to-normal perturbation, got {perturbed} texels"
    );
}
