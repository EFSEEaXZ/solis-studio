//! Tests for GPU Smart Materials: WGSL validity, glTF 2.0 channel packing, RNM normal blending,
//! 3D UV-seam continuity, fallback without baked maps, and animated `.glb` PBR roundtrip.

use glam::{Vec2, Vec3, Vec4};
use solis_core::gltf_load::load_glb_bytes;
use solis_core::graph::Transform;
use solis_core::scene::{Material, Mesh};
use solis_gamedev::{
    bake_maps, bake_smart_textures, decimate, export_animated_glb, rnm_blend, unwrap_uv,
    BakeConfig, DecimateConfig, MaskGenerator, MaskKind, MaterialLayer, MaterialStack, NoiseKind,
    SmartPreset, SmartTexConfig, UvConfig,
};
use solis_gpu::GpuContext;
use solis_model::{mesh_csg, Blend, Csg, Primitive, Xform};
use solis_rig::{auto_skin, generate_clip, RigPreset, Skeleton, SkinConfig, StarterClip};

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
fn smart_tex_shader_is_valid_wgsl() {
    validate_wgsl("smart_tex.wgsl", solis_gamedev::smart_tex::SMART_TEX_SHADER);
}

#[test]
fn rnm_blending_is_unit_finite_and_preserves_sign() {
    let flat = Vec3::Z;
    let base = Vec3::new(0.35, -0.25, 0.90).normalize();
    let detail = Vec3::new(-0.20, 0.30, 0.93).normalize();

    assert!((rnm_blend(base, flat) - base).length() < 1e-4);
    assert!((rnm_blend(flat, detail) - detail).length() < 1e-4);

    let combined = rnm_blend(base, detail);
    assert!(combined.is_finite());
    assert!((combined.length() - 1.0).abs() < 1e-4);
    assert!(combined.z > 0.0, "RNM inverted Z: {combined:?}");

    // Grazing / degenerate inputs must never produce NaN.
    for (b, d) in [
        (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)),
        (Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 0.0, -1.0)),
        (Vec3::ZERO, Vec3::ZERO),
    ] {
        let r = rnm_blend(b, d);
        assert!(r.is_finite(), "NaN from rnm_blend({b:?}, {d:?})");
        assert!((r.length() - 1.0).abs() < 1e-3);
    }
}

/// Two disconnected UV islands sharing identical 3D positions along a split seam.
fn seam_test_mesh() -> Mesh {
    // Two identical 3D squares placed in separate UV regions [0.05..0.45] and [0.55..0.95].
    let p = [
        Vec3::new(-0.5, -0.5, 0.0),
        Vec3::new(0.5, -0.5, 0.0),
        Vec3::new(0.5, 0.5, 0.0),
        Vec3::new(-0.5, 0.5, 0.0),
    ];
    let positions = vec![p[0], p[1], p[2], p[3], p[0], p[1], p[2], p[3]];
    let normals = vec![Vec3::Z; 8];
    let tangents = vec![Vec4::new(1.0, 0.0, 0.0, 1.0); 8];
    let uvs = vec![
        Vec2::new(0.05, 0.1),
        Vec2::new(0.45, 0.1),
        Vec2::new(0.45, 0.9),
        Vec2::new(0.05, 0.9),
        Vec2::new(0.55, 0.1),
        Vec2::new(0.95, 0.1),
        Vec2::new(0.95, 0.9),
        Vec2::new(0.55, 0.9),
    ];
    Mesh {
        name: "SeamQuad".to_owned(),
        positions,
        normals: Some(normals),
        uvs: Some(uvs),
        tangents: Some(tangents),
        indices: vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7],
        material: 0,
    }
}

#[test]
fn gltf_channel_packing_and_3d_seam_continuity() {
    let Ok(ctx) = GpuContext::headless() else {
        return;
    };
    let mesh = seam_test_mesh();

    // 1. Exact channel verification with zero noise variation.
    let constant_stack = MaterialStack {
        name: "ChannelCheck".to_owned(),
        seed: 7,
        micro_normal_strength: 0.0,
        ao_cavity_darken: 0.0,
        layers: vec![MaterialLayer {
            name: "Flat".to_owned(),
            albedo: [0.214, 0.50, 0.05],
            roughness: 0.35,
            metallic: 0.80,
            height_scale: 0.0,
            color_variation: 0.0,
            roughness_variation: 0.0,
            mask: MaskGenerator {
                kind: MaskKind::Constant,
                ..Default::default()
            },
            ..Default::default()
        }],
    };
    let cfg = SmartTexConfig {
        width: 128,
        height: 128,
        margin_px: 2,
    };
    let pbr = bake_smart_textures(&ctx, &mesh, None, &constant_stack, &cfg).unwrap();
    assert!(pbr.base_color.srgb);
    assert!(!pbr.metallic_roughness.srgb);
    assert!(!pbr.normal.srgb);
    assert!(!pbr.ao.srgb);

    // Sample center of left UV island: u = 0.25, v = 0.50 -> (32, 64).
    let idx = (64 * 128 + 32) * 4;
    let bc = &pbr.base_color.rgba8[idx..idx + 4];
    let mr = &pbr.metallic_roughness.rgba8[idx..idx + 4];
    let nm = &pbr.normal.rgba8[idx..idx + 4];
    let ao = &pbr.ao.rgba8[idx..idx + 4];

    // Linear 0.214 -> sRGB ~0.50 -> ~127.
    assert!(
        (bc[0] as i32 - 127).abs() <= 3,
        "baseColor sRGB R mismatch: {bc:?}"
    );
    // glTF 2.0: G = Roughness (0.35 * 255 = 89), B = Metallic (0.80 * 255 = 204), R = AO (255).
    assert!(
        (mr[1] as i32 - 89).abs() <= 2,
        "G=Roughness mismatch: {mr:?}"
    );
    assert!(
        (mr[2] as i32 - 204).abs() <= 2,
        "B=Metallic mismatch: {mr:?}"
    );
    assert_eq!(ao[0], 255, "R=AO mismatch: {ao:?}");
    assert!(
        (nm[0] as i32 - 128).abs() <= 2
            && (nm[1] as i32 - 128).abs() <= 2
            && (nm[2] as i32 - 255).abs() <= 2,
        "flat normal mismatch: {nm:?}"
    );

    // 2. Seamless 3D procedural noise across separate UV islands at identical 3D positions.
    let noisy_stack = MaterialStack {
        name: "SeamNoise".to_owned(),
        seed: 99,
        micro_normal_strength: 1.0,
        ao_cavity_darken: 0.0,
        layers: vec![MaterialLayer {
            name: "Grunge".to_owned(),
            albedo: [0.4, 0.35, 0.3],
            roughness: 0.55,
            metallic: 0.2,
            height_scale: 0.7,
            height_freq: 9.0,
            height_noise: NoiseKind::Grunge,
            color_variation: 0.45,
            roughness_variation: 0.35,
            ..Default::default()
        }],
    };
    let seam_pbr = bake_smart_textures(&ctx, &mesh, None, &noisy_stack, &cfg).unwrap();
    // Same 3D center point sits at UV (0.25, 0.5) -> px (32, 64) and UV (0.75, 0.5) -> px (96, 64).
    let i_left = (64 * 128 + 32) * 4;
    let i_right = (64 * 128 + 96) * 4;
    for ch in 0..3 {
        let d_bc = (seam_pbr.base_color.rgba8[i_left + ch] as i32
            - seam_pbr.base_color.rgba8[i_right + ch] as i32)
            .abs();
        let d_mr = (seam_pbr.metallic_roughness.rgba8[i_left + ch] as i32
            - seam_pbr.metallic_roughness.rgba8[i_right + ch] as i32)
            .abs();
        let d_nm = (seam_pbr.normal.rgba8[i_left + ch] as i32
            - seam_pbr.normal.rgba8[i_right + ch] as i32)
            .abs();
        assert!(d_bc <= 2, "UV seam BaseColor discontinuity ch {ch}: {d_bc}");
        assert!(d_mr <= 2, "UV seam MR discontinuity ch {ch}: {d_mr}");
        assert!(d_nm <= 3, "UV seam Normal discontinuity ch {ch}: {d_nm}");
    }
}

#[test]
fn smart_material_presets_and_animated_glb_roundtrip() {
    let Ok(ctx) = GpuContext::headless() else {
        return;
    };
    let body = Csg::prim(
        Primitive::Capsule {
            radius: 0.12,
            height: 0.45,
        },
        Xform::default(),
    );
    let head = Csg::prim(
        Primitive::Sphere { radius: 0.11 },
        Xform::at([0.0, 0.32, 0.0]),
    );
    let csg = body.union(head, Blend::Round { radius: 0.02 });
    let hi = mesh_csg("Golem", &csg, 0.012, 0).unwrap();
    let (low, _) = decimate(
        &hi,
        &DecimateConfig {
            target_tris: 600,
            ..Default::default()
        },
    )
    .unwrap();
    let (low_uv, _) = unwrap_uv(
        &low,
        &UvConfig {
            texture_size: 256,
            margin_px: 2,
            angle_limit_deg: 55.0,
        },
    )
    .unwrap();

    let baked = bake_maps(
        &ctx,
        &hi,
        &low_uv,
        &BakeConfig {
            width: 256,
            height: 256,
            ao_samples: 16,
            supersample: 1,
            margin_px: 2,
            ..Default::default()
        },
    )
    .unwrap();

    let cfg = SmartTexConfig {
        width: 256,
        height: 256,
        margin_px: 2,
    };
    for preset in SmartPreset::ALL {
        let pbr =
            bake_smart_textures(&ctx, &low_uv, Some(&baked), &preset.build_stack(), &cfg).unwrap();
        assert_eq!(pbr.base_color.width, 256);
        assert_eq!(pbr.contact_sheet_2x2().width, 512);
    }

    // Export WornSteel with skeleton + animation into a single .glb and round-trip it.
    let steel = bake_smart_textures(
        &ctx,
        &low_uv,
        Some(&baked),
        &SmartPreset::WornSteel.build_stack(),
        &cfg,
    )
    .unwrap();
    let mut mat = Material::principled("WornSteel", Vec3::ONE, 1.0, 1.0);
    steel.apply_to_material(&mut mat, 0);
    let textures = steel.as_textures();

    let skel = Skeleton::auto_fit(&low_uv, RigPreset::Chain).unwrap();
    let (weights, _) = auto_skin(&low_uv, &skel, &SkinConfig::default()).unwrap();
    let clip = generate_clip(&skel, StarterClip::Idle);
    let glb = export_animated_glb(
        &low_uv,
        &mat,
        &textures,
        &skel,
        &weights,
        &[clip],
        Transform::default(),
        None,
    )
    .unwrap();

    // Verify glTF 2.0 JSON structure via `gltf` crate.
    let doc = gltf::Gltf::from_slice(&glb).unwrap();
    assert_eq!(doc.skins().count(), 1);
    assert_eq!(doc.animations().count(), 1);
    let gmat = doc.materials().next().unwrap();
    let pbr = gmat.pbr_metallic_roughness();
    assert!(pbr.base_color_texture().is_some());
    assert!(pbr.metallic_roughness_texture().is_some());
    assert!(gmat.normal_texture().is_some());
    assert!(gmat.occlusion_texture().is_some());

    // Verify Solis loader roundtrip.
    let loaded = load_glb_bytes(&glb).unwrap();
    assert_eq!(loaded.meshes.len(), 1);
    let lm = &loaded.materials[loaded.meshes[0].material as usize];
    assert!(lm.base_tex.is_some());
    assert!(lm.mr_tex.is_some());
    assert!(lm.normal_tex.is_some());
    assert!(lm.ao_tex.is_some());
    assert!(loaded.textures[lm.base_tex.unwrap() as usize].srgb);
    assert!(!loaded.textures[lm.mr_tex.unwrap() as usize].srgb);
    assert!(!loaded.textures[lm.normal_tex.unwrap() as usize].srgb);
    assert!(!loaded.textures[lm.ao_tex.unwrap() as usize].srgb);
}

#[test]
fn central_diff_micro_normal_is_consistent_across_flipped_tangent_seam() {
    let Ok(ctx) = GpuContext::headless() else {
        return;
    };
    let mut mesh = seam_test_mesh();
    // Flip tangent X (and handedness) on the second UV island to simulate rotated/mirrored UV cut.
    if let Some(t) = &mut mesh.tangents {
        for v in &mut t[4..8] {
            *v = Vec4::new(-1.0, 0.0, 0.0, -1.0);
        }
    }
    let stack = MaterialStack {
        name: "FlippedSeam".to_owned(),
        seed: 42,
        micro_normal_strength: 1.5,
        ao_cavity_darken: 0.0,
        layers: vec![MaterialLayer {
            name: "Bump".to_owned(),
            albedo: [0.5, 0.5, 0.5],
            roughness: 0.5,
            metallic: 0.0,
            height_scale: 0.9,
            height_freq: 10.0,
            height_noise: NoiseKind::Perlin,
            ..Default::default()
        }],
    };
    let cfg = SmartTexConfig {
        width: 128,
        height: 128,
        margin_px: 2,
    };
    let pbr = bake_smart_textures(&ctx, &mesh, None, &stack, &cfg).unwrap();
    let decode = |px: &[u8]| {
        Vec3::new(
            px[0] as f32 / 255.0 * 2.0 - 1.0,
            px[1] as f32 / 255.0 * 2.0 - 1.0,
            px[2] as f32 / 255.0 * 2.0 - 1.0,
        )
    };
    let i_left = (64 * 128 + 32) * 4;
    let i_right = (64 * 128 + 96) * 4;
    let nl = decode(&pbr.normal.rgba8[i_left..i_left + 4]);
    let nr = decode(&pbr.normal.rgba8[i_right..i_right + 4]);
    // Left island has T=(+1,0,0), B=(0,+1,0); right island has T=(-1,0,0), B=(0,+1,0)
    // (since cross(N, -T) * (-1) = +B). Reconstructed object-space normals must match!
    let obj_l = Vec3::new(nl.x, nl.y, nl.z).normalize();
    let obj_r = Vec3::new(-nr.x, nr.y, nr.z).normalize();
    assert!(
        (obj_l - obj_r).length() < 0.03,
        "flipped tangent seam normal mismatch: obj_l={obj_l:?} obj_r={obj_r:?}"
    );
}
