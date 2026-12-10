//! Tests for `solis_world`: seed determinism, NaN/Inf-free hydraulic & thermal erosion,
//! splatmap weight normalization, Poisson-disk spacing/slope/grounding and blockout colliders.

use solis_phys::is_valid_convex_hull;
use solis_world::{
    bake_terrain_pbr, build_starter_prop, erode_heightfield, generate_level_blockout,
    generate_splatmap, scatter_on_terrain, BiomePreset, BlockoutConfig, BlockoutPreset,
    ErosionConfig, Heightfield, PropKind, ScatterConfig, SplatChannel, TerrainConfig,
    TerrainTexConfig,
};

#[test]
fn terrain_and_erosion_deterministic_and_finite() {
    let cfg = TerrainConfig {
        preset: BiomePreset::Alpine,
        seed: 42,
        width: 96,
        depth: 96,
        size_xz: [48.0, 48.0],
        height_scale: 14.0,
        ..Default::default()
    };
    let ecfg = ErosionConfig {
        seed: 77,
        droplets: 12_000,
        thermal_iterations: 20,
        ..Default::default()
    };

    let mut hf_a = Heightfield::generate(&cfg);
    let mut hf_b = Heightfield::generate(&cfg);
    let st_a = erode_heightfield(&mut hf_a, &ecfg);
    let st_b = erode_heightfield(&mut hf_b, &ecfg);

    assert_eq!(hf_a.heights, hf_b.heights);
    assert_eq!(hf_a.flow, hf_b.flow);
    assert!(st_a.mean_abs_delta > 0.0);
    assert_eq!(st_a, st_b);
    assert!(hf_a.heights.iter().all(|h| h.is_finite()));
    assert!(hf_a.flow.iter().all(|f| f.is_finite() && *f >= 0.0));
    assert!(hf_a.deposit.iter().all(|d| d.is_finite() && *d >= 0.0));

    let mesh = hf_a.to_mesh("Terrain", 1, 0);
    assert!(!mesh.positions.is_empty());
    assert_eq!(mesh.normals.as_ref().unwrap().len(), mesh.positions.len());
    assert_eq!(mesh.uvs.as_ref().unwrap().len(), mesh.positions.len());
    assert_eq!(mesh.tangents.as_ref().unwrap().len(), mesh.positions.len());
    for n in mesh.normals.as_ref().unwrap() {
        assert!(n.is_finite() && n.y > 0.0);
    }
}

#[test]
fn flat_terrain_erosion_has_no_nan_or_div_zero() {
    let mut hf = Heightfield {
        width: 32,
        depth: 32,
        size_xz: [32.0, 32.0],
        preset: BiomePreset::Highland,
        seed: 1,
        heights: vec![2.5; 32 * 32],
        flow: vec![0.0; 32 * 32],
        deposit: vec![0.0; 32 * 32],
    };
    let st = erode_heightfield(
        &mut hf,
        &ErosionConfig {
            droplets: 2000,
            thermal_iterations: 10,
            ..Default::default()
        },
    );
    assert!(hf.heights.iter().all(|h| h.is_finite()));
    assert!(st.mean_abs_delta.is_finite());
    let maps = bake_terrain_pbr(
        &hf,
        &TerrainTexConfig {
            width: 64,
            height: 64,
            ..Default::default()
        },
    );
    assert_eq!(maps.base_color.rgba8.len(), 64 * 64 * 4);
}

#[test]
fn splatmap_weights_sum_to_one_and_rgba_255() {
    let mut hf = Heightfield::generate(&TerrainConfig {
        preset: BiomePreset::Alpine,
        seed: 123,
        width: 64,
        depth: 64,
        ..Default::default()
    });
    erode_heightfield(
        &mut hf,
        &ErosionConfig {
            droplets: 5000,
            thermal_iterations: 10,
            ..Default::default()
        },
    );
    let splat = generate_splatmap(&hf, 128, 128);
    assert_eq!(splat.weights.len(), 128 * 128);
    for (i, w) in splat.weights.iter().enumerate() {
        let sum: f32 = w.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "texel {i} float weights sum = {sum}"
        );
        let px = &splat.texture.rgba8[i * 4..i * 4 + 4];
        let u8_sum: u32 = px.iter().map(|&b| u32::from(b)).sum();
        assert_eq!(u8_sum, 255, "texel {i} u8 channels {px:?} sum != 255");
    }
}

#[test]
fn poisson_scatter_respects_distance_slope_and_exact_grounding() {
    let mut hf = Heightfield::generate(&TerrainConfig {
        preset: BiomePreset::Highland,
        seed: 99,
        width: 96,
        depth: 96,
        size_xz: [60.0, 60.0],
        height_scale: 12.0,
        ..Default::default()
    });
    erode_heightfield(
        &mut hf,
        &ErosionConfig {
            droplets: 8000,
            thermal_iterations: 12,
            ..Default::default()
        },
    );
    let splat = generate_splatmap(&hf, 128, 128);
    let prop = build_starter_prop(PropKind::Boulder, 99);
    let min_dist = 3.0f32;
    let max_slope = 28.0f32;
    let excl = [-6.0f32, -6.0, 6.0, 6.0];
    let instances = scatter_on_terrain(
        &hf,
        Some(&splat),
        &ScatterConfig {
            seed: 555,
            min_distance: min_dist,
            max_count: 80,
            min_height_frac: 0.0,
            max_height_frac: 0.95,
            max_slope_deg: max_slope,
            biome_mask: Some(SplatChannel::Grass),
            min_biome_weight: 0.15,
            align_to_normal: 0.5,
            scale_range: [0.8, 1.2],
            sink_offset: 0.05,
            footprint_radius: prop.footprint_radius,
            mesh_min_y: 0.0,
            exclude_rects: vec![excl],
            existing_xz: Vec::new(),
        },
    );
    assert!(!instances.is_empty());

    for (i, inst) in instances.iter().enumerate() {
        assert!(inst.slope_deg <= max_slope + 0.01);
        let p = inst.transform.position;
        assert!(!(p.x >= excl[0] && p.x <= excl[2] && p.z >= excl[1] && p.z <= excl[3]));

        let (exact_y, _) = hf.sample_surface(p.x, p.z);
        assert!((inst.terrain_y - exact_y).abs() < 1e-4);
        // Grounded into terrain (base slightly sunk, never floating above exact_y).
        assert!(p.y <= exact_y - 0.01 && p.y > exact_y - 1.5);

        for (j, other) in instances.iter().enumerate() {
            if i == j {
                continue;
            }
            let dx = p.x - other.transform.position.x;
            let dz = p.z - other.transform.position.z;
            let d = (dx * dx + dz * dz).sqrt();
            assert!(
                d + 1e-4 >= min_dist,
                "pair ({i},{j}) violated min_dist: {d} < {min_dist}"
            );
        }
    }
}

#[test]
fn blockout_builds_snapped_meshes_and_valid_colliders() {
    let out = generate_level_blockout(
        &BlockoutConfig {
            preset: BlockoutPreset::Arena,
            seed: 7,
            grid_size: [7, 7],
            tile_size: 2.2,
            wall_height: 2.8,
            center_xz: [0.0, 0.0],
            base_y: 3.5,
            generate_colliders: true,
        },
        0,
    );
    assert!(out.meshes.len() >= 3);
    assert!(!out.colliders.is_empty());
    for col in &out.colliders {
        assert!(col.name.ends_with("-colonly"));
        assert!(is_valid_convex_hull(&col.hull, 1e-4));
    }
    for m in &out.meshes {
        let vol = signed_volume(&m.positions, &m.indices);
        assert!(
            vol > 0.0,
            "blockout mesh '{}' has inverted winding (vol={vol})",
            m.name
        );
    }
}

fn signed_volume(pos: &[glam::Vec3], idx: &[u32]) -> f32 {
    let mut sum = 0.0f32;
    for tri in idx.as_chunks::<3>().0 {
        let (a, b, c) = (
            pos[tri[0] as usize],
            pos[tri[1] as usize],
            pos[tri[2] as usize],
        );
        sum += a.dot(b.cross(c));
    }
    sum / 6.0
}

#[test]
fn starter_props_have_outward_winding_and_multipass_scatter_respects_existing() {
    for kind in PropKind::ALL {
        let asset = build_starter_prop(kind, 42);
        let vol = signed_volume(&asset.mesh.positions, &asset.mesh.indices);
        assert!(
            vol > 0.0,
            "prop {:?} has inward/degenerate winding (signed vol={vol})",
            kind
        );
    }

    let hf = Heightfield::generate(&TerrainConfig {
        preset: BiomePreset::Highland,
        seed: 7,
        width: 48,
        depth: 48,
        size_xz: [30.0, 30.0],
        ..Default::default()
    });
    // Pack multiple existing points into the exact same grid cell to verify bucketed lookup.
    let existing = vec![[0.0, 0.0], [0.2, 0.2], [-0.2, 0.2]];
    let instances = scatter_on_terrain(
        &hf,
        None,
        &ScatterConfig {
            seed: 12,
            min_distance: 2.5,
            max_count: 30,
            max_slope_deg: 60.0,
            existing_xz: existing.clone(),
            ..Default::default()
        },
    );
    assert!(!instances.is_empty());
    for inst in &instances {
        let p = inst.transform.position;
        for &[ex, ez] in &existing {
            let d = ((p.x - ex).powi(2) + (p.z - ez).powi(2)).sqrt();
            assert!(d + 1e-4 >= 2.5, "new prop overlapped existing point: d={d}");
        }
    }
}
