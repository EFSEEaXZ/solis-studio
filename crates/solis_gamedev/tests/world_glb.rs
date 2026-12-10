//! Roundtrip glTF 2.0 compliance tests for world export: eroded terrain + PBR textures,
//! `EXT_mesh_gpu_instancing` (`TRANSLATION`, `ROTATION`, `SCALE` accessors + `extensionsUsed`),
//! fallback node expansion and `-colonly` level colliders.

use serde_json::Value;
use solis_core::graph::Transform;
use solis_core::scene::Material;
use solis_gamedev::{export_world_glb, WorldGlbInput, WorldPropGroup, WorldStaticMesh};
use solis_phys::{is_valid_convex_hull, ConvexHull};
use solis_world::{
    bake_terrain_pbr, build_starter_prop, erode_heightfield, generate_level_blockout,
    scatter_on_terrain, BiomePreset, BlockoutConfig, BlockoutPreset, ErosionConfig, Heightfield,
    PropKind, ScatterConfig, TerrainConfig, TerrainTexConfig,
};

#[test]
fn world_glb_roundtrips_terrain_gpu_instancing_and_colonly() {
    let mut hf = Heightfield::generate(&TerrainConfig {
        preset: BiomePreset::Alpine,
        seed: 42,
        width: 48,
        depth: 48,
        size_xz: [40.0, 40.0],
        height_scale: 10.0,
        ..Default::default()
    });
    erode_heightfield(
        &mut hf,
        &ErosionConfig {
            droplets: 3000,
            thermal_iterations: 8,
            ..Default::default()
        },
    );
    let pbr = bake_terrain_pbr(
        &hf,
        &TerrainTexConfig {
            width: 128,
            height: 128,
            ..Default::default()
        },
    );
    let mut textures = pbr.as_textures().to_vec();
    let mut terrain_mat = Material::principled("TerrainMat", solis_core::glam::Vec3::ONE, 0.0, 0.9);
    pbr.apply_to_material(&mut terrain_mat, 0);
    let terrain_mesh = hf.to_mesh("Terrain", 1, 0);

    let blockout = generate_level_blockout(
        &BlockoutConfig {
            preset: BlockoutPreset::Arena,
            grid_size: [5, 5],
            tile_size: 2.0,
            base_y: hf.sample_surface(0.0, 0.0).0,
            ..Default::default()
        },
        1,
    );
    let block_tex_slot = textures.len() as u32;
    textures.push(blockout.texture.clone());
    let mut block_mat = blockout.material.clone();
    block_mat.base_tex = Some(block_tex_slot);

    let mut boulder = build_starter_prop(PropKind::Boulder, 42);
    let b_tex_slot = textures.len() as u32;
    textures.append(&mut boulder.textures);
    boulder.material.base_tex = Some(b_tex_slot);

    let instances = scatter_on_terrain(
        &hf,
        Some(&pbr.splatmap),
        &ScatterConfig {
            seed: 99,
            min_distance: 2.5,
            max_count: 24,
            exclude_rects: vec![blockout.exclusion_rect],
            ..Default::default()
        },
    );
    assert!(!instances.is_empty());

    let static_meshes: Vec<WorldStaticMesh<'_>> = std::iter::once(WorldStaticMesh {
        name: "Terrain".to_owned(),
        mesh: &terrain_mesh,
        material: &terrain_mat,
        transform: Transform::default(),
    })
    .chain(blockout.meshes.iter().map(|m| WorldStaticMesh {
        name: m.name.clone(),
        mesh: m,
        material: &block_mat,
        transform: Transform::default(),
    }))
    .collect();

    let inst_transforms: Vec<Transform> = instances.iter().map(|i| i.transform).collect();
    let glb_inst = export_world_glb(&WorldGlbInput {
        static_meshes: static_meshes.clone_vec(),
        prop_groups: vec![WorldPropGroup {
            name: "Boulder".to_owned(),
            mesh: &boulder.mesh,
            material: &boulder.material,
            instances: inst_transforms.clone(),
        }],
        colliders: &blockout.colliders,
        textures: &textures,
        camera: None,
        use_gpu_instancing: true,
    })
    .unwrap();

    // Parse raw glTF JSON chunk to verify EXT_mesh_gpu_instancing + bufferView.target absence.
    let json_len = u32::from_le_bytes(glb_inst[12..16].try_into().unwrap()) as usize;
    let json_slice = &glb_inst[20..20 + json_len];
    let root: Value = serde_json::from_slice(json_slice).unwrap();
    let used = root["extensionsUsed"].as_array().unwrap();
    assert!(used
        .iter()
        .any(|v| v.as_str() == Some("EXT_mesh_gpu_instancing")));

    let inst_node = root["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|n| n["name"].as_str() == Some("Boulder_Instances"))
        .unwrap();
    let attrs = &inst_node["extensions"]["EXT_mesh_gpu_instancing"]["attributes"];
    for key in ["TRANSLATION", "ROTATION", "SCALE"] {
        let acc_idx = attrs[key].as_u64().unwrap() as usize;
        let acc = &root["accessors"][acc_idx];
        assert_eq!(acc["count"].as_u64().unwrap(), inst_transforms.len() as u64);
        let bv_idx = acc["bufferView"].as_u64().unwrap() as usize;
        assert!(
            root["bufferViews"][bv_idx].get("target").is_none(),
            "EXT_mesh_gpu_instancing bufferView must not set target"
        );
    }

    let (doc, buffers, images) = gltf::import_slice(&glb_inst).unwrap();
    assert!(images.len() >= 5);
    let col_nodes: Vec<_> = doc
        .nodes()
        .filter(|n| n.name().is_some_and(|nm| nm.ends_with("-colonly")))
        .collect();
    assert_eq!(col_nodes.len(), blockout.colliders.len());
    for cn in col_nodes {
        let prim = cn.mesh().unwrap().primitives().next().unwrap();
        let pts: Vec<_> = prim
            .reader(|b| Some(&buffers[b.index()].0))
            .read_positions()
            .unwrap()
            .map(glam::Vec3::from)
            .collect();
        let hull = ConvexHull::from_points(&pts).unwrap();
        assert!(is_valid_convex_hull(&hull, 1e-4));
    }

    // Also test fallback expansion mode (`use_gpu_instancing: false`).
    let glb_flat = export_world_glb(&WorldGlbInput {
        static_meshes: static_meshes.clone_vec(),
        prop_groups: vec![WorldPropGroup {
            name: "Boulder".to_owned(),
            mesh: &boulder.mesh,
            material: &boulder.material,
            instances: inst_transforms.clone(),
        }],
        colliders: &blockout.colliders,
        textures: &textures,
        camera: None,
        use_gpu_instancing: false,
    })
    .unwrap();
    let (doc_flat, _, _) = gltf::import_slice(&glb_flat).unwrap();
    let spawned = doc_flat
        .nodes()
        .filter(|n| n.name().is_some_and(|nm| nm.starts_with("Boulder_")))
        .count();
    assert_eq!(spawned, inst_transforms.len());
}

trait CloneVec<'a> {
    fn clone_vec(&self) -> Vec<WorldStaticMesh<'a>>;
}

impl<'a> CloneVec<'a> for Vec<WorldStaticMesh<'a>> {
    fn clone_vec(&self) -> Vec<WorldStaticMesh<'a>> {
        self.iter()
            .map(|s| WorldStaticMesh {
                name: s.name.clone(),
                mesh: s.mesh,
                material: s.material,
                transform: s.transform,
            })
            .collect()
    }
}
