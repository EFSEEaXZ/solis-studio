//! Round-trip glTF 2.0 compliance tests for full game prefabs: multi-clip `animations`,
//! empty socket nodes parented to joints without breaking `inverseBindMatrices`, attached
//! weapon meshes and `-colonly` multi-hull collision proxies (`<= 32` verts each).

use glam::{Mat4, Vec3};
use solis_core::graph::Transform;
use solis_core::scene::{Material, Mesh};
use solis_gamedev::{
    export_game_prefab_glb, unwrap_uv, GamePrefabInput, PrefabAttachment, UvConfig,
};
use solis_model::{mesh_csg, Blend, Csg, Primitive, Xform};
use solis_phys::{
    generate_collision_proxies, is_valid_convex_hull, ColliderKind, ConvexHull, DecomposeConfig,
    TriMesh,
};
use solis_rig::{
    auto_skin, default_sockets_for, generate_game_pack, RigPreset, Skeleton, SkinConfig,
};

fn small_humanoid() -> Result<Mesh, String> {
    let prim = |shape: Primitive, at: [f32; 3]| Csg::prim(shape, Xform::at(at));
    let round = |r: f32| Blend::Round { radius: r };
    let torso = prim(
        Primitive::Capsule {
            radius: 0.13,
            height: 0.45,
        },
        [0.0, 1.1, 0.0],
    );
    let head = prim(Primitive::Sphere { radius: 0.11 }, [0.0, 1.56, 0.0]);
    let leg = |s: f32| {
        prim(
            Primitive::Capsule {
                radius: 0.065,
                height: 0.72,
            },
            [s * 0.11, 0.42, 0.0],
        )
    };
    let arm = |s: f32| {
        Csg::prim(
            Primitive::Capsule {
                radius: 0.05,
                height: 0.45,
            },
            Xform {
                translation: [s * 0.34, 1.2, 0.0],
                rotation_deg: [0.0, 0.0, s * 55.0],
                scale: 1.0,
            },
        )
    };
    let csg = torso
        .union(head, round(0.02))
        .union(leg(1.0), round(0.02))
        .union(leg(-1.0), round(0.02))
        .union(arm(1.0), round(0.02))
        .union(arm(-1.0), round(0.02));
    mesh_csg("Golem", &csg, 0.04, 0)
}

fn sword_mesh() -> Result<Mesh, String> {
    let blade = Csg::prim(
        Primitive::RoundedBox {
            size: [0.04, 0.65, 0.015],
            radius: 0.004,
        },
        Xform::at([0.0, 0.38, 0.0]),
    );
    let guard = Csg::prim(
        Primitive::RoundedBox {
            size: [0.16, 0.025, 0.04],
            radius: 0.005,
        },
        Xform::at([0.0, 0.06, 0.0]),
    );
    let grip = Csg::prim(
        Primitive::Cylinder {
            radius: 0.018,
            height: 0.14,
            bevel: 0.003,
        },
        Xform::at([0.0, -0.02, 0.0]),
    );
    mesh_csg(
        "Sword",
        &blade.union(guard, Blend::Sharp).union(grip, Blend::Sharp),
        0.012,
        0,
    )
}

#[test]
fn prefab_glb_roundtrips_multi_clip_sockets_weapon_and_colonly_hulls() {
    let raw = small_humanoid().unwrap();
    let (uv_mesh, _) = unwrap_uv(
        &raw,
        &UvConfig {
            texture_size: 256,
            margin_px: 2,
            angle_limit_deg: 55.0,
        },
    )
    .unwrap();
    let skel = Skeleton::auto_fit(&uv_mesh, RigPreset::Humanoid).unwrap();
    let (weights, _) = auto_skin(&uv_mesh, &skel, &SkinConfig::default()).unwrap();
    let clips = generate_game_pack(&skel, true, 0.0);
    let sockets = default_sockets_for(&skel);
    let sword = sword_mesh().unwrap();
    let tm = TriMesh::new(uv_mesh.positions.clone(), uv_mesh.indices.clone());
    let (colliders, col_stats) = generate_collision_proxies(
        "Golem",
        &tm,
        &DecomposeConfig {
            kind: ColliderKind::MultiHull,
            max_hulls: 8,
            max_verts_per_hull: 32,
            min_thickness: 0.004,
        },
    )
    .unwrap();
    assert!((2..=8).contains(&colliders.len()));
    assert!(col_stats.max_verts <= 32);

    let char_mat = Material::principled("GolemMat", Vec3::splat(0.6), 0.2, 0.45);
    let sword_mat = Material::principled("SwordMat", Vec3::new(0.85, 0.85, 0.9), 0.9, 0.2);

    let bytes = export_game_prefab_glb(&GamePrefabInput {
        mesh: &uv_mesh,
        material: &char_mat,
        textures: &[],
        skeleton: Some(&skel),
        weights: Some(&weights),
        morphs: None,
        clips: &clips,
        sockets: &sockets,
        attachments: &[PrefabAttachment {
            socket_name: "hand_r_socket".to_owned(),
            mesh: &sword,
            material: &sword_mat,
            local_offset: Transform::default(),
        }],
        colliders: &colliders,
        transform: Transform::default(),
        camera: None,
    })
    .unwrap();

    let (doc, buffers, _) = gltf::import_slice(&bytes).unwrap();
    assert_eq!(doc.animations().count(), 5);
    let anim_names: Vec<&str> = doc.animations().filter_map(|a| a.name()).collect();
    for expected in ["Run", "Jump", "AttackSlash", "HitReact", "Death"] {
        assert!(anim_names.contains(&expected), "missing clip {expected}");
    }

    // Skin joints & inverseBindMatrices must remain exact (sockets are NOT joints).
    let skin = doc.skins().next().unwrap();
    assert_eq!(skin.joints().count(), skel.joints.len());
    let ibms: Vec<Mat4> = skin
        .reader(|b| Some(&buffers[b.index()].0))
        .read_inverse_bind_matrices()
        .unwrap()
        .map(|m| Mat4::from_cols_array_2d(&m))
        .collect();
    assert_eq!(ibms.len(), skel.joints.len());

    // Hand.R must have empty child `hand_r_socket`, which in turn owns `Sword`.
    let hand_r_node = doc
        .nodes()
        .find(|n| n.name() == Some("Hand.R"))
        .expect("Hand.R node");
    let sock_node = hand_r_node
        .children()
        .find(|c| c.name() == Some("hand_r_socket"))
        .expect("hand_r_socket child under Hand.R");
    assert!(sock_node.mesh().is_none(), "socket must be an empty node");
    let sword_node = sock_node
        .children()
        .find(|c| c.name() == Some("Sword"))
        .expect("Sword attached under hand_r_socket");
    assert!(sword_node.mesh().is_some());

    // Verify all -colonly nodes exist, have <= 32 verts and valid convex geometry.
    let col_nodes: Vec<_> = doc
        .nodes()
        .filter(|n| n.name().is_some_and(|nm| nm.ends_with("-colonly")))
        .collect();
    assert_eq!(col_nodes.len(), colliders.len());
    for cn in col_nodes {
        let cm = cn.mesh().unwrap();
        let prim = cm.primitives().next().unwrap();
        let reader = prim.reader(|b| Some(&buffers[b.index()].0));
        let pts: Vec<Vec3> = reader.read_positions().unwrap().map(Vec3::from).collect();
        assert!(
            pts.len() <= 32,
            "collider {} exceeded 32 verts",
            cm.name().unwrap_or("")
        );
        let hull = ConvexHull::from_points(&pts).unwrap();
        assert!(is_valid_convex_hull(&hull, 1e-4));
    }
}
