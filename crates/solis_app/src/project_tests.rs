use std::path::{Path, PathBuf};

use solis_core::glam::{Vec2, Vec3, Vec4};
use solis_core::graph::{Node, SceneGraph, Transform};
use solis_core::physics_props::{
    BodyKind, ColliderKind, DeformProps, FractureProps, PhysicsProps, PinPreset,
};
use solis_core::scene::{Material, Mesh, Texture};
use solis_model::{Csg, Primitive, Xform};

use super::*;

pub(super) fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("solis_project_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn tri_mesh(name: &str, material: u32) -> Mesh {
    Mesh {
        name: name.to_owned(),
        positions: vec![Vec3::ZERO, Vec3::X, Vec3::new(0.1, 1.0, -0.3)],
        normals: Some(vec![Vec3::Z; 3]),
        uvs: Some(vec![Vec2::ZERO, Vec2::X, Vec2::new(0.25, 0.75)]),
        tangents: Some(vec![Vec4::new(1.0, 0.0, 0.0, -1.0); 3]),
        indices: vec![0, 1, 2],
        material,
    }
}

pub(super) fn sample(dir: &Path) -> Project {
    let mut gold = Material::principled("Gold", Vec3::new(1.0, 0.766, 0.336), 1.0, 0.27);
    gold.base_tex = Some(0);
    gold.normal_scale = 0.5;
    gold.absorption = Vec3::new(0.1, 0.2, 0.3);
    let mut glass = Material::principled("Glass", Vec3::ONE, 0.0, 0.05);
    glass.transmission = 1.0;
    glass.ior = 1.45;
    glass.emission = Vec3::new(0.0, 0.5, 2.0);
    glass.two_sided_emission = true;
    let mut mesh_b = tri_mesh("B", 1);
    mesh_b.normals = None;
    mesh_b.tangents = None;
    let orbit = Orbit {
        target: Vec3::new(0.5, 1.0, -2.0),
        yaw: 0.7,
        pitch: -0.3,
        distance: 4.25,
        vfov_deg: 35.0,
        ortho: false,
    };
    let nodes = vec![
        Node {
            name: "Sphere".into(),
            mesh: 0,
            material: 0,
            transform: Transform {
                position: Vec3::new(1.0, 2.0, 3.0),
                rotation_deg: Vec3::new(10.0, 20.0, 30.0),
                scale: Vec3::new(1.0, 2.0, 0.5),
            },
            visible: true,
            physics: sample_physics(),
        },
        Node {
            name: "Sphere.001".into(),
            mesh: 0,
            material: 1,
            transform: Transform::at(Vec3::NEG_Y),
            visible: false,
            physics: Default::default(),
        },
        Node {
            name: "Imported".into(),
            mesh: 1,
            material: 1,
            transform: Transform::default(),
            visible: true,
            physics: PhysicsProps {
                body: BodyKind::Static,
                collider: ColliderKind::Plane,
                ..Default::default()
            },
        },
    ];
    let graph = SceneGraph {
        meshes: vec![tri_mesh("Sphere", 0), mesh_b],
        nodes,
        materials: vec![gold, glass],
        textures: vec![Texture {
            name: "albedo".into(),
            width: 2,
            height: 1,
            srgb: true,
            rgba8: vec![255, 0, 0, 255, 0, 128, 255, 64],
        }],
        camera: orbit.camera(),
        environment: Vec3::new(0.05, 0.06, 0.07),
    };
    let csg = Csg::prim(Primitive::Sphere { radius: 0.5 }, Xform::default());
    Project {
        graph,
        mesh_csg: vec![Some(csg), None],
        mesh_sculpt: vec![None, None],
        orbit,
        env: Environment {
            hdri: Some(dir.join("hdri").join("studio.exr")),
            strength: 1.5,
            rotation_deg: 90.0,
            color: [0.05, 0.06, 0.07],
        },
        render: Render {
            exposure: -0.5,
            tonemap: "agx".into(),
            denoise: true,
            denoise_iterations: 3,
        },
        extras: ProjectExtras::default(),
    }
}

#[test]
fn save_load_round_trip() {
    let dir = std::path::absolute(temp_dir("roundtrip")).unwrap();
    let p = sample(&dir);
    let file = dir.join("scene.solis");
    save(&p, &file).unwrap();
    let back = load(&file).unwrap();
    assert_eq!(back.graph.nodes, p.graph.nodes);
    assert_eq!(back.graph.meshes, p.graph.meshes);
    assert_eq!(back.graph.materials, p.graph.materials);
    assert_eq!(back.graph.textures, p.graph.textures);
    assert_eq!(back.orbit, p.orbit);
    assert_eq!(back.env, p.env);
    assert_eq!(back.mesh_csg, p.mesh_csg);
    assert_eq!(back, p);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hdri_path_is_stored_relative() {
    let dir = std::path::absolute(temp_dir("relative")).unwrap();
    let json = to_json(&sample(&dir), &dir.join("a.solis")).unwrap();
    assert!(json.contains("\"hdri/studio.exr\""), "{json}");
    assert!(json.contains("\"format\": \"solis\""));
    assert!(json.contains(&format!("\"version\": {VERSION}")));
    let back = from_json(&json, &dir.join("a.solis")).unwrap();
    assert_eq!(back.env.hdri, Some(dir.join("hdri").join("studio.exr")));
}

#[test]
fn malformed_files_are_errors() {
    let f = Path::new("x.solis");
    assert!(from_json("", f).is_err());
    assert!(from_json("not json {", f).is_err());
    assert!(from_json("{\"format\":\"solis\"}", f).is_err());
    assert!(from_json("{\"format\":\"blend\",\"version\":1}", f).is_err());
    assert!(from_json("{\"format\":\"solis\",\"version\":1}", f).is_err());
    assert!(load(Path::new("definitely/missing/file.solis")).is_err());
}

#[test]
fn wrong_version_is_an_error() {
    let dir = temp_dir("version");
    let file = dir.join("v.solis");
    let json = to_json(&sample(&dir), &file).unwrap();
    let next = VERSION + 1;
    let future = json.replacen(
        &format!("\"version\": {VERSION}"),
        &format!("\"version\": {next}"),
        1,
    );
    let err = from_json(&future, &file).unwrap_err().to_string();
    assert!(err.contains(&format!("version {next}")), "{err}");
}

#[test]
fn version_1_files_still_load() {
    let dir = temp_dir("v1");
    let file = dir.join("v1.solis");
    let mut p = sample(&dir);
    for n in &mut p.graph.nodes {
        n.physics = PhysicsProps::default();
    }
    let json = to_json(&p, &file).unwrap();
    assert!(
        !json.contains("\"physics\""),
        "default physics must not be written"
    );
    let v1 = json.replacen(&format!("\"version\": {VERSION}"), "\"version\": 1", 1);
    let back = from_json(&v1, &file).unwrap();
    assert_eq!(back.graph.nodes, p.graph.nodes);
}

#[test]
fn physics_round_trip_v2() {
    let dir = temp_dir("phys");
    let file = dir.join("p.solis");
    let p = sample(&dir);
    let back = from_json(&to_json(&p, &file).unwrap(), &file).unwrap();
    assert_eq!(back.graph.nodes[0].physics, sample_physics());
    assert_eq!(back.graph.nodes[2].physics.collider, ColliderKind::Plane);
    assert_eq!(back.graph.nodes[2].physics.body, BodyKind::Static);
}

fn sample_physics() -> PhysicsProps {
    PhysicsProps {
        body: BodyKind::Dynamic,
        collider: ColliderKind::Sphere,
        mass: 2.5,
        density: 1800.0,
        friction: 0.7,
        restitution: 0.25,
        fracture: FractureProps {
            on_impact: true,
            shards: 12,
            seed: u64::MAX - 3,
            threshold: 4.5,
            interior_material: Some(1),
        },
        follow: Some("Leader".into()),
        deform: DeformProps::default(),
        fluid: Default::default(),
    }
}

#[test]
fn broken_references_are_errors() {
    let dir = temp_dir("refs");
    let file = dir.join("r.solis");
    let mut p = sample(&dir);
    p.graph.nodes[0].mesh = 7;
    assert!(from_json(&to_json(&p, &file).unwrap(), &file).is_err());
    let mut p = sample(&dir);
    p.graph.meshes[0].indices = vec![0, 1, 9];
    assert!(from_json(&to_json(&p, &file).unwrap(), &file).is_err());
    let mut p = sample(&dir);
    p.graph.materials[0].base_tex = Some(4);
    assert!(from_json(&to_json(&p, &file).unwrap(), &file).is_err());
    let json = to_json(&sample(&dir), &file).unwrap();
    let bad = json.replacen("\"principled\"", "\"plastic\"", 1);
    assert!(from_json(&bad, &file).is_err());
}

#[test]
fn base64_round_trip() {
    for n in 0..10u8 {
        let data: Vec<u8> = (0..n).map(|i| i.wrapping_mul(37)).collect();
        assert_eq!(codec::decode(&codec::encode(&data)).unwrap(), data);
    }
    assert!(codec::decode("a$==").is_err());
}

#[test]
fn drop_classification() {
    let k = |s: &str| classify(Path::new(s));
    assert_eq!(k("C:\\models\\chair.glb"), DropKind::Model);
    assert_eq!(k("scene.GLTF"), DropKind::Model);
    assert_eq!(k("sky.hdr"), DropKind::Environment);
    assert_eq!(k("Sky.EXR"), DropKind::Environment);
    assert_eq!(k("work/project.solis"), DropKind::Project);
    assert_eq!(k("photo.png"), DropKind::Unsupported);
    assert_eq!(k("noext"), DropKind::Unsupported);
}

#[test]
fn version_2_files_still_load() {
    let dir = temp_dir("v2");
    let file = dir.join("v2.solis");
    let p = sample(&dir);
    let json = to_json(&p, &file).unwrap();
    assert!(
        !json.contains("\"deform\""),
        "default deform must not be written"
    );
    let v2 = json.replacen(&format!("\"version\": {VERSION}"), "\"version\": 2", 1);
    let back = from_json(&v2, &file).unwrap();
    assert_eq!(back.graph.nodes, p.graph.nodes);
}

#[test]
fn cloth_props_round_trip_v3() {
    let dir = temp_dir("cloth");
    let file = dir.join("c.solis");
    let mut p = sample(&dir);
    let cloth = PhysicsProps {
        body: BodyKind::Cloth,
        mass: 0.4,
        friction: 0.6,
        deform: DeformProps {
            stretch_compliance: 2e-6,
            compression_compliance: 3e-4,
            bend_compliance: 35.0,
            pressure: 1.2,
            volume_compliance: 1e-4,
            thickness: 0.012,
            damping: 0.5,
            pin: PinPreset::TopEdge,
        },
        ..PhysicsProps::default()
    };
    p.graph.nodes[1].physics = cloth.clone();
    let json = to_json(&p, &file).unwrap();
    assert!(json.contains("\"top_edge\"") && json.contains("\"cloth\""));
    let back = from_json(&json, &file).unwrap();
    assert_eq!(back.graph.nodes[1].physics, cloth);
    let bad = json.replacen("\"top_edge\"", "\"middle\"", 1);
    assert!(from_json(&bad, &file).is_err());
}

#[test]
fn v6_subsystems_round_trip() {
    use solis_gamedev::SmartPreset;
    use solis_phys::{ColliderKind as Pk, DecomposeConfig, TriMesh};
    use solis_rig::{auto_skin, generate_starter_clips, RigPreset, Skeleton, SkinConfig};
    use solis_world::{BiomePreset, Heightfield, TerrainConfig};

    let dir = temp_dir("v6_extras");
    let file = dir.join("v6.solis");
    let mut p = sample(&dir);

    let mut ex = ProjectExtras {
        physics_world: Some(PhysicsWorldV6 {
            gravity: [0.0, -3.71, 0.0],
            substeps: 4,
            cloth_substeps: 12,
            wind_dir: [0.0, 0.0, 1.0],
            wind_strength: 5.5,
            wind_turbulence: 0.4,
        }),
        ..ProjectExtras::default()
    };

    // Rig + weights + starter clips
    let skel = Skeleton::auto_fit(&p.graph.meshes[0], RigPreset::Chain).unwrap();
    let (weights, _) = auto_skin(&p.graph.meshes[0], &skel, &SkinConfig::default()).unwrap();
    let clips = generate_starter_clips(&skel);
    ex.rigs.insert(
        0,
        crate::editor::rig::RigAsset {
            rest_mesh: 0,
            skeleton: skel,
            weights: Some(weights),
            morphs: None,
            clips,
            active_clip: 0,
            skin_mode: solis_rig::SkinMode::DualQuaternion,
            time: 0.25,
            custom_pose: None,
            sockets: vec![solis_rig::AttachmentSocket {
                name: "tip_socket".into(),
                joint: 0,
                local_offset: Transform::at(Vec3::new(0.0, 0.2, 0.0)),
            }],
            attachments: vec![crate::editor::rig::SocketAttachment {
                socket_name: "tip_socket".into(),
                child_node: 1,
            }],
        },
    );

    // Smart PBR stack
    ex.smart_stacks
        .insert(0, SmartPreset::WornSteel.build_stack());

    // GameDev lineage + collider
    ex.gamedev_high_source.insert(1, 0);
    let box_mesh = solis_core::primitives::oriented_box(
        "box",
        &solis_core::primitives::BoxSpec {
            center: Vec3::ZERO,
            half: Vec3::splat(0.5),
            yaw_deg: 0.0,
            open_bottom: false,
        },
        0,
    );
    let tm = TriMesh {
        positions: box_mesh.positions,
        indices: box_mesh.indices,
    };
    let (proxies, _) = solis_phys::generate_collision_proxies(
        "Crate",
        &tm,
        &DecomposeConfig {
            kind: Pk::Box,
            ..Default::default()
        },
    )
    .unwrap();
    ex.gamedev_colliders.insert(0, proxies);

    // World heightfield + prop proto + exclusion
    let hf = Heightfield::generate(&TerrainConfig {
        preset: BiomePreset::Alpine,
        width: 16,
        depth: 16,
        ..Default::default()
    });
    ex.world_heightfields.insert(1, hf);
    ex.world_prop_protos.insert(0);
    ex.world_blockout_exclusions
        .insert(1, [-4.0, -4.0, 4.0, 4.0]);

    // 3D PBR PaintCanvas + Render 2.0 state (Physical Sky, Analytic Light, DoF, PostProcess)
    let mut canvas = solis_gamedev::PaintCanvas::new_uniform(32, [0.4, 0.5, 0.6], 0.25, 0.55);
    canvas.albedo[0] = 240;
    canvas.metallic[0] = 220;
    canvas.height_map[0] = 210;
    canvas.touched[0] = 255;
    ex.paint_canvases.insert(0, canvas);
    let mut r2 = crate::editor::lights::Render2State {
        dof_enabled: true,
        dof_fstop: 1.8,
        dof_focus_dist: 1.75,
        firefly_clamp: 12.0,
        ..Default::default()
    };
    r2.sky.enabled = true;
    r2.sky.elevation_deg = 16.0;
    r2.analytic_lights.push(solis_gpu::AnalyticLight {
        name: "KeySpot".into(),
        kind: solis_gpu::AnalyticLightKind::Spot,
        intensity: 18.0,
        ..Default::default()
    });
    r2.post.bloom_strength = 0.45;
    r2.post.vignette = 0.3;
    ex.render2 = Some(r2);

    p.extras = ex;
    let json = to_json(&p, &file).unwrap();
    assert!(json.contains("\"v6\""));
    let back = from_json(&json, &file).unwrap();
    assert_eq!(back.extras.physics_world, p.extras.physics_world);
    assert_eq!(back.extras.rigs, p.extras.rigs);
    assert_eq!(back.extras.smart_stacks, p.extras.smart_stacks);
    assert_eq!(
        back.extras.gamedev_high_source,
        p.extras.gamedev_high_source
    );
    assert_eq!(back.extras.gamedev_colliders.len(), 1);
    assert_eq!(back.extras.world_heightfields, p.extras.world_heightfields);
    assert_eq!(back.extras.world_prop_protos, p.extras.world_prop_protos);
    assert_eq!(
        back.extras.world_blockout_exclusions,
        p.extras.world_blockout_exclusions
    );
    assert_eq!(back.extras.paint_canvases, p.extras.paint_canvases);
    assert_eq!(back.extras.render2, p.extras.render2);
    let _ = std::fs::remove_dir_all(&dir);
}
