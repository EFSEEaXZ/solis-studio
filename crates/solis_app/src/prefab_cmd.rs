//! `solis prefab-asset`: reproducible headless game-prefab pipeline (Auto-UV + Smart PBR +
//! Auto-Rig + Bone-Heat Skin + CSG Sword on `hand_r_socket` + IK-baked Game Pack with
//! Foot-Lock + Multi-Hull `-colonly` colliders + `.glb` export + 2x2 contact sheet +
//! collider wireframe/shell preview).

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use solis_core::glam::Vec3;
use solis_core::graph::{Node, Transform};
use solis_core::scene::{Camera, Material, Mesh, Scene};
use solis_core::tonemap::resolve_rgba8;
use solis_gamedev::{
    bake_maps, bake_smart_textures, unwrap_uv, BakeConfig, SmartPreset, SmartTexConfig, UvConfig,
};
use solis_gpu::{read_vec4, Denoiser, GpuContext, PathTracer};
use solis_model::{mesh_csg, Blend, Csg, Primitive, Xform};
use solis_phys::{ColliderKind, CollisionProxy, DecomposeConfig};
use solis_rig::{skin_mesh, SkinConfig, SkinMode};

use crate::cli::RenderOpts;
use crate::editor::Editor;
use crate::headless::save_rgba;
use crate::scenes::{apply_env, load_scene_for};

#[derive(Debug, Clone, PartialEq)]
pub struct PrefabAssetOpts {
    pub node: Option<String>,
    pub smart_preset: SmartPreset,
    pub collider_kind: ColliderKind,
    pub max_hulls: usize,
    pub max_verts: usize,
    pub foot_lock: bool,
    pub ground_y: f32,
    pub resolution: u32,
    pub samples: u32,
    pub output: PathBuf,
    pub contact_sheet: Option<PathBuf>,
    pub collider_preview: Option<PathBuf>,
    pub posed_glb: Option<PathBuf>,
    pub anim_dir: Option<PathBuf>,
}

fn pick_mesh(scene: &Scene, name: Option<&str>) -> Result<usize> {
    if let Some(n) = name {
        scene
            .meshes
            .iter()
            .position(|m| m.name == n)
            .with_context(|| format!("no mesh named '{n}'"))
    } else {
        scene
            .meshes
            .iter()
            .enumerate()
            .max_by_key(|(_, m)| m.indices.len())
            .map(|(i, _)| i)
            .context("scene has no meshes")
    }
}

/// Builds a stylized CSG sword whose grip is centred at `(0, 0, 0)` and blade extends along `+Y`.
fn build_csg_sword() -> Csg {
    let grip = Csg::prim(
        Primitive::Cylinder {
            radius: 0.017,
            height: 0.16,
            bevel: 0.004,
        },
        Xform::at([0.0, 0.0, 0.0]),
    );
    let pommel = Csg::prim(
        Primitive::Sphere { radius: 0.026 },
        Xform::at([0.0, -0.09, 0.0]),
    );
    let guard = Csg::prim(
        Primitive::RoundedBox {
            size: [0.16, 0.026, 0.042],
            radius: 0.006,
        },
        Xform::at([0.0, 0.085, 0.0]),
    );
    let blade = Csg::prim(
        Primitive::RoundedBox {
            size: [0.044, 0.62, 0.014],
            radius: 0.004,
        },
        Xform::at([0.0, 0.40, 0.0]),
    );
    let tip = Csg::prim(
        Primitive::Cone {
            radius: 0.022,
            height: 0.09,
            top_radius: 0.002,
        },
        Xform::at([0.0, 0.74, 0.0]),
    );
    grip.union(pommel, Blend::Round { radius: 0.004 })
        .union(guard, Blend::Round { radius: 0.005 })
        .union(blade, Blend::Sharp)
        .union(tip, Blend::Sharp)
}

fn render_phases_sheet(
    ctx: &GpuContext,
    ed: &mut Editor,
    rig_node: usize,
    opts: &RenderOpts,
    samples: u32,
    out_png: &Path,
) -> Result<()> {
    let phases = [
        ("Run", 0.25f32),
        ("AttackSlash", 0.28f32),
        ("AttackSlash", 0.48f32),
        ("Jump", 0.46f32),
    ];
    let (w, h) = (opts.width, opts.height);
    let mut frames: Vec<Vec<u8>> = Vec::with_capacity(4);

    for (clip_name, ph) in phases {
        let asset = ed.rig_asset(rig_node).context("rig missing")?.clone();
        let clip_idx = asset
            .clips
            .iter()
            .position(|c| c.name == clip_name)
            .with_context(|| format!("missing clip '{clip_name}'"))?;
        let t = ph * asset.clips[clip_idx].duration;
        ed.set_rig_time(
            rig_node,
            Some(clip_idx),
            t,
            Some(SkinMode::DualQuaternion),
            None,
        )
        .map_err(|e| anyhow!(e))?;

        let mut scene = ed.graph.bake();
        scene.camera = Camera {
            position: Vec3::new(1.32, 1.12, 2.38),
            target: Vec3::new(0.0, 0.90, 0.0),
            up: Vec3::Y,
            vfov_deg: 36.0,
        };
        let mut tracer = PathTracer::new(ctx, &scene, w, h, opts.max_bounces)?;
        apply_env(ctx, &mut tracer, opts)?;
        tracer.set_sampler(opts.sampler);
        let mut done = 0u32;
        while done < samples {
            let step = (samples - done).min(8);
            tracer.render_samples(ctx, step)?;
            done += step;
        }
        let accum = tracer.read_accum(ctx)?;
        frames.push(resolve_rgba8(&accum, opts.exposure, opts.tonemap));
    }

    let (gw, gh) = (w * 2, h * 2);
    let mut grid = vec![0u8; (gw * gh * 4) as usize];
    for (idx, frame) in frames.iter().enumerate() {
        let ox = (idx as u32 % 2) * w;
        let oy = (idx as u32 / 2) * h;
        for y in 0..h {
            let src_off = (y * w * 4) as usize;
            let dst_off = (((oy + y) * gw + ox) * 4) as usize;
            grid[dst_off..dst_off + (w * 4) as usize]
                .copy_from_slice(&frame[src_off..src_off + (w * 4) as usize]);
        }
    }
    save_rgba(out_png, &grid, gw, gh)?;
    Ok(())
}

fn push_edge_strut(
    positions: &mut Vec<Vec3>,
    indices: &mut Vec<u32>,
    a: Vec3,
    b: Vec3,
    radius: f32,
) {
    let dir = b - a;
    let len = dir.length();
    if len < 1e-5 {
        return;
    }
    let axis = dir / len;
    let up = if axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let u = axis.cross(up).normalize_or(Vec3::X) * radius;
    let v = axis.cross(u).normalize_or(Vec3::Z) * radius;
    let base = positions.len() as u32;
    positions.extend_from_slice(&[a + u, a + v, a - u, a - v, b + u, b + v, b - u, b - v]);
    for s in 0..4u32 {
        let s1 = (s + 1) % 4;
        indices.extend_from_slice(&[
            base + s,
            base + 4 + s,
            base + 4 + s1,
            base + s,
            base + 4 + s1,
            base + s1,
        ]);
    }
}

fn hull_tint(idx: usize) -> Vec3 {
    const PALETTE: [[f32; 3]; 8] = [
        [0.25, 0.85, 0.55],
        [0.35, 0.72, 0.95],
        [0.95, 0.68, 0.25],
        [0.85, 0.40, 0.78],
        [0.55, 0.90, 0.35],
        [0.92, 0.42, 0.38],
        [0.45, 0.55, 0.95],
        [0.92, 0.85, 0.35],
    ];
    Vec3::from(PALETTE[idx % PALETTE.len()])
}

fn render_collider_preview(
    ctx: &GpuContext,
    ed: &Editor,
    rig_node: usize,
    colliders: &[CollisionProxy],
    opts: &RenderOpts,
    samples: u32,
    out_png: &Path,
) -> Result<()> {
    let mut viz = ed.graph.bake();
    let world_xform = ed.graph.nodes[rig_node].transform.matrix();

    // Add translucent colored hull shells + bright wireframe edge struts over the character.
    let (mut wp, mut wi) = (Vec::new(), Vec::new());
    for (ci, proxy) in colliders.iter().enumerate() {
        let mat_id = viz.materials.len() as u32;
        let mut shell = Material::principled(&proxy.name, hull_tint(ci), 0.0, 0.22);
        shell.transmission = 0.76;
        shell.ior = 1.04;
        viz.materials.push(shell);

        let pos: Vec<Vec3> = proxy
            .mesh
            .positions
            .iter()
            .map(|&p| world_xform.transform_point3(p))
            .collect();
        viz.meshes.push(Mesh::new(
            &proxy.name,
            pos,
            None,
            proxy.mesh.indices.clone(),
            mat_id,
        ));

        for e in &proxy.hull.edges {
            if let (Some(&va), Some(&vb)) = (
                proxy.hull.vertices.get(e.a as usize),
                proxy.hull.vertices.get(e.b as usize),
            ) {
                push_edge_strut(
                    &mut wp,
                    &mut wi,
                    world_xform.transform_point3(va),
                    world_xform.transform_point3(vb),
                    0.0028,
                );
            }
        }
    }
    if !wi.is_empty() {
        let wire_mat = viz.materials.len() as u32;
        viz.materials.push(Material::principled(
            "ColliderWire",
            Vec3::new(0.15, 0.95, 0.55),
            0.2,
            0.3,
        ));
        viz.meshes
            .push(Mesh::new("ColliderEdges", wp, None, wi, wire_mat));
    }

    viz.camera = Camera {
        position: Vec3::new(1.35, 1.12, 2.35),
        target: Vec3::new(0.0, 0.88, 0.0),
        up: Vec3::Y,
        vfov_deg: 36.0,
    };
    let (w, h) = (opts.width, opts.height);
    let mut tracer = PathTracer::new(ctx, &viz, w, h, opts.max_bounces)?;
    apply_env(ctx, &mut tracer, opts)?;
    tracer.set_sampler(opts.sampler);
    let mut done = 0u32;
    while done < samples {
        let step = (samples - done).min(8);
        tracer.render_samples(ctx, step)?;
        done += step;
    }
    let accum = tracer.read_accum(ctx)?;
    let rgba = resolve_rgba8(&accum, opts.exposure, opts.tonemap);
    save_rgba(out_png, &rgba, w, h)?;
    Ok(())
}

pub fn run(opts: &RenderOpts, p: &PrefabAssetOpts) -> Result<()> {
    let ctx = GpuContext::headless()?;
    let scene = load_scene_for(opts)?;
    let mesh_idx = pick_mesh(&scene, p.node.as_deref())?;
    let mut ed = Editor::new(scene);

    // 1. UV unwrap + GPU bake + Smart Material on the character mesh.
    let res = p.resolution.clamp(128, 2048);
    let _ = ed
        .unwrap_node_uv(
            mesh_idx,
            &UvConfig {
                texture_size: res,
                margin_px: 4,
                angle_limit_deg: 52.0,
            },
        )
        .map_err(|e| anyhow!(e))?;
    let high_mesh = ed.graph.meshes[ed
        .gamedev
        .high_source
        .get(&ed.graph.nodes[mesh_idx].mesh)
        .copied()
        .unwrap_or(ed.graph.nodes[mesh_idx].mesh)]
    .clone();
    let low_mesh = ed.graph.meshes[ed.graph.nodes[mesh_idx].mesh].clone();
    let baked = bake_maps(
        &ctx,
        &high_mesh,
        &low_mesh,
        &BakeConfig {
            width: res,
            height: res,
            ao_samples: 32,
            margin_px: 4,
            supersample: 2,
            ..Default::default()
        },
    )?;
    let mut stack = p.smart_preset.build_stack();
    stack.apply_knobs(1.0, 0.9, 1.0);
    let smart = bake_smart_textures(
        &ctx,
        &low_mesh,
        Some(&baked),
        &stack,
        &SmartTexConfig {
            width: res,
            height: res,
            margin_px: 4,
        },
    )?;
    ed.apply_smart_pbr_to_viewport(mesh_idx, smart)
        .map_err(|e| anyhow!(e))?;

    // 2. Add CSG Sword node with metallic steel material.
    let sword_csg = build_csg_sword();
    let sword_raw = mesh_csg("Sword", &sword_csg, 0.008, 0).map_err(|e| anyhow!(e))?;
    let (sword_uv, _) = unwrap_uv(
        &sword_raw,
        &UvConfig {
            texture_size: 256,
            margin_px: 2,
            angle_limit_deg: 55.0,
        },
    )
    .map_err(|e| anyhow!(e))?;
    let sword_mat_id = ed.graph.materials.len() as u32;
    ed.graph.materials.push(Material::principled(
        "SwordSteel",
        Vec3::new(0.82, 0.85, 0.90),
        0.92,
        0.20,
    ));
    let mut sword_mesh = sword_uv;
    sword_mesh.material = sword_mat_id;
    let sword_slot = ed.graph.meshes.len();
    ed.graph.meshes.push(sword_mesh);
    let sword_node = ed.graph.nodes.len();
    ed.graph.nodes.push(Node {
        name: "Sword".to_owned(),
        mesh: sword_slot,
        material: sword_mat_id,
        transform: Transform::default(),
        visible: true,
        physics: Default::default(),
    });

    // 3. Auto-Rig + Bone-Heat Skin + Socket Attachment + Game Pack + Colliders.
    ed.auto_rig_node(mesh_idx, solis_rig::RigPreset::Humanoid)
        .map_err(|e| anyhow!(e))?;
    ed.skin_rig_node(mesh_idx, &SkinConfig::default())
        .map_err(|e| anyhow!(e))?;
    ed.attach_to_rig_socket(
        mesh_idx,
        "hand_r_socket",
        sword_node,
        Some(Transform {
            position: Vec3::new(0.0, 0.0, 0.02),
            rotation_deg: Vec3::new(72.0, 0.0, 0.0),
            scale: Vec3::ONE,
        }),
    )
    .map_err(|e| anyhow!(e))?;

    let baked_clips = ed
        .bake_rig_game_pack(mesh_idx, &[], p.foot_lock, p.ground_y)
        .map_err(|e| anyhow!(e))?;
    let col_stats = ed
        .generate_node_colliders(
            mesh_idx,
            &DecomposeConfig {
                kind: p.collider_kind,
                max_hulls: p.max_hulls.clamp(2, 16),
                max_verts_per_hull: p.max_verts.clamp(8, 128),
                ..Default::default()
            },
        )
        .map_err(|e| anyhow!(e))?;

    // 4. Export full prefab .glb.
    let aspect = opts.width as f32 / opts.height.max(1) as f32;
    let glb_bytes = ed
        .export_game_prefab(mesh_idx, &p.output, true, true, true, aspect)
        .map_err(|e| anyhow!(e))?;

    // Measure minimum foot joint Y in world space across Run, AttackSlash, Jump.
    let asset_ref = ed.rig_asset(mesh_idx).context("rig missing")?.clone();
    let rig_world = ed.graph.nodes[mesh_idx].transform.matrix();
    let fl_j = asset_ref.skeleton.find_joint("Foot.L").unwrap_or(0);
    let fr_j = asset_ref.skeleton.find_joint("Foot.R").unwrap_or(0);
    let mut min_foot_y = f32::MAX;
    for cname in ["Run", "AttackSlash", "Jump"] {
        if let Some(clip) = asset_ref.clips.iter().find(|c| c.name == cname) {
            for s in 0..=16 {
                let pose = clip.sample(&asset_ref.skeleton, clip.duration * s as f32 / 16.0);
                let wp = asset_ref.skeleton.world_pose_positions(&pose);
                min_foot_y = min_foot_y
                    .min(rig_world.transform_point3(wp[fl_j]).y)
                    .min(rig_world.transform_point3(wp[fr_j]).y);
            }
        }
    }

    // 5. Render collider preview first while character is in rest pose, then 2x2 phase sheet.
    if let Some(col_png) = &p.collider_preview {
        let rest_pose = asset_ref.skeleton.rest_pose();
        if let Some(w) = &asset_ref.weights {
            let rest_mesh = &ed.graph.meshes[asset_ref.rest_mesh];
            let posed = skin_mesh(
                rest_mesh,
                &asset_ref.skeleton,
                w,
                &rest_pose,
                SkinMode::DualQuaternion,
            )
            .map_err(|e| anyhow!(e))?;
            let slot = ed.graph.nodes[mesh_idx].mesh;
            ed.graph.meshes[slot] = posed;
        }
        let cols = ed.node_colliders(mesh_idx).unwrap_or(&[]).to_vec();
        render_collider_preview(&ctx, &ed, mesh_idx, &cols, opts, p.samples, col_png)?;
    }
    if let Some(sheet_png) = &p.contact_sheet {
        render_phases_sheet(&ctx, &mut ed, mesh_idx, opts, p.samples, sheet_png)?;
    }
    if let Some(posed_path) = &p.posed_glb {
        let atk_ci = asset_ref.clips.iter().position(|c| c.name == "AttackSlash");
        if let Some(ci) = atk_ci {
            let dur = asset_ref.clips[ci].duration;
            let _ = ed.set_rig_time(
                mesh_idx,
                Some(ci),
                dur * 0.48,
                Some(SkinMode::DualQuaternion),
                None,
            );
        }
        if let Some(parent) = posed_path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let aspect = opts.width as f32 / opts.height.max(1) as f32;
        let bytes = solis_gamedev::export_scene_glb(&ed.graph, aspect).map_err(|e| anyhow!(e))?;
        std::fs::write(posed_path, bytes)?;
    }
    if let Some(anim_dir) = &p.anim_dir {
        std::fs::create_dir_all(anim_dir)?;
        let run_ci = asset_ref.clips.iter().position(|c| c.name == "Run");
        let atk_ci = asset_ref.clips.iter().position(|c| c.name == "AttackSlash");
        let total_frames = 210u32;
        for f in 0..total_frames {
            let u = f as f32 / (total_frames - 1) as f32;
            let (ci, t) = if f < 90 {
                let d = run_ci.map_or(1.0, |i| asset_ref.clips[i].duration);
                (run_ci, (f as f32 / 89.0) * d)
            } else {
                let d = atk_ci.map_or(1.0, |i| asset_ref.clips[i].duration);
                (atk_ci, ((f - 90) as f32 / 119.0) * d)
            };
            if let Some(c) = ci {
                let _ = ed.set_rig_time(mesh_idx, Some(c), t, Some(SkinMode::DualQuaternion), None);
            }
            let ang = (36.0 + u * 64.0).to_radians();
            let dist = 2.55 - 0.35 * u;
            let cam = Camera {
                position: Vec3::new(ang.cos() * dist, 1.22 - 0.12 * u, ang.sin() * dist),
                target: Vec3::new(0.0, 0.90, 0.0),
                up: Vec3::Y,
                vfov_deg: 34.0,
            };
            let mut s = ed.graph.bake();
            s.camera = cam;
            let mut tracer = PathTracer::new(&ctx, &s, opts.width, opts.height, opts.max_bounces)?;
            apply_env(&ctx, &mut tracer, opts)?;
            tracer.set_sampler(opts.sampler);
            tracer.set_seed(f);
            while tracer.samples() < p.samples {
                let step = (p.samples - tracer.samples()).min(8);
                tracer.render_samples(&ctx, step)?;
            }
            let dn = Denoiser::new(&ctx, &tracer, 5)?;
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            dn.encode(&mut enc);
            ctx.queue.submit([enc.finish()]);
            let rgba = resolve_rgba8(&read_vec4(&ctx, dn.output())?, opts.exposure, opts.tonemap);
            save_rgba(
                &anim_dir.join(format!("frame_{f:04}.png")),
                &rgba,
                opts.width,
                opts.height,
            )?;
        }
    }

    let report = serde_json::json!({
        "node": ed.graph.nodes[mesh_idx].name,
        "smart_preset": p.smart_preset.name(),
        "baked_clips": baked_clips,
        "total_clips": asset_ref.clips.len(),
        "sockets": asset_ref.sockets.iter().map(|s| &s.name).collect::<Vec<_>>(),
        "attachments": asset_ref.attachments.len(),
        "collider_kind": col_stats.kind.label(),
        "collider_hulls": col_stats.hull_count,
        "collider_max_verts": col_stats.max_verts,
        "min_foot_y": min_foot_y,
        "glb_path": p.output.display().to_string(),
        "glb_bytes": glb_bytes,
        "contact_sheet": p.contact_sheet.as_ref().map(|x| x.display().to_string()),
        "collider_preview": p.collider_preview.as_ref().map(|x| x.display().to_string()),
        "posed_glb": p.posed_glb.as_ref().map(|x| x.display().to_string()),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
