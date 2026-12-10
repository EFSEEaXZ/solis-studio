//! `solis morph-retarget`: reproducible headless verification for Facial Blendshapes and
//! Cross-Proportion Animation Retargeting (`2x2` head expression sheet + side-by-side tall
//! vs stout retargeted walk/action comparison + full glTF 2.0 character `.glb` export).

use std::path::PathBuf;

use anyhow::{anyhow, Result};
use solis_core::glam::{Quat, Vec3};
use solis_core::graph::{SceneGraph, Transform};
use solis_core::primitives::quad;
use solis_core::scene::{Camera, Material, Mesh, Scene};
use solis_core::tonemap::resolve_rgba8;
use solis_gamedev::{
    export_animated_glb, export_game_prefab_glb, export_scene_glb, unwrap_uv, GamePrefabInput,
    UvConfig,
};
use solis_gpu::{read_vec4, Denoiser, GpuContext, PathTracer};
use solis_phys::{generate_collision_proxies, ColliderKind, DecomposeConfig, TriMesh};
use solis_rig::{
    auto_skin, default_sockets_for, generate_facial_blendshapes, import_glb_animations_slice,
    retarget_clip, skin_mesh_with_morphs, AnimationClip, EmotionPreset, Interpolation,
    RetargetConfig, RigPreset, Skeleton, SkinConfig, SkinMode,
};

use crate::cli::RenderOpts;
use crate::headless::save_rgba;
use crate::morph_mesh::expressive_humanoid;
use crate::scenes::apply_env;

#[derive(Debug, Clone, PartialEq)]
pub struct MorphRetargetOpts {
    pub samples: u32,
    pub output: PathBuf,
    pub head_sheet: Option<PathBuf>,
    pub retarget_sheet: Option<PathBuf>,
    pub posed_glb: Option<PathBuf>,
    pub anim_dir: Option<PathBuf>,
}

fn studio_lights(materials: &mut Vec<Material>, meshes: &mut Vec<Mesh>) {
    let add_light =
        |mats: &mut Vec<Material>, ms: &mut Vec<Mesh>, nm: &str, c: Vec3, sz: f32, r: f32| {
            let mid = mats.len() as u32;
            let mut m = Material::emitter(nm, Vec3::new(1.0, 0.97, 0.94) * r);
            m.two_sided_emission = true;
            mats.push(m);
            let n = (Vec3::new(0.0, 1.1, 0.0) - c).normalize_or(Vec3::NEG_Y);
            let right = n.cross(Vec3::Y).normalize_or(Vec3::X) * (0.5 * sz);
            let up = right.cross(n).normalize_or(Vec3::Z) * (0.5 * sz);
            ms.push(quad(
                nm,
                [
                    c - right - up,
                    c + right - up,
                    c + right + up,
                    c - right + up,
                ],
                mid,
            ));
        };
    add_light(
        materials,
        meshes,
        "Key",
        Vec3::new(-1.6, 2.3, 2.1),
        1.5,
        11.0,
    );
    add_light(
        materials,
        meshes,
        "Fill",
        Vec3::new(1.8, 1.9, 1.8),
        1.6,
        5.5,
    );
    add_light(
        materials,
        meshes,
        "Rim",
        Vec3::new(1.2, 2.4, -2.0),
        1.3,
        12.0,
    );
}

fn render_frame(
    ctx: &GpuContext,
    scene: &Scene,
    opts: &RenderOpts,
    samples: u32,
) -> Result<Vec<u8>> {
    let mut tracer = PathTracer::new(ctx, scene, opts.width, opts.height, opts.max_bounces)?;
    apply_env(ctx, &mut tracer, opts)?;
    tracer.set_sampler(opts.sampler);
    let mut done = 0u32;
    while done < samples {
        let step = (samples - done).min(8);
        tracer.render_samples(ctx, step)?;
        done += step;
    }
    let accum = if opts.denoise {
        let dn = Denoiser::new(ctx, &tracer, 5)?;
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        dn.encode(&mut enc);
        ctx.queue.submit([enc.finish()]);
        read_vec4(ctx, dn.output())?
    } else {
        tracer.read_accum(ctx)?
    };
    Ok(resolve_rgba8(&accum, opts.exposure, opts.tonemap))
}

/// Builds an external T-pose Mixamo-named `.glb` clip (arms lowered from T-pose + stride + wave)
/// and returns its raw `.glb` bytes for real import + retarget roundtrip.
fn build_external_t_pose_glb_bytes() -> Result<Vec<u8>> {
    let mesh = expressive_humanoid(1.0, 1.0, 0.04, 0).map_err(|e| anyhow!(e))?;
    let skel = Skeleton::from_world_joints(
        "MixamoSource",
        RigPreset::Humanoid,
        &[
            ("mixamorig:Hips", None, Vec3::new(0.0, 0.96, 0.0)),
            ("mixamorig:Spine", Some(0), Vec3::new(0.0, 1.14, 0.0)),
            ("mixamorig:Spine2", Some(1), Vec3::new(0.0, 1.32, 0.0)),
            ("mixamorig:Neck", Some(2), Vec3::new(0.0, 1.46, 0.0)),
            ("mixamorig:Head", Some(3), Vec3::new(0.0, 1.60, 0.0)),
            ("mixamorig:LeftArm", Some(2), Vec3::new(0.20, 1.36, 0.0)),
            ("mixamorig:LeftForeArm", Some(5), Vec3::new(0.48, 1.36, 0.0)),
            ("mixamorig:LeftHand", Some(6), Vec3::new(0.74, 1.36, 0.0)),
            ("mixamorig:RightArm", Some(2), Vec3::new(-0.20, 1.36, 0.0)),
            (
                "mixamorig:RightForeArm",
                Some(8),
                Vec3::new(-0.48, 1.36, 0.0),
            ),
            ("mixamorig:RightHand", Some(9), Vec3::new(-0.74, 1.36, 0.0)),
            ("mixamorig:LeftUpLeg", Some(0), Vec3::new(0.11, 0.90, 0.0)),
            ("mixamorig:LeftLeg", Some(11), Vec3::new(0.11, 0.48, 0.0)),
            ("mixamorig:LeftFoot", Some(12), Vec3::new(0.11, 0.06, 0.0)),
            ("mixamorig:RightUpLeg", Some(0), Vec3::new(-0.11, 0.90, 0.0)),
            ("mixamorig:RightLeg", Some(14), Vec3::new(-0.11, 0.48, 0.0)),
            ("mixamorig:RightFoot", Some(15), Vec3::new(-0.11, 0.06, 0.0)),
        ],
    )
    .map_err(|e| anyhow!(e))?;
    let (weights, _) = auto_skin(&mesh, &skel, &SkinConfig::default()).map_err(|e| anyhow!(e))?;

    let mut clip = AnimationClip::new("MixamoWalk", 1.0, true);
    clip.set_translation_key(0, 0.0, Vec3::new(0.0, 0.96, 0.0), Interpolation::Linear)
        .map_err(|e| anyhow!(e))?;
    clip.set_translation_key(0, 0.25, Vec3::new(0.0, 0.93, 0.0), Interpolation::Linear)
        .map_err(|e| anyhow!(e))?;
    clip.set_translation_key(0, 0.50, Vec3::new(0.0, 0.96, 0.0), Interpolation::Linear)
        .map_err(|e| anyhow!(e))?;
    clip.set_translation_key(0, 0.75, Vec3::new(0.0, 0.93, 0.0), Interpolation::Linear)
        .map_err(|e| anyhow!(e))?;
    clip.set_translation_key(0, 1.0, Vec3::new(0.0, 0.96, 0.0), Interpolation::Linear)
        .map_err(|e| anyhow!(e))?;

    // Arms lowered from T-pose and swinging naturally in stride + knees bent cleanly.
    let l_arm_mid =
        Quat::from_rotation_z(-52.0f32.to_radians()) * Quat::from_rotation_y(-28.0f32.to_radians());
    let r_arm_mid =
        Quat::from_rotation_z(52.0f32.to_radians()) * Quat::from_rotation_y(-28.0f32.to_radians());
    let l_thigh = Quat::from_rotation_x(-28.0f32.to_radians());
    let l_knee = Quat::from_rotation_x(34.0f32.to_radians());
    let r_thigh = Quat::from_rotation_x(24.0f32.to_radians());
    let r_knee = Quat::from_rotation_x(16.0f32.to_radians());

    for (j, q) in [
        (5usize, l_arm_mid),
        (6, Quat::from_rotation_y(30.0f32.to_radians())),
        (8, r_arm_mid),
        (9, Quat::from_rotation_y(25.0f32.to_radians())),
        (11, l_thigh),
        (12, l_knee),
        (14, r_thigh),
        (15, r_knee),
    ] {
        clip.set_rotation_key(j, 0.0, Quat::IDENTITY, Interpolation::Linear)
            .map_err(|e| anyhow!(e))?;
        clip.set_rotation_key(j, 0.25, q, Interpolation::Linear)
            .map_err(|e| anyhow!(e))?;
        clip.set_rotation_key(j, 0.75, q.inverse(), Interpolation::Linear)
            .map_err(|e| anyhow!(e))?;
        clip.set_rotation_key(j, 1.0, Quat::IDENTITY, Interpolation::Linear)
            .map_err(|e| anyhow!(e))?;
    }

    let mat = Material::principled("SrcMat", Vec3::splat(0.5), 0.0, 0.5);
    export_animated_glb(
        &mesh,
        &mat,
        &[],
        &skel,
        &weights,
        &[clip],
        Transform::default(),
        None,
    )
    .map_err(|e| anyhow!(e))
}

fn render_head_expression_sheet(
    ctx: &GpuContext,
    base_mesh: &Mesh,
    skel: &Skeleton,
    weights: &solis_rig::SkinWeights,
    morphs: &solis_rig::MorphSet,
    opts: &RenderOpts,
    mr: &MorphRetargetOpts,
) -> Result<()> {
    let Some(out_png) = &mr.head_sheet else {
        return Ok(());
    };
    let samples = mr.samples;
    let presets = [
        EmotionPreset::Neutral,
        EmotionPreset::Smile,
        EmotionPreset::Talk,
        EmotionPreset::Angry,
    ];
    let head_pos = skel
        .find_joint("Head")
        .map_or(Vec3::new(0.0, 1.58, 0.0), |i| {
            skel.world_rest_positions()[i]
        });
    let (w, h) = (opts.width, opts.height);
    let mut frames = Vec::with_capacity(4);
    let pose = skel.rest_pose();

    for preset in presets {
        let mut w_vec = vec![0.0f32; morphs.targets.len()];
        for (nm, val) in preset.weights() {
            if let Some(ti) = morphs.find_target(nm) {
                w_vec[ti] = val;
            }
        }
        let morphed = skin_mesh_with_morphs(
            base_mesh,
            Some(morphs),
            Some(&w_vec),
            skel,
            weights,
            &pose,
            SkinMode::DualQuaternion,
        )
        .map_err(|e| anyhow!(e))?;

        let mut materials = vec![Material::principled(
            "FaceClay",
            Vec3::new(0.76, 0.64, 0.56),
            0.05,
            0.42,
        )];
        let mut meshes = vec![morphed];
        studio_lights(&mut materials, &mut meshes);
        let scene = Scene {
            meshes,
            materials,
            camera: Camera {
                position: head_pos + Vec3::new(0.16, 0.03, 0.52),
                target: head_pos + Vec3::new(0.0, -0.02, 0.04),
                up: Vec3::Y,
                vfov_deg: 32.0,
            },
            environment: Vec3::splat(0.08),
            textures: Vec::new(),
        };
        frames.push(render_frame(ctx, &scene, opts, samples)?);
    }

    let (gw, gh) = (w * 2, h * 2);
    let mut grid = vec![0u8; (gw * gh * 4) as usize];
    for (idx, frame) in frames.iter().enumerate() {
        let ox = (idx as u32 % 2) * w;
        let oy = (idx as u32 / 2) * h;
        for y in 0..h {
            let s = (y * w * 4) as usize;
            let d = (((oy + y) * gw + ox) * 4) as usize;
            grid[d..d + (w * 4) as usize].copy_from_slice(&frame[s..s + (w * 4) as usize]);
        }
    }
    save_rgba(out_png, &grid, gw, gh)
}

pub fn run(opts: &RenderOpts, mr: &MorphRetargetOpts) -> Result<()> {
    let ctx = GpuContext::headless()?;

    // 1. Tall expressive character (~1.88m) + UV + Blendshapes + Weights Animation + .glb export.
    let tall_raw = expressive_humanoid(1.08, 0.94, 0.015, 0)?;
    let (tall_uv, _) = unwrap_uv(
        &tall_raw,
        &UvConfig {
            texture_size: 256,
            margin_px: 2,
            angle_limit_deg: 55.0,
        },
    )
    .map_err(|e| anyhow!(e))?;
    let tall_skel = Skeleton::auto_fit(&tall_uv, RigPreset::Humanoid).map_err(|e| anyhow!(e))?;
    let (tall_w, _) =
        auto_skin(&tall_uv, &tall_skel, &SkinConfig::default()).map_err(|e| anyhow!(e))?;
    let mut tall_morphs =
        generate_facial_blendshapes(&tall_uv, &tall_skel).map_err(|e| anyhow!(e))?;
    tall_morphs.weights[2] = 0.7;

    // 2. Short stout character (~1.24m, wider torso/limbs) for cross-proportion retargeting.
    let stout_raw = expressive_humanoid(0.72, 1.24, 0.018, 1)?;
    let stout_skel = Skeleton::auto_fit(&stout_raw, RigPreset::Humanoid).map_err(|e| anyhow!(e))?;
    let (stout_w, _) =
        auto_skin(&stout_raw, &stout_skel, &SkinConfig::default()).map_err(|e| anyhow!(e))?;

    // 3. External Mixamo T-pose .glb roundtrip -> import -> retarget to BOTH skeletons.
    let ext_bytes = build_external_t_pose_glb_bytes()?;
    let imported = import_glb_animations_slice(&ext_bytes).map_err(|e| anyhow!(e))?;
    let src_clip = &imported.clips[0];

    let (mut tall_clip, tall_rt) = retarget_clip(
        &imported.skeleton,
        src_clip,
        &tall_skel,
        &RetargetConfig {
            foot_lock: true,
            ground_y: 0.0,
            ..Default::default()
        },
    )
    .map_err(|e| anyhow!(e))?;
    tall_clip
        .set_morph_weights_key(0.0, &[0.0; 8], Interpolation::Linear)
        .map_err(|e| anyhow!(e))?;
    tall_clip
        .set_morph_weights_key(
            0.5,
            &[0.0, 0.0, 0.72, 0.85, 0.0, 0.3, 0.0, 0.4],
            Interpolation::Linear,
        )
        .map_err(|e| anyhow!(e))?;
    tall_clip
        .set_morph_weights_key(1.0, &[0.0; 8], Interpolation::Linear)
        .map_err(|e| anyhow!(e))?;

    let (stout_clip, stout_rt) = retarget_clip(
        &imported.skeleton,
        src_clip,
        &stout_skel,
        &RetargetConfig {
            foot_lock: true,
            ground_y: 0.0,
            ..Default::default()
        },
    )
    .map_err(|e| anyhow!(e))?;

    // 4. Export full glTF 2.0 character .glb with morph targets, weights animation, skin, sockets & -colonly.
    let char_mat = Material::principled("CharMat", Vec3::new(0.74, 0.62, 0.55), 0.06, 0.44);
    let sockets = default_sockets_for(&tall_skel);
    let tm = TriMesh::new(tall_uv.positions.clone(), tall_uv.indices.clone());
    let (colliders, _) = generate_collision_proxies(
        "Char",
        &tm,
        &DecomposeConfig {
            kind: ColliderKind::Capsule,
            max_hulls: 1,
            max_verts_per_hull: 24,
            min_thickness: 0.004,
        },
    )
    .map_err(|e| anyhow!(e))?;
    let aspect = opts.width as f32 / opts.height.max(1) as f32;
    let cam_out = Camera {
        position: Vec3::new(0.0, 1.1, 2.8),
        target: Vec3::new(0.0, 0.9, 0.0),
        up: Vec3::Y,
        vfov_deg: 36.0,
    };
    let glb_bytes = export_game_prefab_glb(&GamePrefabInput {
        mesh: &tall_uv,
        material: &char_mat,
        textures: &[],
        skeleton: Some(&tall_skel),
        weights: Some(&tall_w),
        morphs: Some(&tall_morphs),
        clips: std::slice::from_ref(&tall_clip),
        sockets: &sockets,
        attachments: &[],
        colliders: &colliders,
        transform: Transform::default(),
        camera: Some((&cam_out, aspect)),
    })
    .map_err(|e| anyhow!(e))?;
    if let Some(p) = mr.output.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&mr.output, &glb_bytes)?;

    // 5. Render 2x2 Head Expression Sheet.
    render_head_expression_sheet(&ctx, &tall_uv, &tall_skel, &tall_w, &tall_morphs, opts, mr)?;

    // 6. Render side-by-side Tall vs Stout characters playing the retargeted walk clip at t=0.25.
    if let Some(rt_png) = &mr.retarget_sheet {
        let t_eval = 0.25 * tall_clip.duration;
        let p_tall = tall_clip.sample(&tall_skel, t_eval);
        let p_stout = stout_clip.sample(&stout_skel, t_eval);
        let mw = tall_clip.sample_morph_weights(t_eval);

        let mut tall_posed = skin_mesh_with_morphs(
            &tall_uv,
            Some(&tall_morphs),
            mw.as_deref(),
            &tall_skel,
            &tall_w,
            &p_tall,
            SkinMode::DualQuaternion,
        )
        .map_err(|e| anyhow!(e))?;
        for v in &mut tall_posed.positions {
            v.x -= 0.72;
        }
        tall_posed.material = 1;

        let mut stout_posed = skin_mesh_with_morphs(
            &stout_raw,
            None,
            None,
            &stout_skel,
            &stout_w,
            &p_stout,
            SkinMode::DualQuaternion,
        )
        .map_err(|e| anyhow!(e))?;
        for v in &mut stout_posed.positions {
            v.x += 0.72;
        }
        stout_posed.material = 2;

        let mut materials = vec![
            Material::principled("Floor", Vec3::new(0.20, 0.21, 0.23), 0.0, 0.85),
            Material::principled("TallMat", Vec3::new(0.45, 0.62, 0.78), 0.1, 0.45),
            Material::principled("StoutMat", Vec3::new(0.78, 0.56, 0.40), 0.1, 0.45),
        ];
        let floor = quad(
            "Floor",
            [
                Vec3::new(-6.0, 0.0, -6.0),
                Vec3::new(-6.0, 0.0, 6.0),
                Vec3::new(6.0, 0.0, 6.0),
                Vec3::new(6.0, 0.0, -6.0),
            ],
            0,
        );
        let mut meshes = vec![floor, tall_posed, stout_posed];
        studio_lights(&mut materials, &mut meshes);
        let scene = Scene {
            meshes,
            materials,
            camera: Camera {
                position: Vec3::new(1.35, 1.15, 3.15),
                target: Vec3::new(0.0, 0.82, 0.0),
                up: Vec3::Y,
                vfov_deg: 36.0,
            },
            environment: Vec3::splat(0.08),
            textures: Vec::new(),
        };
        let rgba = render_frame(&ctx, &scene, opts, mr.samples)?;
        save_rgba(rt_png, &rgba, opts.width, opts.height)?;
    }

    if let Some(anim_dir) = &mr.anim_dir {
        std::fs::create_dir_all(anim_dir)?;
        let head_pos = tall_skel
            .find_joint("Head")
            .map_or(Vec3::new(0.0, 1.58, 0.0), |i| {
                tall_skel.world_rest_positions()[i]
            });
        let seq_presets = [
            EmotionPreset::Neutral,
            EmotionPreset::Blink,
            EmotionPreset::Smile,
            EmotionPreset::Talk,
            EmotionPreset::Angry,
        ];
        let to_vec = |p: EmotionPreset| -> Vec<f32> {
            let mut v = vec![0.0f32; tall_morphs.targets.len()];
            for (nm, val) in p.weights() {
                if let Some(ti) = tall_morphs.find_target(nm) {
                    v[ti] = val;
                }
            }
            v
        };
        let keys: Vec<Vec<f32>> = seq_presets.into_iter().map(to_vec).collect();
        let total_frames = 150u32;
        let pose = tall_skel.rest_pose();
        let mut dn_opts = opts.clone();
        dn_opts.denoise = true;
        for f in 0..total_frames {
            let u = f as f32 / (total_frames - 1) as f32;
            let seg_f = u * (keys.len() - 1) as f32;
            let i0 = (seg_f.floor() as usize).min(keys.len() - 2);
            let frac = seg_f - i0 as f32;
            let s = frac * frac * (3.0 - 2.0 * frac);
            let w_vec: Vec<f32> = keys[i0]
                .iter()
                .zip(keys[i0 + 1].iter())
                .map(|(&a, &b)| a + (b - a) * s)
                .collect();
            let morphed = skin_mesh_with_morphs(
                &tall_uv,
                Some(&tall_morphs),
                Some(&w_vec),
                &tall_skel,
                &tall_w,
                &pose,
                SkinMode::DualQuaternion,
            )
            .map_err(|e| anyhow!(e))?;
            let mut materials = vec![Material::principled(
                "FaceClay",
                Vec3::new(0.76, 0.64, 0.56),
                0.05,
                0.42,
            )];
            let mut meshes = vec![morphed];
            studio_lights(&mut materials, &mut meshes);
            let ang = (74.0 + u * 30.0).to_radians();
            let dist = 0.56 - 0.06 * (u * std::f32::consts::PI).sin();
            let scene = Scene {
                meshes,
                materials,
                camera: Camera {
                    position: head_pos + Vec3::new(ang.cos() * dist, 0.03, ang.sin() * dist),
                    target: head_pos + Vec3::new(0.0, -0.02, 0.04),
                    up: Vec3::Y,
                    vfov_deg: 30.0,
                },
                environment: Vec3::splat(0.10),
                textures: Vec::new(),
            };
            let rgba = render_frame(&ctx, &scene, &dn_opts, mr.samples)?;
            save_rgba(
                &anim_dir.join(format!("frame_{f:04}.png")),
                &rgba,
                opts.width,
                opts.height,
            )?;
        }
    }

    if let Some(posed_path) = &mr.posed_glb {
        let mut w_vec = vec![0.0f32; tall_morphs.targets.len()];
        for (nm, val) in EmotionPreset::Smile.weights() {
            if let Some(ti) = tall_morphs.find_target(nm) {
                w_vec[ti] = val;
            }
        }
        let pose = tall_skel.rest_pose();
        let morphed = skin_mesh_with_morphs(
            &tall_uv,
            Some(&tall_morphs),
            Some(&w_vec),
            &tall_skel,
            &tall_w,
            &pose,
            SkinMode::DualQuaternion,
        )
        .map_err(|e| anyhow!(e))?;
        let mut materials = vec![Material::principled(
            "FaceClay",
            Vec3::new(0.76, 0.64, 0.56),
            0.05,
            0.42,
        )];
        let mut meshes = vec![morphed];
        studio_lights(&mut materials, &mut meshes);
        let mut g = SceneGraph::from_scene(Scene {
            meshes,
            materials,
            camera: cam_out,
            environment: Vec3::splat(0.10),
            textures: Vec::new(),
        });
        for n in &mut g.nodes {
            n.visible = true;
        }
        if let Some(parent) = posed_path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let scene_bytes = export_scene_glb(&g, aspect).map_err(|e| anyhow!(e))?;
        std::fs::write(posed_path, &scene_bytes)?;
    }

    let report = serde_json::json!({
        "output": mr.output.display().to_string(),
        "bytes": glb_bytes.len(),
        "blendshapes": tall_morphs.targets.len(),
        "tall_mapped_joints": tall_rt.mapped_joints,
        "tall_hip_scale": tall_rt.hip_scale,
        "tall_min_foot_y": tall_rt.min_foot_y,
        "stout_mapped_joints": stout_rt.mapped_joints,
        "stout_hip_scale": stout_rt.hip_scale,
        "stout_min_foot_y": stout_rt.min_foot_y,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
