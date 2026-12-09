//! `solis rig-asset`: headless end-to-end rigging, auto-skinning, starter animation clip
//! generation, animated `.glb` export, GPU BVH refit 4-frame contact sheet and weights +
//! skeleton visualization render.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use solis_core::glam::{Mat4, Vec3};
use solis_core::graph::{SceneGraph, Transform};
use solis_core::scene::{Camera, Material, Mesh, Scene};
use solis_core::tonemap::resolve_rgba8;
use solis_gamedev::export_animated_glb;
use solis_gpu::{DeformRefit, GpuContext, PathTracer};
use solis_rig::{
    auto_skin, bone_color, generate_starter_clips, skin_to_deform_verts, AnimationClip, RigPreset,
    Skeleton, SkinConfig, SkinMode, SkinWeights, StarterClip,
};

use crate::cli::RenderOpts;
use crate::headless::save_rgba;
use crate::scenes::{apply_env, load_scene_for};

#[derive(Debug, Clone, PartialEq)]
pub struct RigAssetOpts {
    pub node: Option<String>,
    pub preset: RigPreset,
    pub clip: StarterClip,
    pub skin_mode: SkinMode,
    pub samples: u32,
    pub output: PathBuf,
    pub contact_sheet: Option<PathBuf>,
    pub weights_preview: Option<PathBuf>,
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

fn rig_tri_layout(scene: &Scene, target_mesh: usize) -> (Vec<[u32; 4]>, usize) {
    let mut maps = Vec::new();
    let mut flat = 0u32;
    let vert_count = scene
        .meshes
        .get(target_mesh)
        .map_or(0, |m| m.positions.len());
    for (mi, m) in scene.meshes.iter().enumerate() {
        for t in m.indices.as_chunks::<3>().0 {
            let get = |k: u32| m.positions.get(k as usize).copied();
            let (Some(a), Some(b), Some(c)) = (get(t[0]), get(t[1]), get(t[2])) else {
                continue;
            };
            if (b - a).cross(c - a).try_normalize().is_none() {
                continue;
            }
            if mi == target_mesh {
                maps.push([flat, t[0], t[1], t[2]]);
            }
            flat += 1;
        }
    }
    (maps, vert_count)
}

/// Renders a 2x2 contact sheet at `t = 0.0, 0.25, 0.5, 0.75` of `clip.duration` using live
/// GPU BVH refit (`solis_gpu::DeformRefit`) between frames.
#[allow(clippy::too_many_arguments)]
fn render_walk_sheet(
    ctx: &GpuContext,
    scene: &Scene,
    mesh_idx: usize,
    rest_local: &Mesh,
    world_xform: Mat4,
    skeleton: &Skeleton,
    weights: &SkinWeights,
    clip: &AnimationClip,
    mode: SkinMode,
    opts: &RenderOpts,
    samples: u32,
    out_png: &Path,
) -> Result<Vec<f64>> {
    let (w, h) = (opts.width, opts.height);
    let mut tracer = PathTracer::new(ctx, scene, w, h, opts.max_bounces)?;
    apply_env(ctx, &mut tracer, opts)?;
    tracer.set_sampler(opts.sampler);

    // Build GPU DeformRefit from the BVH uploaded on the initial geometry build.
    let (_, bvh) = tracer.update_geometry_bvh(ctx, scene)?;
    let (maps, vcount) = rig_tri_layout(scene, mesh_idx);
    let refit = DeformRefit::new(ctx, &tracer, &bvh, &maps, vcount)?;

    let phases = [0.0f32, 0.25, 0.50, 0.75];
    let mut frames: Vec<Vec<u8>> = Vec::with_capacity(4);
    let mut refit_ms = Vec::with_capacity(4);
    let mut verts = Vec::with_capacity(rest_local.positions.len());

    for &ph in &phases {
        let pose = clip.sample(skeleton, ph * clip.duration);
        skin_to_deform_verts(
            rest_local,
            skeleton,
            weights,
            &pose,
            mode,
            world_xform,
            &mut verts,
        )
        .map_err(|e| anyhow!(e))?;
        let timing = refit.update(ctx, &mut tracer, &verts)?;
        refit_ms.push(timing.upload_ms + timing.dispatch_ms);

        let mut done = 0u32;
        while done < samples {
            let step = (samples - done).min(8);
            tracer.render_samples(ctx, step)?;
            done += step;
        }
        let accum = tracer.read_accum(ctx)?;
        frames.push(resolve_rgba8(&accum, opts.exposure, opts.tonemap));
    }

    // Compose 2x2 grid: top row [0.00, 0.25], bottom row [0.50, 0.75].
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
    Ok(refit_ms)
}

fn push_octa_bone(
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
    let mid = a + dir * 0.25;
    let base = positions.len() as u32;
    positions.extend_from_slice(&[a, b, mid + u, mid + v, mid - u, mid - v]);
    for s in 0..4u32 {
        let r0 = base + 2 + s;
        let r1 = base + 2 + ((s + 1) % 4);
        indices.extend_from_slice(&[base, r1, r0, base + 1, r0, r1]);
    }
}

fn push_joint_octa(positions: &mut Vec<Vec3>, indices: &mut Vec<u32>, c: Vec3, r: f32) {
    let base = positions.len() as u32;
    positions.extend_from_slice(&[
        c + Vec3::Y * r,
        c - Vec3::Y * r,
        c + Vec3::X * r,
        c + Vec3::Z * r,
        c - Vec3::X * r,
        c - Vec3::Z * r,
    ]);
    for s in 0..4u32 {
        let r0 = base + 2 + s;
        let r1 = base + 2 + ((s + 1) % 4);
        indices.extend_from_slice(&[base, r0, r1, base + 1, r1, r0]);
    }
}

/// Renders side-by-side weights visualization (left: per-joint color-coded triangles) and
/// 3D skeleton overlay (right: bone octahedra + joint markers inside translucent shell).
#[allow(clippy::too_many_arguments)]
fn render_weights_and_skeleton(
    ctx: &GpuContext,
    base_scene: &Scene,
    mesh_idx: usize,
    world_mesh: &Mesh,
    world_xform: Mat4,
    skeleton: &Skeleton,
    weights: &SkinWeights,
    opts: &RenderOpts,
    samples: u32,
    out_png: &Path,
) -> Result<()> {
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for &p in &world_mesh.positions {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let centre = 0.5 * (lo + hi);
    let ext = hi - lo;
    let sep = (ext.x * 0.58).max(0.45);

    let mut viz = base_scene.clone();
    viz.meshes.remove(mesh_idx);

    // 1. Left character: triangles grouped by dominant joint color.
    let mut by_joint: Vec<Vec<u32>> = vec![Vec::new(); skeleton.joints.len()];
    for tri in world_mesh.indices.as_chunks::<3>().0 {
        let j = weights
            .dominant_joint(tri[0] as usize)
            .min(skeleton.joints.len() - 1);
        by_joint[j].extend_from_slice(tri);
    }
    let left_shift = Vec3::new(-sep, 0.0, 0.0);
    let left_pos: Vec<Vec3> = world_mesh
        .positions
        .iter()
        .map(|&p| p + left_shift)
        .collect();
    for (j, tris) in by_joint.into_iter().enumerate() {
        if tris.is_empty() {
            continue;
        }
        let mat_id = viz.materials.len() as u32;
        viz.materials.push(Material::principled(
            &format!("Bone_{j}"),
            bone_color(j),
            0.0,
            0.65,
        ));
        viz.meshes.push(Mesh {
            name: format!("WeightRegion_{j}"),
            positions: left_pos.clone(),
            normals: world_mesh.normals.clone(),
            uvs: None,
            tangents: None,
            indices: tris,
            material: mat_id,
        });
    }

    // 2. Right character: semi-transparent glass shell + opaque 3D bone octahedra & joint markers.
    let right_shift = Vec3::new(sep, 0.0, 0.0);
    let shell_mat = viz.materials.len() as u32;
    let mut shell = Material::principled("GhostShell", Vec3::new(0.82, 0.86, 0.92), 0.0, 0.18);
    shell.transmission = 0.72;
    shell.ior = 1.05;
    viz.materials.push(shell);
    viz.meshes.push(Mesh {
        name: "SkeletonShell".to_owned(),
        positions: world_mesh
            .positions
            .iter()
            .map(|&p| p + right_shift)
            .collect(),
        normals: world_mesh.normals.clone(),
        uvs: None,
        tangents: None,
        indices: world_mesh.indices.clone(),
        material: shell_mat,
    });

    let bone_mat = viz.materials.len() as u32;
    viz.materials.push(Material::principled(
        "Bones",
        Vec3::new(0.95, 0.74, 0.15),
        0.25,
        0.35,
    ));
    let joint_mat = viz.materials.len() as u32;
    viz.materials.push(Material::principled(
        "Joints",
        Vec3::new(0.92, 0.22, 0.14),
        0.1,
        0.3,
    ));

    let j_pos: Vec<Vec3> = skeleton
        .world_rest_positions()
        .into_iter()
        .map(|p| world_xform.transform_point3(p) + right_shift)
        .collect();
    let r = (ext.y * 0.014).max(0.012);
    let (mut bp, mut bi) = (Vec::new(), Vec::new());
    for (i, j) in skeleton.joints.iter().enumerate() {
        if let Some(p) = j.parent {
            push_octa_bone(&mut bp, &mut bi, j_pos[p], j_pos[i], r);
        }
    }
    if !bi.is_empty() {
        viz.meshes
            .push(Mesh::new("SkeletonBones", bp, None, bi, bone_mat));
    }
    let (mut jp, mut ji) = (Vec::new(), Vec::new());
    for &c in &j_pos {
        push_joint_octa(&mut jp, &mut ji, c, r * 1.15);
    }
    viz.meshes
        .push(Mesh::new("SkeletonJoints", jp, None, ji, joint_mat));

    let radius = (ext.length() * 0.5).max(0.3);
    viz.camera = Camera {
        position: centre + Vec3::new(0.0, ext.y * 0.08, radius * 3.2),
        target: centre,
        up: Vec3::Y,
        vfov_deg: 34.0,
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

pub fn run(opts: &RenderOpts, r: &RigAssetOpts) -> Result<()> {
    let ctx = GpuContext::headless()?;
    let scene = load_scene_for(opts)?;
    let mesh_idx = pick_mesh(&scene, r.node.as_deref())?;
    let graph = SceneGraph::from_scene(scene.clone());
    let rest_local = &graph.meshes[mesh_idx];
    let world_xform = graph.nodes[mesh_idx].transform.matrix();
    let mat = scene
        .materials
        .get(rest_local.material as usize)
        .cloned()
        .unwrap_or_else(|| Material::principled("Rigged", Vec3::splat(0.6), 0.1, 0.5));

    let skeleton = Skeleton::auto_fit(rest_local, r.preset).map_err(anyhow::Error::msg)?;
    let (weights, skin_stats) =
        auto_skin(rest_local, &skeleton, &SkinConfig::default()).map_err(anyhow::Error::msg)?;
    let clips = generate_starter_clips(&skeleton);
    let active_idx = clips
        .iter()
        .position(|c| c.name.eq_ignore_ascii_case(r.clip.label()))
        .unwrap_or(0);

    if let Some(p) = r.output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(p)?;
    }
    let glb_bytes = export_animated_glb(
        rest_local,
        &mat,
        &scene.textures,
        &skeleton,
        &weights,
        &clips,
        Transform::default(),
        None,
    )
    .map_err(anyhow::Error::msg)?;
    std::fs::write(&r.output, &glb_bytes)
        .with_context(|| format!("cannot write {}", r.output.display()))?;

    let refit_ms = match &r.contact_sheet {
        Some(path) => Some(render_walk_sheet(
            &ctx,
            &scene,
            mesh_idx,
            rest_local,
            world_xform,
            &skeleton,
            &weights,
            &clips[active_idx],
            r.skin_mode,
            opts,
            r.samples,
            path,
        )?),
        None => None,
    };

    if let Some(path) = &r.weights_preview {
        render_weights_and_skeleton(
            &ctx,
            &scene,
            mesh_idx,
            &scene.meshes[mesh_idx],
            world_xform,
            &skeleton,
            &weights,
            opts,
            r.samples,
            path,
        )?;
    }

    let report = serde_json::json!({
        "mesh": rest_local.name,
        "preset": r.preset.label(),
        "joints": skeleton.joints.len(),
        "clips": clips.iter().map(|c| &c.name).collect::<Vec<_>>(),
        "active_clip": clips[active_idx].name,
        "skin_mode": r.skin_mode.label(),
        "vertices": skin_stats.vertices,
        "welded_vertices": skin_stats.welded_vertices,
        "visible_seeded_ratio": skin_stats.visible_seeded_ratio,
        "avg_influences": skin_stats.avg_influences,
        "min_weight_sum": skin_stats.min_weight_sum,
        "max_weight_sum": skin_stats.max_weight_sum,
        "skin_ms": skin_stats.elapsed_ms,
        "gpu_refit_ms": refit_ms,
        "glb_path": r.output.display().to_string(),
        "glb_bytes": glb_bytes.len(),
        "contact_sheet": r.contact_sheet.as_ref().map(|p| p.display().to_string()),
        "weights_preview": r.weights_preview.as_ref().map(|p| p.display().to_string()),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
