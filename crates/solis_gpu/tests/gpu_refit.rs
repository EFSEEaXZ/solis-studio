//! GPU BVH refit for deforming meshes matches the CPU reference refit.

use std::time::Instant;

use solis_core::bvh::Bvh;
use solis_core::cornell::cornell_box;
use solis_core::glam::Vec3;
use solis_core::scene::{Mesh, Scene};
use solis_gpu::deform::level_lists;
use solis_gpu::{DeformRefit, DeformVertex, GpuContext, PathTracer};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn grid(n: u32, t: f32) -> (Vec<Vec3>, Vec<u32>) {
    let mut p = Vec::new();
    for k in 0..n {
        for i in 0..n {
            let (u, v) = (i as f32 / (n - 1) as f32, k as f32 / (n - 1) as f32);
            let y = 0.3 + 0.15 * t * ((u * 9.0).sin() * (v * 7.0).cos());
            p.push(Vec3::new(
                0.1 + 0.8 * u,
                y + 0.2 * t * u * v,
                -0.1 - 0.8 * v,
            ));
        }
    }
    let mut idx = Vec::new();
    for k in 0..n - 1 {
        for i in 0..n - 1 {
            let a = k * n + i;
            idx.extend_from_slice(&[a, a + n, a + 1, a + 1, a + n, a + n + 1]);
        }
    }
    (p, idx)
}

fn normals(p: &[Vec3], idx: &[u32]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; p.len()];
    for t in idx.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|i| i as usize);
        let f = (p[b] - p[a]).cross(p[c] - p[a]);
        n[a] += f;
        n[b] += f;
        n[c] += f;
    }
    n.iter().map(|v| v.normalize_or(Vec3::Y)).collect()
}

fn scene_with(p: Vec<Vec3>, idx: &[u32]) -> Scene {
    let mut s = cornell_box();
    let n = normals(&p, idx);
    s.meshes
        .insert(0, Mesh::new("Cloth", p, Some(n), idx.to_vec(), 0));
    s
}

#[test]
fn level_lists_cover_every_node_once() {
    let s = scene_with(grid(16, 0.0).0, &grid(16, 0.0).1);
    let bvh = Bvh::build(&s.triangles().unwrap());
    let (flat, ranges) = level_lists(&bvh);
    let mut seen = flat.clone();
    seen.sort_unstable();
    assert_eq!(seen, (0..bvh.nodes.len() as u32).collect::<Vec<_>>());
    assert_eq!(ranges.len(), bvh.depth());
    assert_eq!(ranges.last().map(|r| r.1), Some(1), "root level last");
}

#[test]
fn gpu_refit_matches_cpu_refit() {
    let Some(ctx) = gpu() else { return };
    let n = 96u32;
    let (p0, idx) = grid(n, 0.0);
    let mut tracer = PathTracer::new(&ctx, &cornell_box(), 64, 64, 4).unwrap();
    let (_, mut bvh) = tracer
        .update_geometry_bvh(&ctx, &scene_with(p0, &idx))
        .unwrap();
    let tri_map: Vec<[u32; 4]> = idx
        .as_chunks::<3>()
        .0
        .iter()
        .enumerate()
        .map(|(i, t)| [i as u32, t[0], t[1], t[2]])
        .collect();
    let refit = DeformRefit::new(&ctx, &tracer, &bvh, &tri_map, (n * n) as usize).unwrap();
    let mut gpu_ms = Vec::new();
    let mut upload_ms = Vec::new();
    let mut last = None;
    for frame in 1..=12 {
        let (p, _) = grid(n, frame as f32 / 12.0);
        let nr = normals(&p, &idx);
        let verts: Vec<DeformVertex> = p
            .iter()
            .zip(&nr)
            .map(|(a, b)| [a.x, a.y, a.z, 0.0, b.x, b.y, b.z, 0.0])
            .collect();
        ctx.device.poll(wgpu::Maintain::Wait);
        let t0 = Instant::now();
        let t = refit.update(&ctx, &mut tracer, &verts).unwrap();
        ctx.device.poll(wgpu::Maintain::Wait);
        gpu_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        upload_ms.push(t.upload_ms);
        last = Some(p);
    }
    let p = last.unwrap();
    let tris = scene_with(p, &idx).triangles().unwrap();
    let t0 = Instant::now();
    assert!(bvh.refit(&tris));
    let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
    let gpu_nodes = tracer.read_bvh_nodes(&ctx).unwrap();
    assert_eq!(gpu_nodes.len(), bvh.nodes.len());
    let mut worst = 0.0f32;
    for (g, c) in gpu_nodes.iter().zip(&bvh.nodes) {
        assert_eq!((g.left_first, g.count), (c.left_first, c.count));
        for k in 0..3 {
            worst = worst
                .max((g.bmin[k] - c.bmin[k]).abs())
                .max((g.bmax[k] - c.bmax[k]).abs());
        }
    }
    gpu_ms.sort_by(f64::total_cmp);
    eprintln!(
        "GPU refit {} tris / {} nodes: median {:.3} ms (upload {:.3} ms), CPU refit {:.3} ms, max diff {worst:e}",
        refit.triangle_count(),
        bvh.nodes.len(),
        gpu_ms[gpu_ms.len() / 2],
        upload_ms[upload_ms.len() / 2],
        cpu_ms
    );
    assert!(worst <= 1e-6, "GPU and CPU refit bounds differ by {worst}");
}
