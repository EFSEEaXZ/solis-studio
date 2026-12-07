//! Live editor updates: geometry rebuild and material-only upload on an existing tracer.

use solis_core::cornell::cornell_box;
use solis_core::glam::Vec3;
use solis_core::graph::SceneGraph;
use solis_gpu::{GpuContext, PathTracer};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn mean(pt: &mut PathTracer, ctx: &GpuContext, spp: u32) -> anyhow::Result<f64> {
    pt.render_samples(ctx, spp)?;
    let accum = pt.read_accum(ctx)?;
    assert!(accum.iter().all(|a| a.iter().all(|v| v.is_finite())));
    let sum: f64 = accum
        .iter()
        .map(|a| f64::from(a[0] + a[1] + a[2]) / f64::from(a[3].max(1.0)))
        .sum();
    Ok(sum / (3.0 * accum.len() as f64))
}

#[test]
fn rebuilt_graph_matches_the_original_scene() {
    let Some(ctx) = gpu() else { return };
    let mut direct = PathTracer::new(&ctx, &cornell_box(), 64, 64, 8).unwrap();
    let graph = SceneGraph::from_scene(cornell_box());
    let mut live = PathTracer::new(&ctx, &cornell_box(), 64, 64, 8).unwrap();
    live.update_geometry(&ctx, &graph.bake_geometry()).unwrap();
    assert_eq!(live.stats().triangles, direct.stats().triangles);
    let (a, b) = (
        mean(&mut direct, &ctx, 64).unwrap(),
        mean(&mut live, &ctx, 64).unwrap(),
    );
    assert!((a - b).abs() < 0.01 * a, "direct {a} vs rebuilt {b}");
}

#[test]
fn hiding_moving_and_recolouring_update_the_image() {
    let Some(ctx) = gpu() else { return };
    let mut graph = SceneGraph::from_scene(cornell_box());
    let mut pt = PathTracer::new(&ctx, &graph.bake(), 64, 64, 8).unwrap();
    let base = mean(&mut pt, &ctx, 32).unwrap();
    assert!(base > 0.05);

    // Material-only upload: darker walls, same lights.
    for m in &mut graph.materials {
        if !m.is_emissive() {
            m.albedo *= 0.25;
        }
    }
    pt.update_materials(&ctx, &graph.materials).unwrap();
    assert_eq!(pt.samples(), 0);
    let dark = mean(&mut pt, &ctx, 32).unwrap();
    assert!(
        dark < 0.7 * base,
        "albedo edit had no effect: {base} -> {dark}"
    );

    // Moving the light far below the floor leaves the box unlit.
    let light = graph
        .nodes
        .iter()
        .position(|n| graph.materials[n.material as usize].is_emissive())
        .unwrap();
    graph.nodes[light].transform.position = Vec3::new(0.0, -100.0, 0.0);
    pt.update_geometry(&ctx, &graph.bake_geometry()).unwrap();
    let unlit = mean(&mut pt, &ctx, 32).unwrap();
    assert!(unlit < 0.05 * base, "light move had no effect: {unlit}");

    // Every node hidden: the tracer keeps running on an empty scene.
    for n in &mut graph.nodes {
        n.visible = false;
    }
    pt.update_geometry(&ctx, &graph.bake_geometry()).unwrap();
    assert_eq!(pt.stats().lights, 0);
    let empty = mean(&mut pt, &ctx, 4).unwrap();
    assert!(empty.abs() < 1e-6, "empty scene should be black: {empty}");
}

#[test]
fn refit_matches_full_rebuild_after_a_move() {
    let Some(ctx) = gpu() else { return };
    let mut graph = SceneGraph::from_scene(cornell_box());
    let mut refit = PathTracer::new(&ctx, &graph.bake(), 64, 64, 8).unwrap();
    let (_, mut bvh) = refit
        .update_geometry_bvh(&ctx, &graph.bake_geometry())
        .unwrap();
    let last = graph.nodes.len() - 1;
    graph.nodes[last].transform.position += Vec3::new(0.1, 0.2, -0.05);
    graph.nodes[last]
        .transform
        .set_rotation(solis_core::glam::Quat::from_rotation_y(0.4));
    let scene = graph.bake_geometry();
    let timing = refit.refit_geometry(&ctx, &scene, &mut bvh).unwrap();
    assert!(timing.is_some(), "same topology must take the refit path");
    let mut full = PathTracer::new(&ctx, &graph.bake(), 64, 64, 8).unwrap();
    let (a, b) = (
        mean(&mut refit, &ctx, 64).unwrap(),
        mean(&mut full, &ctx, 64).unwrap(),
    );
    assert!(
        (a - b).abs() < 0.01 * a.max(1e-3),
        "refit {a} vs rebuild {b}"
    );
    graph.nodes[last].visible = false;
    let fewer = graph.bake_geometry();
    assert!(refit
        .refit_geometry(&ctx, &fewer, &mut bvh)
        .unwrap()
        .is_none());
}
