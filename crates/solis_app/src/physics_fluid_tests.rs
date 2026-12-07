use serde_json::json;
use solis_core::bvh::Bvh;
use solis_core::geometry::ray_triangle;
use solis_core::glam::Vec3;
use solis_core::graph::SceneGraph;
use solis_core::physics_props::{BodyKind, FluidSource};

use super::GpuHandle;
use crate::demo_fluid;
use crate::editor::Editor;
use crate::live::editor_tool;
use crate::physics_sim::PhysicsSim;

fn gpu() -> Option<GpuHandle> {
    match solis_gpu::GpuContext::headless() {
        Ok(ctx) => Some(GpuHandle::new(&ctx)),
        Err(e) => {
            eprintln!("no GPU, skipping: {e}");
            None
        }
    }
}

fn demo_graph() -> SceneGraph {
    let mut g = SceneGraph::from_scene(demo_fluid::scene());
    demo_fluid::apply_physics(&mut g);
    g
}

fn surface_node(g: &SceneGraph) -> Option<usize> {
    g.nodes.iter().position(|n| n.name == "FluidSurface.Water")
}

#[test]
fn mcp_add_fluid_emitter_creates_sources() {
    let mut ed = Editor::new(demo_fluid::scene());
    let undo = ed.history.undo_len();
    let r = editor_tool(
        &mut ed,
        "add_fluid_emitter",
        &json!({"type": "nozzle", "material": "viscous", "position": [0.0, 0.5, 0.0],
            "radius": 0.02, "velocity": [0.0, -1.0, 0.0], "rate": 5000, "resolution": "final"}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    assert_eq!(r["type"], "nozzle");
    assert_eq!(r["material"], "viscous");
    assert_eq!(r["resolution"], "final");
    assert_eq!(ed.history.undo_len(), undo + 1, "one undo step");
    let name = r["node"].as_str().unwrap();
    let n = ed.graph.nodes.iter().find(|n| n.name == name).unwrap();
    assert_eq!(n.physics.body, BodyKind::Fluid);
    assert_eq!(n.physics.fluid.source, FluidSource::Nozzle);
    assert_eq!(n.physics.fluid.rate, 5000.0);
    let b = editor_tool(
        &mut ed,
        "add_fluid_emitter",
        &json!({"type": "block", "size": [0.1, 0.2, 0.1], "position": [0.0, 0.2, 0.0]}),
        Vec3::ZERO,
    )
    .unwrap()
    .unwrap();
    // A second source shares the first one's domain.
    assert_eq!(b["domain_min"], r["domain_min"]);
    for bad in [
        json!({"type": "hose"}),
        json!({"material": "lava"}),
        json!({"domain_min": [0, 0, 0], "domain_max": [1, -1, 1]}),
    ] {
        let e = editor_tool(&mut ed, "add_fluid_emitter", &bad, Vec3::ZERO).unwrap();
        assert!(e.is_err(), "{bad}");
    }
}

#[test]
fn step_and_reset_drive_the_fluid() {
    let Some(gpu) = gpu() else { return };
    let mut ed = Editor::new(demo_fluid::scene());
    demo_fluid::apply_physics(&mut ed.graph);
    ed.phys.fluid.gpu = Some(gpu);
    let nodes = ed.graph.nodes.len();
    let st = editor_tool(&mut ed, "step_physics", &json!({"n": 12}), Vec3::ZERO)
        .unwrap()
        .unwrap();
    let f = &st["fluid"];
    assert_eq!(f["running"], true, "{st}");
    assert!(f["particles"].as_u64().unwrap() > 10_000, "{f}");
    assert!(f["triangles"].as_u64().unwrap() > 1_000, "{f}");
    let s = surface_node(&ed.graph).unwrap();
    assert!(ed.graph.nodes[s].visible);
    let column = ed
        .graph
        .nodes
        .iter()
        .find(|n| n.name == "WaterColumn")
        .unwrap();
    assert!(!column.visible, "source hidden while simulating");
    // Nothing below the floor collider (one cell of slack for the surface).
    let mesh = &ed.graph.meshes[ed.graph.nodes[s].mesh];
    let low = mesh.positions.iter().map(|p| p.y).fold(f32::MAX, f32::min);
    assert!(low > -0.02, "fluid leaks through the floor: {low}");
    let rs = editor_tool(&mut ed, "reset_physics", &json!({}), Vec3::ZERO)
        .unwrap()
        .unwrap();
    assert_eq!(rs["reset"], true);
    assert_eq!(rs["status"]["fluid"]["running"], false);
    assert_eq!(ed.graph.nodes.len(), nodes);
    assert!(surface_node(&ed.graph).is_none());
    assert!(ed.graph.nodes.iter().all(|n| n.visible));
    // Replays reuse the surface mesh slot.
    let meshes = ed.graph.meshes.len();
    ed.phys_step(2);
    assert_eq!(ed.graph.meshes.len(), meshes);
}

fn run(gpu: &GpuHandle, steps: u32) -> Vec<[f32; 4]> {
    let mut g = demo_graph();
    let mut sim = PhysicsSim::default();
    sim.fluid.gpu = Some(gpu.clone());
    sim.step(&mut g, steps);
    sim.fluid.positions()
}

#[test]
fn fluid_demo_is_bitwise_deterministic() {
    let Some(gpu) = gpu() else { return };
    let a = run(&gpu, 24);
    let b = run(&gpu, 24);
    assert!(a.len() > 10_000);
    assert_eq!(a.len(), b.len());
    let same = a
        .iter()
        .zip(&b)
        .all(|(p, q)| p.map(f32::to_bits) == q.map(f32::to_bits));
    assert!(same, "fluid positions differ between identical runs");
}

#[test]
fn merged_bvh_with_fluid_surface_matches_brute_force() {
    let Some(gpu) = gpu() else { return };
    let mut g = demo_graph();
    let mut sim = PhysicsSim::default();
    sim.fluid.gpu = Some(gpu);
    sim.step(&mut g, 30);
    assert!(sim.fluid.stats.triangles > 1_000);
    let (tris, _) = g.bake_geometry().flatten_geometry().unwrap();
    let t0 = std::time::Instant::now();
    let bvh = Bvh::build(&tris);
    eprintln!(
        "{} tris, BVH build {:.1} ms",
        tris.len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    let mut seed = 12345u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let mut hits = 0;
    for _ in 0..400 {
        let ro = Vec3::new(rnd() - 0.5, 0.05 + 0.5 * rnd(), rnd() - 0.5) * Vec3::new(1.2, 1.0, 1.2)
            + Vec3::new(0.0, 0.3, 0.6);
        let target = Vec3::new(rnd() * 0.8 - 0.5, rnd() * 0.3, rnd() * 0.6 - 0.3);
        let rd = (target - ro).normalize();
        let brute = tris
            .iter()
            .filter_map(|t| {
                let (v0, e1, e2) = (t.v[0], t.v[1] - t.v[0], t.v[2] - t.v[0]);
                ray_triangle(ro, rd, v0, e1, e2, f32::MAX).map(|h| h.0)
            })
            .fold(f32::MAX, f32::min);
        let got = bvh
            .intersect(&tris, ro, rd, f32::MAX)
            .map_or(f32::MAX, |h| h.0);
        assert!(
            (brute - got).abs() <= 1e-4 * brute.max(1.0),
            "{brute} vs {got}"
        );
        hits += usize::from(got < f32::MAX);
    }
    assert!(hits > 300);
}
