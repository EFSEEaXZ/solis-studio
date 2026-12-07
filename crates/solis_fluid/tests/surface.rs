//! Surface extraction on an analytic particle sphere (no GPU needed).

use std::collections::HashMap;

use glam::Vec3;
use solis_fluid::{extract_surface, FluidConfig, SurfaceSettings};

fn sphere_particles(c: Vec3, a: f32, s: f32) -> Vec<[f32; 4]> {
    let n = (a / s).ceil() as i32 + 1;
    let mut out = Vec::new();
    for k in -n..=n {
        for j in -n..=n {
            for i in -n..=n {
                let p = c + Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5) * s;
                if p.distance(c) <= a {
                    out.push([p.x, p.y, p.z, 0.0]);
                }
            }
        }
    }
    out
}

#[test]
fn particle_sphere_surface_matches_analytic() {
    let cfg = FluidConfig::cube(64, 1.0);
    let s = SurfaceSettings::for_config(&cfg);
    let (c, a) = (Vec3::splat(0.5), 0.25);
    let pts = sphere_particles(c, a, s.spacing);
    let m = extract_surface(&pts, Some(0.0), &s);
    eprintln!(
        "{} particles -> {} verts {} tris, splat {:.1} ms, mesh {:.1} ms",
        pts.len(),
        m.positions.len(),
        m.indices.len() / 3,
        m.splat_ms,
        m.mesh_ms
    );
    assert!(m.indices.len() > 3000);
    let (mut area, mut vol) = (0.0f32, 0.0f32);
    for t in m.indices.as_chunks::<3>().0 {
        let p = [t[0], t[1], t[2]].map(|i| m.positions[i as usize]);
        area += (p[1] - p[0]).cross(p[2] - p[0]).length() * 0.5;
        vol += (p[0] - c).dot((p[1] - c).cross(p[2] - c)) / 6.0;
    }
    let a_ref = 4.0 * std::f32::consts::PI * a * a;
    let v_ref = 4.0 / 3.0 * std::f32::consts::PI * a * a * a;
    eprintln!("area {area:.4} / {a_ref:.4}, volume {vol:.5} / {v_ref:.5}");
    assert!((area / a_ref - 1.0).abs() < 0.1, "area {area} vs {a_ref}");
    assert!((vol / v_ref - 1.0).abs() < 0.1, "volume {vol} vs {v_ref}");
    // Normals point outward.
    let outward = m
        .positions
        .iter()
        .zip(&m.normals)
        .filter(|(p, n)| n.dot((**p - c).normalize()) > 0.9)
        .count();
    assert!(outward as f32 > 0.99 * m.positions.len() as f32);
    // Closed and consistently oriented: every directed edge has its opposite.
    let mut count: HashMap<(u32, u32), i32> = HashMap::new();
    for t in m.indices.as_chunks::<3>().0 {
        for (x, y) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *count.entry((x, y)).or_default() += 1;
        }
    }
    let open = count
        .keys()
        .filter(|(x, y)| !count.contains_key(&(*y, *x)))
        .count();
    assert_eq!(open, 0, "open edges");
}

#[test]
fn empty_and_filtered_inputs_give_no_surface() {
    let cfg = FluidConfig::cube(16, 1.0);
    let s = SurfaceSettings::for_config(&cfg);
    assert!(extract_surface(&[], None, &s).indices.is_empty());
    let pts = sphere_particles(Vec3::splat(0.5), 0.25, s.spacing);
    assert!(extract_surface(&pts, Some(2.0), &s).indices.is_empty());
}
