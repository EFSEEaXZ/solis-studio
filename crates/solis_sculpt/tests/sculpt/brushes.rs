//! Brush behaviour, symmetry, field validity, undo / redo, determinism and timings.

use crate::common::{gradient_ok_fraction, inside_centroid, mirror_error, roughness, sphere, Lcg};
use solis_core::glam::Vec3;
use solis_model::{is_watertight, volume};
use solis_sculpt::{Brush, BrushKind, Falloff};

fn brush(kind: BrushKind, radius: f32, strength: f32) -> Brush {
    Brush {
        kind,
        radius,
        strength,
        ..Brush::default()
    }
}

#[test]
fn draw_adds_and_carve_removes_volume() {
    let mut s = sphere(0.3, 0.01).unwrap();
    let v0 = volume(&s.mesh("a", 0));
    let pts = [Vec3::new(0.0, 0.0, 0.3), Vec3::new(0.0, 0.1, 0.28)];
    s.stroke(brush(BrushKind::Draw, 0.05, 0.8), &pts);
    let v1 = volume(&s.mesh("b", 0));
    assert!(v1 > v0 * 1.0003, "draw {v0} -> {v1}");
    let carve = Brush {
        invert: true,
        ..brush(BrushKind::Draw, 0.05, 0.8)
    };
    s.stroke(
        carve,
        &[Vec3::new(0.3, 0.0, 0.0), Vec3::new(0.28, 0.1, 0.0)],
    );
    let v2 = volume(&s.mesh("c", 0));
    assert!(v2 < v1 * 0.9997, "ctrl-draw {v1} -> {v2}");
    s.stroke(
        brush(BrushKind::Carve, 0.05, 0.8),
        &[Vec3::new(-0.3, 0.0, 0.0)],
    );
    let v3 = volume(&s.mesh("d", 0));
    assert!(v3 < v2, "carve {v2} -> {v3}");
    for kind in [BrushKind::Inflate, BrushKind::ClayStrips] {
        let before = volume(&s.mesh("e", 0));
        s.stroke(brush(kind, 0.05, 0.8), &[Vec3::new(0.0, 0.3, 0.0)]);
        let after = volume(&s.mesh("f", 0));
        assert!(after > before, "{kind:?} {before} -> {after}");
    }
    let before = volume(&s.mesh("g", 0));
    s.stroke(
        brush(BrushKind::Crease, 0.05, 0.8),
        &[Vec3::new(0.0, -0.3, 0.0)],
    );
    assert!(volume(&s.mesh("h", 0)) < before, "crease digs by default");
}

#[test]
fn smooth_reduces_noise() {
    let mut s = sphere(0.3, 0.01).unwrap();
    let mut rng = Lcg(3);
    for i in 0..80 {
        let b = Brush {
            invert: i % 2 == 1,
            falloff: Falloff::Sharp,
            ..brush(BrushKind::Draw, 0.025, 1.0)
        };
        s.stroke(b, &[rng.unit() * 0.3]);
    }
    let noisy = roughness(&s.mesh("n", 0));
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    for _pass in 0..2 {
        for i in 0..400 {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / 400.0;
            let r = (1.0 - y * y).sqrt();
            let a = golden * i as f32;
            let p = Vec3::new(r * a.cos(), y, r * a.sin()) * 0.3;
            s.stroke(brush(BrushKind::Smooth, 0.07, 1.0), &[p]);
        }
    }
    let smooth = roughness(&s.mesh("s", 0));
    assert!(smooth < noisy * 0.8, "roughness {noisy} -> {smooth}");
}

#[test]
fn symmetry_x_mirrors_the_stroke() {
    let mut s = sphere(0.3, 0.01).unwrap();
    let b = Brush {
        symmetry: [true, false, false],
        ..brush(BrushKind::Draw, 0.06, 0.9)
    };
    let p0 = Vec3::new(0.2, 0.1, 0.2).normalize() * 0.3;
    let p1 = Vec3::new(0.22, -0.05, 0.19).normalize() * 0.3;
    s.stroke(b, &[p0, p1]);
    let flat = Brush {
        symmetry: [true, false, false],
        ..brush(BrushKind::ClayStrips, 0.05, 0.7)
    };
    s.stroke(flat, &[Vec3::new(0.25, 0.15, -0.1).normalize() * 0.3]);
    // Stroke overlapping the x = 0 symmetry plane must remain symmetric without seam drift.
    s.stroke(
        b,
        &[
            Vec3::new(0.02, 0.0, 0.3).normalize() * 0.3,
            Vec3::new(0.03, 0.08, 0.28).normalize() * 0.3,
        ],
    );
    let m = s.mesh("sym", 0);
    let err = mirror_error(&m, 0.01);
    assert!(err < 0.01 * 0.05, "mirror error {err}");
    assert!(
        m.positions.iter().any(|p| p.length() > 0.31),
        "stroke had no effect"
    );

    // Zero strength ClayStrips must be a no-op.
    let v_before = s.vol.clone();
    s.stroke(
        brush(BrushKind::ClayStrips, 0.06, 0.0),
        &[Vec3::new(0.0, 0.3, 0.0)],
    );
    assert_eq!(s.vol, v_before, "zero strength brush modified volume");
}

#[test]
fn grab_moves_material_with_the_drag() {
    let mut s = sphere(0.3, 0.01).unwrap();
    let c0 = inside_centroid(&s.vol);
    let start = Vec3::new(0.0, 0.0, 0.3);
    let dir = Vec3::new(0.0, 0.5, 1.0).normalize();
    let pts: Vec<Vec3> = (0..=10).map(|i| start + dir * (0.006 * i as f32)).collect();
    s.stroke(brush(BrushKind::Grab, 0.12, 1.0), &pts);
    let c1 = inside_centroid(&s.vol);
    let d = c1 - c0;
    let along = d.dot(dir);
    assert!(
        along > 1e-4 && (d - dir * along).length() < along * 0.5,
        "centroid moved by {d}"
    );
}

/// 200 random dabs of all brushes: the field must stay a distance field.
#[test]
fn field_stays_a_distance_field() {
    let mut s = sphere(0.3, 0.01).unwrap();
    let mut rng = Lcg(11);
    for i in 0..200 {
        let kind = BrushKind::ALL[i % BrushKind::ALL.len()];
        let p = rng.unit() * 0.3;
        let b = Brush {
            invert: rng.next() < 0.4,
            symmetry: [rng.next() < 0.3, false, false],
            ..brush(kind, 0.03 + rng.next() * 0.05, 0.3 + rng.next() * 0.7)
        };
        let pts = if kind == BrushKind::Grab {
            vec![p, p + rng.unit() * 0.02]
        } else {
            vec![p]
        };
        s.stroke(b, &pts);
    }
    let (frac, n) = gradient_ok_fraction(&s.vol);
    println!(
        "|grad| in [0.8, 1.2]: {:.2}% of {n} band samples",
        frac * 100.0
    );
    assert!(frac >= 0.95, "{frac}");
    assert!(is_watertight(&s.mesh("r", 0).indices));
}

#[test]
fn undo_redo_restore_each_stroke() {
    let mut s = sphere(0.3, 0.01).unwrap();
    let v0 = s.vol.clone();
    let m0 = s.mesh("a", 0);
    s.stroke(
        brush(BrushKind::Draw, 0.05, 0.8),
        &[Vec3::new(0.0, 0.0, 0.3)],
    );
    let v1 = s.vol.clone();
    s.stroke(
        brush(BrushKind::Inflate, 0.05, 0.8),
        &[Vec3::new(0.3, 0.0, 0.0)],
    );
    let v2 = s.vol.clone();
    assert_eq!(s.undo_len(), 2);
    assert!(s.undo());
    assert_eq!(s.vol, v1);
    assert!(s.undo());
    assert_eq!(s.vol, v0);
    assert!(!s.undo());
    let m = s.mesh("b", 0);
    assert_eq!(m.indices, m0.indices);
    assert!(s.redo() && s.redo());
    assert_eq!(s.vol, v2);
    assert!(!s.redo());
}

#[test]
fn same_strokes_give_bit_identical_bricks() {
    let run = || {
        let mut s = sphere(0.3, 0.01).unwrap();
        let mut rng = Lcg(5);
        for i in 0..40 {
            let b = brush(BrushKind::ALL[i % 8], 0.04, 0.7);
            let p = rng.unit() * 0.3;
            s.stroke(b, &[p, p + rng.unit() * 0.02]);
        }
        s
    };
    let (a, b) = (run(), run());
    assert_eq!(a.vol.brick_count(), b.vol.brick_count());
    for k in a.vol.keys() {
        let (x, y) = (a.vol.brick(k).unwrap(), b.vol.brick(k).unwrap());
        assert!(x
            .iter()
            .zip(y.iter())
            .all(|(p, q)| p.to_bits() == q.to_bits()));
    }
    assert_eq!(a.vol.to_bytes(), b.vol.to_bytes());
}

/// Timings at a bust-sized resolution (~170k triangles); printed, loosely bounded.
#[test]
fn perf_per_dab() {
    let mut s = sphere(0.15, 0.0018).unwrap();
    let t0 = std::time::Instant::now();
    let m = s.mesh("perf", 0);
    let full = t0.elapsed().as_secs_f64() * 1e3;
    let tris = m.indices.len() / 3;
    let (mut brush_ms, mut remesh_ms, mut asm_ms, mut chunks) = (0.0, 0.0, 0.0, 0);
    let n = 20;
    for i in 0..n {
        let a = i as f32 * 0.05;
        let p = Vec3::new(a.sin(), 0.2, a.cos()).normalize() * 0.15;
        s.begin_stroke(brush(BrushKind::Draw, 0.02, 0.5));
        s.stroke_to(p, None);
        s.end_stroke();
        brush_ms += s.stats.last_dab_ms;
        s.mesh("perf", 0);
        remesh_ms += s.stats.remesh_ms;
        asm_ms += s.stats.assemble_ms;
        chunks += s.stats.chunks_remeshed;
    }
    let k = n as f64;
    println!(
        "perf: {tris} tris, {} bricks, full mesh {full:.1} ms; per dab (r = 0.02): brush {:.2} ms, remesh {:.2} ms ({} chunks), assemble {:.2} ms",
        s.vol.brick_count(),
        brush_ms / k,
        remesh_ms / k,
        chunks / n,
        asm_ms / k
    );
    assert!(tris > 100_000);
    assert!(brush_ms / k < 200.0 && remesh_ms / k < 200.0);
}
