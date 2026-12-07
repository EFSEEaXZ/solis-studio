//! Groom generation, styling and tessellation on a sphere head.

use glam::Vec3;
use solis_core::primitives::uv_sphere;
use solis_core::scene::Mesh;
use solis_hair::groom::{curve_length, segment_lengths};
use solis_hair::style::{apply, cut_plane, scale_length};
use solis_hair::{
    generate, strands, tube_mesh, BrushOp, GenParams, Mask, Preset, StyleKind, Surface, TubeOpts,
};

const R: f32 = 0.1;

fn head() -> Mesh {
    uv_sphere("Head", Vec3::ZERO, R, 64, 32, 0)
}

fn params() -> GenParams {
    GenParams {
        guides: 200,
        children: 4,
        length: 0.12,
        segments: 8,
        mask: Mask {
            center: Vec3::ZERO,
            radius: 1.2 * R,
            up: Vec3::Y,
            min_dot: 0.0,
            min_height: 0.0,
        },
        ..GenParams::default()
    }
}

fn surf(m: &Mesh) -> Surface<'_> {
    Surface::new(&m.positions, m.normals.as_deref(), &m.indices)
}

#[test]
fn generation_is_deterministic_and_respects_the_mask() {
    let m = head();
    let s = surf(&m);
    let a = generate(&s, &params());
    let b = generate(&s, &params());
    assert_eq!(a, b);
    assert_eq!(a.guides.len(), 200);
    assert!(a.guides.iter().all(|g| g.root.pos.y >= -1e-4));
    let other = generate(
        &s,
        &GenParams {
            seed: 2,
            ..params()
        },
    );
    assert_ne!(a.guides[0].points, other.guides[0].points);
    let (c, r) = a.collider;
    assert!(
        c.length() < 0.01 && (r - R).abs() < 0.01,
        "collider {c} {r}"
    );
}

#[test]
fn strands_stay_outside_the_head_and_keep_their_length() {
    let m = head();
    let g = generate(&surf(&m), &params());
    let (c, r) = g.collider;
    for guide in &g.guides {
        assert_eq!(guide.points.len(), 9);
        assert!(guide.points.iter().skip(1).all(|p| (*p - c).length() >= r));
        let l = curve_length(&guide.points);
        assert!(l > 0.12 * 0.85 && l < 0.12 * 1.15, "length {l}");
    }
}

#[test]
fn droop_makes_hair_fall() {
    let m = head();
    let s = surf(&m);
    let tip_y = |droop: f32| -> f32 {
        let g = generate(&s, &GenParams { droop, ..params() });
        g.guides
            .iter()
            .filter_map(|x| x.points.last())
            .map(|p| p.y)
            .sum::<f32>()
            / g.guides.len() as f32
    };
    assert!(tip_y(1.0) < tip_y(0.0) - 0.03);
}

#[test]
fn children_and_tubes() {
    let m = head();
    let s = surf(&m);
    let g = generate(&s, &params());
    let all = strands(&s, &g);
    assert_eq!(all.len(), g.strand_count());
    let opts = TubeOpts {
        sides: 3,
        subdiv: 2,
    };
    let mesh = tube_mesh(&all, opts, "Hair", 1);
    let samples: usize = all.iter().map(|x| (x.points.len() - 1) * 2 + 1).sum();
    assert_eq!(mesh.positions.len(), samples * 3);
    assert_eq!(mesh.indices.len() / 3, (samples - all.len()) * 6);
    assert!(mesh.tangents.is_some() && mesh.uvs.is_some());
    assert!(mesh.positions.iter().all(|p| p.is_finite()));
}

#[test]
fn comb_moves_tips_and_preserves_segment_lengths() {
    let m = head();
    let mut g = generate(
        &surf(&m),
        &GenParams {
            droop: 0.0,
            ..params()
        },
    );
    let before: Vec<Vec<f32>> = g
        .guides
        .iter()
        .map(|x| segment_lengths(&x.points))
        .collect();
    let roots: Vec<Vec3> = g.guides.iter().map(|x| x.points[0]).collect();
    let tips: f32 = g
        .guides
        .iter()
        .filter_map(|x| x.points.last())
        .map(|p| p.z)
        .sum();
    let op = BrushOp {
        kind: StyleKind::Comb,
        center: Vec3::new(0.0, R, 0.0),
        radius: 0.5,
        strength: 1.0,
        drag: Vec3::new(0.0, 0.0, 0.1),
        symmetry_x: false,
    };
    assert!(apply(&mut g, &op) > 100);
    let after: f32 = g
        .guides
        .iter()
        .filter_map(|x| x.points.last())
        .map(|p| p.z)
        .sum();
    assert!(after > tips + 1.0, "{after} vs {tips}");
    for ((x, l), r) in g.guides.iter().zip(&before).zip(&roots) {
        assert_eq!(x.points[0], *r);
        let now = segment_lengths(&x.points);
        assert!(now.iter().zip(l).all(|(a, b)| (a - b).abs() < 1e-4));
    }
}

#[test]
fn cut_and_scale() {
    let m = head();
    let mut g = generate(&surf(&m), &params());
    let total =
        |g: &solis_hair::Groom| -> f32 { g.guides.iter().map(|x| curve_length(&x.points)).sum() };
    let t0 = total(&g);
    scale_length(&mut g, 0.5);
    assert!((total(&g) - 0.5 * t0).abs() < 1e-3 * t0);
    let n = cut_plane(&mut g, Vec3::new(0.0, 0.05, 0.0), Vec3::NEG_Y);
    assert!(n > 0);
    for x in &g.guides {
        assert!(x.points.len() >= 2);
        if x.root.pos.y > 0.05 {
            assert!(x.points.iter().all(|p| p.y >= 0.05 - 1e-4));
        }
    }
}

#[test]
fn presets_parse_and_scale_with_the_head() {
    for p in Preset::ALL {
        assert_eq!(Preset::parse(p.id()), Some(p));
    }
    assert_eq!(Preset::parse("Long-Straight"), Some(Preset::LongStraight));
    let small = Preset::LongStraight.params(&params(), 0.05);
    let big = Preset::LongStraight.params(&params(), 0.1);
    assert!((big.length - 2.0 * small.length).abs() < 1e-6);
    let m = head();
    let s = surf(&m);
    for p in [Preset::Bangs, Preset::Ponytail, Preset::ShortSpiky] {
        let g = generate(&s, &p.params(&params(), R));
        assert!(!g.guides.is_empty());
        assert!(g
            .guides
            .iter()
            .all(|x| x.points.iter().all(|q| q.is_finite())));
    }
}
