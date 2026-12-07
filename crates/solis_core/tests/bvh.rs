//! BVH correctness: brute-force agreement, structure invariants, depth bound.

use solis_core::bvh::{Bvh, MAX_TREE_DEPTH};
use solis_core::cornell::cornell_box;
use solis_core::geometry::ray_triangle;
use solis_core::glam::Vec3;
use solis_core::scene::Triangle;

struct XorShift(u64);

impl XorShift {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    fn vec(&mut self, s: f32) -> Vec3 {
        Vec3::new(
            self.f() * 2.0 - 1.0,
            self.f() * 2.0 - 1.0,
            self.f() * 2.0 - 1.0,
        ) * s
    }

    fn dir(&mut self) -> Vec3 {
        self.vec(1.0).try_normalize().unwrap_or(Vec3::X)
    }
}

fn random_soup(rng: &mut XorShift, n: usize) -> Vec<Triangle> {
    (0..n)
        .map(|_| {
            let c = rng.vec(10.0);
            let v = [c + rng.vec(0.6), c + rng.vec(0.6), c + rng.vec(0.6)];
            let f = (v[1] - v[0]).cross(v[2] - v[0]).normalize_or_zero();
            Triangle {
                v,
                n: [f; 3],
                material: 0,
            }
        })
        .collect()
}

fn brute(tris: &[Triangle], ro: Vec3, rd: Vec3) -> Option<(f32, usize)> {
    let mut best = None;
    let mut tmax = f32::INFINITY;
    for (i, t) in tris.iter().enumerate() {
        if let Some((th, _, _)) =
            ray_triangle(ro, rd, t.v[0], t.v[1] - t.v[0], t.v[2] - t.v[0], tmax)
        {
            tmax = th;
            best = Some((th, i));
        }
    }
    best
}

fn assert_agrees(tris: &[Triangle], bvh: &Bvh, rays: &[(Vec3, Vec3)]) -> usize {
    let mut hits = 0;
    for &(ro, rd) in rays {
        match (
            brute(tris, ro, rd),
            bvh.intersect(tris, ro, rd, f32::INFINITY),
        ) {
            (None, None) => {}
            (Some((ta, _)), Some((tb, _))) => {
                assert!(
                    (ta - tb).abs() <= 1e-4 * ta.max(1.0),
                    "t mismatch {ta} vs {tb}"
                );
                hits += 1;
            }
            other => panic!("hit/miss mismatch for ro={ro} rd={rd}: {other:?}"),
        }
    }
    hits
}

#[test]
fn matches_brute_force_on_random_soup() {
    let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
    let tris = random_soup(&mut rng, 3000);
    let bvh = Bvh::build(&tris);
    let rays: Vec<(Vec3, Vec3)> = (0..4000).map(|_| (rng.vec(15.0), rng.dir())).collect();
    let hits = assert_agrees(&tris, &bvh, &rays);
    assert!(hits > 400, "too few hits to be meaningful: {hits}");
}

#[test]
fn matches_brute_force_in_cornell_box() {
    let tris = cornell_box().triangles().unwrap();
    let bvh = Bvh::build(&tris);
    let mut rng = XorShift(42);
    let rays: Vec<(Vec3, Vec3)> = (0..4000)
        .map(|_| (Vec3::new(0.0, 1.0, 0.0) + rng.vec(0.9), rng.dir()))
        .collect();
    let hits = assert_agrees(&tris, &bvh, &rays);
    // Every ray starts inside a box that is closed except the front: most must hit.
    assert!(hits > 3000, "hits {hits}");
}

#[test]
fn structure_invariants_hold() {
    let mut rng = XorShift(7);
    let tris = random_soup(&mut rng, 5000);
    let bvh = Bvh::build(&tris);
    let mut seen = vec![0u32; tris.len()];
    for (i, node) in bvh.nodes.iter().enumerate() {
        if node.is_leaf() {
            let first = node.left_first as usize;
            for &ti in &bvh.order[first..first + node.count as usize] {
                seen[ti as usize] += 1;
                assert!(node.aabb().contains(&tris[ti as usize].bounds()));
            }
        } else {
            let l = node.left_first as usize;
            assert!(l > i, "children must come after parent");
            assert!(node.aabb().contains(&bvh.nodes[l].aabb()));
            assert!(node.aabb().contains(&bvh.nodes[l + 1].aabb()));
        }
    }
    assert!(seen.iter().all(|&c| c == 1), "every triangle exactly once");
    assert!(bvh.depth() <= MAX_TREE_DEPTH + 1, "depth {}", bvh.depth());
    let leaves: Vec<_> = bvh.nodes.iter().filter(|n| n.is_leaf()).collect();
    let avg = tris.len() as f32 / leaves.len() as f32;
    assert!(avg <= 8.0, "average leaf size {avg}");
}

#[test]
fn degenerate_input_terminates() {
    // 1000 identical triangles: centroid extent 0 on all axes, must become one leaf.
    let t = Triangle {
        v: [Vec3::ZERO, Vec3::X, Vec3::Y],
        n: [Vec3::Z; 3],
        material: 0,
    };
    let tris = vec![t; 1000];
    let bvh = Bvh::build(&tris);
    assert_eq!(bvh.nodes.len(), 1);
    assert!(bvh
        .intersect(&tris, Vec3::new(0.2, 0.2, 1.0), Vec3::NEG_Z, f32::INFINITY)
        .is_some());
    assert!(Bvh::build(&[]).nodes.is_empty());
}

#[test]
fn refit_matches_rebuild_on_moved_scene() {
    let mut rng = XorShift(0x5eed_1234_abcd);
    let mut tris = random_soup(&mut rng, 3000);
    let mut bvh = Bvh::build(&tris);
    // Move groups of triangles rigidly by different offsets (like simulated bodies).
    for (i, t) in tris.iter_mut().enumerate() {
        let off = Vec3::new(
            (i % 7) as f32 * 0.9,
            -((i % 5) as f32) * 1.3,
            (i % 3) as f32,
        );
        for v in &mut t.v {
            *v += off;
        }
    }
    assert!(bvh.refit(&tris));
    let rebuilt = Bvh::build(&tris);
    for _ in 0..2000 {
        let ro = rng.vec(15.0);
        let rd = rng.dir();
        let a = bvh.intersect(&tris, ro, rd, f32::INFINITY);
        let b = rebuilt.intersect(&tris, ro, rd, f32::INFINITY);
        let c = brute(&tris, ro, rd);
        assert_eq!(a.map(|h| h.1), b.map(|h| h.1));
        assert_eq!(a.map(|h| h.1), c.map(|h| h.1));
    }
    assert!(
        !bvh.refit(&tris[..10]),
        "mismatched triangle count must be refused"
    );
}
