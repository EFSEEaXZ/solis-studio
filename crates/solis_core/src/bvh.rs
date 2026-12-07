//! Binned SAH BVH, flattened for the GPU.
//!
//! Node layout matches WGSL `struct Node { bmin: vec3<f32>, left_first: u32, bmax: vec3<f32>, count: u32 }`
//! (32 bytes; a vec3 followed by a u32 packs into one 16-byte slot in std430).
//! Interior node: `count == 0`, children at `left_first` and `left_first + 1`.
//! Leaf: `count > 0` triangles starting at `left_first` in [`Bvh::order`].

use glam::Vec3;

use crate::geometry::{ray_triangle, safe_inverse, Aabb};
use crate::scene::Triangle;

const BINS: usize = 16;
const MAX_LEAF: usize = 8;
const MIN_SPLIT: usize = 2;
/// Cost of one node visit relative to one triangle test.
const TRAVERSAL_COST: f32 = 1.0;
/// Keeps the 32-entry GPU traversal stack from overflowing.
pub const MAX_TREE_DEPTH: usize = 30;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BvhNode {
    pub bmin: [f32; 3],
    pub left_first: u32,
    pub bmax: [f32; 3],
    pub count: u32,
}

impl BvhNode {
    fn leaf(first: usize, count: usize) -> Self {
        Self {
            bmin: [0.0; 3],
            left_first: first as u32,
            bmax: [0.0; 3],
            count: count as u32,
        }
    }

    pub fn is_leaf(&self) -> bool {
        self.count > 0
    }

    pub fn aabb(&self) -> Aabb {
        Aabb {
            min: Vec3::from(self.bmin),
            max: Vec3::from(self.bmax),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Bvh {
    pub nodes: Vec<BvhNode>,
    /// Leaf ranges index into this permutation of the input triangles.
    pub order: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
struct Split {
    axis: usize,
    lo: f32,
    scale: f32,
    bin: usize,
    cost: f32,
}

fn bin_index(c: f32, lo: f32, scale: f32) -> usize {
    (((c - lo) * scale).max(0.0) as usize).min(BINS - 1)
}

impl Bvh {
    pub fn build(tris: &[Triangle]) -> Self {
        if tris.is_empty() {
            return Self::default();
        }
        let centroids: Vec<Vec3> = tris.iter().map(Triangle::centroid).collect();
        let bounds: Vec<Aabb> = tris.iter().map(Triangle::bounds).collect();
        let mut order: Vec<u32> = (0..tris.len() as u32).collect();
        let mut nodes = Vec::with_capacity(tris.len() * 2);
        nodes.push(BvhNode::leaf(0, tris.len()));
        let mut stack = vec![(0usize, 0usize)];
        while let Some((idx, depth)) = stack.pop() {
            let first = nodes[idx].left_first as usize;
            let count = nodes[idx].count as usize;
            let range = &mut order[first..first + count];
            let nb = range_bounds(range, &bounds);
            nodes[idx].bmin = nb.min.to_array();
            nodes[idx].bmax = nb.max.to_array();
            if count <= MIN_SPLIT || depth >= MAX_TREE_DEPTH {
                continue;
            }
            let Some(split) = find_split(range, &centroids, &bounds, nb.area()) else {
                continue;
            };
            if split.cost >= count as f32 && count <= MAX_LEAF {
                continue;
            }
            let mid = partition(range, &centroids, &split);
            if mid == 0 || mid == count {
                continue;
            }
            let left = nodes.len();
            nodes.push(BvhNode::leaf(first, mid));
            nodes.push(BvhNode::leaf(first + mid, count - mid));
            nodes[idx].left_first = left as u32;
            nodes[idx].count = 0;
            stack.push((left, depth + 1));
            stack.push((left + 1, depth + 1));
        }
        Self { nodes, order }
    }

    /// Recomputes node bounds bottom-up for moved triangles, keeping the topology and
    /// `order` (same triangle count and order as the build input). Children always sit after
    /// their parent, so one reverse pass sees both children before the parent. Returns false
    /// (and changes nothing) when `tris` does not match the tree.
    pub fn refit(&mut self, tris: &[Triangle]) -> bool {
        if tris.len() != self.order.len() {
            return false;
        }
        for i in (0..self.nodes.len()).rev() {
            let n = self.nodes[i];
            let b = if n.is_leaf() {
                let (first, count) = (n.left_first as usize, n.count as usize);
                let mut b = Aabb::EMPTY;
                for &t in self.order.get(first..first + count).unwrap_or(&[]) {
                    if let Some(tri) = tris.get(t as usize) {
                        for p in tri.v {
                            b.grow(p);
                        }
                    }
                }
                b
            } else {
                let l = n.left_first as usize;
                let mut b = self.nodes.get(l).map_or(Aabb::EMPTY, BvhNode::aabb);
                if let Some(r) = self.nodes.get(l + 1) {
                    b.grow(Vec3::from(r.bmin));
                    b.grow(Vec3::from(r.bmax));
                }
                b
            };
            self.nodes[i].bmin = b.min.to_array();
            self.nodes[i].bmax = b.max.to_array();
        }
        true
    }

    /// SAH cost of the tree relative to its root surface area (node visits cost
    /// `TRAVERSAL_COST`, triangle tests 1). Used to decide when a refitted tree has degraded
    /// enough to rebuild.
    pub fn sah_cost(&self) -> f32 {
        let Some(root) = self.nodes.first() else {
            return 0.0;
        };
        let ra = root.aabb().area().max(1e-12);
        self.nodes
            .iter()
            .map(|n| {
                let w = if n.is_leaf() {
                    n.count as f32
                } else {
                    TRAVERSAL_COST
                };
                n.aabb().area() / ra * w
            })
            .sum()
    }

    /// Number of node levels (root = 1).
    pub fn depth(&self) -> usize {
        if self.nodes.is_empty() {
            return 0;
        }
        let mut max = 0;
        let mut stack = vec![(0usize, 1usize)];
        while let Some((i, d)) = stack.pop() {
            max = max.max(d);
            let n = &self.nodes[i];
            if !n.is_leaf() {
                let l = n.left_first as usize;
                stack.push((l, d + 1));
                stack.push((l + 1, d + 1));
            }
        }
        max
    }

    /// CPU closest-hit traversal (reference for tests). Returns `(t, triangle index)`.
    pub fn intersect(
        &self,
        tris: &[Triangle],
        ro: Vec3,
        rd: Vec3,
        tmax: f32,
    ) -> Option<(f32, usize)> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv = safe_inverse(rd);
        let mut best = None;
        let mut t_best = tmax;
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);
        while let Some(i) = stack.pop() {
            let node = &self.nodes[i];
            if node.aabb().hit(ro, inv, t_best).is_none() {
                continue;
            }
            if node.is_leaf() {
                let first = node.left_first as usize;
                for &ti in &self.order[first..first + node.count as usize] {
                    let t = &tris[ti as usize];
                    let (e1, e2) = (t.v[1] - t.v[0], t.v[2] - t.v[0]);
                    if let Some((th, _, _)) = ray_triangle(ro, rd, t.v[0], e1, e2, t_best) {
                        t_best = th;
                        best = Some((th, ti as usize));
                    }
                }
            } else {
                let l = node.left_first as usize;
                stack.push(l);
                stack.push(l + 1);
            }
        }
        best
    }
}

fn range_bounds(range: &[u32], bounds: &[Aabb]) -> Aabb {
    let mut b = Aabb::EMPTY;
    for &i in range {
        b.union(&bounds[i as usize]);
    }
    b
}

fn find_split(
    range: &[u32],
    centroids: &[Vec3],
    bounds: &[Aabb],
    parent_area: f32,
) -> Option<Split> {
    if parent_area <= 0.0 {
        return None;
    }
    let mut cb = Aabb::EMPTY;
    for &i in range {
        cb.grow(centroids[i as usize]);
    }
    let ext = cb.extent();
    let mut best: Option<Split> = None;
    for axis in 0..3 {
        let width = ext[axis];
        if width <= 1e-9 {
            continue;
        }
        let lo = cb.min[axis];
        let scale = BINS as f32 / width;
        let mut bins = [(Aabb::EMPTY, 0usize); BINS];
        for &i in range {
            let b = bin_index(centroids[i as usize][axis], lo, scale);
            bins[b].0.union(&bounds[i as usize]);
            bins[b].1 += 1;
        }
        let mut left_area = [0.0f32; BINS];
        let mut left_count = [0usize; BINS];
        let mut acc = Aabb::EMPTY;
        let mut cnt = 0;
        for (k, (bb, bc)) in bins.iter().enumerate() {
            acc.union(bb);
            cnt += bc;
            left_area[k] = acc.area();
            left_count[k] = cnt;
        }
        acc = Aabb::EMPTY;
        cnt = 0;
        for k in (1..BINS).rev() {
            acc.union(&bins[k].0);
            cnt += bins[k].1;
            let lc = left_count[k - 1];
            if lc == 0 || cnt == 0 {
                continue;
            }
            let sah = left_area[k - 1] * lc as f32 + acc.area() * cnt as f32;
            let cost = TRAVERSAL_COST + sah / parent_area;
            if best.is_none_or(|b| cost < b.cost) {
                best = Some(Split {
                    axis,
                    lo,
                    scale,
                    bin: k,
                    cost,
                });
            }
        }
    }
    best
}

/// In-place partition: triangles whose centroid bin is below `split.bin` go left.
fn partition(range: &mut [u32], centroids: &[Vec3], split: &Split) -> usize {
    let mut i = 0;
    let mut j = range.len();
    while i < j {
        let c = centroids[range[i] as usize][split.axis];
        if bin_index(c, split.lo, split.scale) < split.bin {
            i += 1;
        } else {
            j -= 1;
            range.swap(i, j);
        }
    }
    i
}
