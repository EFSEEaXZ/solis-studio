//! Sparse brick SDF volume. Samples sit on the lattice `g * voxel` in the object's local
//! space and are grouped in 8^3 bricks kept in a `BTreeMap` (deterministic iteration).
//! Distances are clamped to +-BAND voxels. An absent brick reads as outside (+clamp), so the
//! interior is stored densely (bricks at -clamp) and the outside sparsely: inside / outside
//! is never ambiguous, which keeps the surface-nets mesh closed.

use std::collections::BTreeMap;

use glam::{IVec3, Vec3};
use solis_model::{Csg, Sdf};

use crate::par::par_slabs;
use crate::redistance::redistance;

pub const BRICK: i32 = 8;
pub const BRICK_LEN: usize = 512;
/// Narrow band half width in voxels (distances are clamped to +-BAND * voxel).
pub const BAND: f32 = 4.0;
/// Largest dense block (samples per axis) a conversion may allocate.
const MAX_AXIS: i32 = 1536;

pub type BrickKey = [i32; 3];
pub type BrickData = Box<[f32]>;
/// Bricks saved before / after an edit (`None` = brick absent).
pub type BrickSnapshot = BTreeMap<BrickKey, Option<BrickData>>;

pub fn key_of(g: IVec3) -> BrickKey {
    [
        g.x.div_euclid(BRICK),
        g.y.div_euclid(BRICK),
        g.z.div_euclid(BRICK),
    ]
}

pub fn key_vec(k: BrickKey) -> IVec3 {
    IVec3::from_array(k)
}

fn local_index(g: IVec3) -> usize {
    let (x, y, z) = (
        g.x.rem_euclid(BRICK),
        g.y.rem_euclid(BRICK),
        g.z.rem_euclid(BRICK),
    );
    ((z * BRICK + y) * BRICK + x) as usize
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Dense copy of the samples in `[min, min + size)` (lattice coordinates).
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub min: IVec3,
    pub size: IVec3,
    pub data: Vec<f32>,
}

impl Block {
    pub fn new(min: IVec3, size: IVec3, fill: f32) -> Self {
        let size = size.max(IVec3::ONE);
        let n = size.x as usize * size.y as usize * size.z as usize;
        Self {
            min,
            size,
            data: vec![fill; n],
        }
    }

    /// Index of local coordinate `l` (must be inside the block).
    pub fn index(&self, l: IVec3) -> usize {
        ((l.z * self.size.y + l.y) * self.size.x + l.x) as usize
    }

    /// Sample at local `l`, clamped to the block.
    pub fn at(&self, l: IVec3) -> f32 {
        let c = l.clamp(IVec3::ZERO, self.size - 1);
        self.data.get(self.index(c)).copied().unwrap_or(0.0)
    }

    /// Trilinear value at local (fractional) coordinate `l`.
    pub fn trilinear(&self, l: Vec3) -> f32 {
        let f = l.floor();
        let i = f.as_ivec3();
        let t = l - f;
        let c = |x: i32, y: i32, z: i32| self.at(i + IVec3::new(x, y, z));
        let y0 = lerp(
            lerp(c(0, 0, 0), c(1, 0, 0), t.x),
            lerp(c(0, 1, 0), c(1, 1, 0), t.x),
            t.y,
        );
        let y1 = lerp(
            lerp(c(0, 0, 1), c(1, 0, 1), t.x),
            lerp(c(0, 1, 1), c(1, 1, 1), t.x),
            t.y,
        );
        lerp(y0, y1, t.z)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Volume {
    pub(crate) voxel: f32,
    pub(crate) bricks: BTreeMap<BrickKey, BrickData>,
}

impl Volume {
    pub fn new(voxel: f32) -> Self {
        let voxel = if voxel.is_finite() {
            voxel.max(1e-5)
        } else {
            0.01
        };
        Self {
            voxel,
            bricks: BTreeMap::new(),
        }
    }

    pub fn voxel(&self) -> f32 {
        self.voxel
    }

    pub fn clamp_dist(&self) -> f32 {
        BAND * self.voxel
    }

    pub fn brick_count(&self) -> usize {
        self.bricks.len()
    }

    pub fn keys(&self) -> impl Iterator<Item = &BrickKey> {
        self.bricks.keys()
    }

    pub fn brick(&self, k: &BrickKey) -> Option<&BrickData> {
        self.bricks.get(k)
    }

    pub(crate) fn set_brick(&mut self, k: BrickKey, data: Option<BrickData>) {
        match data {
            Some(d) => self.bricks.insert(k, d),
            None => self.bricks.remove(&k),
        };
    }

    pub fn sample(&self, g: IVec3) -> f32 {
        self.bricks
            .get(&key_of(g))
            .and_then(|b| b.get(local_index(g)).copied())
            .unwrap_or(self.clamp_dist())
    }

    /// Trilinear distance at local position `p`.
    pub fn eval(&self, p: Vec3) -> f32 {
        let l = p / self.voxel;
        let f = l.floor();
        let i = f.as_ivec3();
        let t = l - f;
        let c = |x: i32, y: i32, z: i32| self.sample(i + IVec3::new(x, y, z));
        let y0 = lerp(
            lerp(c(0, 0, 0), c(1, 0, 0), t.x),
            lerp(c(0, 1, 0), c(1, 1, 0), t.x),
            t.y,
        );
        let y1 = lerp(
            lerp(c(0, 0, 1), c(1, 0, 1), t.x),
            lerp(c(0, 1, 1), c(1, 1, 1), t.x),
            t.y,
        );
        lerp(y0, y1, t.z)
    }

    /// Central-difference gradient of the trilinear field (step one voxel).
    pub fn gradient(&self, p: Vec3) -> Vec3 {
        let h = self.voxel;
        let e = |v: Vec3| self.eval(p + v) - self.eval(p - v);
        Vec3::new(e(Vec3::X * h), e(Vec3::Y * h), e(Vec3::Z * h)) / (2.0 * h)
    }

    /// Inclusive lattice bounds of the stored bricks.
    pub fn lattice_bounds(&self) -> Option<(IVec3, IVec3)> {
        let mut it = self.bricks.keys().map(|k| key_vec(*k));
        let first = it.next()?;
        let (lo, hi) = it.fold((first, first), |(a, b), k| (a.min(k), b.max(k)));
        Some((lo * BRICK, hi * BRICK + (BRICK - 1)))
    }

    /// Local-space bounds of the stored bricks.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let (lo, hi) = self.lattice_bounds()?;
        Some((lo.as_vec3() * self.voxel, hi.as_vec3() * self.voxel))
    }

    pub fn gather(&self, min: IVec3, size: IVec3) -> Block {
        let mut b = Block::new(min, size, self.clamp_dist());
        let max = min + b.size - 1;
        let (k0, k1) = (key_vec(key_of(min)), key_vec(key_of(max)));
        for kz in k0.z..=k1.z {
            for ky in k0.y..=k1.y {
                for kx in k0.x..=k1.x {
                    let Some(data) = self.bricks.get(&[kx, ky, kz]) else {
                        continue;
                    };
                    let base = IVec3::new(kx, ky, kz) * BRICK;
                    let lo = base.max(min);
                    let hi = (base + (BRICK - 1)).min(max);
                    for z in lo.z..=hi.z {
                        for y in lo.y..=hi.y {
                            for x in lo.x..=hi.x {
                                let g = IVec3::new(x, y, z);
                                let i = b.index(g - min);
                                if let (Some(s), Some(&v)) =
                                    (b.data.get_mut(i), data.get(local_index(g)))
                                {
                                    *s = v;
                                }
                            }
                        }
                    }
                }
            }
        }
        b
    }

    /// Writes the block samples inside `[lo, lo + size)` back (clamped to the band), saving
    /// each modified brick into `undo` first. Bricks left entirely outside are dropped.
    /// Returns the modified brick keys.
    pub fn scatter(
        &mut self,
        block: &Block,
        lo: IVec3,
        size: IVec3,
        mut undo: Option<&mut BrickSnapshot>,
    ) -> Vec<BrickKey> {
        let c = self.clamp_dist();
        let hi = lo + size - 1;
        let (k0, k1) = (key_vec(key_of(lo)), key_vec(key_of(hi)));
        let mut changed = Vec::new();
        for kz in k0.z..=k1.z {
            for ky in k0.y..=k1.y {
                for kx in k0.x..=k1.x {
                    let key = [kx, ky, kz];
                    let existing = self.bricks.get(&key).cloned();
                    let mut data = existing
                        .clone()
                        .unwrap_or_else(|| vec![c; BRICK_LEN].into_boxed_slice());
                    let base = IVec3::new(kx, ky, kz) * BRICK;
                    let (a, b) = (base.max(lo), (base + (BRICK - 1)).min(hi));
                    let mut diff = false;
                    for z in a.z..=b.z {
                        for y in a.y..=b.y {
                            for x in a.x..=b.x {
                                let g = IVec3::new(x, y, z);
                                let v = block.at(g - block.min).clamp(-c, c);
                                if let Some(s) = data.get_mut(local_index(g)) {
                                    if s.to_bits() != v.to_bits() {
                                        *s = v;
                                        diff = true;
                                    }
                                }
                            }
                        }
                    }
                    if !diff {
                        continue;
                    }
                    if let Some(u) = undo.as_deref_mut() {
                        u.entry(key).or_insert(existing);
                    }
                    if data.iter().all(|&v| v >= c) {
                        self.bricks.remove(&key);
                    } else {
                        self.bricks.insert(key, data);
                    }
                    changed.push(key);
                }
            }
        }
        changed
    }

    /// Samples `f` over the box `[lo, hi]` (plus the band) at `voxel` spacing.
    pub fn from_fn(
        f: impl Fn(Vec3) -> f32 + Sync,
        lo: Vec3,
        hi: Vec3,
        voxel: f32,
    ) -> Result<Self, String> {
        let mut vol = Self::new(voxel);
        if !(lo.is_finite() && hi.is_finite()) || lo.cmpgt(hi).any() {
            return Err("empty bounds".to_owned());
        }
        let (v, c) = (vol.voxel, vol.clamp_dist());
        let pad = BAND as i32 + 2;
        let min = (lo / v).floor().as_ivec3() - pad;
        let max = (hi / v).ceil().as_ivec3() + pad;
        let size = max - min + 1;
        if size.max_element() > MAX_AXIS {
            return Err(format!("grid {size} too large, raise the voxel size"));
        }
        let mut blk = Block::new(min, size, c);
        let plane = size.x as usize * size.y as usize;
        par_slabs(&mut blk.data, plane, |k, slab| {
            let z = min.z + k as i32;
            for (i, s) in slab.iter_mut().enumerate() {
                let (x, y) = (i as i32 % size.x, i as i32 / size.x);
                let p = IVec3::new(min.x + x, min.y + y, z).as_vec3() * v;
                *s = f(p).clamp(-c, c);
            }
        });
        vol.scatter(&blk, min, size, None);
        Ok(vol)
    }

    /// Exact distance of a solis_model CSG tree (local space).
    pub fn from_csg(csg: &Csg, voxel: f32) -> Result<Self, String> {
        let b = csg.bounds();
        if !b.is_valid() {
            return Err("CSG has empty bounds".to_owned());
        }
        let sdf = Sdf::new(csg);
        Self::from_fn(|p| sdf.eval(p), b.min, b.max, voxel)
    }

    /// Re-distances every stored sample (chamfer sweep over the whole lattice box).
    pub fn redistance_all(&mut self) {
        let Some((lo, hi)) = self.lattice_bounds() else {
            return;
        };
        let min = lo - 2;
        let size = hi - lo + 5;
        let mut blk = self.gather(min, size);
        redistance(&mut blk, self.voxel, self.clamp_dist(), None);
        self.scatter(&blk, min + 1, size - 2, None);
    }

    /// The same shape sampled at a new voxel size (trilinear resample + re-distance).
    pub fn resampled(&self, voxel: f32) -> Result<Self, String> {
        let (lo, hi) = self.bounds().ok_or("empty volume")?;
        let mut out = Self::from_fn(|p| self.eval(p), lo, hi, voxel)?;
        out.redistance_all();
        Ok(out)
    }

    /// First surface crossing along the ray `ro + t rd` (`rd` unit length), sphere tracing
    /// on the trilinear field; `None` when it misses within `tmax`.
    pub fn raycast(&self, ro: Vec3, rd: Vec3, tmax: f32) -> Option<f32> {
        let (lo, hi) = self.bounds()?;
        let safe = |x: f32| if x.abs() < 1e-8 { 1e-8 } else { x };
        let inv = Vec3::new(1.0 / safe(rd.x), 1.0 / safe(rd.y), 1.0 / safe(rd.z));
        let (ta, tb) = ((lo - ro) * inv, (hi - ro) * inv);
        let t0 = ta.min(tb).max_element().max(0.0);
        let t1 = ta.max(tb).min_element().min(tmax);
        if t0 > t1 {
            return None;
        }
        let v = self.voxel;
        let (mut pt, mut pd) = (t0, self.eval(ro + rd * t0));
        if pd <= 0.0 {
            return Some(t0);
        }
        for _ in 0..8192 {
            let t = pt + (pd * 0.9).max(v * 0.3);
            if t > t1 {
                return None;
            }
            let d = self.eval(ro + rd * t);
            if d <= 0.0 {
                let s = pd / (pd - d).max(1e-12);
                return Some(pt + (t - pt) * s);
            }
            (pt, pd) = (t, d);
        }
        None
    }
}
