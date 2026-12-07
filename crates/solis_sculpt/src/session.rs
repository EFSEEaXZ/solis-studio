//! Sculpt session: a volume, its incremental mesher, strokes with distance-based dab
//! spacing and mirror symmetry, and one undo step per stroke (the bricks a stroke touched,
//! before and after).

use std::time::Instant;

use glam::Vec3;
use solis_core::scene::Mesh;

use crate::brush::{apply_dab, Brush, BrushKind, Dab};
use crate::remesh::Remesher;
use crate::volume::{BrickSnapshot, Volume};

const UNDO_LIMIT: usize = 64;

/// Timings in milliseconds (wall clock) and sizes of the last operations.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SculptStats {
    pub dabs: u64,
    /// Last dab, all mirror copies, including the local re-distance.
    pub last_dab_ms: f64,
    /// Sum over dabs since the last remesh.
    pub brush_ms: f64,
    pub remesh_ms: f64,
    pub chunks_remeshed: usize,
    pub assemble_ms: f64,
    pub triangles: usize,
}

struct Active {
    brush: Brush,
    last: Option<Vec3>,
    before: BrickSnapshot,
}

#[derive(Debug, Clone)]
struct Record {
    before: BrickSnapshot,
    after: BrickSnapshot,
}

pub struct Sculpt {
    pub vol: Volume,
    mesher: Remesher,
    undo: Vec<Record>,
    redo: Vec<Record>,
    active: Option<Active>,
    pub stats: SculptStats,
}

impl Sculpt {
    pub fn new(vol: Volume) -> Self {
        let mut mesher = Remesher::default();
        mesher.mark_all(&vol);
        Self {
            vol,
            mesher,
            undo: Vec::new(),
            redo: Vec::new(),
            active: None,
            stats: SculptStats::default(),
        }
    }

    pub fn voxel(&self) -> f32 {
        self.vol.voxel()
    }

    pub fn is_stroking(&self) -> bool {
        self.active.is_some()
    }

    pub fn undo_len(&self) -> usize {
        self.undo.len()
    }

    pub fn redo_len(&self) -> usize {
        self.redo.len()
    }

    pub fn begin_stroke(&mut self, brush: Brush) {
        self.end_stroke();
        self.active = Some(Active {
            brush,
            last: None,
            before: BrickSnapshot::new(),
        });
    }

    /// Moves the stroke to `p` (local space), placing dabs every `brush.spacing`; `normal`
    /// defaults to the field gradient at each dab. Returns the number of dabs placed.
    pub fn stroke_to(&mut self, p: Vec3, normal: Option<Vec3>) -> u32 {
        let Some(mut a) = self.active.take() else {
            return 0;
        };
        let grab = a.brush.kind == BrushKind::Grab;
        let spacing = a.brush.spacing(self.vol.voxel());
        let mut count = 0u32;
        match a.last {
            None => {
                if !grab {
                    self.dab(&mut a, p, normal, Vec3::ZERO);
                    count += 1;
                }
                a.last = Some(p);
            }
            Some(mut last) => {
                while count < 100_000 {
                    let seg = p - last;
                    let len = seg.length();
                    if len.is_nan() || len < spacing {
                        break;
                    }
                    let next = last + seg * (spacing / len);
                    let centre = if grab { last } else { next };
                    self.dab(&mut a, centre, normal, next - last);
                    last = next;
                    count += 1;
                }
                a.last = Some(last);
            }
        }
        self.active = Some(a);
        count
    }

    fn dab(&mut self, a: &mut Active, centre: Vec3, normal: Option<Vec3>, delta: Vec3) {
        let t0 = Instant::now();
        let n = normal
            .and_then(Vec3::try_normalize)
            .or_else(|| self.vol.gradient(centre).try_normalize())
            .unwrap_or(Vec3::Y);
        let tangent = (delta - n * delta.dot(n))
            .try_normalize()
            .unwrap_or_else(|| n.any_orthonormal_pair().0);
        let base = Dab {
            center: centre,
            normal: n,
            delta,
            tangent,
        };
        for s in a.brush.mirrors() {
            let changed = apply_dab(
                &mut self.vol,
                &a.brush,
                &base.mirrored(s),
                Some(&mut a.before),
            );
            self.mesher.mark(changed);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        self.stats.dabs += 1;
        self.stats.last_dab_ms = ms;
        self.stats.brush_ms += ms;
    }

    /// Closes the stroke as one undo step; false when it changed nothing.
    pub fn end_stroke(&mut self) -> bool {
        let Some(a) = self.active.take() else {
            return false;
        };
        if a.before.is_empty() {
            return false;
        }
        let after = a
            .before
            .keys()
            .map(|k| (*k, self.vol.brick(k).cloned()))
            .collect();
        self.undo.push(Record {
            before: a.before,
            after,
        });
        if self.undo.len() > UNDO_LIMIT {
            self.undo.remove(0);
        }
        self.redo.clear();
        true
    }

    /// One complete stroke through `points` (local space, normals from the field).
    pub fn stroke(&mut self, brush: Brush, points: &[Vec3]) -> u32 {
        self.begin_stroke(brush);
        let n: u32 = points.iter().map(|p| self.stroke_to(*p, None)).sum();
        self.end_stroke();
        n
    }

    fn restore(&mut self, snap: &BrickSnapshot) {
        for (k, v) in snap {
            self.vol.set_brick(*k, v.clone());
        }
        self.mesher.mark(snap.keys().copied());
    }

    pub fn undo(&mut self) -> bool {
        self.end_stroke();
        let Some(r) = self.undo.pop() else {
            return false;
        };
        self.restore(&r.before);
        self.redo.push(r);
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(r) = self.redo.pop() else {
            return false;
        };
        self.restore(&r.after);
        self.undo.push(r);
        true
    }

    pub fn needs_remesh(&self) -> bool {
        self.mesher.dirty_count() > 0
    }

    /// Re-meshes the dirty chunks; returns how many.
    pub fn remesh(&mut self) -> usize {
        let t0 = Instant::now();
        let n = self.mesher.update(&self.vol);
        self.stats.remesh_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.stats.chunks_remeshed = n;
        n
    }

    /// Re-meshes what is dirty and assembles the whole object mesh.
    pub fn mesh(&mut self, name: &str, material: u32) -> Mesh {
        self.remesh();
        let t0 = Instant::now();
        let m = self.mesher.assemble(name, material);
        self.stats.assemble_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.stats.triangles = m.indices.len() / 3;
        self.stats.brush_ms = 0.0;
        m
    }

    /// Resamples at a new voxel size (clears the undo history).
    pub fn resample(&mut self, voxel: f32) -> Result<(), String> {
        self.end_stroke();
        self.vol = self.vol.resampled(voxel)?;
        self.undo.clear();
        self.redo.clear();
        self.mesher.mark_all(&self.vol);
        Ok(())
    }

    /// Hit distance and surface normal along a unit ray (local space).
    pub fn raycast(&self, ro: Vec3, rd: Vec3, tmax: f32) -> Option<(f32, Vec3)> {
        let t = self.vol.raycast(ro, rd, tmax)?;
        let n = self
            .vol
            .gradient(ro + rd * t)
            .try_normalize()
            .unwrap_or(-rd);
        Some((t, n))
    }
}
