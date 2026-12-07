//! Deformable bodies (cloth and pressure soft bodies) built from triangle meshes.

use std::collections::BTreeMap;

use glam::Vec3;

use super::constraints::{dihedral, mesh_volume, Bend, Distance, IsoBend, Tether, Volume};
use super::wind::Aero;
use crate::mesh::TriMesh;

/// Material of a deformable body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeformParams {
    /// Total mass in kg (lumped to vertices by triangle area).
    pub mass: f32,
    /// Edge compliance (m/N): 0 = inextensible.
    pub stretch_compliance: f32,
    /// Edge compliance under compression (m/N); >= `stretch_compliance`.
    pub compression_compliance: f32,
    /// Bending compliance (isometric bending energy for cloth, rad^2/J for dihedral); larger
    /// = softer, finer folds. Very stiff cloth bending (< ~10) fights the inextensible
    /// edges with one iteration per substep and can pump energy.
    pub bend_compliance: f32,
    /// Velocity damping per second.
    pub damping: f32,
    /// Collision radius of each particle in metres.
    pub thickness: f32,
    pub friction: f32,
    /// Soft bodies: target volume as a multiple of the rest volume (1 = rest).
    pub pressure: f32,
    /// Soft bodies: volume compliance (m^3/N); 0 = incompressible.
    pub volume_compliance: f32,
    pub aero: Aero,
}

impl Default for DeformParams {
    fn default() -> Self {
        Self {
            mass: 0.3,
            stretch_compliance: 1e-7,
            compression_compliance: 1e-7,
            bend_compliance: 100.0,
            damping: 0.2,
            thickness: 0.01,
            friction: 0.4,
            pressure: 1.0,
            volume_compliance: 0.0,
            aero: Aero::default(),
        }
    }
}

/// Directed edge `(a, b)` of a triangle and its opposite vertex.
type Wing = (u32, u32, u32);

/// Particle system with XPBD constraints.
#[derive(Debug, Clone, Default)]
pub struct Deformable {
    pub x: Vec<Vec3>,
    pub v: Vec<Vec3>,
    pub prev: Vec<Vec3>,
    /// Inverse masses; 0 = pinned.
    pub w: Vec<f32>,
    pub tris: Vec<[u32; 3]>,
    pub distance: Vec<Distance>,
    pub bend: Vec<Bend>,
    pub iso_bend: Vec<IsoBend>,
    pub tethers: Vec<Tether>,
    pub volume: Option<Volume>,
    pub thickness: f32,
    pub friction: f32,
    pub damping: f32,
    pub aero: Aero,
    pub(crate) force: Vec<Vec3>,
}

/// Merges vertices with bit-identical positions. Returns the welded positions, triangles and
/// the input-vertex -> particle map.
pub fn weld(positions: &[Vec3], indices: &[u32]) -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<u32>) {
    let mut key: BTreeMap<[u32; 3], u32> = BTreeMap::new();
    let mut out = Vec::new();
    let mut map = Vec::with_capacity(positions.len());
    for p in positions {
        let k = p.to_array().map(f32::to_bits);
        let id = *key.entry(k).or_insert_with(|| {
            out.push(*p);
            (out.len() - 1) as u32
        });
        map.push(id);
    }
    let tris = indices
        .as_chunks::<3>()
        .0
        .iter()
        .filter_map(|t| {
            let m = |i: u32| map.get(i as usize).copied();
            let tri = [m(t[0])?, m(t[1])?, m(t[2])?];
            (tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2]).then_some(tri)
        })
        .collect();
    (out, tris, map)
}

/// Flat grid of `nx * nz` vertices in the XZ plane, centred on the origin, facing +Y.
pub fn grid_mesh(nx: u32, nz: u32, size_x: f32, size_z: f32) -> TriMesh {
    let (nx, nz) = (nx.max(2), nz.max(2));
    let mut positions = Vec::with_capacity((nx * nz) as usize);
    for k in 0..nz {
        for i in 0..nx {
            let u = i as f32 / (nx - 1) as f32 - 0.5;
            let v = k as f32 / (nz - 1) as f32 - 0.5;
            positions.push(Vec3::new(u * size_x, 0.0, v * size_z));
        }
    }
    let mut indices = Vec::with_capacity(((nx - 1) * (nz - 1) * 6) as usize);
    for k in 0..nz - 1 {
        for i in 0..nx - 1 {
            let a = k * nx + i;
            let (b, c, d) = (a + 1, a + nx, a + nx + 1);
            // Alternate the diagonal for an isotropic fold pattern.
            if (i + k) % 2 == 0 {
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            } else {
                indices.extend_from_slice(&[a, c, d, a, d, b]);
            }
        }
    }
    TriMesh::new(positions, indices)
}

fn lumped_inv_mass(x: &[Vec3], tris: &[[u32; 3]], mass: f32) -> Vec<f32> {
    let mut m = vec![0.0f32; x.len()];
    let mut total = 0.0;
    for t in tris {
        let [a, b, c] = t.map(|i| i as usize);
        let area = 0.5 * (x[b] - x[a]).cross(x[c] - x[a]).length();
        for k in [a, b, c] {
            m[k] += area / 3.0;
        }
        total += area;
    }
    let scale = mass.max(1e-6) / total.max(1e-12);
    m.iter()
        .map(|&mi| if mi > 0.0 { 1.0 / (mi * scale) } else { 0.0 })
        .collect()
}

impl Deformable {
    /// `iso`: isometric bending (flat-rest cloth) instead of dihedral angles.
    fn base(x: Vec<Vec3>, tris: Vec<[u32; 3]>, p: &DeformParams, iso: bool) -> Self {
        let n = x.len();
        let tris: Vec<[u32; 3]> = tris
            .into_iter()
            .filter(|t| t.iter().all(|&i| (i as usize) < n))
            .collect();
        let w = lumped_inv_mass(&x, &tris, p.mass);
        let mut edges: BTreeMap<(u32, u32), Vec<Wing>> = BTreeMap::new();
        for t in &tris {
            for k in 0..3 {
                let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                edges
                    .entry((a.min(b), a.max(b)))
                    .or_default()
                    .push((a, b, c));
            }
        }
        let mut distance = Vec::new();
        let mut bend = Vec::new();
        let mut iso_bend = Vec::new();
        for (&(i, j), adj) in &edges {
            distance.push(Distance {
                i,
                j,
                rest: x[i as usize].distance(x[j as usize]),
                compliance: p.stretch_compliance,
                compression: p.compression_compliance.max(p.stretch_compliance),
                lambda: 0.0,
            });
            if let [(a, b, c), (_, _, d)] = adj.as_slice() {
                let v = [*a, *b, *c, *d];
                let [pa, pb, pc, pd] = v.map(|k| x[k as usize]);
                if iso {
                    iso_bend.extend(IsoBend::new(v, [pa, pb, pc, pd], p.bend_compliance));
                } else if let Some((rest, _)) = dihedral(pa, pb, pc, pd) {
                    bend.push(Bend {
                        v,
                        rest,
                        compliance: p.bend_compliance,
                        lambda: 0.0,
                    });
                }
            }
        }
        Self {
            v: vec![Vec3::ZERO; n],
            prev: x.clone(),
            force: vec![Vec3::ZERO; n],
            x,
            w,
            tris,
            distance,
            bend,
            iso_bend,
            tethers: Vec::new(),
            volume: None,
            thickness: p.thickness.max(1e-4),
            friction: p.friction.max(0.0),
            damping: p.damping.max(0.0),
            aero: p.aero,
        }
    }

    /// Cloth from a welded triangle mesh (world space); `pinned[i]` fixes particle `i`.
    /// Pinned cloth gets long range attachments to the nearest pin.
    pub fn cloth(x: Vec<Vec3>, tris: Vec<[u32; 3]>, pinned: &[bool], p: &DeformParams) -> Self {
        let mut d = Self::base(x, tris, p, true);
        let pins: Vec<u32> = (0..d.x.len() as u32)
            .filter(|&i| pinned.get(i as usize).copied().unwrap_or(false))
            .collect();
        for &i in &pins {
            d.w[i as usize] = 0.0;
        }
        if !pins.is_empty() {
            for i in 0..d.x.len() {
                if d.w[i] <= 0.0 {
                    continue;
                }
                let near = pins.iter().copied().min_by(|&a, &b| {
                    let da = d.x[i].distance_squared(d.x[a as usize]);
                    let db = d.x[i].distance_squared(d.x[b as usize]);
                    da.total_cmp(&db).then(a.cmp(&b))
                });
                if let Some(pin) = near {
                    let max = d.x[i].distance(d.x[pin as usize]) * 1.01;
                    d.tethers.push(Tether {
                        i: i as u32,
                        pin,
                        max,
                    });
                }
            }
        }
        d
    }

    /// Pressure soft body from a closed, welded, outward CCW triangle mesh.
    pub fn soft(x: Vec<Vec3>, tris: Vec<[u32; 3]>, p: &DeformParams) -> Self {
        let mut d = Self::base(x, tris, p, false);
        let rest = mesh_volume(&d.x, &d.tris).abs();
        d.volume = Some(Volume {
            rest,
            pressure: p.pressure.max(0.0),
            compliance: p.volume_compliance.max(0.0),
            lambda: 0.0,
        });
        d
    }

    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    pub fn current_volume(&self) -> f32 {
        mesh_volume(&self.x, &self.tris)
    }

    /// Largest relative edge elongation `len / rest - 1`.
    pub fn max_stretch(&self) -> f32 {
        self.distance
            .iter()
            .map(|c| {
                let l = self.x[c.i as usize].distance(self.x[c.j as usize]);
                l / c.rest.max(1e-9) - 1.0
            })
            .fold(0.0, f32::max)
    }

    pub fn max_speed(&self) -> f32 {
        self.v.iter().map(|v| v.length()).fold(0.0, f32::max)
    }

    /// Area-weighted smooth vertex normals.
    pub fn normals(&self) -> Vec<Vec3> {
        smooth_normals(&self.x, &self.tris)
    }
}

/// Area-weighted smooth normals of a triangle mesh.
pub fn smooth_normals(x: &[Vec3], tris: &[[u32; 3]]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; x.len()];
    for t in tris {
        let [a, b, c] = t.map(|i| i as usize);
        if a >= x.len() || b >= x.len() || c >= x.len() {
            continue;
        }
        let f = (x[b] - x[a]).cross(x[c] - x[a]);
        n[a] += f;
        n[b] += f;
        n[c] += f;
    }
    n.iter().map(|v| v.normalize_or(Vec3::Y)).collect()
}
