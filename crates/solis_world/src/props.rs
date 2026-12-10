//! Procedural starter props (`Boulder`, `PineTree`, `RuinedPillar`, `Crate`, `Barrel`)
//! with UVs, tangents and embedded PBR textures.

use glam::{Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use solis_core::scene::{Material, Mesh, Texture};

use crate::noise::{fbm2, worley2};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PropKind {
    Boulder,
    PineTree,
    RuinedPillar,
    Crate,
    Barrel,
}

impl PropKind {
    pub const ALL: [Self; 5] = [
        Self::Boulder,
        Self::PineTree,
        Self::RuinedPillar,
        Self::Crate,
        Self::Barrel,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Boulder => "boulder",
            Self::PineTree => "pine_tree",
            Self::RuinedPillar => "ruined_pillar",
            Self::Crate => "crate",
            Self::Barrel => "barrel",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Boulder => "Boulder",
            Self::PineTree => "Pine Tree",
            Self::RuinedPillar => "Ruined Pillar",
            Self::Crate => "Wooden Crate",
            Self::Barrel => "Barrel",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "boulder" | "rock" | "stone" => Some(Self::Boulder),
            "pine" | "pine_tree" | "tree" => Some(Self::PineTree),
            "pillar" | "ruined_pillar" | "column" => Some(Self::RuinedPillar),
            "crate" | "box" => Some(Self::Crate),
            "barrel" | "cask" => Some(Self::Barrel),
            _ => None,
        }
    }
}

pub struct PropAsset {
    pub mesh: Mesh,
    pub material: Material,
    pub textures: Vec<Texture>,
    pub footprint_radius: f32,
}

struct MeshBuilder {
    positions: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
}

struct FrustumSpec {
    segs: usize,
    y0: f32,
    y1: f32,
    r0: f32,
    r1: f32,
    v_range: [f32; 2],
    cap_bottom: bool,
    cap_top: bool,
    jitter: f32,
    seed: u64,
}

impl MeshBuilder {
    fn new() -> Self {
        Self {
            positions: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn push_frustum(&mut self, s: &FrustumSpec) {
        let base = self.positions.len() as u32;
        for ring in 0..=1 {
            let t = ring as f32;
            let y = s.y0 + (s.y1 - s.y0) * t;
            let r = s.r0 + (s.r1 - s.r0) * t;
            let v = s.v_range[0] + (s.v_range[1] - s.v_range[0]) * t;
            for seg in 0..=s.segs {
                let u = seg as f32 / s.segs as f32;
                let ang = u * std::f32::consts::TAU;
                let nj = if s.jitter > 0.0 {
                    1.0 + fbm2(
                        ang.cos() * 2.0,
                        ang.sin() * 2.0 + t * 2.0,
                        2,
                        2.0,
                        0.5,
                        s.seed,
                    ) * s.jitter
                } else {
                    1.0
                };
                self.positions
                    .push(Vec3::new(ang.cos() * r * nj, y, ang.sin() * r * nj));
                self.uvs.push(Vec2::new(u, v));
            }
        }
        let stride = (s.segs + 1) as u32;
        for seg in 0..s.segs as u32 {
            let (a, b) = (base + seg, base + seg + 1);
            let (c, d) = (a + stride, a + stride + 1);
            // Outward CCW winding around +Y with (cos, sin) parameterization.
            self.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
        if s.cap_bottom && s.r0 > 1e-4 {
            let cb = self.positions.len() as u32;
            self.positions.push(Vec3::new(0.0, s.y0, 0.0));
            self.uvs.push(Vec2::new(0.5, s.v_range[0]));
            for seg in 0..s.segs as u32 {
                self.indices
                    .extend_from_slice(&[cb, base + seg, base + seg + 1]);
            }
        }
        if s.cap_top && s.r1 > 1e-4 {
            let ct = self.positions.len() as u32;
            self.positions.push(Vec3::new(0.0, s.y1, 0.0));
            self.uvs.push(Vec2::new(0.5, s.v_range[1]));
            for seg in 0..s.segs as u32 {
                let c = base + stride + seg;
                self.indices.extend_from_slice(&[ct, c + 1, c]);
            }
        }
    }

    fn push_box(&mut self, min: Vec3, max: Vec3, v_range: [f32; 2]) {
        let p = [
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(max.x, max.y, min.z),
            Vec3::new(min.x, max.y, min.z),
            Vec3::new(min.x, min.y, max.z),
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(max.x, max.y, max.z),
            Vec3::new(min.x, max.y, max.z),
        ];
        let uvs = [
            Vec2::new(0.0, v_range[0]),
            Vec2::new(1.0, v_range[0]),
            Vec2::new(1.0, v_range[1]),
            Vec2::new(0.0, v_range[1]),
        ];
        let faces = [
            [4, 5, 6, 7],
            [1, 0, 3, 2],
            [5, 1, 2, 6],
            [0, 4, 7, 3],
            [7, 6, 2, 3],
            [0, 1, 5, 4],
        ];
        for f in faces {
            let b = self.positions.len() as u32;
            for (k, vi) in f.into_iter().enumerate() {
                self.positions.push(p[vi]);
                self.uvs.push(uvs[k]);
            }
            self.indices
                .extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
    }

    fn finish(self, name: &str, material: u32) -> Mesh {
        let mut normals = vec![Vec3::ZERO; self.positions.len()];
        for tri in self.indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|i| i as usize);
            let fn_ = (self.positions[b] - self.positions[a])
                .cross(self.positions[c] - self.positions[a]);
            normals[a] += fn_;
            normals[b] += fn_;
            normals[c] += fn_;
        }
        let normals: Vec<Vec3> = normals
            .into_iter()
            .map(|n| n.try_normalize().unwrap_or(Vec3::Y))
            .collect();
        let tangents: Vec<Vec4> = normals
            .iter()
            .map(|&n| {
                let ref_v = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                let t = n.cross(ref_v).try_normalize().unwrap_or(Vec3::X);
                Vec4::new(t.x, t.y, t.z, 1.0)
            })
            .collect();
        Mesh {
            name: name.to_owned(),
            positions: self.positions,
            normals: Some(normals),
            uvs: Some(self.uvs),
            tangents: Some(tangents),
            indices: self.indices,
            material,
        }
    }
}

fn make_boulder_texture(seed: u64) -> Texture {
    let sz = 128u32;
    let mut rgba8 = Vec::with_capacity((sz * sz * 4) as usize);
    for y in 0..sz {
        let v = y as f32 / sz as f32;
        for x in 0..sz {
            let u = x as f32 / sz as f32;
            let (wf, edge) = worley2(u * 6.0, v * 6.0, seed + 31);
            let n = fbm2(u * 8.0, v * 8.0, 3, 2.0, 0.5, seed + 7) * 0.5 + 0.5;
            let moss = (1.0 - v * 1.4).clamp(0.0, 1.0) * f32::from(u8::from(n > 0.55)) * 0.35;
            let base = 0.28 + 0.22 * n - 0.12 * (1.0 - edge.clamp(0.0, 1.0)) + 0.08 * (1.0 - wf);
            let r = (base * (1.0 - moss) + 0.14 * moss).clamp(0.04, 0.85);
            let g = (base * (1.0 - moss) + 0.28 * moss).clamp(0.04, 0.85);
            let b = (base * 1.04 * (1.0 - moss) + 0.10 * moss).clamp(0.04, 0.85);
            rgba8.extend_from_slice(&[
                (r * 255.0) as u8,
                (g * 255.0) as u8,
                (b * 255.0) as u8,
                255,
            ]);
        }
    }
    Texture {
        name: "boulder_albedo".to_owned(),
        width: sz,
        height: sz,
        srgb: true,
        rgba8,
    }
}

fn make_pine_texture(seed: u64) -> Texture {
    let sz = 128u32;
    let mut rgba8 = Vec::with_capacity((sz * sz * 4) as usize);
    for y in 0..sz {
        let v = y as f32 / sz as f32;
        for x in 0..sz {
            let u = x as f32 / sz as f32;
            let n = fbm2(u * 12.0, v * 12.0, 3, 2.0, 0.5, seed + 99) * 0.5 + 0.5;
            let (r, g, b) = if v < 0.55 {
                (0.07 + 0.05 * n, 0.20 + 0.14 * n, 0.08 + 0.04 * n)
            } else {
                let bark = fbm2(u * 18.0, v * 4.0, 2, 2.0, 0.5, seed + 13) * 0.5 + 0.5;
                (0.24 + 0.14 * bark, 0.15 + 0.09 * bark, 0.09 + 0.05 * bark)
            };
            rgba8.extend_from_slice(&[
                (r.clamp(0.0, 1.0) * 255.0) as u8,
                (g.clamp(0.0, 1.0) * 255.0) as u8,
                (b.clamp(0.0, 1.0) * 255.0) as u8,
                255,
            ]);
        }
    }
    Texture {
        name: "pine_albedo".to_owned(),
        width: sz,
        height: sz,
        srgb: true,
        rgba8,
    }
}

fn make_wood_texture(seed: u64) -> Texture {
    let sz = 128u32;
    let mut rgba8 = Vec::with_capacity((sz * sz * 4) as usize);
    for y in 0..sz {
        let v = y as f32 / sz as f32;
        for x in 0..sz {
            let u = x as f32 / sz as f32;
            let grain = fbm2(u * 4.0, v * 20.0, 3, 2.0, 0.5, seed + 41) * 0.5 + 0.5;
            let (r, g, b) = if !(0.15..=0.85).contains(&v) {
                (0.18, 0.19, 0.21)
            } else {
                (
                    0.38 + 0.18 * grain,
                    0.24 + 0.12 * grain,
                    0.12 + 0.06 * grain,
                )
            };
            rgba8.extend_from_slice(&[
                (r.clamp(0.0, 1.0) * 255.0) as u8,
                (g.clamp(0.0, 1.0) * 255.0) as u8,
                (b.clamp(0.0, 1.0) * 255.0) as u8,
                255,
            ]);
        }
    }
    Texture {
        name: "wood_albedo".to_owned(),
        width: sz,
        height: sz,
        srgb: true,
        rgba8,
    }
}

/// Builds a procedural starter prop (`Boulder`, `PineTree`, `RuinedPillar`, `Crate`, `Barrel`).
pub fn build_starter_prop(kind: PropKind, seed: u64) -> PropAsset {
    match kind {
        PropKind::Boulder => build_boulder(seed),
        PropKind::PineTree => build_pine_tree(seed),
        PropKind::RuinedPillar => build_ruined_pillar(seed),
        PropKind::Crate => build_crate(seed),
        PropKind::Barrel => build_barrel(seed),
    }
}

fn build_boulder(seed: u64) -> PropAsset {
    let (stacks, slices) = (10usize, 16usize);
    let mut mb = MeshBuilder::new();
    for st in 0..=stacks {
        let v = st as f32 / stacks as f32;
        let phi = v * std::f32::consts::PI;
        for sl in 0..=slices {
            let u = sl as f32 / slices as f32;
            let theta = u * std::f32::consts::TAU;
            let dir = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
            let disp = fbm2(
                dir.x * 1.9 + dir.y * 0.7,
                dir.z * 1.9 - dir.y * 0.5,
                3,
                2.0,
                0.5,
                seed,
            );
            let (_, edge) = worley2(dir.x * 2.2 + 1.3, dir.z * 2.2 + dir.y, seed + 17);
            let r = (0.72 + 0.24 * disp + 0.14 * edge.clamp(0.0, 1.0)).clamp(0.45, 1.15);
            let mut p = dir * r;
            p.y = p.y * 0.72 + 0.42;
            mb.positions.push(p);
            mb.uvs.push(Vec2::new(u, v));
        }
    }
    let stride = (slices + 1) as u32;
    for st in 0..stacks as u32 {
        for sl in 0..slices as u32 {
            let (a, b) = (st * stride + sl, st * stride + sl + 1);
            let (c, d) = (a + stride, a + stride + 1);
            mb.indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    let mut mat = Material::principled("BoulderMat", Vec3::ONE, 0.0, 0.82);
    mat.base_tex = Some(0);
    PropAsset {
        mesh: mb.finish("Boulder", 0),
        material: mat,
        textures: vec![make_boulder_texture(seed)],
        footprint_radius: 0.78,
    }
}

fn build_pine_tree(seed: u64) -> PropAsset {
    let mut mb = MeshBuilder::new();
    mb.push_frustum(&FrustumSpec {
        segs: 8,
        y0: -0.18,
        y1: 2.1,
        r0: 0.18,
        r1: 0.07,
        v_range: [0.62, 0.96],
        cap_bottom: true,
        cap_top: true,
        jitter: 0.05,
        seed,
    });
    for (k, (y0, y1, r0, r1)) in [
        (1.05, 2.35, 1.25, 0.18),
        (1.90, 3.25, 1.02, 0.15),
        (2.75, 4.05, 0.78, 0.10),
        (3.55, 4.75, 0.48, 0.01),
    ]
    .into_iter()
    .enumerate()
    {
        mb.push_frustum(&FrustumSpec {
            segs: 10,
            y0,
            y1,
            r0,
            r1,
            v_range: [0.05, 0.48],
            cap_bottom: true,
            cap_top: false,
            jitter: 0.12,
            seed: seed + (k as u64 + 1) * 131,
        });
    }
    let mut mat = Material::principled("PineTreeMat", Vec3::ONE, 0.0, 0.88);
    mat.base_tex = Some(0);
    PropAsset {
        mesh: mb.finish("PineTree", 0),
        material: mat,
        textures: vec![make_pine_texture(seed)],
        footprint_radius: 0.40,
    }
}

fn build_ruined_pillar(seed: u64) -> PropAsset {
    let mut mb = MeshBuilder::new();
    mb.push_box(
        Vec3::new(-0.46, -0.15, -0.46),
        Vec3::new(0.46, 0.30, 0.46),
        [0.05, 0.95],
    );
    mb.push_frustum(&FrustumSpec {
        segs: 12,
        y0: 0.30,
        y1: 2.45,
        r0: 0.34,
        r1: 0.30,
        v_range: [0.10, 0.90],
        cap_bottom: false,
        cap_top: true,
        jitter: 0.04,
        seed: seed + 19,
    });
    let mut mat = Material::principled("RuinedPillarMat", Vec3::ONE, 0.0, 0.80);
    mat.base_tex = Some(0);
    PropAsset {
        mesh: mb.finish("RuinedPillar", 0),
        material: mat,
        textures: vec![make_boulder_texture(seed + 409)],
        footprint_radius: 0.48,
    }
}

fn build_crate(seed: u64) -> PropAsset {
    let mut mb = MeshBuilder::new();
    mb.push_box(
        Vec3::new(-0.42, -0.04, -0.42),
        Vec3::new(0.42, 0.80, 0.42),
        [0.20, 0.80],
    );
    mb.push_box(
        Vec3::new(-0.44, 0.72, -0.44),
        Vec3::new(0.44, 0.82, 0.44),
        [0.02, 0.14],
    );
    let mut mat = Material::principled("CrateMat", Vec3::ONE, 0.05, 0.76);
    mat.base_tex = Some(0);
    PropAsset {
        mesh: mb.finish("Crate", 0),
        material: mat,
        textures: vec![make_wood_texture(seed)],
        footprint_radius: 0.45,
    }
}

fn build_barrel(seed: u64) -> PropAsset {
    let mut mb = MeshBuilder::new();
    mb.push_frustum(&FrustumSpec {
        segs: 14,
        y0: -0.04,
        y1: 0.46,
        r0: 0.32,
        r1: 0.40,
        v_range: [0.10, 0.50],
        cap_bottom: true,
        cap_top: false,
        jitter: 0.0,
        seed,
    });
    mb.push_frustum(&FrustumSpec {
        segs: 14,
        y0: 0.46,
        y1: 0.96,
        r0: 0.40,
        r1: 0.32,
        v_range: [0.50, 0.92],
        cap_bottom: false,
        cap_top: true,
        jitter: 0.0,
        seed,
    });
    let mut mat = Material::principled("BarrelMat", Vec3::ONE, 0.08, 0.70);
    mat.base_tex = Some(0);
    PropAsset {
        mesh: mb.finish("Barrel", 0),
        material: mat,
        textures: vec![make_wood_texture(seed + 71)],
        footprint_radius: 0.38,
    }
}
