//! Parametric modular level blockout generator (`Arena`, `Dungeon`, `Ruins`) with exact
//! `tile_size` grid snapping, box-mapped UVs and lightweight `Box`/`ConvexHull` `-colonly` colliders.

use glam::{Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use solis_core::scene::{Material, Mesh, Texture};
use solis_phys::{
    generate_collision_proxies, ColliderKind, CollisionProxy, DecomposeConfig, TriMesh,
};

use crate::noise::{fbm2, worley2, Rng};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlockoutPreset {
    #[default]
    Arena,
    Dungeon,
    Ruins,
}

impl BlockoutPreset {
    pub const ALL: [Self; 3] = [Self::Arena, Self::Dungeon, Self::Ruins];

    pub fn name(self) -> &'static str {
        match self {
            Self::Arena => "arena",
            Self::Dungeon => "dungeon",
            Self::Ruins => "ruins",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Arena => "Stone Arena",
            Self::Dungeon => "Dungeon Hall",
            Self::Ruins => "Ruined Sanctum",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "arena" | "colosseum" => Some(Self::Arena),
            "dungeon" | "hall" | "keep" => Some(Self::Dungeon),
            "ruins" | "sanctum" | "temple" => Some(Self::Ruins),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockoutConfig {
    pub preset: BlockoutPreset,
    pub seed: u64,
    pub grid_size: [usize; 2],
    pub tile_size: f32,
    pub wall_height: f32,
    pub center_xz: [f32; 2],
    pub base_y: f32,
    pub generate_colliders: bool,
}

impl Default for BlockoutConfig {
    fn default() -> Self {
        Self {
            preset: BlockoutPreset::Arena,
            seed: 901,
            grid_size: [7, 7],
            tile_size: 2.2,
            wall_height: 2.8,
            center_xz: [0.0, 0.0],
            base_y: 0.0,
            generate_colliders: true,
        }
    }
}

impl BlockoutConfig {
    pub fn exclusion_rect(&self, pad_m: f32) -> [f32; 4] {
        let hx = 0.5 * self.grid_size[0].max(3) as f32 * self.tile_size + pad_m;
        let hz = 0.5 * self.grid_size[1].max(3) as f32 * self.tile_size + pad_m;
        [
            self.center_xz[0] - hx,
            self.center_xz[1] - hz,
            self.center_xz[0] + hx,
            self.center_xz[1] + hz,
        ]
    }
}

pub struct BlockoutPiece {
    pub mesh: Mesh,
    pub collider_kind: ColliderKind,
}

pub struct BlockoutOutput {
    pub meshes: Vec<Mesh>,
    pub material: Material,
    pub texture: Texture,
    pub colliders: Vec<CollisionProxy>,
    pub exclusion_rect: [f32; 4],
}

struct MeshAcc {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
}

impl MeshAcc {
    fn new() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn push_box(&mut self, min: Vec3, max: Vec3, uv_scale: f32) {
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
        // (corner indices CCW outward, face normal, UV projection axes)
        let faces: [([usize; 4], Vec3, u8); 6] = [
            ([4, 5, 6, 7], Vec3::Z, 0),
            ([1, 0, 3, 2], Vec3::NEG_Z, 0),
            ([5, 1, 2, 6], Vec3::X, 1),
            ([0, 4, 7, 3], Vec3::NEG_X, 1),
            ([7, 6, 2, 3], Vec3::Y, 2),
            ([0, 1, 5, 4], Vec3::NEG_Y, 2),
        ];
        for (idx, n, axis) in faces {
            let base = self.positions.len() as u32;
            for vi in idx {
                let v = p[vi];
                let uv = match axis {
                    0 => Vec2::new(v.x * uv_scale, v.y * uv_scale),
                    1 => Vec2::new(v.z * uv_scale, v.y * uv_scale),
                    _ => Vec2::new(v.x * uv_scale, v.z * uv_scale),
                };
                self.positions.push(v);
                self.normals.push(n);
                self.uvs.push(uv);
            }
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    fn push_cylinder(&mut self, center_xz: [f32; 2], y0: f32, y1: f32, r: f32, segs: usize) {
        let base = self.positions.len() as u32;
        for ring in 0..=1 {
            let y = if ring == 0 { y0 } else { y1 };
            let v = y * 0.5;
            for s in 0..=segs {
                let u = s as f32 / segs as f32;
                let ang = u * std::f32::consts::TAU;
                let nx = ang.cos();
                let nz = ang.sin();
                self.positions
                    .push(Vec3::new(center_xz[0] + nx * r, y, center_xz[1] + nz * r));
                self.normals.push(Vec3::new(nx, 0.0, nz));
                self.uvs.push(Vec2::new(u * 2.0, v));
            }
        }
        let stride = (segs + 1) as u32;
        for s in 0..segs as u32 {
            let a = base + s;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            self.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
        // Top cap
        let tc = self.positions.len() as u32;
        self.positions
            .push(Vec3::new(center_xz[0], y1, center_xz[1]));
        self.normals.push(Vec3::Y);
        self.uvs.push(Vec2::new(0.5, 0.5));
        for s in 0..=segs {
            let ang = (s as f32 / segs as f32) * std::f32::consts::TAU;
            self.positions.push(Vec3::new(
                center_xz[0] + ang.cos() * r,
                y1,
                center_xz[1] + ang.sin() * r,
            ));
            self.normals.push(Vec3::Y);
            self.uvs
                .push(Vec2::new(0.5 + 0.5 * ang.cos(), 0.5 + 0.5 * ang.sin()));
        }
        for s in 0..segs as u32 {
            self.indices
                .extend_from_slice(&[tc, tc + 2 + s, tc + 1 + s]);
        }
    }

    fn into_mesh(self, name: &str, material: u32) -> Mesh {
        let tangents: Vec<Vec4> = self
            .normals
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
            normals: Some(self.normals),
            uvs: Some(self.uvs),
            tangents: Some(tangents),
            indices: self.indices,
            material,
        }
    }
}

fn make_stone_texture(seed: u64) -> Texture {
    let sz = 256u32;
    let mut rgba8 = Vec::with_capacity((sz * sz * 4) as usize);
    for y in 0..sz {
        let v = y as f32 / sz as f32;
        for x in 0..sz {
            let u = x as f32 / sz as f32;
            // Ashlar masonry courses + stone weathering
            let row = (v * 6.0).floor();
            let shift = if (row as i32) % 2 == 0 { 0.0 } else { 0.5 };
            let bu = (u * 4.0 + shift).fract();
            let bv = (v * 6.0).fract();
            let mortar = (bu < 0.045 || bv < 0.055) as u8 as f32;
            let (_, edge) = worley2(u * 10.0, v * 10.0, seed + 11);
            let n = fbm2(u * 12.0, v * 12.0, 3, 2.0, 0.5, seed + 29) * 0.5 + 0.5;
            let block_var =
                ((row * 17.3 + (u * 4.0 + shift).floor() * 31.7).sin() * 0.5 + 0.5) * 0.10;
            let base = (0.34 + 0.16 * n + block_var - 0.08 * (1.0 - edge.clamp(0.0, 1.0)))
                * (1.0 - 0.45 * mortar);
            let r = (base * 1.04).clamp(0.05, 0.90);
            let g = (base * 0.99).clamp(0.05, 0.90);
            let b = (base * 0.91).clamp(0.05, 0.90);
            rgba8.extend_from_slice(&[
                (r * 255.0) as u8,
                (g * 255.0) as u8,
                (b * 255.0) as u8,
                255,
            ]);
        }
    }
    Texture {
        name: "blockout_stone_albedo".to_owned(),
        width: sz,
        height: sz,
        srgb: true,
        rgba8,
    }
}

fn add_box_collider(
    colliders: &mut Vec<CollisionProxy>,
    name: &str,
    min: Vec3,
    max: Vec3,
    kind: ColliderKind,
) {
    let mut acc = MeshAcc::new();
    acc.push_box(min, max, 1.0);
    let tm = TriMesh::new(acc.positions, acc.indices);
    if let Ok((mut proxies, _)) = generate_collision_proxies(
        name,
        &tm,
        &DecomposeConfig {
            kind,
            max_hulls: 1,
            max_verts_per_hull: 24,
            min_thickness: 0.01,
        },
    ) {
        colliders.append(&mut proxies);
    }
}

/// Generates a snapped modular level blockout (`Floor`, `Walls`, `Pillars`, `Stairs`) + `-colonly` colliders.
pub fn generate_level_blockout(cfg: &BlockoutConfig, material: u32) -> BlockoutOutput {
    let nx = cfg.grid_size[0].clamp(3, 25);
    let nz = cfg.grid_size[1].clamp(3, 25);
    let ts = cfg.tile_size.clamp(1.0, 8.0);
    let wh = cfg.wall_height.clamp(1.2, 8.0);
    let cx = cfg.center_xz[0];
    let cz = cfg.center_xz[1];
    let y0 = cfg.base_y;
    let total_w = nx as f32 * ts;
    let total_d = nz as f32 * ts;
    let x0 = cx - 0.5 * total_w;
    let z0 = cz - 0.5 * total_d;

    let mut floor = MeshAcc::new();
    let mut walls = MeshAcc::new();
    let mut pillars = MeshAcc::new();
    let mut stairs = MeshAcc::new();
    let mut colliders = Vec::new();
    let mut rng = Rng::new(cfg.seed);

    // 1. Foundation plinth + tiled floor deck.
    let f_min = Vec3::new(x0, y0 - 1.4, z0);
    let f_max = Vec3::new(x0 + total_w, y0 + 0.18, z0 + total_d);
    floor.push_box(f_min, f_max, 0.35);
    if cfg.generate_colliders {
        add_box_collider(
            &mut colliders,
            "BlockoutFloor",
            Vec3::new(x0, y0 - 0.4, z0),
            f_max,
            ColliderKind::Box,
        );
    }

    // 2. Perimeter walls & entrance doorways on midpoints.
    let wall_t = (ts * 0.24).clamp(0.32, 0.85);
    let mid_x = nx / 2;
    let mid_z = nz / 2;

    for gx in 0..nx {
        for gz in 0..nz {
            let is_edge_x = gx == 0 || gx + 1 == nx;
            let is_edge_z = gz == 0 || gz + 1 == nz;
            if !is_edge_x && !is_edge_z {
                // Interior dungeon divider walls or arena dais step.
                if cfg.preset == BlockoutPreset::Dungeon && gx == mid_x && gz != mid_z {
                    let tx0 = x0 + gx as f32 * ts + 0.5 * (ts - wall_t);
                    let tz0 = z0 + gz as f32 * ts;
                    let wmin = Vec3::new(tx0, y0 + 0.18, tz0);
                    let wmax = Vec3::new(tx0 + wall_t, y0 + wh, tz0 + ts);
                    walls.push_box(wmin, wmax, 0.4);
                    if cfg.generate_colliders {
                        add_box_collider(
                            &mut colliders,
                            &format!("Wall_Int_{gx}_{gz}"),
                            wmin,
                            wmax,
                            ColliderKind::Box,
                        );
                    }
                }
                continue;
            }

            let is_gate = (is_edge_z && gx == mid_x) || (is_edge_x && gz == mid_z);
            let tx = x0 + gx as f32 * ts;
            let tz = z0 + gz as f32 * ts;

            if is_gate {
                // Arch lintel spanning the doorway + exterior stepped stairs down to terrain.
                let lintel_y = y0 + wh * 0.72;
                let (lmin, lmax) = if is_edge_z {
                    let wz = if gz == 0 { tz } else { tz + ts - wall_t };
                    (
                        Vec3::new(tx, lintel_y, wz),
                        Vec3::new(tx + ts, y0 + wh, wz + wall_t),
                    )
                } else {
                    let wx = if gx == 0 { tx } else { tx + ts - wall_t };
                    (
                        Vec3::new(wx, lintel_y, tz),
                        Vec3::new(wx + wall_t, y0 + wh, tz + ts),
                    )
                };
                walls.push_box(lmin, lmax, 0.4);

                // Stepped stair flight outside the entrance.
                for step in 0..4 {
                    let sy = y0 + 0.18 - (step as f32 + 1.0) * 0.22;
                    let s_off = (step as f32 + 1.0) * 0.42;
                    let (smin, smax) = if gz == 0 {
                        (
                            Vec3::new(tx + 0.15, sy - 0.45, tz - s_off),
                            Vec3::new(tx + ts - 0.15, sy + 0.22, tz - s_off + 0.44),
                        )
                    } else if gz + 1 == nz {
                        (
                            Vec3::new(tx + 0.15, sy - 0.45, tz + ts + s_off - 0.44),
                            Vec3::new(tx + ts - 0.15, sy + 0.22, tz + ts + s_off),
                        )
                    } else if gx == 0 {
                        (
                            Vec3::new(tx - s_off, sy - 0.45, tz + 0.15),
                            Vec3::new(tx - s_off + 0.44, sy + 0.22, tz + ts - 0.15),
                        )
                    } else {
                        (
                            Vec3::new(tx + ts + s_off - 0.44, sy - 0.45, tz + 0.15),
                            Vec3::new(tx + ts + s_off, sy + 0.22, tz + ts - 0.15),
                        )
                    };
                    stairs.push_box(smin, smax, 0.45);
                }
                continue;
            }

            // Ruined walls drop height randomly on `Ruins` preset.
            let seg_h = match cfg.preset {
                BlockoutPreset::Ruins => {
                    let r = rng.f32();
                    if r < 0.28 {
                        wh * 0.28
                    } else if r < 0.65 {
                        wh * 0.62
                    } else {
                        wh
                    }
                }
                _ => wh,
            };

            if is_edge_z {
                let wz = if gz == 0 { tz } else { tz + ts - wall_t };
                let wmin = Vec3::new(tx, y0 + 0.18, wz);
                let wmax = Vec3::new(tx + ts, y0 + seg_h, wz + wall_t);
                walls.push_box(wmin, wmax, 0.4);
                if cfg.generate_colliders {
                    add_box_collider(
                        &mut colliders,
                        &format!("Wall_Z_{gx}_{gz}"),
                        wmin,
                        wmax,
                        ColliderKind::Box,
                    );
                }
            } else {
                let wx = if gx == 0 { tx } else { tx + ts - wall_t };
                let wmin = Vec3::new(wx, y0 + 0.18, tz);
                let wmax = Vec3::new(wx + wall_t, y0 + seg_h, tz + ts);
                walls.push_box(wmin, wmax, 0.4);
                if cfg.generate_colliders {
                    add_box_collider(
                        &mut colliders,
                        &format!("Wall_X_{gx}_{gz}"),
                        wmin,
                        wmax,
                        ColliderKind::Box,
                    );
                }
            }
        }
    }

    // 3. Corner & interior colonnade pillars.
    let col_r = (ts * 0.16).clamp(0.22, 0.45);
    let pillar_coords = [
        [x0 + ts, z0 + ts],
        [x0 + total_w - ts, z0 + ts],
        [x0 + ts, z0 + total_d - ts],
        [x0 + total_w - ts, z0 + total_d - ts],
    ];
    for (pi, p_xz) in pillar_coords.into_iter().enumerate() {
        let ph = if cfg.preset == BlockoutPreset::Ruins && pi % 2 == 1 {
            wh * 0.68
        } else {
            wh * 1.12
        };
        pillars.push_box(
            Vec3::new(p_xz[0] - col_r * 1.35, y0 + 0.18, p_xz[1] - col_r * 1.35),
            Vec3::new(p_xz[0] + col_r * 1.35, y0 + 0.44, p_xz[1] + col_r * 1.35),
            0.4,
        );
        pillars.push_cylinder(p_xz, y0 + 0.44, y0 + ph, col_r, 10);
        if cfg.generate_colliders {
            add_box_collider(
                &mut colliders,
                &format!("Pillar_{pi}"),
                Vec3::new(p_xz[0] - col_r, y0 + 0.18, p_xz[1] - col_r),
                Vec3::new(p_xz[0] + col_r, y0 + ph, p_xz[1] + col_r),
                ColliderKind::ConvexHull,
            );
        }
    }

    let mut meshes = vec![floor.into_mesh("BlockoutFloor", material)];
    if !walls.indices.is_empty() {
        meshes.push(walls.into_mesh("BlockoutWalls", material));
    }
    if !pillars.indices.is_empty() {
        meshes.push(pillars.into_mesh("BlockoutPillars", material));
    }
    if !stairs.indices.is_empty() {
        meshes.push(stairs.into_mesh("BlockoutStairs", material));
    }

    let tex = make_stone_texture(cfg.seed);
    let mut mat = Material::principled("BlockoutStoneMat", Vec3::ONE, 0.0, 0.80);
    mat.base_tex = Some(0);

    BlockoutOutput {
        meshes,
        material: mat,
        texture: tex,
        colliders,
        exclusion_rect: cfg.exclusion_rect(1.5),
    }
}
