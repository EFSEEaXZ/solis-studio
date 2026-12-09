//! Scene -> GPU buffers: BVH-ordered triangles + attributes, materials, light CDF,
//! texture atlas (one u32 RGBA8 buffer) and the shared tables buffer (Sobol + GGX LUTs).

use std::time::Instant;

use anyhow::{bail, Result};
use bytemuck::Zeroable;
use glam::Vec3;
use solis_core::bvh::{Bvh, BvhNode};
use solis_core::microfacet::{luts, N_D, N_E};
use solis_core::scene::{Material, Scene, TriAttrs, Triangle};
use solis_core::sobol::sobol_byte_tables;

use crate::gpu_types::{GpuLight, GpuMaterial, GpuTexInfo, GpuTriAttr, GpuTriangle};

/// Word offsets inside the tables buffer (mirror of TAB_* in common.wgsl).
pub const TAB_SOBOL: usize = 0;
pub const TAB_E: usize = TAB_SOBOL + 3 * 1024;
pub const TAB_EAVG: usize = TAB_E + N_E * N_E;
pub const TAB_FAVG: usize = TAB_EAVG + N_E;
pub const TAB_EDIEL: usize = TAB_FAVG + N_D;
pub const TAB_LEN: usize = TAB_EDIEL + N_D * N_D * N_D;
const _: () = assert!(TAB_E == 3072 && TAB_EAVG == 4096 && TAB_FAVG == 4128 && TAB_EDIEL == 4144);

const NONE: u32 = u32::MAX;

pub struct PackedScene {
    pub triangles: Vec<GpuTriangle>,
    pub attrs: Vec<GpuTriAttr>,
    pub nodes: Vec<BvhNode>,
    pub materials: Vec<GpuMaterial>,
    /// Never empty (a zeroed dummy is inserted); use `light_count`.
    pub lights: Vec<GpuLight>,
    pub light_count: u32,
    pub light_area: f32,
    /// Never empty; real count in `tex_count`.
    pub tex_infos: Vec<GpuTexInfo>,
    pub tex_count: u32,
    pub texels: Vec<u32>,
    pub tables: Vec<u32>,
    pub bvh_build_ms: f64,
}

fn lane(v: Vec3) -> [f32; 4] {
    [v.x, v.y, v.z, 0.0]
}

fn gpu_triangle(t: &Triangle) -> GpuTriangle {
    GpuTriangle {
        v0: t.v[0].to_array(),
        material: t.material,
        e1: lane(t.v[1] - t.v[0]),
        e2: lane(t.v[2] - t.v[0]),
    }
}

fn gpu_attr(t: &Triangle, a: &TriAttrs) -> GpuTriAttr {
    GpuTriAttr {
        n: t.n.map(lane),
        t: a.tangent.map(|v| v.to_array()),
        uv01: [a.uv[0].x, a.uv[0].y, a.uv[1].x, a.uv[1].y],
        uv2: [a.uv[2].x, a.uv[2].y, 0.0, 0.0],
    }
}

pub fn gpu_material(m: &Material) -> GpuMaterial {
    if m.kind == solis_core::scene::MaterialKind::Hair {
        return hair_material(m);
    }
    GpuMaterial {
        base: m.albedo.to_array(),
        kind: m.kind.gpu_id(),
        emission: m.emission.to_array(),
        flags: u32::from(m.two_sided_emission),
        absorb: m.absorption.to_array(),
        ior: m.ior,
        metallic: m.metallic,
        roughness: m.roughness,
        transmission: m.transmission,
        normal_scale: m.normal_scale,
        base_tex: m.base_tex.unwrap_or(NONE),
        mr_tex: m.mr_tex.unwrap_or(NONE),
        normal_tex: m.normal_tex.unwrap_or(NONE),
        ao_tex: m.ao_tex.unwrap_or(NONE),
    }
}

/// Hair lanes: absorb = sigma_a (Melanin + tint), roughness / metallic = longitudinal /
/// azimuthal roughness, transmission = Coat, normal_scale = cuticle tilt in radians.
fn hair_material(m: &Material) -> GpuMaterial {
    let h = &m.hair;
    let sigma = solis_core::hair_bsdf::hair_sigma(h);
    GpuMaterial {
        base: solis_core::hair_bsdf::hair_albedo(sigma, h.radial_roughness).to_array(),
        kind: m.kind.gpu_id(),
        emission: [0.0; 3],
        flags: 0,
        absorb: sigma.to_array(),
        ior: m.ior,
        metallic: h.radial_roughness,
        roughness: h.roughness,
        transmission: h.coat,
        normal_scale: h.offset_deg.to_radians(),
        base_tex: NONE,
        mr_tex: NONE,
        normal_tex: NONE,
        ao_tex: NONE,
    }
}

/// Byte-sliced Sobol tables followed by the GGX energy-compensation tables (f32 bits).
pub fn build_tables() -> Vec<u32> {
    let mut t = vec![0u32; TAB_LEN];
    let sobol = sobol_byte_tables();
    t[TAB_SOBOL..TAB_SOBOL + sobol.len()].copy_from_slice(&sobol);
    let l = luts();
    let put = |t: &mut Vec<u32>, off: usize, src: &[f32]| {
        for (dst, v) in t[off..off + src.len()].iter_mut().zip(src) {
            *dst = v.to_bits();
        }
    };
    put(&mut t, TAB_E, &l.e);
    put(&mut t, TAB_EAVG, &l.e_avg);
    put(&mut t, TAB_FAVG, &l.f_avg);
    put(&mut t, TAB_EDIEL, &l.e_diel);
    t
}

pub(crate) fn pack_textures(
    textures: &[solis_core::scene::Texture],
) -> Result<(Vec<GpuTexInfo>, Vec<u32>)> {
    let mut infos = Vec::new();
    let mut texels = Vec::new();
    for tex in textures {
        let n = tex.width as usize * tex.height as usize;
        if tex.rgba8.len() != n * 4 || n == 0 {
            bail!(
                "texture '{}' has {} bytes for {}x{}",
                tex.name,
                tex.rgba8.len(),
                tex.width,
                tex.height
            );
        }
        infos.push(GpuTexInfo {
            offset: u32::try_from(texels.len())?,
            width: tex.width,
            height: tex.height,
            srgb: u32::from(tex.srgb),
        });
        texels.extend(
            tex.rgba8
                .as_chunks::<4>()
                .0
                .iter()
                .map(|px| u32::from_le_bytes(*px)),
        );
    }
    if infos.is_empty() {
        infos.push(GpuTexInfo::zeroed());
    }
    if texels.is_empty() {
        texels.push(0);
    }
    Ok((infos, texels))
}

pub fn pack_scene(scene: &Scene) -> Result<PackedScene> {
    let (tris, tri_attrs) = scene.flatten()?;
    let g = pack_tris(&tris, &tri_attrs, &scene.materials);
    let (tex_infos, texels) = pack_textures(&scene.textures)?;
    Ok(PackedScene {
        triangles: g.triangles,
        attrs: g.attrs,
        nodes: g.nodes,
        materials: g.materials,
        lights: g.lights,
        light_count: g.light_count,
        light_area: g.light_area,
        tex_infos,
        tex_count: scene.textures.len() as u32,
        texels,
        tables: build_tables(),
        bvh_build_ms: g.bvh_build_ms,
    })
}

/// Geometry-dependent buffers only (no textures, no tables), for live editor updates.
pub struct PackedGeometry {
    pub triangles: Vec<GpuTriangle>,
    pub attrs: Vec<GpuTriAttr>,
    pub nodes: Vec<BvhNode>,
    pub materials: Vec<GpuMaterial>,
    pub lights: Vec<GpuLight>,
    pub light_count: u32,
    pub light_area: f32,
    pub bvh_build_ms: f64,
    /// BVH triangle permutation (with `nodes`, enough to refit later).
    pub order: Vec<u32>,
}

/// Packs triangles, BVH, materials and lights. Textures are not checked (the uploaded atlas
/// is kept). An empty scene gets one degenerate triangle that no ray can hit.
pub fn pack_geometry(scene: &Scene) -> Result<PackedGeometry> {
    if scene.materials.is_empty() {
        bail!("scene has no materials");
    }
    let (mut tris, mut attrs) = scene.flatten_geometry()?;
    if tris.is_empty() {
        let far = Vec3::new(0.0, -1.0e6, 0.0);
        tris.push(Triangle {
            v: [far; 3],
            n: [Vec3::Y; 3],
            material: 0,
        });
        attrs.push(TriAttrs {
            uv: [glam::Vec2::ZERO; 3],
            tangent: [glam::Vec4::ZERO; 3],
        });
    }
    Ok(pack_tris(&tris, &attrs, &scene.materials))
}

/// Triangles and attributes in BVH leaf order (for refit uploads).
pub fn order_tris(
    tris: &[Triangle],
    attrs: &[TriAttrs],
    order: &[u32],
) -> (Vec<GpuTriangle>, Vec<GpuTriAttr>) {
    let mut out_t = Vec::with_capacity(order.len());
    let mut out_a = Vec::with_capacity(order.len());
    for &i in order {
        if let (Some(t), Some(a)) = (tris.get(i as usize), attrs.get(i as usize)) {
            out_t.push(gpu_triangle(t));
            out_a.push(gpu_attr(t, a));
        }
    }
    (out_t, out_a)
}

fn pack_tris(tris: &[Triangle], tri_attrs: &[TriAttrs], mats: &[Material]) -> PackedGeometry {
    let t0 = Instant::now();
    let bvh = Bvh::build(tris);
    let bvh_build_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut triangles = Vec::with_capacity(tris.len());
    let mut attrs = Vec::with_capacity(tris.len());
    for &i in &bvh.order {
        let i = i as usize;
        triangles.push(gpu_triangle(&tris[i]));
        attrs.push(gpu_attr(&tris[i], &tri_attrs[i]));
    }
    let materials = mats.iter().map(gpu_material).collect();
    let mut lights = Vec::new();
    let mut area = 0.0f32;
    for (slot, &ti) in bvh.order.iter().enumerate() {
        let t = &tris[ti as usize];
        let emissive = mats
            .get(t.material as usize)
            .is_some_and(|m| m.is_emissive());
        let a = t.area();
        if emissive && a > 0.0 {
            area += a;
            lights.push(GpuLight {
                tri: slot as u32,
                area: a,
                cdf: area,
                pad: 0,
            });
        }
    }
    let light_count = lights.len() as u32;
    if lights.is_empty() {
        lights.push(GpuLight::zeroed());
    }
    PackedGeometry {
        triangles,
        attrs,
        nodes: bvh.nodes,
        materials,
        lights,
        light_count,
        light_area: area,
        bvh_build_ms,
        order: bvh.order,
    }
}
