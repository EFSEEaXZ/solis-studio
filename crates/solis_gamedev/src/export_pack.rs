//! Engine-specific PBR texture channel packing & PNG export presets:
//! - **glTF / Godot**: `BaseColor` (sRGB), `ORM` (R=AO, G=Rough, B=Metal), `Normal_GL` (+Y), `AO`
//! - **Unity URP / HDRP**: `Albedo` (sRGB), `MaskMap` (R=Metal, G=AO, B=0, A=Smoothness), `Normal_GL` (+Y)
//! - **Unreal Engine**: `BaseColor` (sRGB), `ORM` (R=AO, G=Rough, B=Metal), `Normal_DX` (-Y green-flipped)

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use solis_core::scene::Texture;

use crate::bake::BakedMaps;
use crate::smart_tex::SmartPbrMaps;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum EngineTarget {
    #[default]
    GltfGodot,
    UnityUrp,
    UnrealEngine,
}

impl EngineTarget {
    pub const ALL: [Self; 3] = [Self::GltfGodot, Self::UnityUrp, Self::UnrealEngine];

    pub fn label(self) -> &'static str {
        match self {
            Self::GltfGodot => "glTF / Godot",
            Self::UnityUrp => "Unity URP",
            Self::UnrealEngine => "Unreal Engine",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::GltfGodot => "godot",
            Self::UnityUrp => "unity",
            Self::UnrealEngine => "unreal",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s
            .trim()
            .to_ascii_lowercase()
            .replace([' ', '-'], "_")
            .as_str()
        {
            "gltf" | "godot" | "gltf_godot" | "bevy" => Some(Self::GltfGodot),
            "unity" | "unity_urp" | "unity_hdrp" | "urp" => Some(Self::UnityUrp),
            "unreal" | "ue" | "ue5" | "unreal_engine" => Some(Self::UnrealEngine),
            _ => None,
        }
    }
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    image::save_buffer(path, rgba, width, height, image::ExtendedColorType::Rgba8)
        .with_context(|| format!("cannot write {}", path.display()))
}

fn flip_normal_green(tex: &Texture) -> Vec<u8> {
    let mut out = tex.rgba8.clone();
    for px in out.as_chunks_mut::<4>().0 {
        px[1] = 255u8.saturating_sub(px[1]);
    }
    out
}

/// Packs Unity URP/HDRP MaskMap: R = Metallic, G = AO, B = 0, A = Smoothness (`1 - Roughness`).
fn pack_unity_mask_map(mr: &Texture, ao: &Texture) -> Vec<u8> {
    let n = (mr.width as usize) * (mr.height as usize);
    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        let o = i * 4;
        let rough = mr.rgba8.get(o + 1).copied().unwrap_or(128);
        let metal = mr.rgba8.get(o + 2).copied().unwrap_or(0);
        let ao_v = ao.rgba8.get(o).copied().unwrap_or(255);
        out[o] = metal;
        out[o + 1] = ao_v;
        out[o + 2] = 0;
        out[o + 3] = 255u8.saturating_sub(rough);
    }
    out
}

/// Exports Smart PBR maps (plus any optional baked auxiliary maps) packed for `target` into `dir`.
pub fn export_engine_pack(
    pbr: &SmartPbrMaps,
    baked: Option<&BakedMaps>,
    target: EngineTarget,
    dir: &Path,
    stem: &str,
) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    let stem = if stem.is_empty() { "asset" } else { stem };
    let (w, h) = (pbr.base_color.width, pbr.base_color.height);
    let mut written = Vec::new();

    match target {
        EngineTarget::GltfGodot => {
            for (suffix, tex) in [
                ("BaseColor.png", &pbr.base_color),
                ("ORM.png", &pbr.metallic_roughness),
                ("Normal_GL.png", &pbr.normal),
                ("AO.png", &pbr.ao),
            ] {
                let p = dir.join(format!("{stem}_{suffix}"));
                write_png(&p, tex.width, tex.height, &tex.rgba8)?;
                written.push(p);
            }
        }
        EngineTarget::UnityUrp => {
            let alb = dir.join(format!("{stem}_Albedo.png"));
            write_png(&alb, w, h, &pbr.base_color.rgba8)?;
            written.push(alb);

            let mask = pack_unity_mask_map(&pbr.metallic_roughness, &pbr.ao);
            let mp = dir.join(format!("{stem}_MaskMap.png"));
            write_png(&mp, w, h, &mask)?;
            written.push(mp);

            let nrm = dir.join(format!("{stem}_Normal_GL.png"));
            write_png(&nrm, pbr.normal.width, pbr.normal.height, &pbr.normal.rgba8)?;
            written.push(nrm);
        }
        EngineTarget::UnrealEngine => {
            let bc = dir.join(format!("{stem}_BaseColor.png"));
            write_png(&bc, w, h, &pbr.base_color.rgba8)?;
            written.push(bc);

            let orm = dir.join(format!("{stem}_ORM.png"));
            write_png(
                &orm,
                pbr.metallic_roughness.width,
                pbr.metallic_roughness.height,
                &pbr.metallic_roughness.rgba8,
            )?;
            written.push(orm);

            let nrm_dx = flip_normal_green(&pbr.normal);
            let np = dir.join(format!("{stem}_Normal_DX.png"));
            write_png(&np, pbr.normal.width, pbr.normal.height, &nrm_dx)?;
            written.push(np);
        }
    }

    if let Some(b) = baked {
        for (suffix, opt) in [
            ("Curvature.png", Some(&b.curvature)),
            ("Height.png", b.height.as_ref()),
            ("Thickness.png", b.thickness.as_ref()),
            ("BentNormal.png", b.bent_normal.as_ref()),
            ("Position.png", b.position.as_ref()),
            ("ColorID.png", b.color_id.as_ref()),
        ] {
            if let Some(tex) = opt {
                let p = dir.join(format!("{stem}_{suffix}"));
                write_png(&p, tex.width, tex.height, &tex.rgba8)?;
                written.push(p);
            }
        }
    }
    Ok(written)
}
