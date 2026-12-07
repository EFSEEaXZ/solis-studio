//! Groom construction shared by the editor, the live MCP tools and the hair demo: the
//! automatic scalp mask, preset resolution and tessellation of a groom into a tube mesh.

use solis_core::glam::Vec3;
use solis_core::scene::Mesh;
use solis_hair::presets::head_radius;
use solis_hair::{GenParams, Groom, Mask, Preset, Surface, TubeOpts};

/// Scalp mask for a head-like mesh (+Y up, face toward +Z): a sphere fitted to the top
/// quarter of the mesh, with the hairline tilted so it sits higher on the forehead than at
/// the nape and stays above the ears.
pub fn auto_mask(positions: &[Vec3]) -> Mask {
    let (lo, hi) = positions
        .iter()
        .fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
    if positions.is_empty() || !lo.is_finite() || !hi.is_finite() {
        return Mask::default();
    }
    let cut = hi.y - 0.25 * (hi.y - lo.y);
    let top: Vec<Vec3> = positions.iter().copied().filter(|p| p.y >= cut).collect();
    let (tlo, thi) = top
        .iter()
        .fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
    let mid = (tlo + thi) * 0.5;
    let r = top
        .iter()
        .map(|p| Vec3::new(p.x - mid.x, 0.0, p.z - mid.z).length())
        .fold(0.0f32, f32::max)
        .max(1e-4);
    Mask {
        center: Vec3::new(mid.x, hi.y - r, mid.z),
        radius: 1.3 * r,
        up: Vec3::new(0.0, 0.85, -0.53).normalize(),
        min_dot: -0.3,
        min_height: -0.1 * r,
    }
}

/// Generator parameters with the preset applied for this surface.
pub fn resolve_params(surf: &Surface, base: &GenParams) -> GenParams {
    if base.preset == Preset::Custom {
        return *base;
    }
    let head = head_radius(surf, &base.mask, base.seed);
    base.preset.params(base, head)
}

/// Tube mesh of every strand of `groom` (groom space) and the strand count.
pub fn groom_mesh(
    surf: &Surface,
    groom: &Groom,
    tube: TubeOpts,
    name: &str,
    material: u32,
) -> (Mesh, usize) {
    let strands = solis_hair::strands(surf, groom);
    (
        solis_hair::tube_mesh(&strands, tube, name, material),
        strands.len(),
    )
}

#[cfg(test)]
#[path = "hair_build_tests.rs"]
mod tests;
