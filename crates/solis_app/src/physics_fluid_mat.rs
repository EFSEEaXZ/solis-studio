//! Fluid materials: solver material per kind and the render material of the surface.

use solis_core::glam::Vec3;
use solis_core::physics_props::FluidKind;
use solis_core::scene::Material;
use solis_fluid::Material as FMat;

pub fn sim_material(k: FluidKind) -> FMat {
    match k {
        FluidKind::Water => FMat::Water,
        FluidKind::Viscous => FMat::Viscous,
        FluidKind::Sand => FMat::Sand,
    }
}

/// Render material of a fluid: water (IOR 1.333, faint blue absorption), honey (IOR 1.5,
/// amber absorption) or rough diffuse sand.
pub fn render_material(k: FluidKind) -> Material {
    match k {
        FluidKind::Water | FluidKind::Viscous => {
            let water = k == FluidKind::Water;
            let name = if water { "Fluid.Water" } else { "Fluid.Honey" };
            let mut m = Material::principled(name, Vec3::ONE, 0.0, 0.0);
            m.transmission = 1.0;
            m.ior = if water { 1.333 } else { 1.5 };
            m.absorption = if water {
                Vec3::new(0.38, 0.08, 0.02)
            } else {
                Vec3::new(3.0, 9.0, 40.0)
            };
            m
        }
        FluidKind::Sand => {
            Material::principled("Fluid.Sand", Vec3::new(0.74, 0.6, 0.42), 0.0, 0.95)
        }
    }
}
