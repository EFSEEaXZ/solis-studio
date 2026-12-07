//! GPU MLS-MPM fluid / sand simulator (Hu et al. 2018, APIC, quadratic B-splines) in
//! WGSL compute, for Solis Studio.
//!
//! Per substep, in one compute pass of one encoder:
//! 1. `clear_grid`: zero the fixed-point grid (4 x `atomic<i32>` per node).
//! 2. `p2g`: scatter momentum `w (v + (C - dt 4/dx^2 tau) dpos)` and mass `w` as
//!    fixed-point integers ([`MOMENTUM_SCALE`], [`MASS_SCALE`]); integer adds are order
//!    independent, so results are bitwise deterministic.
//! 3. `grid_update`: normalise, gravity, domain walls (slip / friction / sticky) and
//!    static SDF colliders (planes, spheres, boxes).
//! 4. `g2p`: gather v and C, advect, then the constitutive update: water / viscous
//!    (EOS on J + deviatoric viscosity) or sand (F update, 3x3 Jacobi SVD, Klar et al.
//!    2016 Drucker-Prager projection, Hencky stress). The stress is stored per particle
//!    so P2G stays material agnostic.
//!
//! Particle mass is 1; all moduli are specific (divided by density).

mod config;
mod emit;
mod gpu;
mod sim;
mod step;
pub mod surface;

pub use config::{
    Block, Collider, ColliderShape, Emitter, FluidConfig, FluidMaterial, Material, SandMaterial,
    Shape, BOUND_CELLS, MASS_SCALE, MAX_COLLIDERS, MAX_SUBSTEPS, MOMENTUM_SCALE,
};
pub use emit::{fill_block, hash, hash01};
pub use gpu::{GpuCollider, GpuParams, GpuParticle, SHADER};
pub use sim::FluidSim;
pub use step::FluidStats;
pub use surface::{extract_surface, FluidMesh, SurfaceSettings};
