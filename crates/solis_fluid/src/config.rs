//! Simulation configuration, materials, particle sources and static colliders.
//!
//! Units: particle mass is normalised to 1, so every modulus below is a *specific*
//! modulus (Pa per kg/m^3 = m^2/s^2) and viscosities are kinematic (m^2/s).

use anyhow::{bail, Result};
use glam::Vec3;

/// Capacity of the collider SDF list.
pub const MAX_COLLIDERS: usize = 64;
/// Upper bound of substeps per `step` call (dt grows beyond the CFL limit past this).
pub const MAX_SUBSTEPS: u32 = 256;
/// Fixed-point scale of grid mass. i32 range => at most 2147 mass units per cell
/// (rest density is 8 particles per cell, so ~268x headroom).
pub const MASS_SCALE: f32 = 1.0e6;
/// Fixed-point scale of grid momentum (unit mass * m/s); |p| <= 21474 per cell and axis.
pub const MOMENTUM_SCALE: f32 = 1.0e5;
/// Grid nodes within this many cells of a domain face are wall nodes.
pub const BOUND_CELLS: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Material {
    /// Weakly compressible water: EOS on J plus a small viscosity.
    Water,
    /// Same EOS with a high deviatoric viscosity (honey-like).
    Viscous,
    /// Drucker-Prager elastoplastic sand (Klar et al. 2016).
    Sand,
}

impl Material {
    pub fn index(self) -> usize {
        match self {
            Material::Water => 0,
            Material::Viscous => 1,
            Material::Sand => 2,
        }
    }

    /// Id stored in the shader (positions.w and particle c0.w).
    pub fn id(self) -> f32 {
        self.index() as f32
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluidMaterial {
    /// Specific bulk modulus K/rho (m^2/s^2); sound speed is sqrt(bulk).
    pub bulk: f32,
    /// Kinematic viscosity (m^2/s), applied to the deviatoric strain rate.
    pub viscosity: f32,
}

impl FluidMaterial {
    pub fn sound_speed(&self) -> f32 {
        self.bulk.max(0.0).sqrt()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SandMaterial {
    /// Specific Young's modulus E/rho (m^2/s^2).
    pub youngs: f32,
    pub poisson: f32,
    /// Friction angle in degrees (sets the Drucker-Prager cone).
    pub friction_deg: f32,
}

impl SandMaterial {
    /// Lame parameters (mu, lambda).
    pub fn lame(&self) -> (f32, f32) {
        let (e, nu) = (self.youngs, self.poisson);
        (
            e / (2.0 * (1.0 + nu)),
            e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
        )
    }

    /// Drucker-Prager alpha = sqrt(2/3) * 2 sin(phi) / (3 - sin(phi)).
    pub fn alpha(&self) -> f32 {
        let s = self.friction_deg.to_radians().sin();
        (2.0f32 / 3.0).sqrt() * 2.0 * s / (3.0 - s)
    }

    pub fn sound_speed(&self) -> f32 {
        let (mu, la) = self.lame();
        (la + 2.0 * mu).max(0.0).sqrt()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluidConfig {
    /// Minimum corner of the grid.
    pub origin: Vec3,
    /// Cell size (m).
    pub dx: f32,
    /// Grid nodes per axis.
    pub dims: [u32; 3],
    /// Maximum particle count.
    pub capacity: u32,
    pub gravity: Vec3,
    /// Fixed upper bound of the substep.
    pub max_dt: f32,
    /// CFL number: dt <= cfl * dx / (max speed + sound speed).
    pub cfl: f32,
    pub water: FluidMaterial,
    pub viscous: FluidMaterial,
    pub sand: SandMaterial,
    /// Coulomb friction of the domain walls (ignored when sticky).
    pub wall_friction: f32,
    /// Walls zero the whole velocity instead of only the inward normal part.
    pub wall_sticky: bool,
}

impl Default for FluidConfig {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            dx: 1.0 / 64.0,
            dims: [64; 3],
            capacity: 200_000,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            max_dt: 2.0e-3,
            cfl: 0.4,
            water: FluidMaterial {
                bulk: 60.0,
                viscosity: 1.0e-2,
            },
            viscous: FluidMaterial {
                bulk: 60.0,
                viscosity: 0.08,
            },
            sand: SandMaterial {
                youngs: 400.0,
                poisson: 0.3,
                friction_deg: 30.0,
            },
            wall_friction: 0.0,
            wall_sticky: false,
        }
    }
}

impl FluidConfig {
    /// Cubic domain `[0, size]^3` with `res` cells per axis.
    pub fn cube(res: u32, size: f32) -> Self {
        Self {
            dx: size / res as f32,
            dims: [res; 3],
            ..Self::default()
        }
    }

    pub fn cell_count(&self) -> u64 {
        self.dims.iter().map(|&d| d as u64).product()
    }

    pub fn domain_max(&self) -> Vec3 {
        let d = self.dims;
        self.origin + Vec3::new(d[0] as f32, d[1] as f32, d[2] as f32) * self.dx
    }

    /// Region between the wall layers; sources only spawn particles inside it.
    pub fn interior(&self) -> (Vec3, Vec3) {
        let b = BOUND_CELLS as f32 * self.dx;
        (self.origin + b, self.domain_max() - b)
    }

    pub fn validate(&self) -> Result<()> {
        if !(self.dx.is_finite() && self.dx > 0.0) {
            bail!("fluid dx must be positive");
        }
        if self.dims.iter().any(|&d| d < 2 * BOUND_CELLS + 2) {
            bail!(
                "fluid grid needs at least {} cells per axis",
                2 * BOUND_CELLS + 2
            );
        }
        if self.cell_count() * 4 > u32::MAX as u64 {
            bail!("fluid grid too large");
        }
        if self.capacity == 0 {
            bail!("fluid capacity must be > 0");
        }
        if !(self.max_dt > 0.0 && self.cfl > 0.0) {
            bail!("fluid max_dt and cfl must be positive");
        }
        if !(self.sand.poisson > -0.99 && self.sand.poisson < 0.49) {
            bail!("sand poisson ratio out of range");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    Box { min: Vec3, max: Vec3 },
    Sphere { center: Vec3, radius: f32 },
}

impl Shape {
    pub fn contains(&self, p: Vec3) -> bool {
        match *self {
            Shape::Box { min, max } => p.cmpge(min).all() && p.cmple(max).all(),
            Shape::Sphere { center, radius } => p.distance_squared(center) <= radius * radius,
        }
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        match *self {
            Shape::Box { min, max } => (min, max),
            Shape::Sphere { center, radius } => (center - radius, center + radius),
        }
    }
}

/// Block fill: jittered lattice (spacing dx/2, 8 particles per cell) inside `shape`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Block {
    pub shape: Shape,
    pub material: Material,
    pub velocity: Vec3,
}

/// Continuous nozzle: `rate` particles/s leave a disk of `radius` at `origin` with
/// `velocity` (the disk is perpendicular to the velocity).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Emitter {
    pub origin: Vec3,
    pub velocity: Vec3,
    pub radius: f32,
    pub rate: f32,
    pub material: Material,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ColliderShape {
    /// Solid half-space `dot(normal, x) < offset`.
    Plane {
        normal: Vec3,
        offset: f32,
    },
    Sphere {
        center: Vec3,
        radius: f32,
    },
    /// Axis-aligned box.
    Box {
        center: Vec3,
        half_extents: Vec3,
    },
}

/// Static SDF collider applied to grid velocities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Collider {
    pub shape: ColliderShape,
    pub friction: f32,
    pub sticky: bool,
}
