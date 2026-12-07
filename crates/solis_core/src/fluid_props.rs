//! Per-node fluid source settings (plain data; the GPU MLS-MPM solver lives in
//! `solis_fluid` and the Studio glue in `solis_app`).

use glam::Vec3;

/// How a fluid node adds particles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FluidSource {
    /// Fills the node's world bounds once at Play (dam break).
    #[default]
    Block,
    /// Continuous disk emitter at the node origin, perpendicular to `velocity`.
    Nozzle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FluidKind {
    #[default]
    Water,
    /// Honey-like high viscosity liquid.
    Viscous,
    /// Drucker-Prager granular material.
    Sand,
}

/// Grid resolution preset along the longest domain axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FluidResolution {
    /// 64 cells: interactive viewport.
    #[default]
    Preview,
    /// 128 cells: final renders.
    Final,
}

impl FluidSource {
    pub const ALL: [Self; 2] = [Self::Block, Self::Nozzle];

    pub fn name(self) -> &'static str {
        match self {
            Self::Block => "block",
            Self::Nozzle => "nozzle",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == s)
    }
}

impl FluidKind {
    pub const ALL: [Self; 3] = [Self::Water, Self::Viscous, Self::Sand];

    pub fn name(self) -> &'static str {
        match self {
            Self::Water => "water",
            Self::Viscous => "viscous",
            Self::Sand => "sand",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == s)
    }
}

impl FluidResolution {
    pub const ALL: [Self; 2] = [Self::Preview, Self::Final];

    pub fn name(self) -> &'static str {
        match self {
            Self::Preview => "preview",
            Self::Final => "final",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == s)
    }

    /// Grid cells along the longest domain axis.
    pub fn cells(self) -> u32 {
        match self {
            Self::Preview => 64,
            Self::Final => 128,
        }
    }

    /// Particle capacity.
    pub fn capacity(self) -> u32 {
        match self {
            Self::Preview => 120_000,
            Self::Final => 600_000,
        }
    }
}

/// Fluid source and simulation domain of one node (`BodyKind::Fluid`).
#[derive(Debug, Clone, PartialEq)]
pub struct FluidProps {
    pub source: FluidSource,
    pub kind: FluidKind,
    /// Initial (block) or exit (nozzle) velocity, m/s.
    pub velocity: Vec3,
    /// Nozzle radius, m.
    pub radius: f32,
    /// Nozzle rate, particles per second (at Preview; scaled by 8 at Final so the
    /// volume flow stays the same).
    pub rate: f32,
    pub resolution: FluidResolution,
    /// World-space simulation domain (the first fluid node's domain is used).
    pub domain_min: Vec3,
    pub domain_max: Vec3,
}

impl Default for FluidProps {
    fn default() -> Self {
        Self {
            source: FluidSource::Block,
            kind: FluidKind::Water,
            velocity: Vec3::ZERO,
            radius: 0.03,
            rate: 20_000.0,
            resolution: FluidResolution::Preview,
            domain_min: Vec3::new(-0.5, 0.0, -0.5),
            domain_max: Vec3::new(0.5, 1.0, 0.5),
        }
    }
}
