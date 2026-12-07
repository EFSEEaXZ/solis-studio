//! `.solis` version 4 fluid block of a node's physics settings.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use solis_core::glam::Vec3;
use solis_core::physics_props::{FluidKind, FluidProps, FluidResolution, FluidSource};

#[derive(Serialize, Deserialize)]
pub struct FluidV4 {
    /// `block` | `nozzle`.
    pub source: String,
    /// `water` | `viscous` | `sand`.
    pub material: String,
    pub velocity: [f32; 3],
    pub radius: f32,
    pub rate: f32,
    /// `preview` | `final`.
    pub resolution: String,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
}

pub fn encode(f: &FluidProps) -> Option<FluidV4> {
    (*f != FluidProps::default()).then(|| FluidV4 {
        source: f.source.name().to_owned(),
        material: f.kind.name().to_owned(),
        velocity: f.velocity.to_array(),
        radius: f.radius,
        rate: f.rate,
        resolution: f.resolution.name().to_owned(),
        domain_min: f.domain_min.to_array(),
        domain_max: f.domain_max.to_array(),
    })
}

pub fn decode(f: Option<FluidV4>, node: &str) -> Result<FluidProps> {
    let Some(f) = f else {
        return Ok(FluidProps::default());
    };
    let Some(source) = FluidSource::parse(&f.source) else {
        bail!("node '{node}': unknown fluid source '{}'", f.source);
    };
    let Some(kind) = FluidKind::parse(&f.material) else {
        bail!("node '{node}': unknown fluid material '{}'", f.material);
    };
    let Some(resolution) = FluidResolution::parse(&f.resolution) else {
        bail!("node '{node}': unknown fluid resolution '{}'", f.resolution);
    };
    let nums = f
        .velocity
        .iter()
        .chain(&f.domain_min)
        .chain(&f.domain_max)
        .chain([&f.radius, &f.rate]);
    if nums.into_iter().any(|v| !v.is_finite()) || f.radius < 0.0 || f.rate < 0.0 {
        bail!("node '{node}': invalid fluid value");
    }
    Ok(FluidProps {
        source,
        kind,
        velocity: Vec3::from_array(f.velocity),
        radius: f.radius,
        rate: f.rate,
        resolution,
        domain_min: Vec3::from_array(f.domain_min),
        domain_max: Vec3::from_array(f.domain_max),
    })
}
