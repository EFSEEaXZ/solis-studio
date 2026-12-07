//! `.solis` node physics block: version 2 (rigid bodies, fracture), version 3 adds the
//! optional `deform` block (cloth / soft body settings), version 4 the optional `fluid`
//! block. Absent in version 1 files and for nodes without physics settings.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use solis_core::physics_props::{
    BodyKind, ColliderKind, DeformProps, FractureProps, PhysicsProps, PinPreset,
};

#[derive(Serialize, Deserialize)]
pub struct PhysicsV2 {
    /// `none` | `dynamic` | `static`.
    pub body: String,
    /// `auto` | `box` | `sphere` | `plane`.
    pub collider: String,
    pub mass: f32,
    pub density: f32,
    pub friction: f32,
    pub restitution: f32,
    pub fracture: FractureV2,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow: Option<String>,
    /// Version 3: cloth / soft body settings (omitted when default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deform: Option<DeformV3>,
    /// Version 4: fluid source settings (omitted when default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fluid: Option<super::fluid::FluidV4>,
}

#[derive(Serialize, Deserialize)]
pub struct DeformV3 {
    pub stretch_compliance: f32,
    #[serde(default)]
    pub compression_compliance: f32,
    pub bend_compliance: f32,
    pub pressure: f32,
    pub volume_compliance: f32,
    pub thickness: f32,
    pub damping: f32,
    /// `none` | `corners` | `top_corners` | `top_edge`.
    pub pin: String,
}

fn encode_deform(d: &DeformProps) -> Option<DeformV3> {
    (*d != DeformProps::default()).then(|| DeformV3 {
        stretch_compliance: d.stretch_compliance,
        compression_compliance: d.compression_compliance,
        bend_compliance: d.bend_compliance,
        pressure: d.pressure,
        volume_compliance: d.volume_compliance,
        thickness: d.thickness,
        damping: d.damping,
        pin: d.pin.name().to_owned(),
    })
}

fn decode_deform(d: Option<DeformV3>, node: &str) -> Result<DeformProps> {
    let Some(d) = d else {
        return Ok(DeformProps::default());
    };
    let Some(pin) = PinPreset::parse(&d.pin) else {
        bail!("node '{node}': unknown pin preset '{}'", d.pin);
    };
    let nums = [
        d.stretch_compliance,
        d.compression_compliance,
        d.bend_compliance,
        d.pressure,
        d.volume_compliance,
        d.thickness,
        d.damping,
    ];
    if nums.iter().any(|v| !v.is_finite() || *v < 0.0) {
        bail!("node '{node}': invalid cloth / soft body value");
    }
    Ok(DeformProps {
        stretch_compliance: d.stretch_compliance,
        compression_compliance: d.compression_compliance,
        bend_compliance: d.bend_compliance,
        pressure: d.pressure,
        volume_compliance: d.volume_compliance,
        thickness: d.thickness,
        damping: d.damping,
        pin,
    })
}

#[derive(Serialize, Deserialize)]
pub struct FractureV2 {
    pub on_impact: bool,
    pub shards: u32,
    pub seed: u64,
    pub threshold: f32,
    #[serde(default)]
    pub interior_material: Option<u32>,
}

/// `None` for default settings (keeps files of non-physics scenes unchanged).
pub fn encode(p: &PhysicsProps) -> Option<PhysicsV2> {
    if p.is_default() {
        return None;
    }
    let f = &p.fracture;
    Some(PhysicsV2 {
        body: p.body.name().to_owned(),
        collider: p.collider.name().to_owned(),
        mass: p.mass,
        density: p.density,
        friction: p.friction,
        restitution: p.restitution,
        fracture: FractureV2 {
            on_impact: f.on_impact,
            shards: f.shards,
            seed: f.seed,
            threshold: f.threshold,
            interior_material: f.interior_material,
        },
        follow: p.follow.clone(),
        deform: encode_deform(&p.deform),
        fluid: super::fluid::encode(&p.fluid),
    })
}

pub fn decode(p: Option<PhysicsV2>, node: &str, materials: usize) -> Result<PhysicsProps> {
    let Some(p) = p else {
        return Ok(PhysicsProps::default());
    };
    let Some(body) = BodyKind::parse(&p.body) else {
        bail!("node '{node}': unknown body type '{}'", p.body);
    };
    let Some(collider) = ColliderKind::parse(&p.collider) else {
        bail!("node '{node}': unknown collider '{}'", p.collider);
    };
    let f = p.fracture;
    let deform = decode_deform(p.deform, node)?;
    let fluid = super::fluid::decode(p.fluid, node)?;
    if f.interior_material.is_some_and(|m| m as usize >= materials) {
        bail!("node '{node}': interior material is missing");
    }
    let nums = [p.mass, p.density, p.friction, p.restitution, f.threshold];
    if nums.iter().any(|v| !v.is_finite()) {
        bail!("node '{node}': non-finite physics value");
    }
    Ok(PhysicsProps {
        body,
        collider,
        mass: p.mass,
        density: p.density,
        friction: p.friction,
        restitution: p.restitution,
        fracture: FractureProps {
            on_impact: f.on_impact,
            shards: f.shards,
            seed: f.seed,
            threshold: f.threshold,
            interior_material: f.interior_material,
        },
        follow: p.follow,
        deform,
        fluid,
    })
}
