//! `.solis` version 4: fluid source settings round trip; version 3 files still load.

use solis_core::glam::Vec3;
use solis_core::physics_props::{
    BodyKind, FluidKind, FluidProps, FluidResolution, FluidSource, PhysicsProps,
};

use super::tests::{sample, temp_dir};
use super::*;

#[test]
fn fluid_props_round_trip_v4() {
    let dir = temp_dir("fluid");
    let file = dir.join("f.solis");
    let mut p = sample(&dir);
    let fluid = PhysicsProps {
        body: BodyKind::Fluid,
        fluid: FluidProps {
            source: FluidSource::Nozzle,
            kind: FluidKind::Viscous,
            velocity: Vec3::new(0.0, -1.5, 0.25),
            radius: 0.04,
            rate: 12_000.0,
            resolution: FluidResolution::Final,
            domain_min: Vec3::new(-1.0, -0.1, -0.5),
            domain_max: Vec3::new(1.0, 1.2, 0.5),
        },
        ..PhysicsProps::default()
    };
    p.graph.nodes[1].physics = fluid.clone();
    let json = to_json(&p, &file).unwrap();
    assert!(json.contains(&format!("\"version\": {VERSION}")));
    assert!(json.contains("\"nozzle\"") && json.contains("\"viscous\""));
    let back = from_json(&json, &file).unwrap();
    assert_eq!(back.graph.nodes[1].physics, fluid);
    let bad = json.replacen("\"nozzle\"", "\"hose\"", 1);
    assert!(from_json(&bad, &file).is_err());
}

#[test]
fn version_3_files_still_load() {
    let dir = temp_dir("v3");
    let file = dir.join("v3.solis");
    let p = sample(&dir);
    let json = to_json(&p, &file).unwrap();
    assert!(
        !json.contains("\"fluid\""),
        "default fluid must not be written"
    );
    let v3 = json.replacen(&format!("\"version\": {VERSION}"), "\"version\": 3", 1);
    let back = from_json(&v3, &file).unwrap();
    assert_eq!(back.graph.nodes, p.graph.nodes);
    for n in &back.graph.nodes {
        assert_eq!(n.physics.fluid, FluidProps::default());
    }
}
