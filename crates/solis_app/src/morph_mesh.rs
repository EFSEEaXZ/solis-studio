//! Expressive procedural CSG humanoid builder used by `morph-retarget`.

use anyhow::{anyhow, Result};
use solis_core::scene::Mesh;
use solis_model::{mesh_csg, Blend, Csg, Primitive, Xform};

fn prim(shape: Primitive, at: [f32; 3]) -> Csg {
    Csg::prim(shape, Xform::at(at))
}

fn round(r: f32) -> Blend {
    Blend::Round { radius: r }
}

/// Builds a stylized humanoid with sculpted facial anatomy (brow, eye sockets, nose,
/// cheeks, jaw/mouth groove) so facial blendshapes read clearly.
pub fn expressive_humanoid(
    height_scale: f32,
    width_scale: f32,
    voxel: f32,
    mat: u32,
) -> Result<Mesh> {
    let sx = width_scale;
    let sy = height_scale;

    let pelvis = prim(
        Primitive::RoundedBox {
            size: [0.24 * sx, 0.14 * sy, 0.16 * sx],
            radius: 0.05 * sx.min(sy),
        },
        [0.0, 0.88 * sy, 0.0],
    );
    let waist = prim(
        Primitive::Capsule {
            radius: 0.105 * sx,
            height: 0.18 * sy,
        },
        [0.0, 1.04 * sy, 0.0],
    );
    let chest = prim(
        Primitive::RoundedBox {
            size: [0.33 * sx, 0.24 * sy, 0.19 * sx],
            radius: 0.07 * sx.min(sy),
        },
        [0.0, 1.24 * sy, 0.005],
    );
    let neck = prim(
        Primitive::Cylinder {
            radius: 0.048 * sx,
            height: 0.12 * sy,
            bevel: 0.0,
        },
        [0.0, 1.43 * sy, 0.0],
    );

    let cranium = prim(
        Primitive::Capsule {
            radius: 0.105 * sx,
            height: 0.07 * sy,
        },
        [0.0, 1.60 * sy, 0.0],
    );
    let jaw = prim(
        Primitive::RoundedBox {
            size: [0.13 * sx, 0.10 * sy, 0.12 * sx],
            radius: 0.035 * sx.min(sy),
        },
        [0.0, 1.52 * sy, 0.03 * sx],
    );
    let nose = prim(
        Primitive::RoundedBox {
            size: [0.026 * sx, 0.055 * sy, 0.042 * sx],
            radius: 0.009 * sx.min(sy),
        },
        [0.0, 1.58 * sy, 0.108 * sx],
    );
    let brow = prim(
        Primitive::RoundedBox {
            size: [0.13 * sx, 0.022 * sy, 0.04 * sx],
            radius: 0.008 * sx.min(sy),
        },
        [0.0, 1.635 * sy, 0.095 * sx],
    );
    let cheek_l = prim(
        Primitive::Sphere { radius: 0.034 * sx },
        [0.052 * sx, 1.56 * sy, 0.088 * sx],
    );
    let cheek_r = prim(
        Primitive::Sphere { radius: 0.034 * sx },
        [-0.052 * sx, 1.56 * sy, 0.088 * sx],
    );
    let eye_l = prim(
        Primitive::Sphere { radius: 0.020 * sx },
        [0.040 * sx, 1.61 * sy, 0.098 * sx],
    );
    let eye_r = prim(
        Primitive::Sphere { radius: 0.020 * sx },
        [-0.040 * sx, 1.61 * sy, 0.098 * sx],
    );
    let mouth_groove = prim(
        Primitive::RoundedBox {
            size: [0.072 * sx, 0.016 * sy, 0.035 * sx],
            radius: 0.006 * sx.min(sy),
        },
        [0.0, 1.525 * sy, 0.098 * sx],
    );

    let leg = |side: f32| {
        let x = side * 0.115 * sx;
        let thigh = prim(
            Primitive::Capsule {
                radius: 0.068 * sx,
                height: 0.34 * sy,
            },
            [x, 0.64 * sy, 0.0],
        );
        let calf = prim(
            Primitive::Capsule {
                radius: 0.052 * sx,
                height: 0.33 * sy,
            },
            [x, 0.26 * sy, 0.0],
        );
        let foot = prim(
            Primitive::RoundedBox {
                size: [0.095 * sx, 0.075 * sy, 0.22 * sx],
                radius: 0.024 * sx.min(sy),
            },
            [x, 0.04 * sy, 0.045 * sx],
        );
        thigh.union(calf, round(0.015)).union(foot, round(0.012))
    };

    let arm = |side: f32| {
        let upper = Csg::prim(
            Primitive::Capsule {
                radius: 0.050 * sx,
                height: 0.24 * sy,
            },
            Xform {
                translation: [side * 0.30 * sx, 1.22 * sy, 0.0],
                rotation_deg: [0.0, 0.0, side * 48.0],
                scale: 1.0,
            },
        );
        let lower = Csg::prim(
            Primitive::Capsule {
                radius: 0.042 * sx,
                height: 0.23 * sy,
            },
            Xform {
                translation: [side * 0.50 * sx, 1.04 * sy, 0.005],
                rotation_deg: [0.0, 0.0, side * 48.0],
                scale: 1.0,
            },
        );
        let hand = prim(
            Primitive::RoundedBox {
                size: [0.090 * sx, 0.072 * sy, 0.052 * sx],
                radius: 0.022 * sx.min(sy),
            },
            [side * 0.60 * sx, 0.95 * sy, 0.015],
        );
        upper.union(lower, round(0.012)).union(hand, round(0.01))
    };

    let head = cranium
        .union(jaw, round(0.018))
        .union(brow, round(0.008))
        .union(nose, round(0.008))
        .union(cheek_l, round(0.010))
        .union(cheek_r, round(0.010))
        .union(eye_l, round(0.004))
        .union(eye_r, round(0.004))
        .subtract(mouth_groove, round(0.004));

    let csg = pelvis
        .union(waist, round(0.02))
        .union(chest, round(0.022))
        .union(neck, round(0.015))
        .union(head, round(0.014))
        .union(leg(1.0), round(0.015))
        .union(leg(-1.0), round(0.015))
        .union(arm(1.0), round(0.015))
        .union(arm(-1.0), round(0.015));

    mesh_csg("ExpressiveChar", &csg, voxel, mat).map_err(|e| anyhow!(e))
}
