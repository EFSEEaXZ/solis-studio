//! `--scene banner` and `--scene logo`: the SOLIS wordmark (and SOLIS STUDIO for the
//! trailer packshot) as extruded, bevelled CSG glyphs. Letters are matte dark metal, the O
//! is clear glass; a glossy black floor, a large softbox and two strip lights behind.

use anyhow::Result;
use solis_core::glam::Vec3;
use solis_core::primitives::quad;
use solis_core::scene::{Camera, Material, Mesh, Scene};
use solis_model::{mesh_csg, Blend, Csg, Primitive, Xform};

pub const BANNER: &str = "banner";
pub const LOGO: &str = "logo";

/// Cap height, stroke width, extrusion depth and edge bevel (metres).
const H: f32 = 0.3;
const W: f32 = 0.062;
const D: f32 = 0.07;
const BEVEL: f32 = 0.008;
const GAP: f32 = 0.055;
const CELL: f32 = 0.0016;

fn bar(x0: f32, y0: f32, x1: f32, y1: f32) -> Csg {
    let c = [(x0 + x1) * 0.5, (y0 + y1) * 0.5, 0.0];
    let size = [(x1 - x0).abs(), (y1 - y0).abs(), D];
    Csg::prim(
        Primitive::RoundedBox {
            size,
            radius: BEVEL,
        },
        Xform::at(c),
    )
}

/// Extruded ring in the XY plane (stroke centred on radius `r`).
fn ring(cx: f32, cy: f32, r: f32) -> Csg {
    let disc = |radius: f32, h: f32, bevel: f32| {
        Csg::prim(
            Primitive::Cylinder {
                radius,
                height: h,
                bevel,
            },
            Xform::at([cx, cy, 0.0]).rotated([90.0, 0.0, 0.0]),
        )
    };
    disc(r + W * 0.5, D, BEVEL).subtract(
        disc(r - W * 0.5, D * 2.0, 0.0),
        Blend::Round {
            radius: BEVEL * 0.5,
        },
    )
}

/// Region left of the line through (cx, cy) with direction `deg` (counter-clockwise from +X).
fn half_plane(cx: f32, cy: f32, deg: f32) -> Csg {
    let big = 1.0;
    let a = deg.to_radians();
    let n = [-a.sin(), a.cos()];
    Csg::prim(
        Primitive::Box {
            size: [2.0 * big, big, D * 3.0],
        },
        Xform::at([cx + n[0] * big * 0.5, cy + n[1] * big * 0.5, 0.0]).rotated([0.0, 0.0, deg]),
    )
}

/// Angular sector from `a0` to `a1` degrees (counter-clockwise, under 180) around (cx, cy).
fn wedge(cx: f32, cy: f32, a0: f32, a1: f32) -> Csg {
    half_plane(cx, cy, a0).intersect(half_plane(cx, cy, a1 + 180.0), Blend::Sharp)
}

/// Axis-aligned cutter covering x0..x1, y0..y1 through the whole depth.
fn cutter(x0: f32, y0: f32, x1: f32, y1: f32) -> Csg {
    Csg::prim(
        Primitive::Box {
            size: [(x1 - x0).abs(), (y1 - y0).abs(), D * 3.0],
        },
        Xform::at([(x0 + x1) * 0.5, (y0 + y1) * 0.5, 0.0]),
    )
}

/// One glyph with its left edge at x = 0 and baseline y = 0; returns (shape, advance).
fn glyph(c: char) -> Option<(Csg, f32)> {
    let big = 1.0;
    Some(match c {
        'S' => {
            // Two rings; terminals cut at 30 degrees past horizontal (top right, bottom left).
            // Each ring runs 8 degrees past the centre so the union has no internal seam.
            let r = (H - W) / 4.0;
            let cx = r + W * 0.5;
            let (top, bot) = (H - W * 0.5 - r, W * 0.5 + r);
            let upper = ring(cx, top, r).subtract(wedge(cx, top, -82.0, 30.0), Blend::Sharp);
            let lower = ring(cx, bot, r).subtract(wedge(cx, bot, 98.0, 210.0), Blend::Sharp);
            (upper.union(lower, Blend::Sharp), 2.0 * cx)
        }
        'O' => {
            let r = (H - W) / 2.0;
            let cx = r + W * 0.5;
            (ring(cx, H * 0.5, r), 2.0 * cx)
        }
        'L' => {
            let w = 0.17;
            (
                bar(0.0, 0.0, W, H).union(bar(0.0, 0.0, w, W), Blend::Sharp),
                w,
            )
        }
        'I' => (bar(0.0, 0.0, W, H), W),
        'T' => {
            let w = 0.2;
            let x = (w - W) * 0.5;
            (
                bar(0.0, H - W, w, H).union(bar(x, 0.0, x + W, H), Blend::Sharp),
                w,
            )
        }
        'U' => {
            let r = 0.075;
            let cx = r + W * 0.5;
            let bowl = ring(cx, W * 0.5 + r, r)
                .subtract(cutter(-big, W * 0.5 + r, big, big), Blend::Sharp);
            let legs = bar(0.0, W * 0.5 + r, W, H)
                .union(bar(2.0 * cx - W, W * 0.5 + r, 2.0 * cx, H), Blend::Sharp);
            (bowl.union(legs, Blend::Sharp), 2.0 * cx)
        }
        'D' => {
            let r = (H - W) / 2.0;
            let stem = 0.03;
            let cx = stem + W * 0.5;
            let bowl = ring(cx, H * 0.5, r).subtract(cutter(-big, -big, cx, big), Blend::Sharp);
            let shape = bowl
                .union(bar(0.0, 0.0, W, H), Blend::Sharp)
                .union(bar(0.0, 0.0, cx, W), Blend::Sharp)
                .union(bar(0.0, H - W, cx, H), Blend::Sharp);
            (shape, cx + r + W * 0.5)
        }
        _ => return None,
    })
}

/// Meshes `text` centred on x = 0 at height `y0` and depth `z`, scaled by `s`. Each letter
/// is its own mesh; letters matching `glass.0` use material `glass.1`, the rest `metal`.
fn wordmark(
    text: &str,
    s: f32,
    y0: f32,
    z: f32,
    metal: u32,
    glass: Option<(char, u32)>,
) -> Result<Vec<Mesh>> {
    let mut placed = Vec::new();
    let mut x = 0.0;
    for c in text.chars() {
        if c == ' ' {
            x += 2.5 * GAP;
            continue;
        }
        let Some((g, adv)) = glyph(c) else {
            continue;
        };
        placed.push((c, g, x));
        x += adv + GAP;
    }
    let width = x - GAP;
    let mut out = Vec::new();
    for (i, (c, g, gx)) in placed.into_iter().enumerate() {
        let mat = match glass {
            Some((gc, gm)) if gc == c => gm,
            _ => metal,
        };
        let mut m = mesh_csg(&format!("{c}.{i}"), &g, CELL, mat).map_err(anyhow::Error::msg)?;
        let off = Vec3::new((gx - width * 0.5) * s, y0, z);
        for p in &mut m.positions {
            *p = *p * s + off;
        }
        out.push(m);
    }
    Ok(out)
}

fn emitter(name: &str, radiance: f32, warm: bool) -> Material {
    let tint = if warm {
        Vec3::new(1.0, 0.96, 0.9)
    } else {
        Vec3::new(0.88, 0.94, 1.0)
    };
    let mut m = Material::emitter(name, tint * radiance);
    m.two_sided_emission = true;
    m
}

/// Rectangle light centred at `c` facing `target`, size w x h.
fn panel(name: &str, c: Vec3, target: Vec3, w: f32, h: f32, material: u32) -> Mesh {
    let n = (target - c).normalize_or(Vec3::NEG_Y);
    let right = n.cross(Vec3::Y).normalize_or(Vec3::X) * (0.5 * w);
    let up = right.cross(n).normalize_or(Vec3::Z) * (0.5 * h);
    quad(
        name,
        [
            c - right - up,
            c + right - up,
            c + right + up,
            c - right + up,
        ],
        material,
    )
}

fn studio(text: &str, scale: f32, camera: Camera) -> Result<Scene> {
    let mut glass = Material::glass("Glass", Vec3::ONE, 1.5);
    glass.absorption = Vec3::new(1.2, 0.5, 0.25);
    let materials = vec![
        Material::principled("Floor", Vec3::splat(0.012), 0.0, 0.22),
        Material::principled("DarkMetal", Vec3::splat(0.3), 1.0, 0.4),
        glass,
        emitter("Softbox", 5.0, true),
        emitter("Strip.L", 14.0, false),
        emitter("Strip.R", 10.0, false),
        emitter("FrontCard", 1.8, true),
    ];
    let floor = [
        Vec3::new(-20.0, 0.0, -20.0),
        Vec3::new(-20.0, 0.0, 20.0),
        Vec3::new(20.0, 0.0, 20.0),
        Vec3::new(20.0, 0.0, -20.0),
    ];
    let mut meshes = vec![quad("Floor", floor, 0)];
    meshes.extend(wordmark(text, scale, 0.0, 0.0, 1, Some(('O', 2)))?);
    let centre = Vec3::new(0.0, 0.5 * H * scale, 0.0);
    let span = scale * (0.25 * text.len() as f32 + 0.5);
    // Overhead softbox, two rim strips high behind the letters (out of frame) and a dim
    // card behind the camera that gives the metal fronts a soft gradient.
    let lights = [
        ("Softbox", Vec3::new(0.0, 2.0, 1.1), span * 1.2, 1.0),
        ("Strip.L", Vec3::new(-0.55 * span, 1.45, -1.0), 0.15, 1.6),
        ("Strip.R", Vec3::new(0.55 * span, 1.45, -1.0), 0.15, 1.6),
        ("FrontCard", Vec3::new(0.4, 1.0, 4.0), span * 1.6, 1.4),
    ];
    for (i, (name, c, w, h)) in lights.into_iter().enumerate() {
        meshes.push(panel(name, c, centre, w, h, 3 + i as u32));
    }
    Ok(Scene {
        meshes,
        materials,
        camera,
        environment: Vec3::splat(0.002),
        textures: Vec::new(),
    })
}

/// README banner: SOLIS, framed for a 2.4:1 image.
pub fn banner() -> Result<Scene> {
    studio(
        "SOLIS",
        1.0,
        Camera {
            position: Vec3::new(0.25, 0.42, 2.25),
            target: Vec3::new(0.0, 0.14, 0.0),
            up: Vec3::Y,
            vfov_deg: 16.0,
        },
    )
}

/// Trailer packshot: SOLIS STUDIO, framed for 16:9.
pub fn logo() -> Result<Scene> {
    studio(
        "SOLIS STUDIO",
        0.6,
        Camera {
            position: Vec3::new(0.0, 0.3, 3.0),
            target: Vec3::new(0.0, 0.09, 0.0),
            up: Vec3::Y,
            vfov_deg: 18.0,
        },
    )
}
