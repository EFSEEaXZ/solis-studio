//! `--scene sculpt`: a stylised clay bust sculpted by scripted strokes (the same calls an
//! agent makes through `sculpt_stroke`): a CSG base (cranium, face column, chin, neck,
//! shoulders, flat cut base) converted to a sculpt volume, then brow ridge (Clay Strips),
//! eye sockets (Carve), nose bridge and tip, cheekbones, lips, chin and ears (symmetry X),
//! finished with Smooth passes. Matte warm grey clay on a stone plinth, studio area lights.

use anyhow::Result;
use solis_core::glam::Vec3;
use solis_core::primitives::{oriented_box, quad, BoxSpec};
use solis_core::scene::{Camera, Material, Mesh, Scene};
use solis_model::{Blend, Csg, Primitive, Xform};
use solis_sculpt::{Brush, BrushKind, Falloff, Sculpt, Volume};

use crate::cli::RenderOpts;
use crate::editor::Editor;

pub const NAME: &str = "sculpt";
const PLINTH_TOP: f32 = 0.6;
const BASE_Y: f32 = -0.235;
/// World position of the bust's local origin (symmetry centre).
pub const BUST_AT: Vec3 = Vec3::new(0.0, PLINTH_TOP - BASE_Y + 0.001, 0.0);
const VOXEL: f32 = 0.0018;

fn prim(shape: Primitive, at: [f32; 3]) -> Csg {
    Csg::prim(shape, Xform::at(at))
}

fn round(r: f32) -> Blend {
    Blend::Round { radius: r }
}

/// Cranium, face column, chin, neck and shoulders, cut flat at the base. Blend radii stay
/// small: solis_model's Round blend is a smooth min with k = 4 r.
fn base() -> Csg {
    let cranium = prim(Primitive::Sphere { radius: 0.08 }, [0.0, 0.036, -0.012]);
    let face = prim(
        Primitive::Capsule {
            radius: 0.047,
            height: 0.05,
        },
        [0.0, -0.014, 0.012],
    );
    let chin = prim(Primitive::Sphere { radius: 0.026 }, [0.0, -0.066, 0.034]);
    let neck = prim(
        Primitive::Cylinder {
            radius: 0.042,
            height: 0.12,
            bevel: 0.0,
        },
        [0.0, -0.11, -0.016],
    );
    let shoulders = prim(
        Primitive::RoundedBox {
            size: [0.26, 0.09, 0.13],
            radius: 0.045,
        },
        [0.0, -0.19, -0.022],
    );
    let cut = prim(
        Primitive::Box {
            size: [1.0, 0.2, 1.0],
        },
        [0.0, BASE_Y - 0.1, 0.0],
    );
    cranium
        .union(face, round(0.02))
        .union(chin, round(0.01))
        .union(neck, round(0.01))
        .union(shoulders, round(0.018))
        .subtract(cut, Blend::Sharp)
}

struct Sculptor {
    s: Sculpt,
}

impl Sculptor {
    /// Surface point hit from far along `dir` through (a, b) on the other two axes.
    fn surf(&self, p: Vec3, dir: Vec3) -> Vec3 {
        let o = p - dir * 1.0;
        self.s.raycast(o, dir, 2.0).map_or(p, |(t, _)| o + dir * t)
    }

    /// Front-facing surface points (raycast along -Z) through `xy` pairs.
    fn front(&self, xy: &[[f32; 2]]) -> Vec<Vec3> {
        xy.iter()
            .map(|[x, y]| self.surf(Vec3::new(*x, *y, 0.0), Vec3::NEG_Z))
            .collect()
    }

    /// Side surface points (raycast along -X) through `yz` pairs.
    fn side(&self, yz: &[[f32; 2]]) -> Vec<Vec3> {
        yz.iter()
            .map(|[y, z]| self.surf(Vec3::new(0.0, *y, *z), Vec3::NEG_X))
            .collect()
    }

    fn stroke(&mut self, kind: BrushKind, r: f32, s: f32, sym: bool, pts: &[Vec3]) {
        let brush = Brush {
            kind,
            radius: r,
            strength: s,
            falloff: Falloff::Smooth,
            invert: false,
            symmetry: [sym, false, false],
        };
        self.s.stroke(brush, pts);
    }
}

/// The scripted bust (local frame: origin between the ears, face towards +Z).
pub fn bust() -> Result<Sculpt, String> {
    let vol = Volume::from_csg(&base(), VOXEL)?;
    let mut k = Sculptor {
        s: Sculpt::new(vol),
    };
    use BrushKind::{Carve, ClayStrips, Crease, Draw, Inflate, Smooth};
    // Brow ridge.
    for _ in 0..2 {
        let brow = k.front(&[
            [0.004, 0.039],
            [0.018, 0.042],
            [0.032, 0.04],
            [0.043, 0.034],
        ]);
        k.stroke(Draw, 0.012, 0.9, true, &brow);
    }
    // Eye sockets.
    for _ in 0..3 {
        let eye = k.front(&[[0.024, 0.019], [0.032, 0.018], [0.039, 0.019]]);
        k.stroke(Carve, 0.016, 1.0, true, &eye);
    }
    let lid = k.front(&[[0.031, 0.018]]);
    k.stroke(Inflate, 0.011, 1.0, true, &lid);
    // Nose bridge, tip and wings.
    for r in [0.011, 0.0095, 0.008] {
        let bridge = k.front(&[[0.0, 0.03], [0.0, 0.01], [0.0, -0.008], [0.0, -0.02]]);
        k.stroke(Draw, r, 1.0, false, &bridge);
    }
    let tip = k.front(&[[0.0, -0.021]]);
    k.stroke(Inflate, 0.011, 1.0, false, &tip);
    let wing = k.front(&[[0.011, -0.024]]);
    k.stroke(Inflate, 0.007, 0.9, true, &wing);
    // Cheekbones and jaw line.
    let cheek = k.front(&[[0.04, 0.0], [0.046, -0.008]]);
    k.stroke(Inflate, 0.02, 0.7, true, &cheek);
    let jaw = k.front(&[[0.044, -0.032], [0.034, -0.054], [0.02, -0.068]]);
    k.stroke(ClayStrips, 0.012, 0.35, true, &jaw);
    // Mouth line and lips.
    let mouth = k.front(&[[-0.017, -0.044], [0.0, -0.045], [0.017, -0.044]]);
    k.stroke(Crease, 0.008, 0.7, false, &mouth);
    let lips = k.front(&[[0.0, -0.039], [0.0, -0.051]]);
    k.stroke(Inflate, 0.009, 0.7, false, &lips);
    // Chin.
    let chin = k.front(&[[0.0, -0.068]]);
    k.stroke(Draw, 0.016, 0.9, false, &chin);
    // Ears.
    for _ in 0..3 {
        let ear = k.side(&[
            [0.034, -0.016],
            [0.02, -0.02],
            [0.002, -0.018],
            [-0.012, -0.012],
        ]);
        k.stroke(Draw, 0.013, 1.0, true, &ear);
    }
    let concha = k.side(&[[0.016, -0.012], [0.006, -0.012]]);
    k.stroke(Carve, 0.006, 0.8, true, &concha);
    // Smooth the stroke edges (brow, nose sides), then the face and the transitions.
    for dy in [0.006, -0.002] {
        let brow = k.front(&[
            [0.004, 0.039 + dy],
            [0.018, 0.042 + dy],
            [0.032, 0.04 + dy],
            [0.043, 0.034 + dy],
        ]);
        k.stroke(Smooth, 0.008, 0.9, true, &brow);
    }
    let nose_side = k.front(&[
        [0.007, 0.028],
        [0.007, 0.01],
        [0.008, -0.008],
        [0.009, -0.02],
    ]);
    k.stroke(Smooth, 0.007, 0.8, true, &nose_side);
    let face: Vec<[f32; 2]> = (0..13)
        .flat_map(|j| (0..10).map(move |i| [i as f32 * 0.009, 0.052 - j as f32 * 0.011]))
        .collect();
    for _ in 0..2 {
        for p in k.front(&face) {
            k.stroke(Smooth, 0.012, 0.7, true, &[p]);
        }
    }
    Ok(k.s)
}

fn light(name: &str, centre: Vec3, size: f32, material: u32) -> Mesh {
    let n = (Vec3::new(0.0, 0.85, 0.0) - centre).normalize_or(Vec3::NEG_Y);
    let right = n.cross(Vec3::Y).normalize_or(Vec3::X) * (0.5 * size);
    let up = right.cross(n).normalize_or(Vec3::Z) * (0.5 * size);
    let c = [
        centre - right - up,
        centre + right - up,
        centre + right + up,
        centre - right + up,
    ];
    quad(name, c, material)
}

fn emitter(name: &str, radiance: f32) -> Material {
    let mut m = Material::emitter(name, Vec3::new(1.0, 0.97, 0.93) * radiance);
    m.two_sided_emission = true;
    m
}

pub fn scene() -> Result<Scene> {
    let t0 = std::time::Instant::now();
    let mut s = bust().map_err(anyhow::Error::msg)?;
    let mut bust = s.mesh("Bust", 2);
    for p in &mut bust.positions {
        *p += BUST_AT;
    }
    eprintln!(
        "sculpt: bust {} triangles, {} bricks, {} dabs in {:.2} s",
        bust.indices.len() / 3,
        s.vol.brick_count(),
        s.stats.dabs,
        t0.elapsed().as_secs_f64()
    );
    let materials = vec![
        Material::principled("Floor", Vec3::new(0.18, 0.18, 0.19), 0.0, 0.85),
        Material::principled("Stone", Vec3::new(0.36, 0.35, 0.33), 0.0, 0.8),
        Material::principled("Clay", Vec3::new(0.52, 0.47, 0.42), 0.0, 0.78),
        emitter("StudioLight.Key", 9.0),
        emitter("StudioLight.Rim", 12.0),
        emitter("StudioLight.Top", 2.5),
    ];
    let floor = [
        Vec3::new(-6.0, 0.0, -6.0),
        Vec3::new(-6.0, 0.0, 6.0),
        Vec3::new(6.0, 0.0, 6.0),
        Vec3::new(6.0, 0.0, -6.0),
    ];
    let plinth = BoxSpec {
        center: Vec3::new(0.0, PLINTH_TOP * 0.5, -0.02),
        half: Vec3::new(0.2, PLINTH_TOP * 0.5, 0.16),
        yaw_deg: 0.0,
        open_bottom: true,
    };
    Ok(Scene {
        meshes: vec![
            quad("Floor", floor, 0),
            oriented_box("Plinth", &plinth, 1),
            bust,
            light("StudioLight.Key", Vec3::new(-1.3, 1.9, 1.3), 1.1, 3),
            light("StudioLight.Rim", Vec3::new(1.2, 1.5, -1.4), 0.8, 4),
            light("StudioLight.Top", Vec3::new(0.0, 2.8, 0.3), 1.6, 5),
        ],
        materials,
        camera: Camera {
            position: Vec3::new(0.42, 1.0, 0.88),
            target: Vec3::new(0.0, 0.8, 0.0),
            up: Vec3::Y,
            vfov_deg: 30.0,
        },
        environment: Vec3::splat(0.05),
        textures: Vec::new(),
    })
}

/// Studio start: re-attach the bust as a live sculpt (symmetry centre = its local origin)
/// and honour `--sculpt`.
pub fn setup_editor(opts: &RenderOpts, ed: &mut Editor) {
    ed.sculpt.start_active = opts.sculpt;
    if opts.scene != NAME && opts.scene != crate::demo_hair::NAME {
        return;
    }
    let Some(node) = ed.graph.nodes.iter().position(|n| n.name == "Bust") else {
        return;
    };
    match bust() {
        Ok(s) => {
            ed.sculpt.voxel = s.voxel();
            let _ = ed.attach_sculpt(node, s, BUST_AT);
        }
        Err(e) => eprintln!("sculpt: {e}"),
    }
}
