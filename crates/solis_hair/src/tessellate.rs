//! Strand tessellation for the triangle path tracer: uniform Catmull-Rom through the control
//! points (end points duplicated, the same curve Cycles evaluates for hair curves), then a
//! thin tube per strand with smooth ring normals, the curve tangent in the tangent lane and
//! (ring circumradius, curve parameter) in the uv lane, which the hair shader reads.
//!
//! A ring of N vertices at circumradius R = r * pi / (N sin(pi / N)) has the same mean
//! projected width (perimeter / pi, Cauchy) as the round fibre of radius r.

use glam::{Vec2, Vec3, Vec4};
use solis_core::scene::Mesh;

use crate::generate::transport_frames;
use crate::groom::Strand;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TubeOpts {
    /// Vertices per ring (3 = triangular prism).
    pub sides: u32,
    /// Curve samples per control span.
    pub subdiv: u32,
}

impl Default for TubeOpts {
    fn default() -> Self {
        Self {
            sides: 3,
            subdiv: 2,
        }
    }
}

/// Uniform Catmull-Rom position and derivative on one span.
fn cr(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: f32) -> (Vec3, Vec3) {
    let (u2, u3) = (u * u, u * u * u);
    let pos = 0.5
        * (2.0 * p1
            + (p2 - p0) * u
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
            + (3.0 * p1 - p0 - 3.0 * p2 + p3) * u3);
    let d = 0.5
        * ((p2 - p0)
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (2.0 * u)
            + (3.0 * p1 - p0 - 3.0 * p2 + p3) * (3.0 * u2));
    (pos, d)
}

/// Samples (position, unit tangent, curve parameter 0..1) along the Catmull-Rom curve.
pub fn catmull_rom(p: &[Vec3], subdiv: u32) -> Vec<(Vec3, Vec3, f32)> {
    let n = p.len();
    if n < 2 {
        return Vec::new();
    }
    let sub = subdiv.max(1) as usize;
    let spans = n - 1;
    let mut out = Vec::with_capacity(spans * sub + 1);
    let at = |i: isize| p[i.clamp(0, n as isize - 1) as usize];
    let mut last_t = (p[1] - p[0]).try_normalize().unwrap_or(Vec3::Y);
    for s in 0..spans {
        let i = s as isize;
        let steps = if s + 1 == spans { sub + 1 } else { sub };
        for k in 0..steps {
            let u = k as f32 / sub as f32;
            let (pos, d) = cr(at(i - 1), at(i), at(i + 1), at(i + 2), u);
            let t = d.try_normalize().unwrap_or(last_t);
            last_t = t;
            out.push((pos, t, (s as f32 + u) / spans as f32));
        }
    }
    out
}

/// Tube mesh of all strands (positions in groom space). Vertex attributes for the hair
/// shader: normal = ring direction, tangent.xyz = curve tangent (w = 0), uv = (R, t).
pub fn tube_mesh(strands: &[Strand], opts: TubeOpts, name: &str, material: u32) -> Mesh {
    let sides = opts.sides.max(3) as usize;
    let k = std::f32::consts::PI / (sides as f32 * (std::f32::consts::PI / sides as f32).sin());
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut tangents = Vec::new();
    let mut indices = Vec::new();
    for s in strands {
        let samples = catmull_rom(&s.points, opts.subdiv);
        if samples.len() < 2 {
            continue;
        }
        let centres: Vec<Vec3> = samples.iter().map(|x| x.0).collect();
        let frames = transport_frames(&centres);
        let base = positions.len() as u32;
        for ((c, t, u), (_, b1, _)) in samples.iter().zip(frames) {
            let r = (s.radius_root + (s.radius_tip - s.radius_root) * u) * k;
            let b1 = (b1 - *t * t.dot(b1)).try_normalize().unwrap_or(b1);
            let b2 = t.cross(b1);
            for j in 0..sides {
                let a = j as f32 / sides as f32 * std::f32::consts::TAU;
                let dir = b1 * a.cos() + b2 * a.sin();
                positions.push(*c + dir * r);
                normals.push(dir);
                uvs.push(Vec2::new(r, *u));
                tangents.push(Vec4::new(t.x, t.y, t.z, 0.0));
            }
        }
        let s32 = sides as u32;
        for ring in 0..(samples.len() - 1) as u32 {
            let a0 = base + ring * s32;
            let b0 = a0 + s32;
            for j in 0..s32 {
                let j1 = (j + 1) % s32;
                indices.extend_from_slice(&[a0 + j, a0 + j1, b0 + j1, a0 + j, b0 + j1, b0 + j]);
            }
        }
    }
    Mesh {
        name: name.to_owned(),
        positions,
        normals: Some(normals),
        uvs: Some(uvs),
        tangents: Some(tangents),
        indices,
        material,
    }
}
