//! Parametric CSG tree (serde-friendly, Y-up, metres). Primitives are centred on the origin;
//! `Xform` places them (uniform scale only, so the signed distance stays exact).

use glam::{EulerRot, Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};

use solis_core::geometry::Aabb;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Primitive {
    /// Full extents.
    Box {
        size: [f32; 3],
    },
    RoundedBox {
        size: [f32; 3],
        radius: f32,
    },
    /// Along Y; `bevel` rounds both rims.
    Cylinder {
        radius: f32,
        height: f32,
        #[serde(default)]
        bevel: f32,
    },
    Sphere {
        radius: f32,
    },
    /// Along Y; `height` is the distance between the two cap centres.
    Capsule {
        radius: f32,
        height: f32,
    },
    /// In the XZ plane.
    Torus {
        major: f32,
        minor: f32,
    },
    /// Capped cone along Y, base at -height/2.
    Cone {
        radius: f32,
        height: f32,
        #[serde(default)]
        top_radius: f32,
    },
}

/// Edge treatment of a boolean.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Blend {
    #[default]
    Sharp,
    /// Fillet (polynomial smooth min) of this radius.
    Round { radius: f32 },
    /// 45 degree chamfer of this size.
    Chamfer { radius: f32 },
}

impl Blend {
    pub fn radius(self) -> f32 {
        match self {
            Self::Sharp => 0.0,
            Self::Round { radius } | Self::Chamfer { radius } => radius.max(0.0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Xform {
    #[serde(default)]
    pub translation: [f32; 3],
    /// Blender XYZ Euler, degrees.
    #[serde(default)]
    pub rotation_deg: [f32; 3],
    #[serde(default = "one")]
    pub scale: f32,
}

fn one() -> f32 {
    1.0
}

impl Default for Xform {
    fn default() -> Self {
        Self {
            translation: [0.0; 3],
            rotation_deg: [0.0; 3],
            scale: 1.0,
        }
    }
}

impl Xform {
    pub fn at(t: [f32; 3]) -> Self {
        Self {
            translation: t,
            ..Self::default()
        }
    }

    pub fn rotated(mut self, deg: [f32; 3]) -> Self {
        self.rotation_deg = deg;
        self
    }

    pub fn quat(&self) -> Quat {
        let r = Vec3::from(self.rotation_deg) * (std::f32::consts::PI / 180.0);
        Quat::from_euler(EulerRot::ZYX, r.z, r.y, r.x)
    }

    pub fn rotation(&self) -> Mat3 {
        Mat3::from_quat(self.quat())
    }

    pub fn scale(&self) -> f32 {
        self.scale.max(1e-4)
    }

    pub fn apply(&self, p: Vec3) -> Vec3 {
        self.rotation() * (p * self.scale()) + Vec3::from(self.translation)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Csg {
    Primitive {
        shape: Primitive,
        #[serde(default)]
        xform: Xform,
    },
    Union {
        a: Box<Csg>,
        b: Box<Csg>,
        #[serde(default)]
        blend: Blend,
    },
    Subtract {
        a: Box<Csg>,
        b: Box<Csg>,
        #[serde(default)]
        blend: Blend,
    },
    Intersect {
        a: Box<Csg>,
        b: Box<Csg>,
        #[serde(default)]
        blend: Blend,
    },
    Transform {
        child: Box<Csg>,
        xform: Xform,
    },
    /// Child plus its mirror image across the plane `axis = 0`.
    Mirror {
        child: Box<Csg>,
        axis: usize,
    },
    /// `count` copies, each shifted by `offset` from the previous one.
    Array {
        child: Box<Csg>,
        count: u32,
        offset: [f32; 3],
    },
    /// `count` copies rotated evenly around `axis` through the origin.
    Radial {
        child: Box<Csg>,
        count: u32,
        axis: usize,
    },
    /// Inflates the child by `radius` (rounds every convex edge).
    Round {
        child: Box<Csg>,
        radius: f32,
    },
    /// Hollow wall of `thickness` centred on the child's surface.
    Shell {
        child: Box<Csg>,
        thickness: f32,
    },
    /// Closed 2D XY polygon extruded along Z by `height` with optional edge `bevel`.
    Extrude {
        profile: Vec<[f32; 2]>,
        height: f32,
        #[serde(default)]
        bevel: f32,
    },
    /// Closed 2D `(radius >= 0, y)` polygon revolved around the Y axis with optional `bevel`.
    Lathe {
        profile: Vec<[f32; 2]>,
        #[serde(default)]
        bevel: f32,
    },
}

fn bx(c: Csg) -> Box<Csg> {
    Box::new(c)
}

/// Builder helpers.
impl Csg {
    pub fn prim(shape: Primitive, xform: Xform) -> Self {
        Self::Primitive { shape, xform }
    }

    pub fn union(self, b: Csg, blend: Blend) -> Self {
        Self::Union {
            a: bx(self),
            b: bx(b),
            blend,
        }
    }

    pub fn subtract(self, b: Csg, blend: Blend) -> Self {
        Self::Subtract {
            a: bx(self),
            b: bx(b),
            blend,
        }
    }

    pub fn intersect(self, b: Csg, blend: Blend) -> Self {
        Self::Intersect {
            a: bx(self),
            b: bx(b),
            blend,
        }
    }

    pub fn transformed(self, xform: Xform) -> Self {
        Self::Transform {
            child: bx(self),
            xform,
        }
    }

    pub fn mirrored(self, axis: usize) -> Self {
        Self::Mirror {
            child: bx(self),
            axis: axis.min(2),
        }
    }

    pub fn radial(self, count: u32, axis: usize) -> Self {
        Self::Radial {
            child: bx(self),
            count: count.max(1),
            axis: axis.min(2),
        }
    }

    pub fn array(self, count: u32, offset: [f32; 3]) -> Self {
        Self::Array {
            child: bx(self),
            count: count.max(1),
            offset,
        }
    }

    pub fn rounded(self, radius: f32) -> Self {
        Self::Round {
            child: bx(self),
            radius,
        }
    }

    pub fn shell(self, thickness: f32) -> Self {
        Self::Shell {
            child: bx(self),
            thickness,
        }
    }

    pub fn extrude(profile: Vec<[f32; 2]>, height: f32, bevel: f32) -> Self {
        Self::Extrude {
            profile,
            height: height.max(1e-4),
            bevel: bevel.max(0.0),
        }
    }

    pub fn lathe(profile: Vec<[f32; 2]>, bevel: f32) -> Self {
        Self::Lathe {
            profile,
            bevel: bevel.max(0.0),
        }
    }

    /// Removes the outermost unary modifier (`Mirror`, `Array`, `Radial`, `Round`, `Shell`,
    /// `Transform`), returning its child tree.
    pub fn pop_modifier(&self) -> Option<Self> {
        match self {
            Self::Transform { child, .. }
            | Self::Mirror { child, .. }
            | Self::Array { child, .. }
            | Self::Radial { child, .. }
            | Self::Round { child, .. }
            | Self::Shell { child, .. } => Some((**child).clone()),
            _ => None,
        }
    }

    /// Short human-readable summary of this CSG node for inspector tree displays.
    pub fn label(&self) -> String {
        let axis_ch = |a: usize| ["X", "Y", "Z"][a.min(2)];
        match self {
            Self::Primitive { shape, .. } => match *shape {
                Primitive::Box { size } => {
                    format!("Box {:.2}x{:.2}x{:.2}", size[0], size[1], size[2])
                }
                Primitive::RoundedBox { size, radius } => {
                    format!(
                        "RBox {:.2}x{:.2}x{:.2} r{radius:.3}",
                        size[0], size[1], size[2]
                    )
                }
                Primitive::Cylinder { radius, height, .. } => {
                    format!("Cyl r{radius:.2} h{height:.2}")
                }
                Primitive::Sphere { radius } => format!("Sphere r{radius:.2}"),
                Primitive::Capsule { radius, height } => {
                    format!("Capsule r{radius:.2} h{height:.2}")
                }
                Primitive::Torus { major, minor } => format!("Torus {major:.2}/{minor:.2}"),
                Primitive::Cone {
                    radius,
                    height,
                    top_radius,
                } => format!("Cone {radius:.2}->{top_radius:.2} h{height:.2}"),
            },
            Self::Union { blend, .. } => format!("Union ({})", blend_tag(*blend)),
            Self::Subtract { blend, .. } => format!("Subtract ({})", blend_tag(*blend)),
            Self::Intersect { blend, .. } => format!("Intersect ({})", blend_tag(*blend)),
            Self::Transform { .. } => "Transform".to_owned(),
            Self::Mirror { axis, .. } => format!("Mirror {}", axis_ch(*axis)),
            Self::Array { count, .. } => format!("Array x{count}"),
            Self::Radial { count, axis, .. } => format!("Radial x{count} {}", axis_ch(*axis)),
            Self::Round { radius, .. } => format!("Round {radius:.3}"),
            Self::Shell { thickness, .. } => format!("Shell {thickness:.3}"),
            Self::Extrude {
                profile, height, ..
            } => format!("Extrude {}pts h{height:.2}", profile.len()),
            Self::Lathe { profile, .. } => format!("Lathe {}pts", profile.len()),
        }
    }

    /// Flattens the tree into `(depth, label)` rows for UI tree inspection.
    pub fn tree_rows(&self) -> Vec<(usize, String)> {
        fn walk(n: &Csg, depth: usize, out: &mut Vec<(usize, String)>) {
            out.push((depth, n.label()));
            match n {
                Csg::Union { a, b, .. }
                | Csg::Subtract { a, b, .. }
                | Csg::Intersect { a, b, .. } => {
                    walk(a, depth + 1, out);
                    walk(b, depth + 1, out);
                }
                Csg::Transform { child, .. }
                | Csg::Mirror { child, .. }
                | Csg::Array { child, .. }
                | Csg::Radial { child, .. }
                | Csg::Round { child, .. }
                | Csg::Shell { child, .. } => walk(child, depth + 1, out),
                Csg::Primitive { .. } | Csg::Extrude { .. } | Csg::Lathe { .. } => {}
            }
        }
        let mut out = Vec::new();
        walk(self, 0, &mut out);
        out
    }
}

fn blend_tag(b: Blend) -> String {
    match b {
        Blend::Sharp => "Sharp".to_owned(),
        Blend::Round { radius } => format!("Round {radius:.3}"),
        Blend::Chamfer { radius } => format!("Chamfer {radius:.3}"),
    }
}

fn grow(b: Aabb, r: f32) -> Aabb {
    Aabb {
        min: b.min - Vec3::splat(r),
        max: b.max + Vec3::splat(r),
    }
}

fn corners(b: &Aabb) -> [Vec3; 8] {
    std::array::from_fn(|i| {
        Vec3::new(
            if i & 1 == 0 { b.min.x } else { b.max.x },
            if i & 2 == 0 { b.min.y } else { b.max.y },
            if i & 4 == 0 { b.min.z } else { b.max.z },
        )
    })
}

fn map_box(b: &Aabb, f: impl Fn(Vec3) -> Vec3) -> Aabb {
    let mut out = Aabb::EMPTY;
    for c in corners(b) {
        out.grow(f(c));
    }
    out
}

fn union_box(a: Aabb, b: Aabb) -> Aabb {
    let mut out = a;
    out.union(&b);
    out
}

pub(crate) fn axis_rotation(axis: usize, angle: f32) -> Mat3 {
    match axis {
        0 => Mat3::from_rotation_x(angle),
        1 => Mat3::from_rotation_y(angle),
        _ => Mat3::from_rotation_z(angle),
    }
}

impl Primitive {
    pub fn half_extents(&self) -> Vec3 {
        match *self {
            Self::Box { size } | Self::RoundedBox { size, .. } => Vec3::from(size) * 0.5,
            Self::Cylinder { radius, height, .. } => Vec3::new(radius, height * 0.5, radius),
            Self::Sphere { radius } => Vec3::splat(radius),
            Self::Capsule { radius, height } => Vec3::new(radius, height * 0.5 + radius, radius),
            Self::Torus { major, minor } => Vec3::new(major + minor, minor, major + minor),
            Self::Cone {
                radius,
                height,
                top_radius,
            } => {
                let r = radius.max(top_radius);
                Vec3::new(r, height * 0.5, r)
            }
        }
    }
}

impl Csg {
    /// Conservative world-space bounds.
    pub fn bounds(&self) -> Aabb {
        match self {
            Self::Primitive { shape, xform } => {
                let h = shape.half_extents();
                map_box(&Aabb { min: -h, max: h }, |p| xform.apply(p))
            }
            Self::Union { a, b, blend } => grow(union_box(a.bounds(), b.bounds()), blend.radius()),
            Self::Subtract { a, blend, .. } => grow(a.bounds(), blend.radius()),
            Self::Intersect { a, b, .. } => {
                let (a, b) = (a.bounds(), b.bounds());
                Aabb {
                    min: a.min.max(b.min),
                    max: a.max.min(b.max),
                }
            }
            Self::Transform { child, xform } => map_box(&child.bounds(), |p| xform.apply(p)),
            Self::Mirror { child, axis } => {
                let b = child.bounds();
                let mut m = Vec3::ONE;
                m[(*axis).min(2)] = -1.0;
                union_box(b, map_box(&b, |p| p * m))
            }
            Self::Array {
                child,
                count,
                offset,
            } => {
                let b = child.bounds();
                let last = Vec3::from(*offset) * (count.saturating_sub(1)) as f32;
                union_box(b, map_box(&b, |p| p + last))
            }
            Self::Radial { child, count, axis } => {
                let b = child.bounds();
                (0..*count).fold(b, |acc, k| {
                    let r = axis_rotation(*axis, k as f32 * std::f32::consts::TAU / *count as f32);
                    union_box(acc, map_box(&b, |p| r * p))
                })
            }
            Self::Round { child, radius } => grow(child.bounds(), radius.max(0.0)),
            Self::Shell { child, thickness } => grow(child.bounds(), thickness.abs() * 0.5),
            Self::Extrude {
                profile,
                height,
                bevel,
            } => {
                let mut lo = Vec3::splat(f32::MAX);
                let mut hi = Vec3::splat(f32::MIN);
                let hh = height.abs() * 0.5;
                for &[x, y] in profile {
                    lo = lo.min(Vec3::new(x, y, -hh));
                    hi = hi.max(Vec3::new(x, y, hh));
                }
                if lo.x > hi.x {
                    return Aabb {
                        min: Vec3::ZERO,
                        max: Vec3::ZERO,
                    };
                }
                grow(Aabb { min: lo, max: hi }, bevel.max(0.0))
            }
            Self::Lathe { profile, bevel } => {
                let mut r_max = 0.0f32;
                let mut y_min = f32::MAX;
                let mut y_max = f32::MIN;
                for &[r, y] in profile {
                    r_max = r_max.max(r.abs());
                    y_min = y_min.min(y);
                    y_max = y_max.max(y);
                }
                if y_min > y_max {
                    return Aabb {
                        min: Vec3::ZERO,
                        max: Vec3::ZERO,
                    };
                }
                grow(
                    Aabb {
                        min: Vec3::new(-r_max, y_min, -r_max),
                        max: Vec3::new(r_max, y_max, r_max),
                    },
                    bevel.max(0.0),
                )
            }
        }
    }
}
