//! solis_hair: hair grooms for Solis Studio. Guide curves rooted on a mesh surface (triangle
//! id + barycentrics + normal), Catmull-Rom interpolated, grown from generator parameters
//! (length, droop, curl, frizz) inside a scalp mask, interpolated children with clumping,
//! styling brushes (comb, cut, puff, smooth, length) with X symmetry, stylised presets, and
//! tessellation of the strands into thin tubes for the path tracer. Everything is
//! deterministic (PCG32 seeded from the parameters). See README.md for the design.

pub mod children;
pub mod generate;
pub mod groom;
pub mod presets;
pub mod rng;
pub mod style;
pub mod surface;
pub mod tessellate;

pub use children::{child_strands, strands};
pub use generate::{generate, scatter};
pub use groom::{GenParams, Groom, Guide, Mask, Root, Strand};
pub use presets::Preset;
pub use style::{BrushOp, StyleKind};
pub use surface::Surface;
pub use tessellate::{catmull_rom, tube_mesh, TubeOpts};
