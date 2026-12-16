//! solis_model: parametric SDF / CSG modelling for Solis Studio. Primitives (box, rounded
//! box, cylinder, sphere, capsule, torus, cone), booleans with sharp / fillet / chamfer
//! edges, mirror, linear and radial arrays, rounding and shells; surface-nets meshing into
//! closed meshes with normals and UVs; binary glTF export.

pub mod csg;
pub mod glb;
pub mod lamp;
pub mod mesher;
pub mod poly;
pub mod poly_gen;
pub mod poly_mod;
mod poly_ops;
pub mod profiles;
pub mod sdf;

pub use csg::{Blend, Csg, Primitive, Xform};
pub use glb::export_glb;
pub use lamp::{desk_lamp, parts_to_scene, Part};
pub use mesher::{is_watertight, mesh_csg, volume};
pub use poly::{edge_key, PolyMesh};
pub use poly_gen::{curve_preset, CURVE_PRESETS};
pub use poly_mod::PolyModifier;
pub use profiles::{extrude_preset, lathe_preset, EXTRUDE_PRESETS, LATHE_PRESETS};
pub use sdf::Sdf;
