//! solis_model: parametric SDF / CSG modelling for Solis Studio. Primitives (box, rounded
//! box, cylinder, sphere, capsule, torus, cone), booleans with sharp / fillet / chamfer
//! edges, mirror, linear and radial arrays, rounding and shells; surface-nets meshing into
//! closed meshes with normals and UVs; binary glTF export.

pub mod csg;
pub mod glb;
pub mod lamp;
pub mod mesher;
pub mod sdf;

pub use csg::{Blend, Csg, Primitive, Xform};
pub use glb::export_glb;
pub use lamp::{desk_lamp, parts_to_scene, Part};
pub use mesher::{is_watertight, mesh_csg, volume};
pub use sdf::Sdf;
