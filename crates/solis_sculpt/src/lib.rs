//! solis_sculpt: voxel / SDF sculpting for Solis Studio. A sparse brick volume (8^3 f32
//! samples per brick, narrow band of +-4 voxels, dense interior), built from a solis_model
//! CSG tree, any distance function or a closed mesh; brushes (Draw, Carve, Clay Strips,
//! Smooth, Inflate, Grab, Crease, Flatten) applied as spaced dabs with XYZ mirror symmetry,
//! local re-distancing after every dab, one undo step per stroke, and incremental surface
//! nets that re-mesh only the chunks around modified bricks. See README.md for the design.

pub mod brush;
mod io;
mod mesh_sdf;
mod par;
pub mod redistance;
pub mod remesh;
pub mod session;
pub mod volume;

pub use brush::{apply_dab, Brush, BrushKind, Dab, Falloff};
pub use remesh::{mesh_chunk, Chunk, Remesher};
pub use session::{Sculpt, SculptStats};
pub use volume::{Block, BrickKey, Volume, BAND, BRICK};
