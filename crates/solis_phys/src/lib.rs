//! Solis physics: deterministic CPU rigid body dynamics, Voronoi fracture and XPBD
//! cloth / soft bodies.
//!
//! Conventions match `solis_core`: Y-up, right-handed, metres, CCW front faces.
//! Everything is single-threaded and order-stable, so identical input produces
//! bit-identical output.

mod body;
mod broadphase;
mod contact;
pub mod decompose;
mod decompose_fit;
pub mod fracture;
mod hull;
pub mod mass;
mod mesh;
mod narrow;
mod quickhull;
mod shape;
mod shapes;
mod sleep;
mod solver;
mod world;
pub mod xpbd;

pub use body::{Body, BodyDesc, BodyHandle};
pub use contact::{ContactPoint, Manifold};
pub use decompose::{
    bounded_hull, generate_collision_proxies, is_valid_convex_hull, ColliderKind, CollisionProxy,
    DecomposeConfig, DecomposeStats, ProxyShape,
};
pub use fracture::{fracture, fracture_random, random_seeds, Pcg32, Shard};
pub use hull::{ConvexHull, HullEdge, HullFace};
pub use mass::MassProps;
pub use mesh::TriMesh;
pub use shape::Collider;
pub use shapes::{box_mesh, icosphere};
pub use world::{Settings, Snapshot, World};
