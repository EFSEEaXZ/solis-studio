//! Per-node rigid body settings (plain data; the simulation lives in `solis_phys` and the
//! Studio glue in `solis_app`).

pub use crate::fluid_props::{FluidKind, FluidProps, FluidResolution, FluidSource};

/// How a node takes part in the simulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BodyKind {
    #[default]
    None,
    Dynamic,
    Static,
    /// XPBD cloth (the node mesh deforms; open surfaces).
    Cloth,
    /// XPBD pressure soft body (closed surfaces).
    Soft,
    /// GPU MLS-MPM fluid source (block or nozzle); the node itself is not rendered
    /// while simulating.
    Fluid,
}

/// Collision shape derived from the node's mesh and scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColliderKind {
    /// Convex hull of the mesh.
    #[default]
    Auto,
    Box,
    Sphere,
    /// Infinite static plane through the top of the mesh bounds (node +Y up).
    Plane,
}

impl BodyKind {
    pub const ALL: [Self; 6] = [
        Self::None,
        Self::Dynamic,
        Self::Static,
        Self::Cloth,
        Self::Soft,
        Self::Fluid,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Dynamic => "dynamic",
            Self::Static => "static",
            Self::Cloth => "cloth",
            Self::Soft => "soft",
            Self::Fluid => "fluid",
        }
    }

    /// Cloth or soft body (simulated by deforming the mesh).
    pub fn is_deformable(self) -> bool {
        matches!(self, Self::Cloth | Self::Soft)
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == s)
    }
}

impl ColliderKind {
    pub const ALL: [Self; 4] = [Self::Auto, Self::Box, Self::Sphere, Self::Plane];

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Box => "box",
            Self::Sphere => "sphere",
            Self::Plane => "plane",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == s)
    }
}

/// Pinned particles of a cloth, chosen from the node mesh bounds (local frame). "Top" is
/// +Y for a cloth that is taller than deep, otherwise the -Z edge of a lying cloth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PinPreset {
    #[default]
    None,
    /// The 4 corners.
    Corners,
    /// The 2 corners of the top edge.
    TopCorners,
    /// The whole top edge.
    TopEdge,
}

impl PinPreset {
    pub const ALL: [Self; 4] = [Self::None, Self::Corners, Self::TopCorners, Self::TopEdge];

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Corners => "corners",
            Self::TopCorners => "top_corners",
            Self::TopEdge => "top_edge",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == s)
    }
}

/// Cloth / soft body settings (XPBD). Mass, friction come from [`PhysicsProps`].
#[derive(Debug, Clone, PartialEq)]
pub struct DeformProps {
    /// Edge compliance (m/N), 0 = inextensible.
    pub stretch_compliance: f32,
    /// Edge compliance under compression (fabric buckles instead of resisting).
    pub compression_compliance: f32,
    /// Bending compliance; larger = softer folds.
    pub bend_compliance: f32,
    /// Soft body target volume / rest volume.
    pub pressure: f32,
    /// Soft body volume compliance (m^3/N).
    pub volume_compliance: f32,
    /// Particle collision radius in metres.
    pub thickness: f32,
    /// Velocity damping per second.
    pub damping: f32,
    pub pin: PinPreset,
}

impl Default for DeformProps {
    fn default() -> Self {
        Self {
            stretch_compliance: 1e-7,
            compression_compliance: 2e-4,
            bend_compliance: 500.0,
            pressure: 1.0,
            volume_compliance: 0.0,
            thickness: 0.008,
            damping: 0.2,
            pin: PinPreset::None,
        }
    }
}

/// Voronoi fracture settings (manual tool and fracture on impact).
#[derive(Debug, Clone, PartialEq)]
pub struct FractureProps {
    /// Break into shards when the contact impulse exceeds `threshold` while simulating.
    pub on_impact: bool,
    pub shards: u32,
    pub seed: u64,
    /// Total normal contact impulse (N s) in one step that breaks the body.
    pub threshold: f32,
    /// Material of the cut faces (`None` = the node's own material).
    pub interior_material: Option<u32>,
}

impl Default for FractureProps {
    fn default() -> Self {
        Self {
            on_impact: false,
            shards: 24,
            seed: 1,
            threshold: 2.0,
            interior_material: None,
        }
    }
}

/// Rigid body settings of one node.
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicsProps {
    pub body: BodyKind,
    pub collider: ColliderKind,
    /// Mass in kg; `<= 0` means `density * volume` (cloth / soft: `density` kg/m^2 of
    /// surface area).
    pub mass: f32,
    /// kg/m^3, used when `mass <= 0`.
    pub density: f32,
    pub friction: f32,
    pub restitution: f32,
    pub fracture: FractureProps,
    /// Node name this node rigidly follows (copies its position and rotation while
    /// simulating). Used for the cut-face half of a shard.
    pub follow: Option<String>,
    /// Cloth / soft body settings (used when `body` is deformable).
    pub deform: DeformProps,
    /// Fluid source settings (used when `body` is `Fluid`).
    pub fluid: FluidProps,
}

impl Default for PhysicsProps {
    fn default() -> Self {
        Self {
            body: BodyKind::None,
            collider: ColliderKind::Auto,
            mass: 0.0,
            density: 1000.0,
            friction: 0.5,
            restitution: 0.1,
            fracture: FractureProps::default(),
            follow: None,
            deform: DeformProps::default(),
            fluid: FluidProps::default(),
        }
    }
}

impl PhysicsProps {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}
