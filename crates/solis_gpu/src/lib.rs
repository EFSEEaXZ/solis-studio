//! solis_gpu: wgpu compute path tracer (WGSL), progressive accumulation and display pass.

mod buffers;
pub mod context;
pub mod deform;
pub mod denoise;
pub mod display;
pub mod gpu_types;
pub mod pack;
mod readback;
pub mod tracer;
mod tracer_update;

pub use context::GpuContext;
pub use deform::{DeformRefit, DeformTiming, DeformVertex};
pub use denoise::Denoiser;
pub use display::Display;
pub use gpu_types::{SamplerKind, ViewMode};
pub use readback::read_vec4;
pub use tracer::{PathTracer, SceneStats};
pub use tracer_update::RefitTiming;
