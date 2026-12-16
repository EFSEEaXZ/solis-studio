// Solis Studio shared WGSL declarations.
// Host mirrors: solis_gpu/src/gpu_types.rs (sizes asserted at compile time).
// std430 rule used everywhere: vec3<f32> has align 16 / size 12, so a trailing
// u32 or f32 fills the slot. Never put a vec3 last without a scalar after it.

const PI: f32 = 3.14159265358979;
const T_MIN: f32 = 1e-4;
const FAR: f32 = 1e30;
const NO_HIT: u32 = 0xffffffffu;
const NONE: u32 = 0xffffffffu;
const STACK_SIZE: u32 = 32u;

// Offsets into `tables` (u32 words; LUT entries are f32 bit patterns).
// Mirror: solis_gpu/src/pack.rs TAB_* constants.
const TAB_SOBOL: u32 = 0u;
const TAB_E: u32 = 3072u;
const TAB_EAVG: u32 = 4096u;
const TAB_FAVG: u32 = 4128u;
const TAB_EDIEL: u32 = 4144u;

struct Params {
    cam_pos: vec3<f32>, frame: u32,
    cam_right: vec3<f32>, width: u32,
    cam_up: vec3<f32>, height: u32,
    cam_fwd: vec3<f32>, max_depth: u32,
    env: vec3<f32>, light_count: u32,
    tan_half_fov: f32, aspect: f32, light_total_area: f32, spp: u32,
    sampler_kind: u32, seed: u32, tex_count: u32, view_flags: u32,
    env_w: u32, env_h: u32, env_strength: f32, env_prob: f32,
    env_rot_cos: f32, env_rot_sin: f32, env_marg_off: u32, env_cond_off: u32,
    dof_aperture: f32, dof_focus_dist: f32, firefly_clamp: f32, sky_flags: u32,
    sun_dir: vec3<f32>, sun_cos_half: f32,
    sun_radiance: vec3<f32>, sky_turbidity: f32,
}

struct AnalyticLight {
    pos_kind: vec4<f32>,
    dir_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    cone: vec4<f32>,
}

struct AnalyticLights {
    count: u32, pad0: u32, pad1: u32, pad2: u32,
    lights: array<AnalyticLight, 8>,
}

// Intersection data only (48 B); shading attributes live in `attrs`.
struct Tri { v0: vec3<f32>, mat: u32, e1: vec4<f32>, e2: vec4<f32> }

struct Attr {
    n0: vec4<f32>, n1: vec4<f32>, n2: vec4<f32>,
    t0: vec4<f32>, t1: vec4<f32>, t2: vec4<f32>,
    uv01: vec4<f32>, uv2: vec4<f32>,
}

struct Node { bmin: vec3<f32>, left_first: u32, bmax: vec3<f32>, count: u32 }

// kind: 0 Lambert, 1 ideal mirror, 2 smooth glass, 3 principled, 4 hair. flags bit 0: two-sided emission.
struct Material {
    base: vec3<f32>, kind: u32,
    emission: vec3<f32>, flags: u32,
    absorb: vec3<f32>, ior: f32,
    metallic: f32, roughness: f32, transmission: f32, normal_scale: f32,
    base_tex: u32, mr_tex: u32, normal_tex: u32, ao_tex: u32,
}

struct Light { tri: u32, area: f32, cdf: f32, pad: u32 }
struct TexInfo { offset: u32, width: u32, height: u32, srgb: u32 }
struct Hit { t: f32, u: f32, v: f32, tri: u32 }

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> tris: array<Tri>;
@group(0) @binding(2) var<storage, read> nodes: array<Node>;
@group(0) @binding(3) var<storage, read> materials: array<Material>;
@group(0) @binding(4) var<storage, read> lights: array<Light>;
@group(0) @binding(5) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> counter: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> attrs: array<Attr>;
@group(0) @binding(8) var<storage, read> tex_infos: array<TexInfo>;
@group(0) @binding(9) var<storage, read> texels: array<u32>;
@group(0) @binding(10) var<storage, read> tables: array<u32>;
// HDRI pixels + CDFs (see env.wgsl); a single zero when no map is loaded.
@group(0) @binding(11) var<storage, read> env_data: array<f32>;
// Denoiser guides, 3 vec4 per pixel: (albedo sum, n), (normal sum, 0), (lum sum, lum^2 sum, 0, 0).
@group(0) @binding(12) var<storage, read_write> gbuf: array<vec4<f32>>;
@group(0) @binding(13) var<uniform> extra_lights: AnalyticLights;

var<private> ray_count: u32;
