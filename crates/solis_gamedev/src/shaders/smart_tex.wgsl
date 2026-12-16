// GPU procedural Smart Material synthesizer: evaluates a stack of PBR layers in 3D
// object space (seamless across UV seams) using baked Normal / AO / Curvature maps,
// computes 3D tangent-space micro-detail normals via RNM blending, and outputs
// glTF 2.0 BaseColor (sRGB), MetallicRoughness (R=AO, G=Rough, B=Metal), Normal and AO.

const NO_HIT: u32 = 0xffffffffu;
const MAX_LAYERS: u32 = 16u;

struct SmartParams {
    width: u32,
    height: u32,
    layer_count: u32,
    seed: u32,
    bmin: vec4<f32>,
    inv_extent: vec4<f32>,
    micro_normal_strength: f32,
    ao_cavity_darken: f32,
    grad_eps: f32,
    has_baked: u32,
}

struct GpuMaterialLayer {
    albedo_rough: vec4<f32>, // xyz = linear albedo, w = roughness
    pbr: vec4<f32>,          // x = metallic, y = height_scale, z = height_freq, w = opacity
    var_mask: vec4<f32>,     // x = color_var, y = rough_var, z = mask.strength, w = mask.threshold
    mask_noise: vec4<f32>,   // x = mask.contrast, y = mask.noise_scale, z = mask.noise_amount, w = mask.invert
    ids: vec4<u32>,          // x = blend_mode, y = height_noise, z = mask.kind, w = mask.noise_kind
    slope_dir: vec4<f32>,    // xyz = normalized slope axis (default +Y)
}

struct LowTri {
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    t0: vec4<f32>,
    t1: vec4<f32>,
    t2: vec4<f32>,
    uv01: vec4<f32>,
    uv2: vec4<f32>,
}

struct TexelSample {
    tri_id: u32,
    u: f32,
    v: f32,
    coverage: u32,
}

struct EvalResult {
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    height: f32,
}

@group(0) @binding(0) var<uniform> params: SmartParams;
@group(0) @binding(1) var<storage, read> low_tris: array<LowTri>;
@group(0) @binding(2) var<storage, read> samples: array<TexelSample>;
@group(0) @binding(3) var<storage, read> layers: array<GpuMaterialLayer>;
@group(0) @binding(4) var<storage, read> in_norm: array<u32>;
@group(0) @binding(5) var<storage, read> in_ao: array<u32>;
@group(0) @binding(6) var<storage, read> in_curv: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_base: array<u32>;
@group(0) @binding(8) var<storage, read_write> out_mr: array<u32>;
@group(0) @binding(9) var<storage, read_write> out_norm: array<u32>;
@group(0) @binding(10) var<storage, read_write> out_ao: array<u32>;
// Optional per-layer hand-painted R8 UV masks packed 4 bytes per u32.
// A layer references plane `k` via `slope_dir.w = f32(k + 1)` (`0.0` = unmasked).
@group(0) @binding(11) var<storage, read> paint_masks: array<u32>;

fn pcg(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn hash3(p: vec3<i32>, seed: u32) -> vec3<f32> {
    let x = bitcast<u32>(p.x);
    let y = bitcast<u32>(p.y);
    let z = bitcast<u32>(p.z);
    let h0 = pcg(x ^ pcg(y ^ pcg(z ^ seed)));
    let h1 = pcg(h0 ^ 0x9e3779b9u);
    let h2 = pcg(h1 ^ 0x85ebca6bu);
    let inv = 1.0 / 4294967295.0;
    return vec3<f32>(f32(h0) * inv, f32(h1) * inv, f32(h2) * inv);
}

fn grad3(p: vec3<i32>, seed: u32) -> vec3<f32> {
    let g = hash3(p, seed) * 2.0 - vec3<f32>(1.0);
    let len = length(g);
    return select(vec3<f32>(0.0, 1.0, 0.0), g / len, len > 1e-5);
}

fn fade3(t: vec3<f32>) -> vec3<f32> {
    return t * t * t * (t * (t * 6.0 - vec3<f32>(15.0)) + vec3<f32>(10.0));
}

// Seamless 3D gradient Perlin noise mapped to [0, 1].
fn perlin3(p: vec3<f32>, seed: u32) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = fade3(f);

    let n000 = dot(grad3(i + vec3<i32>(0, 0, 0), seed), f - vec3<f32>(0.0, 0.0, 0.0));
    let n100 = dot(grad3(i + vec3<i32>(1, 0, 0), seed), f - vec3<f32>(1.0, 0.0, 0.0));
    let n010 = dot(grad3(i + vec3<i32>(0, 1, 0), seed), f - vec3<f32>(0.0, 1.0, 0.0));
    let n110 = dot(grad3(i + vec3<i32>(1, 1, 0), seed), f - vec3<f32>(1.0, 1.0, 0.0));
    let n001 = dot(grad3(i + vec3<i32>(0, 0, 1), seed), f - vec3<f32>(0.0, 0.0, 1.0));
    let n101 = dot(grad3(i + vec3<i32>(1, 0, 1), seed), f - vec3<f32>(1.0, 0.0, 1.0));
    let n011 = dot(grad3(i + vec3<i32>(0, 1, 1), seed), f - vec3<f32>(0.0, 1.0, 1.0));
    let n111 = dot(grad3(i + vec3<i32>(1, 1, 1), seed), f - vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return clamp(mix(nxy0, nxy1, u.z) * 0.72 + 0.5, 0.0, 1.0);
}

fn fbm3(p_in: vec3<f32>, seed: u32) -> f32 {
    var p = p_in;
    var sum = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    for (var o = 0u; o < 4u; o++) {
        sum += amp * perlin3(p, seed + o * 1013u);
        norm += amp;
        p = p * 2.03 + vec3<f32>(13.7, 7.1, 19.3);
        amp *= 0.5;
    }
    return sum / max(norm, 1e-5);
}

// 3D Worley cellular noise: returns vec2(F1, F2 - F1).
fn worley3(p: vec3<f32>, seed: u32) -> vec2<f32> {
    let cell = vec3<i32>(floor(p));
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let nb = cell + vec3<i32>(dx, dy, dz);
                let jitter = hash3(nb, seed);
                let diff = vec3<f32>(f32(dx), f32(dy), f32(dz)) + jitter - f;
                let dist = dot(diff, diff);
                if dist < d1 {
                    d2 = d1;
                    d1 = dist;
                } else if dist < d2 {
                    d2 = dist;
                }
            }
        }
    }
    let f1 = clamp(sqrt(d1), 0.0, 1.0);
    let edge = clamp(sqrt(d2) - sqrt(d1), 0.0, 1.0);
    return vec2<f32>(f1, edge);
}

fn eval_noise(kind: u32, p: vec3<f32>, seed: u32) -> f32 {
    switch kind {
        case 0u: { // Fbm
            return fbm3(p, seed);
        }
        case 1u: { // Perlin
            return perlin3(p, seed);
        }
        case 2u: { // Worley
            return worley3(p, seed).x;
        }
        case 3u: { // Voronoi crack/ridge
            let w = worley3(p, seed);
            return clamp(1.0 - smoothstep(0.0, 0.28, w.y), 0.0, 1.0);
        }
        case 4u: { // Grunge (domain-warped FBM + cellular blotches)
            let warp = vec3<f32>(
                perlin3(p * 0.65 + vec3<f32>(4.1, 1.7, 9.3), seed + 17u),
                perlin3(p * 0.65 + vec3<f32>(8.3, 5.2, 2.9), seed + 31u),
                perlin3(p * 0.65 + vec3<f32>(2.4, 9.1, 6.7), seed + 53u),
            );
            let a = fbm3(p + (warp - vec3<f32>(0.5)) * 1.4, seed + 71u);
            let b = 1.0 - worley3(p * 0.75, seed + 97u).x;
            return clamp(a * 0.68 + b * 0.32, 0.0, 1.0);
        }
        case 5u: { // WoodGrain (anisotropic rings warped by 3D FBM)
            let q = vec3<f32>(p.x * 1.8, p.y * 0.22, p.z * 1.8);
            let w = fbm3(q * 0.8, seed + 13u) * 2.4;
            let r = length(vec2<f32>(q.x, q.z)) * 3.5 + w;
            let rings = 0.5 + 0.5 * sin(r * 6.2831853);
            let fibers = perlin3(vec3<f32>(p.x * 6.0, p.y * 0.7, p.z * 6.0), seed + 41u);
            return clamp(rings * 0.72 + fibers * 0.28, 0.0, 1.0);
        }
        default: { // Pores (6u)
            let w = worley3(p * 1.35, seed + 19u);
            let dimple = smoothstep(0.08, 0.45, w.x);
            let micro = perlin3(p * 2.1, seed + 61u);
            return clamp(dimple * 0.75 + micro * 0.25, 0.0, 1.0);
        }
    }
}

fn eval_mask(l: GpuMaterialLayer, p3: vec3<f32>, n_obj: vec3<f32>, ao: f32, curv: f32, seed: u32) -> f32 {
    let kind = l.ids.z;
    let strength = l.var_mask.z;
    let threshold = l.var_mask.w;
    let contrast = l.mask_noise.x;
    let noise_scale = l.mask_noise.y;
    let noise_amount = l.mask_noise.z;
    let invert = l.mask_noise.w > 0.5;
    let noise_kind = l.ids.w;

    var raw = 1.0;
    if kind == 0u {
        raw = 1.0;
    } else {
        let n_val = eval_noise(noise_kind, p3 * noise_scale, seed + 503u);
        if kind == 1u {
            // Cavity / Dirt: dark AO + concave curvature (curv < 0.5).
            let cavity = clamp((1.0 - ao) * 0.75 + clamp((0.5 - curv) * 2.0, 0.0, 1.0) * 0.55, 0.0, 1.0);
            raw = clamp(cavity + (n_val - 0.5) * noise_amount, 0.0, 1.0);
        } else if kind == 2u {
            // Edge Wear: convex curvature (curv > 0.5) broken up by 3D noise.
            let convex = clamp((curv - 0.5) * 2.8, 0.0, 1.0);
            raw = clamp(convex + (n_val - 0.5) * noise_amount, 0.0, 1.0);
        } else if kind == 3u {
            // Top-Down / Slope: alignment with slope_dir (default +Y) + noise.
            let slope = clamp(dot(n_obj, l.slope_dir.xyz), 0.0, 1.0);
            raw = clamp(slope + (n_val - 0.5) * noise_amount, 0.0, 1.0);
        } else {
            // HeightGrunge (4u): pure 3D procedural grunge breakup.
            raw = n_val;
        }
        raw = clamp((raw - threshold) * contrast + 0.5, 0.0, 1.0);
        if invert {
            raw = 1.0 - raw;
        }
        raw = clamp(raw * strength, 0.0, 1.0);
    }
    return raw;
}

fn blend_rgb(mode: u32, dst: vec3<f32>, src: vec3<f32>, w: f32) -> vec3<f32> {
    var blended = src;
    switch mode {
        case 1u: { // Multiply
            blended = dst * src;
        }
        case 2u: { // Add
            blended = min(dst + src, vec3<f32>(1.0));
        }
        case 3u: { // Overlay
            let lo = 2.0 * dst * src;
            let hi = vec3<f32>(1.0) - 2.0 * (vec3<f32>(1.0) - dst) * (vec3<f32>(1.0) - src);
            blended = select(hi, lo, dst < vec3<f32>(0.5));
        }
        case 4u: { // Screen
            blended = vec3<f32>(1.0) - (vec3<f32>(1.0) - dst) * (vec3<f32>(1.0) - src);
        }
        default: { // Normal (0u)
            blended = src;
        }
    }
    return clamp(mix(dst, blended, w), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_paint_mask(slope_w: f32, texel_idx: u32) -> f32 {
    if slope_w < 0.5 {
        return 1.0;
    }
    let plane = u32(slope_w - 0.5);
    let n_texels = params.width * params.height;
    let byte_idx = plane * n_texels + texel_idx;
    let word = paint_masks[byte_idx >> 2u];
    let shift = (byte_idx & 3u) * 8u;
    return f32((word >> shift) & 255u) * (1.0 / 255.0);
}

fn eval_stack(p3: vec3<f32>, n_obj: vec3<f32>, ao: f32, curv: f32, texel_idx: u32) -> EvalResult {
    var albedo = vec3<f32>(0.5);
    var rough = 0.5;
    var metal = 0.0;
    var height = 0.0;

    let count = min(params.layer_count, MAX_LAYERS);
    for (var i = 0u; i < count; i++) {
        let l = layers[i];
        let lseed = params.seed + i * 7919u;
        let m = eval_mask(l, p3, n_obj, ao, curv, lseed) * sample_paint_mask(l.slope_dir.w, texel_idx);
        let w = clamp(l.pbr.w * m, 0.0, 1.0);
        if w <= 1e-4 && i > 0u {
            continue;
        }

        let h_noise = eval_noise(l.ids.y, p3 * l.pbr.z, lseed + 131u);
        let c_var = (h_noise - 0.5) * 2.0 * l.var_mask.x;
        let r_var = (h_noise - 0.5) * 2.0 * l.var_mask.y;

        let l_albedo = clamp(l.albedo_rough.xyz * (1.0 + c_var), vec3<f32>(0.0), vec3<f32>(1.0));
        let l_rough = clamp(l.albedo_rough.w + r_var, 0.04, 1.0);
        let l_metal = clamp(l.pbr.x, 0.0, 1.0);
        let l_height = (h_noise - 0.5) * l.pbr.y;

        if i == 0u {
            albedo = mix(albedo, l_albedo, w);
            rough = mix(rough, l_rough, w);
            metal = mix(metal, l_metal, w);
            height = mix(height, l_height, w);
        } else {
            albedo = blend_rgb(l.ids.x, albedo, l_albedo, w);
            rough = mix(rough, l_rough, w);
            metal = mix(metal, l_metal, w);
            height = mix(height, height + l_height, w);
        }
    }

    let ao_mul = mix(1.0, ao, clamp(params.ao_cavity_darken, 0.0, 1.0));
    albedo = clamp(albedo * ao_mul, vec3<f32>(0.0), vec3<f32>(1.0));
    return EvalResult(albedo, clamp(rough, 0.04, 1.0), clamp(metal, 0.0, 1.0), height);
}

// Fast height-only stack evaluation for central-difference micro-normal gradients.
fn eval_height_only(p3: vec3<f32>, n_obj: vec3<f32>, ao: f32, curv: f32, texel_idx: u32) -> f32 {
    var height = 0.0;
    let count = min(params.layer_count, MAX_LAYERS);
    for (var i = 0u; i < count; i++) {
        let l = layers[i];
        let lseed = params.seed + i * 7919u;
        let m = eval_mask(l, p3, n_obj, ao, curv, lseed) * sample_paint_mask(l.slope_dir.w, texel_idx);
        let w = clamp(l.pbr.w * m, 0.0, 1.0);
        if w <= 1e-4 && i > 0u {
            continue;
        }
        let h_noise = eval_noise(l.ids.y, p3 * l.pbr.z, lseed + 131u);
        let l_height = (h_noise - 0.5) * l.pbr.y;
        if i == 0u {
            height = l_height * w;
        } else {
            height = mix(height, height + l_height, w);
        }
    }
    return height;
}

// Reoriented Normal Mapping (RNM) in tangent space (Barré-Brisebois & Hill).
// Clamps input Z >= 1e-4 before normalizing so grazing/quantized normals never flip or NaN.
fn rnm_blend(base_in: vec3<f32>, detail_in: vec3<f32>) -> vec3<f32> {
    let b_clamped = vec3<f32>(base_in.xy, max(base_in.z, 1e-4));
    let d_clamped = vec3<f32>(detail_in.xy, max(detail_in.z, 1e-4));
    let b_len = length(b_clamped);
    let d_len = length(d_clamped);
    let b = select(vec3<f32>(0.0, 0.0, 1.0), b_clamped / b_len, b_len > 1e-5);
    let d = select(vec3<f32>(0.0, 0.0, 1.0), d_clamped / d_len, d_len > 1e-5);
    let t = vec3<f32>(b.xy, b.z + 1.0);
    let u = vec3<f32>(-d.xy, d.z);
    let r = t * (dot(t, u) / max(t.z, 1e-4)) - u;
    let r_len = length(r);
    if r_len <= 1e-5 {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    var out = r / r_len;
    if out.z < 0.05 {
        out = normalize(vec3<f32>(out.xy, 0.05));
    }
    return out;
}

fn linear_to_srgb_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if x <= 0.0031308 {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_ch(rgb.x),
        linear_to_srgb_ch(rgb.y),
        linear_to_srgb_ch(rgb.z),
    );
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let samp = samples[idx];
    if samp.tri_id == NO_HIT {
        out_base[idx] = pack4x8unorm(vec4<f32>(0.0, 0.0, 0.0, 0.0));
        out_mr[idx] = pack4x8unorm(vec4<f32>(1.0, 0.5, 0.0, 0.0));
        out_norm[idx] = pack4x8unorm(vec4<f32>(0.5, 0.5, 1.0, 0.0));
        out_ao[idx] = pack4x8unorm(vec4<f32>(1.0, 1.0, 1.0, 0.0));
        return;
    }

    let lt = low_tris[samp.tri_id];
    let u = samp.u;
    let v = samp.v;
    let w = 1.0 - u - v;

    let pos_low = lt.p0.xyz * w + lt.p1.xyz * u + lt.p2.xyz * v;
    let n_raw = lt.n0.xyz * w + lt.n1.xyz * u + lt.n2.xyz * v;
    let n_len = length(n_raw);
    let n_low = select(vec3<f32>(0.0, 1.0, 0.0), n_raw / n_len, n_len > 1e-5);

    let t_interp = lt.t0 * w + lt.t1 * u + lt.t2 * v;
    let t_proj = t_interp.xyz - n_low * dot(n_low, t_interp.xyz);
    let t_len = length(t_proj);
    let fallback_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n_low.y) < 0.9);
    let t_vec = select(normalize(cross(n_low, fallback_ref)), t_proj / t_len, t_len > 1e-5);
    let b_sign = select(-1.0, 1.0, t_interp.w >= 0.0);
    let b_vec = cross(n_low, t_vec) * b_sign;

    let p3 = (pos_low - params.bmin.xyz) * params.inv_extent.xyz;

    let base_n_enc = unpack4x8unorm(in_norm[idx]).xyz;
    let base_n = base_n_enc * 2.0 - vec3<f32>(1.0);
    let ao = unpack4x8unorm(in_ao[idx]).x;
    let curv = unpack4x8unorm(in_curv[idx]).x;

    let center = eval_stack(p3, n_low, ao, curv, idx);

    // 3D central-difference micro-detail normal along tangent/bitangent (antisymmetric
    // under tangent sign flips across UV seams so mirrored/rotated islands stay seamless).
    var final_n = base_n;
    if params.micro_normal_strength > 1e-4 {
        let eps = max(params.grad_eps, 2e-4);
        let ht_p = eval_height_only(p3 + t_vec * eps, n_low, ao, curv, idx);
        let ht_m = eval_height_only(p3 - t_vec * eps, n_low, ao, curv, idx);
        let hb_p = eval_height_only(p3 + b_vec * eps, n_low, ao, curv, idx);
        let hb_m = eval_height_only(p3 - b_vec * eps, n_low, ao, curv, idx);
        let dh_dt = (ht_p - ht_m) / (2.0 * eps);
        let dh_db = (hb_p - hb_m) / (2.0 * eps);
        let bump_scale = params.micro_normal_strength * 0.008;
        let detail_n = normalize(vec3<f32>(-dh_dt * bump_scale, -dh_db * bump_scale, 1.0));
        final_n = rnm_blend(base_n, detail_n);
    } else {
        let b_clamped = vec3<f32>(final_n.xy, max(final_n.z, 1e-4));
        let fl = length(b_clamped);
        final_n = select(vec3<f32>(0.0, 0.0, 1.0), b_clamped / fl, fl > 1e-5);
    }

    let base_srgb = linear_to_srgb(center.albedo);
    out_base[idx] = pack4x8unorm(vec4<f32>(base_srgb, 1.0));
    // glTF 2.0 MetallicRoughness: R = AO (ORM compatible), G = Roughness, B = Metallic (linear).
    out_mr[idx] = pack4x8unorm(vec4<f32>(ao, center.roughness, center.metallic, 1.0));
    out_norm[idx] = pack4x8unorm(vec4<f32>(clamp(final_n * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    out_ao[idx] = pack4x8unorm(vec4<f32>(ao, ao, ao, 1.0));
}
