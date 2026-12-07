// Simplified Principled BSDF (Cycles 4.x/5.x structure, GGX distribution):
//   metal      w_m = metallic                      GGX, Schlick F0 = base (F82 tint white)
//   glass      w_g = (1 - metallic) * transmission GGX/smooth dielectric, base tints transmission
//   dielectric w_d = rest: GGX specular (exact Fresnel) over Lambert scaled by 1 - E_spec(mu_o)
// GGX lobes use Kulla-Conty / Turquin energy compensation from LUTs (solis_core::microfacet).
// Plain Lambert is the special case p_diff = 1, w_diel = 1, e_spec = 0.

const MIN_ROUGH: f32 = 0.03;

struct Pbr {
    base: vec3<f32>, alpha: f32,
    es_metal: vec3<f32>, es_diel: f32,
    rough: f32, ior: f32, e_spec: f32, w_metal: f32,
    w_diel: f32, w_glass: f32, p_metal: f32, p_spec: f32,
    p_diff: f32, p_glass: f32,
    // Smooth (non-bumped) shading normal Ns, facing the incoming ray, + flag for the
    // Cycles bump shadowing term on normal-mapped surfaces.
    ng: vec3<f32>, bumped: f32,
}

fn tab(i: u32) -> f32 { return bitcast<f32>(tables[i]); }

fn lut1(off: u32, n: u32, x: f32) -> f32 {
    let f = clamp(x, 0.0, 1.0) * f32(n - 1u);
    let i = min(u32(f), n - 2u);
    return mix(tab(off + i), tab(off + i + 1u), f - f32(i));
}

fn lut2(off: u32, n: u32, y: f32, x: f32) -> f32 {
    let f = clamp(y, 0.0, 1.0) * f32(n - 1u);
    let i = min(u32(f), n - 2u);
    return mix(lut1(off + i * n, n, x), lut1(off + (i + 1u) * n, n, x), f - f32(i));
}

fn lut3(off: u32, n: u32, z: f32, y: f32, x: f32) -> f32 {
    let f = clamp(z, 0.0, 1.0) * f32(n - 1u);
    let i = min(u32(f), n - 2u);
    return mix(lut2(off + i * n * n, n, y, x), lut2(off + (i + 1u) * n * n, n, y, x), f - f32(i));
}

fn luminance(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }

fn ggx_d(cos_h: f32, a2: f32) -> f32 {
    let d = cos_h * cos_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

fn ggx_lambda(c: f32, a2: f32) -> f32 {
    let c2 = max(c * c, 1e-12);
    return 0.5 * (-1.0 + sqrt(1.0 + a2 * max(1.0 - c2, 0.0) / c2));
}

// Exact unpolarised dielectric Fresnel; eta = n_incident / n_transmitted.
fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
    if sin2_t >= 1.0 { return 1.0; }
    let cos_t = sqrt(1.0 - sin2_t);
    let rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    let rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    return 0.5 * (rs * rs + rp * rp);
}

fn schlick(f0: vec3<f32>, c: f32) -> vec3<f32> {
    let m = clamp(1.0 - c, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (vec3<f32>(1.0) - f0) * (m2 * m2 * m);
}

// Duff et al. 2017 branchless orthonormal basis; columns = (t, b, n).
fn onb(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let bt = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, bt, n);
}

fn cosine_dir(n: vec3<f32>, u: vec2<f32>) -> vec3<f32> {
    let phi = 2.0 * PI * u.x;
    let r = sqrt(u.y);
    let l = vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u.y)));
    return normalize(onb(n) * l);
}

// Visible normals, spherical caps (Dupuy & Benyoub 2023); returns a world-space half vector.
fn sample_vndf(n: vec3<f32>, wo: vec3<f32>, alpha: f32, u: vec2<f32>) -> vec3<f32> {
    let f = onb(n);
    let wl = transpose(f) * wo;
    let ws = normalize(vec3<f32>(wl.x * alpha, wl.y * alpha, wl.z));
    let phi = 2.0 * PI * u.x;
    let z = (1.0 - u.y) * (1.0 + ws.z) - ws.z;
    let s = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    let h = vec3<f32>(s * cos(phi), s * sin(phi), z) + ws;
    return normalize(f * normalize(vec3<f32>(h.x * alpha, h.y * alpha, max(h.z, 0.0))));
}

fn energy_scale(e: f32, e_avg: f32, f_ss: f32) -> f32 {
    let f_ms = f_ss * e_avg / max(1.0 - f_ss * (1.0 - e_avg), 1e-6);
    return 1.0 + f_ms * (1.0 - e) / max(e, 1e-4);
}

fn lambert_pbr(albedo: vec3<f32>) -> Pbr {
    var p: Pbr;
    p.base = albedo;
    p.w_diel = 1.0;
    p.p_diff = 1.0;
    p.ior = 1.0;
    p.alpha = 1.0;
    p.rough = 1.0;
    return p;
}

fn pbr_setup(m: Material, uv: vec2<f32>, mu_o: f32) -> Pbr {
    var base = m.base;
    var metallic = m.metallic;
    var rough = m.roughness;
    if m.base_tex != NONE { base *= tex_sample(m.base_tex, uv).rgb; }
    if m.mr_tex != NONE {
        let mr = tex_sample(m.mr_tex, uv);
        rough *= mr.g;
        metallic *= mr.b;
    }
    var p: Pbr;
    p.base = base;
    p.ior = max(m.ior, 1.0001);
    p.rough = clamp(rough, 0.0, 1.0);
    let r = max(p.rough, MIN_ROUGH);
    p.alpha = r * r;
    metallic = clamp(metallic, 0.0, 1.0);
    p.w_metal = metallic;
    p.w_glass = (1.0 - metallic) * clamp(m.transmission, 0.0, 1.0);
    p.w_diel = (1.0 - metallic) - p.w_glass;
    let mu = clamp(mu_o, 1e-3, 1.0);
    let e = lut2(TAB_E, 32u, r, mu);
    let e_avg = lut1(TAB_EAVG, 32u, r);
    let f_avg = base + (vec3<f32>(1.0) - base) / 21.0;
    let f_ms = f_avg * e_avg / max(vec3<f32>(1.0) - f_avg * (1.0 - e_avg), vec3<f32>(1e-6));
    p.es_metal = vec3<f32>(1.0) + f_ms * (1.0 - e) / max(e, 1e-4);
    let z = sqrt((p.ior - 1.0) / (p.ior + 1.0));
    p.es_diel = energy_scale(e, e_avg, lut1(TAB_FAVG, 16u, z));
    p.e_spec = clamp(lut3(TAB_EDIEL, 16u, z, r, mu), 0.0, 1.0);
    let a_metal = p.w_metal;
    let a_spec = p.w_diel * p.e_spec;
    let a_diff = p.w_diel * (1.0 - p.e_spec) * luminance(base);
    let a_glass = p.w_glass;
    let total = a_metal + a_spec + a_diff + a_glass;
    if total > 0.0 {
        p.p_metal = a_metal / total;
        p.p_spec = a_spec / total;
        p.p_diff = a_diff / total;
        p.p_glass = a_glass / total;
    }
    return p;
}

// Non-glass lobes: returns (f * cos_i, pdf of the non-glass sampling technique).
// `nd` shades the diffuse lobe, `n` the microfacet lobes: like Cycles, only the
// specular closures get the ensure-valid-reflection normal of a normal-mapped surface.
fn pbr_eval(p: Pbr, nd: vec3<f32>, n: vec3<f32>, wo: vec3<f32>, wi: vec3<f32>) -> vec4<f32> {
    var f = vec3<f32>(0.0);
    var pdf = 0.0;
    let cos_d = dot(nd, wi);
    if p.p_diff > 0.0 && cos_d > 0.0 {
        var shadow = 1.0;
        if p.bumped > 0.5 { shadow = bump_shadowing(p.ng, nd, wi); }
        f += p.w_diel * (1.0 - p.e_spec) * p.base * (cos_d * shadow / PI);
        pdf += p.p_diff * cos_d / PI;
    }
    let cos_o = dot(n, wo);
    let cos_i = dot(n, wi);
    // Cycles 5.2 bump_shadowing_term rejection, applied to every closure in eval:
    // wi and the closure normal on different sides of the smooth surface.
    let rejected = p.bumped > 0.5 && dot(p.ng, wi) * dot(p.ng, n) * cos_i < 0.0;
    if !rejected && p.p_metal + p.p_spec > 0.0 && cos_o > 0.0 && cos_i > 0.0 {
        let h = normalize(wo + wi);
        let a2 = p.alpha * p.alpha;
        let d = ggx_d(dot(n, h), a2);
        let lo = ggx_lambda(cos_o, a2);
        let spec = d / (4.0 * cos_o * (1.0 + lo + ggx_lambda(cos_i, a2)));
        let cos_oh = clamp(dot(wo, h), 0.0, 1.0);
        if p.w_metal > 0.0 { f += p.w_metal * schlick(p.base, cos_oh) * p.es_metal * spec; }
        if p.w_diel > 0.0 {
            f += vec3<f32>(p.w_diel * fresnel_dielectric(cos_oh, 1.0 / p.ior) * p.es_diel * spec);
        }
        pdf += (p.p_metal + p.p_spec) * d / (4.0 * cos_o * (1.0 + lo));
    }
    return vec4<f32>(f, pdf);
}

// Samples a non-glass lobe; `u.x` in [0, 1) is already rescaled to the non-glass range.
fn pbr_sample(p: Pbr, nd: vec3<f32>, n: vec3<f32>, wo: vec3<f32>, u: vec3<f32>) -> vec3<f32> {
    let ng_total = max(1.0 - p.p_glass, 1e-6);
    if u.x * ng_total < p.p_diff { return cosine_dir(nd, u.yz); }
    let h = sample_vndf(n, wo, p.alpha, u.yz);
    return reflect(-wo, h);
}

struct Scatter { dir: vec3<f32>, weight: vec3<f32>, transmit: bool, ok: bool }

// Glass lobe (always sampled, never light-sampled). Rough glass has no energy
// compensation yet (Cycles has one), smooth glass (roughness < MIN_ROUGH) is exact.
fn glass_sample(p: Pbr, n: vec3<f32>, wo: vec3<f32>, front: bool, u: vec3<f32>) -> Scatter {
    let eta = select(p.ior, 1.0 / p.ior, front);
    var out = Scatter(vec3<f32>(0.0), vec3<f32>(1.0), false, true);
    var m = n;
    var g = 1.0;
    if p.rough >= MIN_ROUGH {
        m = sample_vndf(n, wo, p.alpha, u.yz);
    }
    let cos_om = clamp(dot(wo, m), 0.0, 1.0);
    let f = fresnel_dielectric(cos_om, eta);
    if u.x < f {
        out.dir = reflect(-wo, m);
        if dot(out.dir, n) <= 0.0 { out.ok = false; }
    } else {
        out.dir = normalize(refract(-wo, m, eta));
        out.transmit = true;
        out.weight = p.base;
        if dot(out.dir, n) >= 0.0 { out.ok = false; }
    }
    if p.rough >= MIN_ROUGH {
        let a2 = p.alpha * p.alpha;
        let lo = ggx_lambda(dot(n, wo), a2);
        g = (1.0 + lo) / (1.0 + lo + ggx_lambda(abs(dot(n, out.dir)), a2));
    }
    out.weight *= g;
    return out;
}

// Blender 5.2 bump_shadowing_term (kernel/closure/bsdf.h, Conty Estevez et al. 2019,
// "A Microfacet-Based Shadowing Function to Solve the Bump Terminator Problem") for the
// diffuse closure: rejects wi on the wrong side of the smooth normal Ns, then GGX G1 with
// alpha^2 = clamp(tan^2(d) / 8, 0, 1), d = angle between Ns and the bumped normal n.
fn bump_shadowing(ns: vec3<f32>, n: vec3<f32>, wi: vec3<f32>) -> f32 {
    let cos_si = dot(ns, wi);
    let cos_sn = dot(ns, n);
    if cos_si * cos_sn * dot(n, wi) < 0.0 { return 0.0; }
    let cos_i = abs(cos_si);
    let cos_d = abs(cos_sn);
    if cos_d >= 1.0 || cos_i >= 1.0 { return 1.0; }
    if cos_i < 1e-6 { return 0.0; }
    let a2 = clamp(0.125 * (1.0 / (cos_d * cos_d) - 1.0), 0.0, 1.0);
    let t2 = max(1.0 / (cos_i * cos_i) - 1.0, 0.0);
    return 2.0 / (1.0 + sqrt(1.0 + a2 * t2));
}

// Cycles ensure_valid_specular_reflection: bends a bumped normal so the mirror
// direction of wo stays above the geometric surface.
fn ensure_valid_reflection(ng: vec3<f32>, wo: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let r = 2.0 * dot(n, wo) * n - wo;
    let iz = dot(wo, ng);
    let threshold = min(0.9 * iz, 0.01);
    if dot(ng, r) >= threshold { return n; }
    let x = normalize(n - dot(n, ng) * ng);
    let ix = dot(wo, x);
    let a = ix * ix + iz * iz;
    let b = 2.0 * (a + iz * threshold);
    let c = (threshold + iz) * (threshold + iz);
    let disc = sqrt(max(b * b - 4.0 * a * c, 0.0));
    let nz2 = select(0.25 * (b - disc) / a, 0.25 * (b + disc) / a, ix < 0.0);
    return sqrt(max(1.0 - nz2, 0.0)) * x + sqrt(max(nz2, 0.0)) * ng;
}
