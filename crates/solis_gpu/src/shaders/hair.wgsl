// Chiang et al. 2016 hair BSDF: line-by-line port of solis_core::hair_bsdf, which mirrors
// Cycles bsdf_principled_hair_chiang.h (blender-v5.2-release). Hair strands are tessellated
// tubes: attrs tangent xyz = curve tangent, uv.x = ring circumradius, smooth ring normals.
// Material lanes (pack.rs hair_material): absorb = sigma_a, roughness = longitudinal,
// metallic = azimuthal roughness, transmission = Coat, normal_scale = cuticle tilt (rad).

const HAIR_SQRT_PI_8: f32 = 0.62665707;
const HAIR_LN_2PI: f32 = 1.8378771;
const LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

struct HairBsdf {
    sigma: vec3<f32>, v: f32, s: f32, m0: f32, alpha: f32, eta: f32, h: f32,
    x: vec3<f32>, y: vec3<f32>, z: vec3<f32>,
}

struct HairGeo {
    sin_o: f32, cos_o: f32, phi_o: f32, gamma_o: f32, gamma_t: f32,
    a0: vec3<f32>, a1: vec3<f32>, a2: vec3<f32>, a3: vec3<f32>, ae: vec4<f32>,
    ang_s: vec3<f32>, ang_c: vec3<f32>,
}

struct HairSample { dir: vec3<f32>, f: vec3<f32>, pdf: f32 }

fn h_cos(s: f32) -> f32 { return sqrt(max(1.0 - s * s, 0.0)); }

fn h_fresnel(cosi: f32, eta: f32) -> f32 {
    let c = abs(cosi);
    var g = eta * eta - 1.0 + c * c;
    if g <= 0.0 { return 1.0; }
    g = sqrt(g);
    let a = (g - c) / (g + c);
    let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}

fn h_delta_phi(p: f32, go: f32, gt: f32) -> f32 { return 2.0 * p * gt - 2.0 * go + p * PI; }

fn h_wrap(a: f32) -> f32 { return (a + PI) - 2.0 * PI * floor((a + PI) / (2.0 * PI)) - PI; }

fn h_logistic(x: f32, s: f32) -> f32 {
    let v = exp(-abs(x) / s);
    return v / (s * (1.0 + v) * (1.0 + v));
}

fn h_logistic_cdf(x: f32, s: f32) -> f32 {
    let arg = -x / s;
    if arg > 88.0 { return 0.0; }
    return 1.0 / (1.0 + exp(arg));
}

fn h_bessel_i0(xx: f32) -> f32 {
    let x = xx * xx;
    var val = 1.0 + 0.25 * x;
    var pow_x_2i = x * x;
    var i_fac_2 = 1.0;
    var pow_4_i = 16.0;
    for (var i = 2; i < 10; i++) {
        i_fac_2 *= f32(i * i);
        let nv = val + pow_x_2i / (pow_4_i * i_fac_2);
        if val == nv { return val; }
        val = nv;
        pow_x_2i *= x;
        pow_4_i *= 4.0;
    }
    return val;
}

fn h_log_bessel_i0(x: f32) -> f32 {
    if x > 12.0 { return x + 0.5 * (1.0 / (8.0 * x) - HAIR_LN_2PI - log(x)); }
    return log(h_bessel_i0(x));
}

fn h_trimmed(x: f32, s: f32) -> f32 {
    let scale = 1.0 - 2.0 * h_logistic_cdf(-PI, s);
    if scale == 0.0 { return 0.0; }
    return h_logistic(x, s) / scale;
}

fn h_sample_trimmed(u: f32, s: f32) -> f32 {
    let c = h_logistic_cdf(-PI, s);
    let x = -s * log(1.0 / (u * (1.0 - 2.0 * c) + c) - 1.0);
    return clamp(x, -PI, PI);
}

fn h_azimuthal(phi: f32, p: f32, s: f32, go: f32, gt: f32) -> f32 {
    return h_trimmed(h_wrap(phi - h_delta_phi(p, go, gt)), s);
}

fn h_long(sin_i: f32, cos_i: f32, sin_o: f32, cos_o: f32, v: f32) -> f32 {
    let inv_v = 1.0 / v;
    let cos_arg = cos_i * cos_o * inv_v;
    let sin_arg = sin_i * sin_o * inv_v;
    if v <= 0.1 {
        let i0 = h_log_bessel_i0(cos_arg);
        return exp(i0 - sin_arg - inv_v + 0.6931472 + log(0.5 * inv_v));
    }
    return exp(-sin_arg) * h_bessel_i0(cos_arg) / (sinh(inv_v) * 2.0 * v);
}

fn h_map_v(x: f32) -> f32 {
    let t = 0.726 * x + 0.812 * x * x + 3.7 * pow(x, 20.0);
    return t * t;
}

// Frame from the curve tangent and the view direction; h from the tube normal (Cycles
// thick curves: h = dot(cross(Ng, X), Z)).
fn hair_setup(m: Material, tangent: vec3<f32>, ns: vec3<f32>, wo: vec3<f32>) -> HairBsdf {
    var b: HairBsdf;
    let v = clamp(m.roughness, 0.001, 1.0);
    let s = clamp(m.metallic, 0.001, 1.0);
    b.sigma = m.absorb;
    b.v = h_map_v(v);
    b.s = (0.265 * s + 1.194 * s * s + 5.372 * pow(s, 22.0)) * HAIR_SQRT_PI_8;
    b.m0 = h_map_v(clamp((1.0 - clamp(m.transmission, 0.0, 1.0)) * v, 0.001, 1.0));
    b.alpha = -m.normal_scale;
    b.eta = m.ior;
    b.x = normalize(tangent);
    var y = cross(b.x, wo);
    if dot(y, y) < 1e-12 { y = onb(b.x)[0]; }
    b.y = normalize(y);
    b.z = normalize(cross(b.x, b.y));
    b.h = clamp(dot(cross(ns, b.x), b.z), -1.0, 1.0);
    return b;
}

fn hair_local(b: HairBsdf, d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(d, b.x), dot(d, b.y), dot(d, b.z));
}

fn hair_geo(b: HairBsdf, o: vec3<f32>) -> HairGeo {
    var g: HairGeo;
    g.sin_o = o.x;
    g.cos_o = h_cos(o.x);
    g.phi_o = atan2(o.z, o.y);
    let sin_t = g.sin_o / b.eta;
    let cos_t = h_cos(sin_t);
    let cos_go = h_cos(b.h);
    g.gamma_o = asin(clamp(b.h, -1.0, 1.0));
    let sin_gt = b.h * g.cos_o / sqrt(b.eta * b.eta - g.sin_o * g.sin_o);
    let cos_gt = h_cos(sin_gt);
    g.gamma_t = asin(clamp(sin_gt, -1.0, 1.0));
    let t = exp(-b.sigma * (2.0 * cos_gt / cos_t));
    let f = h_fresnel(g.cos_o * cos_go, b.eta);
    g.a0 = vec3<f32>(f);
    var col = (1.0 - f) * (1.0 - f) * t;
    g.a1 = col;
    col *= t * f;
    g.a2 = col;
    let tf = t * f;
    let den = vec3<f32>(1.0) - tf;
    g.a3 = col * select(vec3<f32>(0.0), tf / den, den != vec3<f32>(0.0));
    var ae = vec4<f32>(f, dot(g.a1, LUMA), dot(g.a2, LUMA), dot(g.a3, LUMA));
    let tot = ae.x + ae.y + ae.z + ae.w;
    ae *= select(0.0, 1.0 / tot, tot != 0.0);
    g.ae = ae;
    let s1 = sin(b.alpha);
    let c1 = h_cos(s1);
    let s2 = 2.0 * s1 * c1;
    let c2 = c1 * c1 - s1 * s1;
    let s4 = 2.0 * s2 * c2;
    let c4 = c2 * c2 - s2 * s2;
    g.ang_s = vec3<f32>(g.sin_o * c2 - g.cos_o * s2, g.sin_o * c1 + g.cos_o * s1, g.sin_o * c4 + g.cos_o * s4);
    g.ang_c = abs(vec3<f32>(g.cos_o * c2 + g.sin_o * s2, g.cos_o * c1 - g.sin_o * s1, g.cos_o * c4 - g.sin_o * s4));
    return g;
}

// (BSDF * cos, pdf) summed over R, TT, TRT and the residual TRRT+.
fn hair_lobes(b: HairBsdf, g: HairGeo, sin_i: f32, cos_i: f32, phi: f32) -> vec4<f32> {
    let m0 = h_long(sin_i, cos_i, g.ang_s.x, g.ang_c.x, b.m0);
    let m1 = h_long(sin_i, cos_i, g.ang_s.y, g.ang_c.y, 0.25 * b.v);
    let m2 = h_long(sin_i, cos_i, g.ang_s.z, g.ang_c.z, 4.0 * b.v);
    let m3 = h_long(sin_i, cos_i, g.sin_o, g.cos_o, 4.0 * b.v);
    let n0 = h_azimuthal(phi, 0.0, b.s, g.gamma_o, g.gamma_t);
    let n1 = h_azimuthal(phi, 1.0, b.s, g.gamma_o, g.gamma_t);
    let n2 = h_azimuthal(phi, 2.0, b.s, g.gamma_o, g.gamma_t);
    let n3 = 0.5 / PI;
    let f = g.a0 * (m0 * n0) + g.a1 * (m1 * n1) + g.a2 * (m2 * n2) + g.a3 * (m3 * n3);
    let pdf = dot(g.ae, vec4<f32>(m0 * n0, m1 * n1, m2 * n2, m3 * n3));
    return vec4<f32>(f, pdf);
}

fn hair_eval(b: HairBsdf, wo: vec3<f32>, wi: vec3<f32>) -> vec4<f32> {
    let g = hair_geo(b, hair_local(b, wo));
    let i = hair_local(b, wi);
    return hair_lobes(b, g, i.x, h_cos(i.x), atan2(i.z, i.y) - g.phi_o);
}

fn hair_sample(b: HairBsdf, wo: vec3<f32>, u: vec3<f32>) -> HairSample {
    let g = hair_geo(b, hair_local(b, wo));
    var rz = u.z;
    var p = 0u;
    loop {
        if p >= 3u || rz < g.ae[p] { break; }
        rz -= g.ae[p];
        p += 1u;
    }
    rz = max(rz / g.ae[p], 1e-5);
    var v = b.m0;
    var st = g.sin_o;
    var ct = g.cos_o;
    if p == 1u { v = 0.25 * b.v; }
    if p >= 2u { v = 4.0 * b.v; }
    if p < 3u {
        st = g.ang_s[p];
        ct = g.ang_c[p];
    }
    let fac = 1.0 + v * log(rz + (1.0 - rz) * exp(-2.0 / v));
    let sin_i = -fac * st + h_cos(fac) * cos(2.0 * PI * u.y) * ct;
    let cos_i = h_cos(sin_i);
    var phi = 2.0 * PI * u.x;
    if p < 3u { phi = h_delta_phi(f32(p), g.gamma_o, g.gamma_t) + h_sample_trimmed(u.x, b.s); }
    let fe = hair_lobes(b, g, sin_i, cos_i, phi);
    let phi_i = g.phi_o + phi;
    let dir = b.x * sin_i + b.y * (cos_i * cos(phi_i)) + b.z * (cos_i * sin(phi_i));
    return HairSample(dir, fe.rgb, fe.w);
}
