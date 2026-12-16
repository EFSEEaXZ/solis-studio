// Fullscreen triangle: accumulation buffer + half-res Gaussian bloom -> color grading -> exposure -> tonemap -> vignette -> (optional) sRGB OETF.
// Exact GPU mirror of `solis_gpu::display::tonemap_rgba8_post` and `solis_core::tonemap`.

struct DisplayParams {
    width: u32, height: u32, exposure: f32, mode: u32,
    encode_srgb: u32, bloom_strength: f32, bloom_threshold: f32, bloom_radius: f32,
    vignette: f32, contrast: f32, saturation: f32, temperature: f32,
    tint: f32, bloom_w: u32, bloom_h: u32, pad0: u32,
}

@group(0) @binding(0) var<uniform> disp: DisplayParams;
@group(0) @binding(1) var<storage, read> accum: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bloom_buf: array<vec4<f32>>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

fn rrt_odt(v: vec3<f32>) -> vec3<f32> {
    let a = v * (v + 0.0245786) - 0.000090537;
    let b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return a / b;
}

fn aces_fitted(c: vec3<f32>) -> vec3<f32> {
    let i = vec3<f32>(
        dot(vec3<f32>(0.59719, 0.35458, 0.04823), c),
        dot(vec3<f32>(0.07600, 0.90834, 0.01566), c),
        dot(vec3<f32>(0.02840, 0.13383, 0.83777), c));
    let r = rrt_odt(i);
    let o = vec3<f32>(
        dot(vec3<f32>(1.60475, -0.53108, -0.07367), r),
        dot(vec3<f32>(-0.10208, 1.10813, -0.00605), r),
        dot(vec3<f32>(-0.00327, -0.07276, 1.07602), r));
    return clamp(o, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn srgb_oetf(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(1e-8)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

// AgX base (Sobotka) with the 6th-order contrast fit; mirror of solis_core::tonemap::agx.
fn agx(c: vec3<f32>) -> vec3<f32> {
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    let i = vec3<f32>(
        dot(vec3<f32>(0.842479062, 0.0784336, 0.079223745), c),
        dot(vec3<f32>(0.042328242, 0.8784686, 0.07916613), c),
        dot(vec3<f32>(0.042375654, 0.0784336, 0.87914297), c));
    let x = (clamp(log2(max(i, vec3<f32>(1e-10))), vec3<f32>(min_ev), vec3<f32>(max_ev)) - min_ev) / (max_ev - min_ev);
    let x2 = x * x;
    let x4 = x2 * x2;
    let v = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
    let o = vec3<f32>(
        dot(vec3<f32>(1.196879, -0.09802088, -0.09902974), v),
        dot(vec3<f32>(-0.05289685, 1.1519031, -0.09896118), v),
        dot(vec3<f32>(-0.052971635, -0.09804345, 1.1510737), v));
    return clamp(pow(max(o, vec3<f32>(0.0)), vec3<f32>(2.2)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_bloom_bilinear(px: f32, py: f32) -> vec3<f32> {
    let bx = px * 0.5 - 0.5;
    let by = py * 0.5 - 0.5;
    let max_x = i32(disp.bloom_w) - 1;
    let max_y = i32(disp.bloom_h) - 1;
    let x0 = clamp(i32(floor(bx)), 0, max_x);
    let y0 = clamp(i32(floor(by)), 0, max_y);
    let x1 = min(x0 + 1, max_x);
    let y1 = min(y0 + 1, max_y);
    let tx = clamp(bx - floor(bx), 0.0, 1.0);
    let ty = clamp(by - floor(by), 0.0, 1.0);
    let bw = disp.bloom_w;
    let c00 = bloom_buf[u32(y0) * bw + u32(x0)].xyz;
    let c10 = bloom_buf[u32(y0) * bw + u32(x1)].xyz;
    let c01 = bloom_buf[u32(y1) * bw + u32(x0)].xyz;
    let c11 = bloom_buf[u32(y1) * bw + u32(x1)].xyz;
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let x = min(u32(pos.x), disp.width - 1u);
    let y = min(u32(pos.y), disp.height - 1u);
    let gain = exp2(disp.exposure);
    let a = accum[y * disp.width + x];
    var c = max(a.xyz / max(a.w, 1.0) * gain, vec3<f32>(0.0));
    if disp.bloom_strength > 1e-4 {
        c += sample_bloom_bilinear(f32(x) + 0.5, f32(y) + 0.5) * disp.bloom_strength;
    }
    if abs(disp.temperature) > 1e-4 || abs(disp.tint) > 1e-4 {
        let wb = max(vec3<f32>(
            1.0 + disp.temperature * 0.22 + disp.tint * 0.08,
            1.0 - disp.tint * 0.14,
            1.0 - disp.temperature * 0.22 + disp.tint * 0.08,
        ), vec3<f32>(0.2));
        c = max(c * wb, vec3<f32>(0.0));
    }
    if abs(disp.contrast - 1.0) > 1e-4 {
        c = pow(max(c / 0.18, vec3<f32>(0.0)), vec3<f32>(disp.contrast)) * 0.18;
    }
    if abs(disp.saturation - 1.0) > 1e-4 {
        let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
        c = max(mix(vec3<f32>(lum), c, disp.saturation), vec3<f32>(0.0));
    }
    var m = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    if disp.mode == 1u { m = aces_fitted(c); }
    if disp.mode == 2u { m = agx(c); }
    if disp.vignette > 1e-4 {
        let uv = vec2<f32>(
            (f32(x) + 0.5) / f32(disp.width) * 2.0 - 1.0,
            (f32(y) + 0.5) / f32(disp.height) * 2.0 - 1.0,
        );
        let r2 = dot(uv, uv) * 0.5;
        m *= clamp(1.0 - disp.vignette * r2, 0.0, 1.0);
    }
    if disp.encode_srgb == 1u { m = srgb_oetf(m); }
    return vec4<f32>(m, 1.0);
}
