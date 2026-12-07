// Edge-aware A-Trous wavelet denoiser (Dammertz et al. 2010) with SVGF-style
// luminance edge stopping (Schied et al. 2017), for the interactive viewport only.
// mode 0: demodulate accum by the albedo guide and estimate variance
// mode 1: one A-Trous iteration with hole spacing `step` (5x5 B3-spline taps)
// mode 2: remodulate into the display buffer (rgb, w = 1)

struct DnParams {
    width: u32, height: u32, step: u32, mode: u32,
    sigma_l: f32, sigma_n: f32, sigma_a: f32, pad: u32,
}

@group(0) @binding(0) var<uniform> dp: DnParams;
@group(0) @binding(1) var<storage, read> accum: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gbuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst: array<vec4<f32>>;

const ALB_MIN: f32 = 0.02;

fn lum(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }

fn albedo(i: u32) -> vec3<f32> {
    let g = gbuf[3u * i];
    return max(g.xyz / max(g.w, 1.0), vec3<f32>(ALB_MIN));
}

fn normal(i: u32) -> vec3<f32> {
    let n = gbuf[3u * i + 1u].xyz;
    let l = length(n);
    return select(vec3<f32>(0.0), n / l, l > 1e-6);
}

fn demod(i: u32) -> vec3<f32> {
    let a = accum[i];
    return a.xyz / max(a.w, 1.0) / albedo(i);
}

fn prepare(px: vec2<i32>, i: u32) {
    let c = demod(i);
    let g = gbuf[3u * i + 2u];
    let n = max(gbuf[3u * i].w, 1.0);
    let al = lum(albedo(i));
    var v = max(g.y / n - (g.x / n) * (g.x / n), 0.0) / n / (al * al);
    if n < 4.0 {
        // Too few samples for a temporal estimate: spatial variance over 5x5.
        var m1 = 0.0;
        var m2 = 0.0;
        var cnt = 0.0;
        for (var dy = -2; dy <= 2; dy++) {
            for (var dx = -2; dx <= 2; dx++) {
                let q = clamp(px + vec2<i32>(dx, dy), vec2<i32>(0), vec2<i32>(i32(dp.width) - 1, i32(dp.height) - 1));
                let l = lum(demod(u32(q.y) * dp.width + u32(q.x)));
                m1 += l;
                m2 += l * l;
                cnt += 1.0;
            }
        }
        v = max(m2 / cnt - (m1 / cnt) * (m1 / cnt), 0.0);
    }
    dst[i] = vec4<f32>(c, v);
}

fn atrous(px: vec2<i32>, i: u32) {
    var k = array<f32, 3>(0.375, 0.25, 0.0625);
    let cp = src[i];
    let lp = lum(cp.xyz);
    let np = normal(i);
    let ap = albedo(i);
    // SVGF: 3x3 Gaussian prefilter of the variance before the edge-stopping test.
    var var_p = 0.0;
    for (var vy = -1; vy <= 1; vy++) {
        for (var vx = -1; vx <= 1; vx++) {
            let q = clamp(px + vec2<i32>(vx, vy), vec2<i32>(0), vec2<i32>(i32(dp.width) - 1, i32(dp.height) - 1));
            let g = select(0.5, 1.0, vx == 0) * select(0.5, 1.0, vy == 0) * 0.25;
            var_p += g * src[u32(q.y) * dp.width + u32(q.x)].w;
        }
    }
    let denom = dp.sigma_l * sqrt(max(var_p, 0.0)) + 1e-4;
    var sum = vec3<f32>(0.0);
    var var_sum = 0.0;
    var wsum = 0.0;
    let s = i32(dp.step);
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let q = px + vec2<i32>(dx, dy) * s;
            if q.x < 0 || q.y < 0 || q.x >= i32(dp.width) || q.y >= i32(dp.height) { continue; }
            let j = u32(q.y) * dp.width + u32(q.x);
            let cq = src[j];
            let nq = normal(j);
            var wn = 1.0;
            if dot(np, np) > 0.0 && dot(nq, nq) > 0.0 {
                wn = pow(max(dot(np, nq), 0.0), dp.sigma_n);
            } else if dot(np, np) != dot(nq, nq) {
                wn = 0.0;
            }
            let da = ap - albedo(j);
            let wa = exp(-dot(da, da) / (dp.sigma_a * dp.sigma_a));
            let wl = exp(-abs(lp - lum(cq.xyz)) / denom);
            let w = k[abs(dx)] * k[abs(dy)] * wn * wa * wl;
            sum += w * cq.xyz;
            var_sum += w * w * cq.w;
            wsum += w;
        }
    }
    // The centre tap always has weight k0^2 > 0.
    dst[i] = vec4<f32>(sum / wsum, var_sum / (wsum * wsum));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= dp.width || gid.y >= dp.height { return; }
    let i = gid.y * dp.width + gid.x;
    let px = vec2<i32>(gid.xy);
    if dp.mode == 0u {
        prepare(px, i);
    } else if dp.mode == 1u {
        atrous(px, i);
    } else {
        dst[i] = vec4<f32>(src[i].xyz * albedo(i), 1.0);
    }
}
