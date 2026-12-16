// Half-resolution 2-pass separable Gaussian HDR Bloom compute shader.
// Pass 1 (`bloom_horiz`): 2x2 box-downsampled bright-pass + 1D horizontal Gaussian blur.
// Pass 2 (`bloom_vert`):  1D vertical Gaussian blur -> silky zero-ghosting glow halo.

struct BloomParams {
    width: u32, height: u32, bw: u32, bh: u32,
    exposure: f32, threshold: f32, radius: f32, pad: u32,
}

@group(0) @binding(0) var<uniform> bp: BloomParams;
@group(0) @binding(1) var<storage, read> src_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<vec4<f32>>;

fn bright_pass(c: vec3<f32>, thr: f32) -> vec3<f32> {
    let l = max(c.x, max(c.y, c.z));
    let knee = max(thr * 0.5, 0.05);
    let soft = clamp(l - thr + knee, 0.0, 2.0 * knee);
    let contrib = max(l - thr, (soft * soft) / (4.0 * knee + 1e-5));
    return c * (contrib / max(l, 1e-5));
}

fn fetch_half_bright(hx: i32, hy: i32, gain: f32, thr: f32) -> vec3<f32> {
    let bx = clamp(hx, 0, i32(bp.bw) - 1);
    let by = clamp(hy, 0, i32(bp.bh) - 1);
    let fx0 = min(u32(bx * 2), bp.width - 1u);
    let fx1 = min(fx0 + 1u, bp.width - 1u);
    let fy0 = min(u32(by * 2), bp.height - 1u);
    let fy1 = min(fy0 + 1u, bp.height - 1u);
    let a00 = src_buf[fy0 * bp.width + fx0];
    let a10 = src_buf[fy0 * bp.width + fx1];
    let a01 = src_buf[fy1 * bp.width + fx0];
    let a11 = src_buf[fy1 * bp.width + fx1];
    let c00 = max(a00.xyz / max(a00.w, 1.0) * gain, vec3<f32>(0.0));
    let c10 = max(a10.xyz / max(a10.w, 1.0) * gain, vec3<f32>(0.0));
    let c01 = max(a01.xyz / max(a01.w, 1.0) * gain, vec3<f32>(0.0));
    let c11 = max(a11.xyz / max(a11.w, 1.0) * gain, vec3<f32>(0.0));
    return (bright_pass(c00, thr) + bright_pass(c10, thr) + bright_pass(c01, thr) + bright_pass(c11, thr)) * 0.25;
}

@compute @workgroup_size(8, 8, 1)
fn bloom_horiz(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= bp.bw || gid.y >= bp.bh { return; }
    let gain = exp2(bp.exposure);
    let thr = max(bp.threshold, 0.05);
    let sigma = max(bp.radius * 5.2, 1.0);
    let inv2s2 = 0.5 / (sigma * sigma);
    let step_px = max(1, i32(round(max(bp.radius, 0.5))));
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    let x = i32(gid.x);
    let y = i32(gid.y);
    for (var k = -16; k <= 16; k++) {
        let d = f32(k * step_px);
        let w = exp(-d * d * inv2s2);
        sum += fetch_half_bright(x + k * step_px, y, gain, thr) * w;
        wsum += w;
    }
    dst_buf[gid.y * bp.bw + gid.x] = vec4<f32>(sum / max(wsum, 1e-6), 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn bloom_vert(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= bp.bw || gid.y >= bp.bh { return; }
    let sigma = max(bp.radius * 5.2, 1.0);
    let inv2s2 = 0.5 / (sigma * sigma);
    let step_px = max(1, i32(round(max(bp.radius, 0.5))));
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    let x = i32(gid.x);
    let y = i32(gid.y);
    let max_y = i32(bp.bh) - 1;
    for (var k = -16; k <= 16; k++) {
        let d = f32(k * step_px);
        let w = exp(-d * d * inv2s2);
        let sy = u32(clamp(y + k * step_px, 0, max_y));
        sum += src_buf[sy * bp.bw + gid.x].xyz * w;
        wsum += w;
    }
    dst_buf[gid.y * bp.bw + gid.x] = vec4<f32>(sum / max(wsum, 1e-6), 1.0);
}
