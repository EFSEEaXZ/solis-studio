// 8-neighbor UV island edge dilation pass (ping-ponged margin_px + 2 times).
// Valid texels have alpha >= 0.5; invalid background texels inherit the weighted
// average of adjacent valid texels so mipmaps and bilinear filtering never bleed.

struct DilateParams {
    width: u32,
    height: u32,
    is_normal: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> params: DilateParams;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let cur = unpack4x8unorm(src[idx]);
    if cur.a > 0.5 {
        dst[idx] = src[idx];
        return;
    }

    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    let w = i32(params.width);
    let h = i32(params.height);
    let cx = i32(gid.x);
    let cy = i32(gid.y);

    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = cx + dx;
            let ny = cy + dy;
            if nx < 0 || ny < 0 || nx >= w || ny >= h {
                continue;
            }
            let n_col = unpack4x8unorm(src[u32(ny * w + nx)]);
            if n_col.a > 0.5 {
                let wt = select(0.70710678, 1.0, dx == 0 || dy == 0);
                if params.is_normal != 0u {
                    acc += (n_col.rgb * 2.0 - vec3<f32>(1.0)) * wt;
                } else {
                    acc += n_col.rgb * wt;
                }
                wsum += wt;
            }
        }
    }

    if wsum > 0.0 {
        var rgb = acc / wsum;
        if params.is_normal != 0u {
            let len = length(rgb);
            let n = select(vec3<f32>(0.0, 0.0, 1.0), rgb / len, len > 1e-5);
            rgb = clamp(n * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
        } else {
            rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        }
        dst[idx] = pack4x8unorm(vec4<f32>(rgb, 1.0));
    } else {
        dst[idx] = src[idx];
    }
}
