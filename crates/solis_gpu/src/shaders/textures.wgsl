// Texture atlas in one storage buffer: RGBA8 texels packed as u32, per-texture
// (offset, width, height, srgb). Bilinear, repeat wrap, filtered in stored space,
// then sRGB -> linear (what Cycles does for byte images).

fn texel(t: TexInfo, x: i32, y: i32) -> vec4<f32> {
    let w = i32(t.width);
    let h = i32(t.height);
    let xi = ((x % w) + w) % w;
    let yi = ((y % h) + h) % h;
    return unpack4x8unorm(texels[t.offset + u32(yi * w + xi)]);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, c / 12.92, c <= vec3<f32>(0.04045));
}

fn tex_sample(id: u32, uv: vec2<f32>) -> vec4<f32> {
    let t = tex_infos[id];
    let fx = fract(uv.x) * f32(t.width) - 0.5;
    let fy = fract(uv.y) * f32(t.height) - 0.5;
    let x0 = floor(fx);
    let y0 = floor(fy);
    let ax = fx - x0;
    let ay = fy - y0;
    let ix = i32(x0);
    let iy = i32(y0);
    let top = mix(texel(t, ix, iy), texel(t, ix + 1, iy), ax);
    let bottom = mix(texel(t, ix, iy + 1), texel(t, ix + 1, iy + 1), ax);
    let c = mix(top, bottom, ay);
    if t.srgb != 0u { return vec4<f32>(srgb_to_linear(c.rgb), c.a); }
    return c;
}
