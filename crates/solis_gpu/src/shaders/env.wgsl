// Equirectangular HDRI: lookup, 2D-CDF importance sampling and pdf.
// Mirror of solis_core::envmap (Cycles mapping, Blender Mapping-node Z rotation).
// env_data layout (f32): pixels RGBA [w*h*4] | marginal CDF [h+1] | conditional CDFs [h*(w+1)].

fn env_to_blender(d: vec3<f32>) -> vec3<f32> {
    let b = vec3<f32>(d.x, -d.z, d.y);
    let c = params.env_rot_cos;
    let s = params.env_rot_sin;
    return vec3<f32>(c * b.x - s * b.y, s * b.x + c * b.y, b.z);
}

// (fx, fy from top, sin theta) in pixel units.
fn env_image_coords(d: vec3<f32>) -> vec3<f32> {
    let b = env_to_blender(normalize(d));
    let u = 0.5 - atan2(b.y, b.x) / (2.0 * PI);
    let theta = acos(clamp(b.z, -1.0, 1.0));
    let fx = fract(u) * f32(params.env_w);
    let fy = theta / PI * f32(params.env_h);
    return vec3<f32>(fx, fy, sin(theta));
}

fn env_texel(x: i32, y: i32) -> vec3<f32> {
    let w = i32(params.env_w);
    let h = i32(params.env_h);
    let xi = ((x % w) + w) % w;
    let yi = clamp(y, 0, h - 1);
    let o = u32(yi * w + xi) * 4u;
    return vec3<f32>(env_data[o], env_data[o + 1u], env_data[o + 2u]);
}

// Procedural Rayleigh + Mie physical sky dome (without the sharp solar disk).
fn physical_sky_atm(d: vec3<f32>) -> vec3<f32> {
    let dir = normalize(d);
    let sun = normalize(params.sun_dir);
    let sun_h = clamp(sun.y, -0.15, 1.0);
    let day = smoothstep(-0.08, 0.25, sun_h);
    let sunset = smoothstep(0.45, -0.02, sun_h) * smoothstep(-0.14, 0.02, sun_h);
    let turb = clamp((params.sky_turbidity - 1.5) / 6.5, 0.0, 1.0);

    let zenith_day = vec3<f32>(0.09, 0.26, 0.68);
    let zenith_dusk = vec3<f32>(0.05, 0.08, 0.22);
    let zenith = mix(zenith_dusk, zenith_day, day);

    let horiz_day = mix(vec3<f32>(0.55, 0.72, 0.92), vec3<f32>(0.76, 0.74, 0.70), turb);
    let horiz_sunset = vec3<f32>(1.15, 0.42, 0.14);
    let horizon = mix(horiz_day * (0.12 + 0.88 * day), horiz_sunset, sunset * 0.85);

    if dir.y < 0.0 {
        let g = clamp(-dir.y * 3.0, 0.0, 1.0);
        let ground = vec3<f32>(0.14, 0.13, 0.12) * (0.12 + 0.75 * day + 0.35 * sunset);
        return mix(horizon * 0.65, ground, g);
    }

    let elev = pow(clamp(dir.y, 0.0, 1.0), 0.48 - 0.14 * turb);
    var sky = mix(horizon, zenith, elev);

    // Mie forward-scattering solar aureole (Henyey-Greenstein g ~ 0.82).
    let cos_t = clamp(dot(dir, sun), -1.0, 1.0);
    let g = 0.82 - 0.14 * turb;
    let denom = max(1.0 + g * g - 2.0 * g * cos_t, 1e-4);
    let mie = (1.0 - g * g) / (4.0 * PI * pow(denom, 1.5));
    let sun_tint = mix(vec3<f32>(1.0, 0.95, 0.88), vec3<f32>(1.25, 0.48, 0.16), sunset);
    let horizon_boost = 0.35 + 0.65 * pow(1.0 - clamp(dir.y, 0.0, 1.0), 2.5);
    sky += sun_tint * mie * (0.18 + 0.45 * turb) * horizon_boost * (0.15 + 0.85 * day + 0.6 * sunset);
    return max(sky, vec3<f32>(0.0));
}

// Radiance from the environment (HDRI, physical sky, or constant colour).
fn env_eval(d: vec3<f32>) -> vec3<f32> {
    if params.env_w == 0u {
        if (params.sky_flags & 1u) != 0u {
            let dir = normalize(d);
            var c = physical_sky_atm(dir) * params.env_strength;
            if dot(dir, normalize(params.sun_dir)) >= params.sun_cos_half {
                c += params.sun_radiance;
            }
            return c;
        }
        return params.env;
    }
    let c = env_image_coords(d);
    let x = c.x - 0.5;
    let y = c.y - 0.5;
    let x0 = floor(x);
    let y0 = floor(y);
    let tx = x - x0;
    let ty = y - y0;
    let xi = i32(x0);
    let yi = i32(y0);
    let top = mix(env_texel(xi, yi), env_texel(xi + 1, yi), tx);
    let bottom = mix(env_texel(xi, yi + 1), env_texel(xi + 1, yi + 1), tx);
    return mix(top, bottom, ty) * params.env_strength;
}

// Largest i in [first, first + n - 1] with cdf[i] <= u (cdf has n + 1 entries).
fn env_find(first: u32, n: u32, u: f32) -> u32 {
    var lo = 0u;
    var hi = n - 1u;
    loop {
        if lo >= hi { break; }
        let mid = (lo + hi + 1u) / 2u;
        if env_data[first + mid] <= u { lo = mid; } else { hi = mid - 1u; }
    }
    return lo;
}

fn env_pixel_prob(row: u32, col: u32) -> f32 {
    let m = params.env_marg_off;
    let pm = env_data[m + row + 1u] - env_data[m + row];
    let c = params.env_cond_off + row * (params.env_w + 1u);
    return pm * (env_data[c + col + 1u] - env_data[c + col]);
}

fn env_pdf(d: vec3<f32>) -> f32 {
    let c = env_image_coords(d);
    let col = min(u32(c.x), params.env_w - 1u);
    let row = min(u32(c.y), params.env_h - 1u);
    let n = f32(params.env_w) * f32(params.env_h);
    return env_pixel_prob(row, col) * n / (2.0 * PI * PI * max(c.z, 1e-6));
}

// Returns (direction, solid-angle pdf).
fn env_sample(u: vec2<f32>) -> vec4<f32> {
    let w = params.env_w;
    let h = params.env_h;
    let m = params.env_marg_off;
    let row = env_find(m, h, u.x);
    let m0 = env_data[m + row];
    let m1 = env_data[m + row + 1u];
    let ty = clamp((u.x - m0) / max(m1 - m0, 1e-12), 0.0, 0.999999);
    let c = params.env_cond_off + row * (w + 1u);
    let col = env_find(c, w, u.y);
    let c0 = env_data[c + col];
    let c1 = env_data[c + col + 1u];
    let tx = clamp((u.y - c0) / max(c1 - c0, 1e-12), 0.0, 0.999999);
    let fx = f32(col) + tx;
    let fy = f32(row) + ty;
    let phi = (0.5 - fx / f32(w)) * 2.0 * PI;
    let theta = fy / f32(h) * PI;
    let st = sin(theta);
    let b = vec3<f32>(st * cos(phi), st * sin(phi), cos(theta));
    let cr = params.env_rot_cos;
    let sr = params.env_rot_sin;
    let r = vec3<f32>(cr * b.x + sr * b.y, -sr * b.x + cr * b.y, b.z);
    let d = vec3<f32>(r.x, r.z, -r.y);
    let pdf = (m1 - m0) * (c1 - c0) * f32(w) * f32(h) / (2.0 * PI * PI * max(st, 1e-6));
    return vec4<f32>(d, pdf);
}
