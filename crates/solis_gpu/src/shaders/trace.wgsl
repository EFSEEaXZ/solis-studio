// Path integrator: Lambert / mirror / smooth glass, Principled and Chiang hair fibres.
// Next-event estimation on emissive triangles (area-proportional pick) and the HDRI
// (2D CDF), chosen with probability env_prob; MIS power heuristic.
// Emission is one-sided unless material flag bit 0 (glTF emitters are two-sided in Blender).

var<private> gb_set: bool;
var<private> gb_alb: vec3<f32>;
var<private> gb_nrm: vec3<f32>;

fn gbuffer_write(alb: vec3<f32>, n: vec3<f32>) {
    if gb_set { return; }
    gb_set = true;
    gb_alb = clamp(alb, vec3<f32>(0.0), vec3<f32>(1.0));
    gb_nrm = n;
}

struct Surf {
    p: vec3<f32>, g: vec3<f32>, ns: vec3<f32>, uv: vec2<f32>, t: vec4<f32>,
    mat: u32, front: bool,
}

fn mis_power(a: f32, b: f32) -> f32 {
    if a <= 0.0 { return 0.0; }
    let r = b / a;
    return 1.0 / (1.0 + r * r);
}

fn concentric_disk(u: vec2<f32>) -> vec2<f32> {
    let o = u * 2.0 - vec2<f32>(1.0);
    if o.x == 0.0 && o.y == 0.0 { return vec2<f32>(0.0); }
    var r: f32;
    var theta: f32;
    if abs(o.x) > abs(o.y) {
        r = o.x;
        theta = (PI * 0.25) * (o.y / o.x);
    } else {
        r = o.y;
        theta = (PI * 0.5) - (PI * 0.25) * (o.x / o.y);
    }
    return r * vec2<f32>(cos(theta), sin(theta));
}

fn clamp_radiance(c: vec3<f32>, limit: f32) -> vec3<f32> {
    if limit <= 0.0 { return c; }
    let peak = max(c.x, max(c.y, c.z));
    if peak > limit { return c * (limit / peak); }
    return c;
}

fn hash_u2(u: vec2<f32>, salt: u32) -> vec2<f32> {
    let hx = pcg(bitcast<u32>(u.x) ^ (salt * 0x9E3779B9u + 0x243F6A88u));
    let hy = pcg(bitcast<u32>(u.y) ^ (salt * 0x85EBCA6Bu + 0xB7E15162u));
    return vec2<f32>(f32(hx >> 8u), f32(hy >> 8u)) * (1.0 / 16777216.0);
}

// Direct NEE for the Physical Sky solar disk (uniform cone sampling with MIS).
fn direct_sun(p: vec3<f32>, ng: vec3<f32>, nd: vec3<f32>, n: vec3<f32>, wo: vec3<f32>, pb: Pbr, u: vec2<f32>) -> vec3<f32> {
    if (params.sky_flags & 1u) == 0u || params.env_w != 0u { return vec3<f32>(0.0); }
    if all(params.sun_radiance <= vec3<f32>(0.0)) { return vec3<f32>(0.0); }
    let sun = normalize(params.sun_dir);
    let cos_h = params.sun_cos_half;
    let cos_t = mix(cos_h, 1.0, u.x);
    let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    let phi = 2.0 * PI * u.y;
    let basis = onb(sun);
    let wi = normalize(basis * vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t));
    if dot(ng, wi) <= 0.0 { return vec3<f32>(0.0); }
    let ev = pbr_eval(pb, nd, n, wo, wi);
    if ev.w <= 0.0 { return vec3<f32>(0.0); }
    let sh = trace(offset_ray(p, ng), wi, FAR, true);
    if sh.tri != NO_HIT { return vec3<f32>(0.0); }
    let solid_angle = max(2.0 * PI * (1.0 - cos_h), 1e-7);
    let pdf_sun = 1.0 / solid_angle;
    return params.sun_radiance * ev.rgb * (mis_power(pdf_sun, ev.w) * solid_angle);
}

// Direct NEE for up to 8 analytic Point, Spot, and Directional lights with soft shadows.
fn direct_analytic_lights(p: vec3<f32>, ng: vec3<f32>, nd: vec3<f32>, n: vec3<f32>, wo: vec3<f32>, pb: Pbr, u: vec2<f32>) -> vec3<f32> {
    let n_lights = min(extra_lights.count, 8u);
    if n_lights == 0u { return vec3<f32>(0.0); }
    var acc = vec3<f32>(0.0);
    for (var i = 0u; i < n_lights; i++) {
        let lt = extra_lights.lights[i];
        let kind = u32(lt.pos_kind.w + 0.5);
        let ui = hash_u2(u, i + 1u);
        if kind == 2u {
            // Directional light with optional angular softness (`dir_radius.w = tan(half_angle)`).
            let base_wi = normalize(-lt.dir_radius.xyz);
            var wi = base_wi;
            if lt.dir_radius.w > 1e-5 {
                let disk = concentric_disk(ui) * lt.dir_radius.w;
                let basis = onb(base_wi);
                wi = normalize(base_wi + basis[0] * disk.x + basis[1] * disk.y);
            }
            if dot(ng, wi) <= 0.0 { continue; }
            let ev = pbr_eval(pb, nd, n, wo, wi);
            if ev.w <= 0.0 { continue; }
            let sh = trace(offset_ray(p, ng), wi, FAR, true);
            if sh.tri != NO_HIT { continue; }
            acc += lt.color_intensity.rgb * ev.rgb;
        } else {
            // Point (0) or Spot (1) light with optional sphere soft-shadow jitter.
            var lpos = lt.pos_kind.xyz;
            if lt.dir_radius.w > 1e-5 {
                let z = 1.0 - 2.0 * ui.x;
                let rr = sqrt(max(1.0 - z * z, 0.0));
                let phi = 2.0 * PI * ui.y;
                lpos += vec3<f32>(rr * cos(phi), rr * sin(phi), z) * lt.dir_radius.w;
            }
            let d = lpos - p;
            let dist2 = max(dot(d, d), 1e-5);
            let dist = sqrt(dist2);
            let wi = d / dist;
            if dot(ng, wi) <= 0.0 { continue; }
            var atten = 1.0 / dist2;
            if kind == 1u {
                let cos_theta = dot(-wi, normalize(lt.dir_radius.xyz));
                let cone_w = smoothstep(lt.cone.y, max(lt.cone.x, lt.cone.y + 1e-4), cos_theta);
                if cone_w <= 0.0 { continue; }
                atten *= cone_w;
            }
            let ev = pbr_eval(pb, nd, n, wo, wi);
            if ev.w <= 0.0 { continue; }
            let sh = trace(offset_ray(p, ng), wi, dist * (1.0 - 1e-3), true);
            if sh.tri != NO_HIT { continue; }
            acc += lt.color_intensity.rgb * (ev.rgb * atten);
        }
    }
    return acc;
}

fn offset_ray(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let s = max(1.0, max(abs(p.x), max(abs(p.y), abs(p.z))));
    return p + n * (2e-4 * s);
}

// Unflipped geometric normal `g`, interpolated normal, uv and tangent.
fn surface_at(rd: vec3<f32>, h: Hit) -> Surf {
    let tr = tris[h.tri];
    let at = attrs[h.tri];
    let w = 1.0 - h.u - h.v;
    let p = tr.v0 + tr.e1.xyz * h.u + tr.e2.xyz * h.v;
    let g = normalize(cross(tr.e1.xyz, tr.e2.xyz));
    let ns = normalize(at.n0.xyz * w + at.n1.xyz * h.u + at.n2.xyz * h.v);
    let uv = at.uv01.xy * w + at.uv01.zw * h.u + at.uv2.xy * h.v;
    let t = at.t0 * w + at.t1 * h.u + at.t2 * h.v;
    return Surf(p, g, ns, uv, t, tr.mat, dot(rd, g) < 0.0);
}

fn normal_mapped(sf: Surf, m: Material) -> bool {
    return m.kind == 3u && m.normal_tex != NONE && dot(sf.t.xyz, sf.t.xyz) > 1e-12;
}

// Tangent-space normal map, then flip to face the incoming ray (diffuse normal).
fn shading_normal(sf: Surf, m: Material, ng: vec3<f32>) -> vec3<f32> {
    var n = sf.ns;
    if normal_mapped(sf, m) {
        let c = tex_sample(m.normal_tex, sf.uv).xyz * 2.0 - vec3<f32>(1.0);
        let tn = vec3<f32>(c.xy * m.normal_scale, c.z);
        let t = normalize(sf.t.xyz - n * dot(n, sf.t.xyz));
        let b = cross(n, t) * select(-1.0, 1.0, sf.t.w >= 0.0);
        n = normalize(t * tn.x + b * tn.y + n * tn.z);
    }
    n = select(-n, n, sf.front);
    if dot(n, ng) <= 0.0 { n = ng; }
    return n;
}

// NEE: the HDRI with probability env_prob, else one emissive triangle by area CDF
// (binary search); MIS against the BSDF technique.
fn direct_light(p: vec3<f32>, ng: vec3<f32>, nd: vec3<f32>, n: vec3<f32>, wo: vec3<f32>, pb: Pbr, u: vec3<f32>) -> vec3<f32> {
    let pe = params.env_prob;
    if u.x < pe {
        let s = env_sample(u.yz);
        if s.w <= 0.0 || dot(ng, s.xyz) <= 0.0 { return vec3<f32>(0.0); }
        let ev = pbr_eval(pb, nd, n, wo, s.xyz);
        if ev.w <= 0.0 { return vec3<f32>(0.0); }
        let sh = trace(offset_ray(p, ng), s.xyz, FAR, true);
        if sh.tri != NO_HIT { return vec3<f32>(0.0); }
        let pdf_e = pe * s.w;
        return env_eval(s.xyz) * ev.rgb * (mis_power(pdf_e, ev.w) / pdf_e);
    }
    if params.light_count == 0u { return vec3<f32>(0.0); }
    let pick = clamp((u.x - pe) / (1.0 - pe), 0.0, 1.0) * params.light_total_area;
    var lo = 0u;
    var hi = params.light_count - 1u;
    loop {
        if lo >= hi { break; }
        let mid = (lo + hi) / 2u;
        if lights[mid].cdf < pick { lo = mid + 1u; } else { hi = mid; }
    }
    let lt = tris[lights[lo].tri];
    let lm = materials[lt.mat];
    let su = sqrt(u.y);
    let q = lt.v0 + lt.e1.xyz * (1.0 - su) + lt.e2.xyz * (u.z * su);
    let nl = normalize(cross(lt.e1.xyz, lt.e2.xyz));
    let d = q - p;
    let dist2 = dot(d, d);
    let dist = sqrt(dist2);
    let wi = d / dist;
    var cos_l = -dot(nl, wi);
    if (lm.flags & 1u) != 0u { cos_l = abs(cos_l); }
    if dot(ng, wi) <= 0.0 || cos_l <= 0.0 { return vec3<f32>(0.0); }
    let ev = pbr_eval(pb, nd, n, wo, wi);
    if ev.w <= 0.0 { return vec3<f32>(0.0); }
    let sh = trace(offset_ray(p, ng), wi, dist * (1.0 - 1e-3), true);
    if sh.tri != NO_HIT { return vec3<f32>(0.0); }
    let pdf_l = dist2 / (cos_l * params.light_total_area) * (1.0 - pe);
    return lm.emission * ev.rgb * (mis_power(pdf_l, ev.w) / pdf_l);
}

fn wire_alpha(h: Hit, ortho: bool) -> f32 {
    let tr = tris[h.tri];
    let e1 = tr.e1.xyz;
    let e2 = tr.e2.xyz;
    let area2 = length(cross(e1, e2));
    let w = 1.0 - h.u - h.v;
    let d0 = w * area2 / max(length(e2 - e1), 1e-8);
    let d1 = h.u * area2 / max(length(e2), 1e-8);
    let d2 = h.v * area2 / max(length(e1), 1e-8);
    let edge_m = min(d0, min(d1, d2));
    let px_m = select(2.0 * h.t * params.tan_half_fov, 2.0 * params.tan_half_fov, ortho)
        / max(f32(params.height), 1.0);
    let px_dist = edge_m / max(px_m, 1e-7);
    return 1.0 - smoothstep(0.45, 1.35, px_dist);
}

fn uv_checker(uv: vec2<f32>) -> vec3<f32> {
    let g = uv * 16.0;
    let cell = vec2<i32>(floor(g));
    let f = fract(g);
    let chk = ((cell.x + cell.y) & 1) == 0;
    let sub = fract(uv * 4.0);
    let border = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)) < 0.045;
    let tint = vec3<f32>(0.42 + 0.35 * sub.x, 0.42 + 0.35 * sub.y, 0.56);
    var c = select(tint * 0.32, tint, chk);
    if border { c *= 0.65; }
    return c;
}

fn shade_view_mode(mode: u32, rd: vec3<f32>, h: Hit) -> vec3<f32> {
    let sf = surface_at(rd, h);
    let m = materials[sf.mat];
    let wo = -rd;
    let ng = select(-sf.g, sf.g, sf.front);
    let nd = shading_normal(sf, m, ng);
    var col = vec3<f32>(0.5);
    switch mode {
        case 1u: { // Clay matcap: key + sky/ground fill + subtle grazing rim
            let key = normalize(params.cam_right * 0.35 + params.cam_up * 0.55 - params.cam_fwd * 0.75);
            let diff = max(dot(nd, key), 0.0) * 0.72 + (dot(nd, vec3<f32>(0.0, 1.0, 0.0)) * 0.5 + 0.5) * 0.24;
            let rim = pow(1.0 - clamp(dot(nd, wo), 0.0, 1.0), 3.0) * 0.14;
            let clay = select(vec3<f32>(0.46, 0.26, 0.24), vec3<f32>(0.58, 0.56, 0.53), sf.front);
            col = clay * (0.12 + diff) + vec3<f32>(rim);
        }
        case 2u: { // World shading normals
            col = clamp(nd * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
        }
        case 3u: { // UV Checker
            col = uv_checker(sf.uv);
        }
        case 4u: { // Base Color
            col = m.base;
            if m.base_tex != NONE { col *= tex_sample(m.base_tex, sf.uv).rgb; }
        }
        case 5u: { // Roughness
            var r = m.roughness;
            if m.mr_tex != NONE { r *= tex_sample(m.mr_tex, sf.uv).g; }
            col = vec3<f32>(clamp(r, 0.0, 1.0));
        }
        case 6u: { // Metallic
            var mt = m.metallic;
            if m.mr_tex != NONE { mt *= tex_sample(m.mr_tex, sf.uv).b; }
            col = vec3<f32>(clamp(mt, 0.0, 1.0));
        }
        case 7u: { // Ambient Occlusion
            let ao = select(1.0, tex_sample(m.ao_tex, sf.uv).r, m.ao_tex != NONE);
            col = vec3<f32>(clamp(ao, 0.0, 1.0));
        }
        default: { // 8u: Tangent-space Normal Map
            col = select(vec3<f32>(0.5, 0.5, 1.0), tex_sample(m.normal_tex, sf.uv).rgb, m.normal_tex != NONE);
        }
    }
    gbuffer_write(col, nd);
    return col;
}

fn radiance(px: vec2<u32>) -> vec3<f32> {
    let cam = sample4(0u);
    let sx = (f32(px.x) + cam.x) / f32(params.width) * 2.0 - 1.0;
    let sy = 1.0 - (f32(px.y) + cam.y) / f32(params.height) * 2.0;
    let view_mode = params.view_flags & 255u;
    let show_wire = (params.view_flags & 256u) != 0u;
    let ortho = (params.view_flags & 512u) != 0u;
    var ro = params.cam_pos;
    var rd = params.cam_fwd;
    if ortho {
        ro = params.cam_pos
            + params.cam_right * (sx * params.tan_half_fov * params.aspect)
            + params.cam_up * (sy * params.tan_half_fov);
    } else {
        rd = normalize(params.cam_fwd
            + params.cam_right * (sx * params.tan_half_fov * params.aspect)
            + params.cam_up * (sy * params.tan_half_fov));
        if params.dof_aperture > 1e-6 && params.dof_focus_dist > 1e-3 {
            let lens = concentric_disk(cam.zw) * params.dof_aperture;
            let focus_pt = ro + rd * (params.dof_focus_dist / max(dot(rd, params.cam_fwd), 1e-4));
            ro = ro + params.cam_right * lens.x + params.cam_up * lens.y;
            rd = normalize(focus_pt - ro);
        }
    }
    if view_mode != 0u {
        let h = trace(ro, rd, FAR, false);
        if h.tri == NO_HIT {
            let bg = mix(vec3<f32>(0.055), vec3<f32>(0.105), clamp(rd.y * 0.5 + 0.5, 0.0, 1.0));
            gbuffer_write(bg, -rd);
            return bg;
        }
        var col = shade_view_mode(view_mode, rd, h);
        if show_wire {
            let wa = wire_alpha(h, ortho);
            col = mix(col, vec3<f32>(0.05, 0.07, 0.10), wa * 0.72);
        }
        return col;
    }
    var thr = vec3<f32>(1.0);
    var l = vec3<f32>(0.0);
    var specular = true;
    var prev_pdf = 0.0;
    var first_wire = 0.0;
    for (var depth = 0u; depth <= params.max_depth; depth++) {
        let h = trace(ro, rd, FAR, false);
        if h.tri == NO_HIT {
            var contrib: vec3<f32>;
            if params.env_w == 0u && (params.sky_flags & 1u) != 0u {
                let dir = normalize(rd);
                var sky_c = physical_sky_atm(dir) * params.env_strength;
                if dot(dir, normalize(params.sun_dir)) >= params.sun_cos_half {
                    var sun_w = 1.0;
                    if !specular {
                        let pdf_sun = 1.0 / max(2.0 * PI * (1.0 - params.sun_cos_half), 1e-7);
                        sun_w = mis_power(prev_pdf, pdf_sun);
                    }
                    sky_c += params.sun_radiance * sun_w;
                }
                contrib = thr * sky_c;
            } else {
                var wgt = 1.0;
                if !specular && params.env_prob > 0.0 {
                    wgt = mis_power(prev_pdf, params.env_prob * env_pdf(rd));
                }
                contrib = thr * env_eval(rd) * wgt;
            }
            if depth > 0u { contrib = clamp_radiance(contrib, params.firefly_clamp); }
            l += contrib;
            gbuffer_write(vec3<f32>(1.0), -rd);
            break;
        }
        if depth == 0u && show_wire {
            first_wire = wire_alpha(h, ortho);
        }
        let sf = surface_at(rd, h);
        let m = materials[sf.mat];
        // Leaving a transmissive volume: the segment ran inside it.
        if !sf.front && m.kind != 4u && any(m.absorb > vec3<f32>(0.0)) { thr *= exp(-m.absorb * h.t); }
        let emits = sf.front || (m.flags & 1u) != 0u;
        if emits && any(m.emission > vec3<f32>(0.0)) {
            var wgt = 1.0;
            if !specular && params.light_count > 0u {
                let cos_l = max(abs(dot(rd, sf.g)), 1e-6);
                let pdf_l = h.t * h.t / (cos_l * params.light_total_area) * (1.0 - params.env_prob);
                wgt = mis_power(prev_pdf, pdf_l);
            }
            var em_c = thr * m.emission * wgt;
            if depth > 0u { em_c = clamp_radiance(em_c, params.firefly_clamp); }
            l += em_c;
        }
        if depth == params.max_depth { break; }
        let ub = sample4(1u + 2u * depth);
        let ul = sample4(2u + 2u * depth);
        let wo = -rd;
        let ng = select(-sf.g, sf.g, sf.front);
        let nd = shading_normal(sf, m, ng);
        var n = nd;
        if normal_mapped(sf, m) { n = ensure_valid_reflection(ng, wo, nd); }
        if m.kind == 4u {
            let hs = hair_step(sf, m, wo, ub, ul);
            l += thr * hs.l;
            if !hs.ok { break; }
            thr *= hs.thr;
            prev_pdf = hs.pdf;
            ro = hs.ro;
            rd = hs.rd;
            specular = false;
        } else if m.kind == 1u {
            rd = reflect(rd, n);
            ro = offset_ray(sf.p, ng);
            thr *= m.base;
            specular = true;
        } else if m.kind == 2u {
            let eta = select(m.ior, 1.0 / m.ior, sf.front);
            let cos_i = clamp(dot(wo, n), 0.0, 1.0);
            if ub.x < fresnel_dielectric(cos_i, eta) {
                rd = reflect(rd, n);
                ro = offset_ray(sf.p, ng);
            } else {
                rd = normalize(refract(rd, n, eta));
                ro = offset_ray(sf.p, -ng);
            }
            thr *= m.base;
            specular = true;
        } else {
            var pb: Pbr;
            if m.kind == 0u {
                if all(m.base <= vec3<f32>(0.0)) {
                    gbuffer_write(m.base, nd);
                    break;
                }
                pb = lambert_pbr(m.base);
            } else {
                pb = pbr_setup(m, sf.uv, dot(n, wo));
                pb.ng = select(-sf.ns, sf.ns, sf.front);
                pb.bumped = select(0.0, 1.0, normal_mapped(sf, m));
            }
            if pb.p_glass < 0.5 {
                let spec = pb.w_diel * pb.e_spec;
                gbuffer_write(pb.base * (pb.w_metal + pb.w_diel - spec) + vec3<f32>(spec + pb.w_glass), nd);
            }
            if pb.p_metal + pb.p_spec + pb.p_diff + pb.p_glass <= 0.0 { break; }
            // Unconditional NEE for non-glass lobes so MIS against pbr_eval's unconditional
            // PDF sums to 1 even on partially transmissive materials (0 < p_glass < 1).
            if pb.p_metal + pb.p_spec + pb.p_diff > 0.0 {
                var dl = direct_light(sf.p, ng, nd, n, wo, pb, ul.xyz)
                    + direct_sun(sf.p, ng, nd, n, wo, pb, hash_u2(ul.yz, 97u))
                    + direct_analytic_lights(sf.p, ng, nd, n, wo, pb, ul.yz);
                var dc = thr * dl;
                if depth > 0u { dc = clamp_radiance(dc, params.firefly_clamp); }
                l += dc;
            }
            if ub.x < pb.p_glass {
                let sc = glass_sample(pb, n, wo, sf.front, vec3<f32>(ub.y, ub.z, ul.w));
                if !sc.ok { break; }
                rd = sc.dir;
                ro = offset_ray(sf.p, select(ng, -ng, sc.transmit));
                thr *= sc.weight * (pb.w_glass / pb.p_glass);
                specular = true;
            } else {
                let ux = (ub.x - pb.p_glass) / max(1.0 - pb.p_glass, 1e-6);
                let wi = pbr_sample(pb, nd, n, wo, vec3<f32>(ux, ub.y, ub.z));
                if dot(wi, ng) <= 0.0 { break; }
                let ev = pbr_eval(pb, nd, n, wo, wi);
                if ev.w <= 0.0 { break; }
                thr *= ev.rgb / ev.w;
                prev_pdf = ev.w;
                ro = offset_ray(sf.p, ng);
                rd = wi;
                specular = false;
            }
        }
        if depth >= 3u {
            let q = clamp(max(thr.x, max(thr.y, thr.z)), 0.05, 0.95);
            if ub.w > q { break; }
            thr /= q;
        }
    }
    if first_wire > 0.0 {
        l = mix(l, vec3<f32>(0.05, 0.07, 0.10), first_wire * 0.72);
    }
    return l;
}

fn render_pixel(px: vec2<u32>) {
    let idx = px.y * params.width + px.x;
    var sum = vec3<f32>(0.0);
    var alb = vec3<f32>(0.0);
    var nrm = vec3<f32>(0.0);
    var lum = vec2<f32>(0.0);
    var valid = 0u;
    for (var s = 0u; s < params.spp; s++) {
        start_sample(idx, s);
        gb_set = false;
        gb_alb = vec3<f32>(1.0);
        gb_nrm = vec3<f32>(0.0);
        let c = radiance(px);
        // Rejects NaN/Inf: comparisons with NaN are false.
        if all(c >= vec3<f32>(0.0)) && all(c < vec3<f32>(1e20)) {
            sum += c;
            alb += gb_alb;
            nrm += gb_nrm;
            let y = luminance(c);
            lum += vec2<f32>(y, y * y);
            valid += 1u;
        }
    }
    if valid > 0u {
        let n = f32(valid);
        accum[idx] += vec4<f32>(sum, n);
        gbuf[3u * idx] += vec4<f32>(alb, n);
        gbuf[3u * idx + 1u] += vec4<f32>(nrm, 0.0);
        gbuf[3u * idx + 2u] += vec4<f32>(lum, 0.0, 0.0);
    }
}

var<workgroup> wg_rays: atomic<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lidx: u32) {
    if lidx == 0u { atomicStore(&wg_rays, 0u); }
    workgroupBarrier();
    ray_count = 0u;
    if gid.x < params.width && gid.y < params.height { render_pixel(gid.xy); }
    atomicAdd(&wg_rays, ray_count);
    workgroupBarrier();
    if lidx == 0u { atomicAdd(&counter[0], atomicLoad(&wg_rays)); }
}
