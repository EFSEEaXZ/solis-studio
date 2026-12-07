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

fn radiance(px: vec2<u32>) -> vec3<f32> {
    let cam = sample4(0u);
    let sx = (f32(px.x) + cam.x) / f32(params.width) * 2.0 - 1.0;
    let sy = 1.0 - (f32(px.y) + cam.y) / f32(params.height) * 2.0;
    var rd = normalize(params.cam_fwd
        + params.cam_right * (sx * params.tan_half_fov * params.aspect)
        + params.cam_up * (sy * params.tan_half_fov));
    var ro = params.cam_pos;
    var thr = vec3<f32>(1.0);
    var l = vec3<f32>(0.0);
    var specular = true;
    var prev_pdf = 0.0;
    for (var depth = 0u; depth <= params.max_depth; depth++) {
        let h = trace(ro, rd, FAR, false);
        if h.tri == NO_HIT {
            var wgt = 1.0;
            if !specular && params.env_prob > 0.0 {
                wgt = mis_power(prev_pdf, params.env_prob * env_pdf(rd));
            }
            l += thr * env_eval(rd) * wgt;
            gbuffer_write(vec3<f32>(1.0), -rd);
            break;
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
            l += thr * m.emission * wgt;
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
            if ub.x < pb.p_glass {
                let sc = glass_sample(pb, n, wo, sf.front, vec3<f32>(ub.y, ub.z, ul.w));
                if !sc.ok { break; }
                rd = sc.dir;
                ro = offset_ray(sf.p, select(ng, -ng, sc.transmit));
                thr *= sc.weight * (pb.w_glass / pb.p_glass);
                specular = true;
            } else {
                l += thr * direct_light(sf.p, ng, nd, n, wo, pb, ul.xyz);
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
    return l;
}

fn render_pixel(px: vec2<u32>) {
    let idx = px.y * params.width + px.x;
    var sum = vec3<f32>(0.0);
    var alb = vec3<f32>(0.0);
    var nrm = vec3<f32>(0.0);
    var lum = vec2<f32>(0.0);
    for (var s = 0u; s < params.spp; s++) {
        start_sample(idx, s);
        gb_set = false;
        gb_alb = vec3<f32>(1.0);
        gb_nrm = vec3<f32>(0.0);
        let c = radiance(px);
        alb += gb_alb;
        nrm += gb_nrm;
        // Rejects NaN/Inf: comparisons with NaN are false.
        if all(c >= vec3<f32>(0.0)) && all(c < vec3<f32>(1e20)) {
            sum += c;
            let y = luminance(c);
            lum += vec2<f32>(y, y * y);
        }
    }
    let n = f32(params.spp);
    accum[idx] += vec4<f32>(sum, n);
    gbuf[3u * idx] += vec4<f32>(alb, n);
    gbuf[3u * idx + 1u] += vec4<f32>(nrm, 0.0);
    gbuf[3u * idx + 2u] += vec4<f32>(lum, 0.0, 0.0);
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
