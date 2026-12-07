// Path vertex on a hair fibre: NEE (HDRI or emissive triangle, MIS) and BSDF sampling with
// the Chiang BSDF. A fibre scatters from all sides, so there is no geometric-normal test;
// new rays start 2.2 ring radii along their direction, which clears the fibre's own tube
// (chord <= 2 R) so TT / TRT paths do not scatter twice inside the same strand.

struct HairStep { l: vec3<f32>, thr: vec3<f32>, ro: vec3<f32>, rd: vec3<f32>, pdf: f32, ok: bool }

fn hair_offset(radius: f32) -> f32 { return 2.2 * max(radius, 0.0) + 1e-6; }

fn hair_direct(p: vec3<f32>, ofs: f32, b: HairBsdf, wo: vec3<f32>, u: vec3<f32>) -> vec3<f32> {
    let pe = params.env_prob;
    if u.x < pe {
        let s = env_sample(u.yz);
        if s.w <= 0.0 { return vec3<f32>(0.0); }
        let ev = hair_eval(b, wo, s.xyz);
        if ev.w <= 0.0 { return vec3<f32>(0.0); }
        let sh = trace(p + s.xyz * ofs, s.xyz, FAR, true);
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
    if cos_l <= 0.0 || dist <= ofs { return vec3<f32>(0.0); }
    let ev = hair_eval(b, wo, wi);
    if ev.w <= 0.0 { return vec3<f32>(0.0); }
    let sh = trace(p + wi * ofs, wi, (dist - ofs) * (1.0 - 1e-3), true);
    if sh.tri != NO_HIT { return vec3<f32>(0.0); }
    let pdf_l = dist2 / (cos_l * params.light_total_area) * (1.0 - pe);
    return lm.emission * ev.rgb * (mis_power(pdf_l, ev.w) / pdf_l);
}

fn hair_step(sf: Surf, m: Material, wo: vec3<f32>, ub: vec4<f32>, ul: vec4<f32>) -> HairStep {
    var st: HairStep;
    st.ok = false;
    st.l = vec3<f32>(0.0);
    let ns = select(-sf.ns, sf.ns, sf.front);
    gbuffer_write(m.base, ns);
    if dot(sf.t.xyz, sf.t.xyz) < 1e-12 { return st; }
    let b = hair_setup(m, sf.t.xyz, sf.ns, wo);
    let ofs = hair_offset(sf.uv.x);
    st.l = hair_direct(sf.p, ofs, b, wo, ul.xyz);
    let smp = hair_sample(b, wo, ub.xyz);
    if !(smp.pdf > 0.0) || !(smp.pdf < 1e30) { return st; }
    st.thr = smp.f / smp.pdf;
    st.pdf = smp.pdf;
    st.rd = smp.dir;
    st.ro = sf.p + smp.dir * ofs;
    st.ok = true;
    return st;
}
