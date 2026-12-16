// GPU compute baker: traces a high-poly SAH BVH from each covered low-poly UV texel
// to bake Tangent-Space Normal (MikkTSpace / OpenGL green-up), Ambient Occlusion and
// High-Poly Curvature maps in one pass with optional 2x2 sub-texel supersampling.

const PI: f32 = 3.14159265358979;
const FAR: f32 = 1e30;
const NO_HIT: u32 = 0xffffffffu;
const STACK_SIZE: u32 = 32u;

struct BakeParams {
    width: u32,
    height: u32,
    ao_samples: u32,
    supersample: u32,
    cage_offset: f32,
    max_ray_dist: f32,
    ao_radius: f32,
    curv_radius: f32,
    curv_strength: f32,
    hi_tri_count: u32,
    seed: u32,
    map_flags: u32,
    bmin: vec4<f32>,
    inv_extent: vec4<f32>,
}

struct Node {
    bmin: vec3<f32>, left_first: u32,
    bmax: vec3<f32>, count: u32,
}

struct HighTri {
    v0: vec4<f32>,
    e1: vec4<f32>,
    e2: vec4<f32>,
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
}

struct LowTri {
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    t0: vec4<f32>,
    t1: vec4<f32>,
    t2: vec4<f32>,
    uv01: vec4<f32>,
    uv2: vec4<f32>,
}

struct TexelSample {
    tri_id: u32,
    u: f32,
    v: f32,
    coverage: u32,
}

struct CageHit {
    hit: bool,
    tri: u32,
    pos: vec3<f32>,
    normal: vec3<f32>,
    geo_normal: vec3<f32>,
}

@group(0) @binding(0) var<uniform> params: BakeParams;
@group(0) @binding(1) var<storage, read> hi_tris: array<HighTri>;
@group(0) @binding(2) var<storage, read> nodes: array<Node>;
@group(0) @binding(3) var<storage, read> low_tris: array<LowTri>;
@group(0) @binding(4) var<storage, read> samples: array<TexelSample>;
@group(0) @binding(5) var<storage, read_write> out_normal: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_ao: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_curv: array<u32>;
// Optional extra maps packed sequentially (5 planes * width * height when map_flags != 0):
// 0 = Height, 1 = Thickness, 2 = BentNormal, 3 = Position, 4 = ColorID.
@group(0) @binding(8) var<storage, read_write> out_extra: array<u32>;

fn safe_inv(d: vec3<f32>) -> vec3<f32> {
    let tiny = select(vec3<f32>(1e-8), vec3<f32>(-1e-8), d < vec3<f32>(0.0));
    return 1.0 / select(d, tiny, abs(d) < vec3<f32>(1e-8));
}

fn hit_box_range(ro: vec3<f32>, inv: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, tmin: f32, tmax: f32) -> f32 {
    let t0 = (bmin - ro) * inv;
    let t1 = (bmax - ro) * inv;
    let lo = min(t0, t1);
    let hi = max(t0, t1);
    let tn = max(max(lo.x, lo.y), lo.z);
    let tf = min(min(hi.x, hi.y), hi.z);
    if tf >= max(tn, tmin) && tn <= tmax {
        return max(tn, tmin);
    }
    return FAR;
}

fn hit_tri_hi(ro: vec3<f32>, rd: vec3<f32>, i: u32, tmin: f32, tmax: f32) -> vec3<f32> {
    let tr = hi_tris[i];
    let p = cross(rd, tr.e2.xyz);
    let det = dot(tr.e1.xyz, p);
    if abs(det) < 1e-12 {
        return vec3<f32>(-1.0);
    }
    let inv = 1.0 / det;
    let s = ro - tr.v0.xyz;
    let u = dot(s, p) * inv;
    if u < 0.0 || u > 1.0 {
        return vec3<f32>(-1.0);
    }
    let q = cross(s, tr.e1.xyz);
    let v = dot(rd, q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return vec3<f32>(-1.0);
    }
    let t = dot(tr.e2.xyz, q) * inv;
    if t <= tmin || t >= tmax {
        return vec3<f32>(-1.0);
    }
    return vec3<f32>(t, u, v);
}

// Finds the high-poly surface hit closest to `pos_low` along `n_low`, preferring
// front-facing high-poly normals so overhangs / thin walls do not steal hits.
fn trace_cage(pos_low: vec3<f32>, n_low: vec3<f32>, cage_off: f32, inward: f32) -> CageHit {
    let ro = pos_low + n_low * cage_off;
    let rd = -n_low;
    let tmax = cage_off + inward;
    let inv = safe_inv(rd);

    var best_front_d = FAR;
    var best_front_tri = NO_HIT;
    var best_front_uv = vec2<f32>(0.0);
    var best_front_t = 0.0;

    var best_any_d = FAR;
    var best_any_tri = NO_HIT;
    var best_any_uv = vec2<f32>(0.0);
    var best_any_t = 0.0;

    if hit_box_range(ro, inv, nodes[0].bmin, nodes[0].bmax, 0.0, tmax) >= FAR {
        return CageHit(false, NO_HIT, pos_low, n_low, n_low);
    }

    var stack: array<u32, 32>;
    var sp = 0u;
    var node = 0u;
    loop {
        let n = nodes[node];
        if n.count > 0u {
            for (var i = 0u; i < n.count; i++) {
                let ti = n.left_first + i;
                let r = hit_tri_hi(ro, rd, ti, 0.0, tmax);
                if r.x > 0.0 {
                    let delta = abs(r.x - cage_off);
                    let tr = hi_tris[ti];
                    let w = 1.0 - r.y - r.z;
                    let nh = normalize(tr.n0.xyz * w + tr.n1.xyz * r.y + tr.n2.xyz * r.z);
                    if dot(nh, n_low) >= 0.0 {
                        if delta < best_front_d {
                            best_front_d = delta;
                            best_front_tri = ti;
                            best_front_uv = r.yz;
                            best_front_t = r.x;
                        }
                    }
                    if delta < best_any_d {
                        best_any_d = delta;
                        best_any_tri = ti;
                        best_any_uv = r.yz;
                        best_any_t = r.x;
                    }
                }
            }
            if sp == 0u { break; }
            sp -= 1u;
            node = stack[sp];
            continue;
        }
        let c0 = n.left_first;
        let c1 = c0 + 1u;
        let d0 = hit_box_range(ro, inv, nodes[c0].bmin, nodes[c0].bmax, 0.0, tmax);
        let d1 = hit_box_range(ro, inv, nodes[c1].bmin, nodes[c1].bmax, 0.0, tmax);
        var nn = c0;
        var ff = c1;
        var dn = d0;
        var df = d1;
        if d1 < d0 {
            nn = c1; ff = c0; dn = d1; df = d0;
        }
        if dn >= FAR {
            if sp == 0u { break; }
            sp -= 1u;
            node = stack[sp];
            continue;
        }
        node = nn;
        if df < FAR && sp < STACK_SIZE {
            stack[sp] = ff;
            sp += 1u;
        }
    }

    var pick_tri = best_front_tri;
    var pick_uv = best_front_uv;
    var pick_t = best_front_t;
    if pick_tri == NO_HIT {
        pick_tri = best_any_tri;
        pick_uv = best_any_uv;
        pick_t = best_any_t;
    }
    if pick_tri == NO_HIT {
        return CageHit(false, NO_HIT, pos_low, n_low, n_low);
    }
    let tr = hi_tris[pick_tri];
    let w = 1.0 - pick_uv.x - pick_uv.y;
    var nh = normalize(tr.n0.xyz * w + tr.n1.xyz * pick_uv.x + tr.n2.xyz * pick_uv.y);
    if dot(nh, n_low) < 0.0 {
        nh = -nh;
    }
    var ng = normalize(cross(tr.e1.xyz, tr.e2.xyz));
    if dot(ng, nh) < 0.0 {
        ng = -ng;
    }
    return CageHit(true, pick_tri, ro + rd * pick_t, nh, ng);
}

// Any-hit shadow ray against the high-poly BVH (for ambient occlusion).
fn trace_occluded(ro: vec3<f32>, rd: vec3<f32>, tmin: f32, tmax: f32, skip_tri: u32) -> bool {
    let inv = safe_inv(rd);
    if hit_box_range(ro, inv, nodes[0].bmin, nodes[0].bmax, tmin, tmax) >= FAR {
        return false;
    }
    var stack: array<u32, 32>;
    var sp = 0u;
    var node = 0u;
    loop {
        let n = nodes[node];
        if n.count > 0u {
            for (var i = 0u; i < n.count; i++) {
                let ti = n.left_first + i;
                if ti == skip_tri {
                    continue;
                }
                let r = hit_tri_hi(ro, rd, ti, tmin, tmax);
                if r.x > 0.0 {
                    return true;
                }
            }
            if sp == 0u { break; }
            sp -= 1u;
            node = stack[sp];
            continue;
        }
        let c0 = n.left_first;
        let c1 = c0 + 1u;
        let d0 = hit_box_range(ro, inv, nodes[c0].bmin, nodes[c0].bmax, tmin, tmax);
        let d1 = hit_box_range(ro, inv, nodes[c1].bmin, nodes[c1].bmax, tmin, tmax);
        var nn = c0;
        var ff = c1;
        var dn = d0;
        var df = d1;
        if d1 < d0 {
            nn = c1; ff = c0; dn = d1; df = d0;
        }
        if dn >= FAR {
            if sp == 0u { break; }
            sp -= 1u;
            node = stack[sp];
            continue;
        }
        node = nn;
        if df < FAR && sp < STACK_SIZE {
            stack[sp] = ff;
            sp += 1u;
        }
    }
    return false;
}

fn pcg_hash(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn onb_u(n: vec3<f32>) -> vec3<f32> {
    let ref_v = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.9);
    return normalize(cross(n, ref_v));
}

fn cosine_hemisphere(n: vec3<f32>, u: vec2<f32>) -> vec3<f32> {
    let phi = 2.0 * PI * u.x;
    let r = sqrt(clamp(u.y, 0.0, 1.0));
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(0.0, 1.0 - u.y));
    let t = onb_u(n);
    let b = cross(n, t);
    return normalize(t * x + b * y + n * z);
}

// Closest-hit ray distance against the high-poly BVH (for interior thickness baking).
fn trace_closest_dist(ro: vec3<f32>, rd: vec3<f32>, tmin: f32, tmax: f32, skip_tri: u32) -> f32 {
    let inv = safe_inv(rd);
    var best = tmax;
    if hit_box_range(ro, inv, nodes[0].bmin, nodes[0].bmax, tmin, best) >= FAR {
        return best;
    }
    var stack: array<u32, 32>;
    var sp = 0u;
    var node = 0u;
    loop {
        let n = nodes[node];
        if n.count > 0u {
            for (var i = 0u; i < n.count; i++) {
                let ti = n.left_first + i;
                if ti == skip_tri {
                    continue;
                }
                let r = hit_tri_hi(ro, rd, ti, tmin, best);
                if r.x > 0.0 && r.x < best {
                    best = r.x;
                }
            }
            if sp == 0u { break; }
            sp -= 1u;
            node = stack[sp];
            continue;
        }
        let c0 = n.left_first;
        let c1 = c0 + 1u;
        let d0 = hit_box_range(ro, inv, nodes[c0].bmin, nodes[c0].bmax, tmin, best);
        let d1 = hit_box_range(ro, inv, nodes[c1].bmin, nodes[c1].bmax, tmin, best);
        var nn = c0;
        var ff = c1;
        var dn = d0;
        var df = d1;
        if d1 < d0 {
            nn = c1; ff = c0; dn = d1; df = d0;
        }
        if dn >= FAR {
            if sp == 0u { break; }
            sp -= 1u;
            node = stack[sp];
            continue;
        }
        node = nn;
        if df < FAR && sp < STACK_SIZE {
            stack[sp] = ff;
            sp += 1u;
        }
    }
    return best;
}

fn eval_ao_bent(p: vec3<f32>, n: vec3<f32>, ng: vec3<f32>, skip_tri: u32, texel_hash: u32) -> vec4<f32> {
    let count = max(params.ao_samples, 1u);
    let eps = max(params.ao_radius * 2e-3, 1e-5);
    let ro = p + ng * eps;
    let jx = f32(pcg_hash(texel_hash)) * (1.0 / 4294967296.0);
    let jy = f32(pcg_hash(texel_hash ^ 0x9e3779b9u)) * (1.0 / 4294967296.0);
    var unoccluded = 0.0;
    var valid = 0.0;
    var bent = vec3<f32>(0.0);
    for (var s = 0u; s < count; s++) {
        // R2 quasi-random sequence with per-texel Cranley-Patterson rotation.
        let sf = f32(s) + 0.5;
        let u1 = fract(jx + sf * 0.7548776662);
        let u2 = fract(jy + sf * 0.5698402910);
        let dir = cosine_hemisphere(n, vec2<f32>(u1, u2));
        if dot(dir, ng) <= 0.01 {
            continue;
        }
        valid += 1.0;
        if !trace_occluded(ro, dir, eps, params.ao_radius, skip_tri) {
            unoccluded += 1.0;
            bent += dir;
        }
    }
    if valid < 1.0 {
        return vec4<f32>(n, 1.0);
    }
    let bn = select(n, normalize(bent), length(bent) > 1e-4);
    return vec4<f32>(bn, unoccluded / valid);
}

fn eval_thickness(p: vec3<f32>, n: vec3<f32>, ng: vec3<f32>, skip_tri: u32, texel_hash: u32) -> f32 {
    let count = clamp(params.ao_samples / 2u, 4u, 64u);
    let max_d = max(params.ao_radius * 1.5, 1e-4);
    let eps = max(max_d * 2e-3, 1e-5);
    let ro = p - ng * eps;
    let jx = f32(pcg_hash(texel_hash ^ 0x517cc1b7u)) * (1.0 / 4294967296.0);
    let jy = f32(pcg_hash(texel_hash ^ 0x94d049bbu)) * (1.0 / 4294967296.0);
    var sum = 0.0;
    var valid = 0.0;
    for (var s = 0u; s < count; s++) {
        let sf = f32(s) + 0.5;
        let u1 = fract(jx + sf * 0.7548776662);
        let u2 = fract(jy + sf * 0.5698402910);
        let dir = cosine_hemisphere(-n, vec2<f32>(u1, u2));
        if dot(dir, -ng) <= 0.01 {
            continue;
        }
        valid += 1.0;
        let dist = trace_closest_dist(ro, dir, eps, max_d, skip_tri);
        sum += clamp(dist / max_d, 0.0, 1.0);
    }
    if valid < 1.0 {
        return 1.0;
    }
    return clamp(sum / valid, 0.0, 1.0);
}

fn eval_curvature_ring(p: vec3<f32>, n: vec3<f32>, u: vec3<f32>, v: vec3<f32>, r: f32) -> vec2<f32> {
    var acc = 0.0;
    var hits = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let ang = f32(k) * (2.0 * PI / 8.0);
        let d = u * cos(ang) + v * sin(ang);
        let probe = p + d * r;
        let h = trace_cage(probe, n, 2.0 * r, 2.0 * r);
        if h.hit && dot(h.normal, n) > 0.0 {
            let kn = dot(h.normal - n, d) / r;
            let kh = 2.0 * dot(p - h.pos, n) / (r * r);
            acc += 0.65 * kn + 0.35 * kh;
            hits += 1.0;
        }
    }
    return vec2<f32>(acc, hits);
}

fn eval_curvature(p: vec3<f32>, n: vec3<f32>) -> f32 {
    let r = max(params.curv_radius, 1e-5);
    let u = onb_u(n);
    let v = cross(n, u);
    // Two-scale probe: fine detail (0.55 r) + medium form (1.35 r) for crisp wear/dirt masks.
    let fine = eval_curvature_ring(p, n, u, v, r * 0.55);
    let med = eval_curvature_ring(p, n, u, v, r * 1.35);
    var k_fine = 0.0;
    var k_med = 0.0;
    var w_sum = 0.0;
    if fine.y >= 1.0 {
        k_fine = fine.x / fine.y;
        w_sum += 0.6;
    }
    if med.y >= 1.0 {
        k_med = med.x / med.y;
        w_sum += 0.4;
    }
    if w_sum < 0.1 {
        return 0.5;
    }
    let mean_k = (0.6 * k_fine + 0.4 * k_med) / w_sum;
    let scaled = clamp(mean_k * params.curv_strength, -6.0, 6.0);
    return clamp(0.5 + 0.5 * tanh(scaled), 0.0, 1.0);
}

fn bary_for_uv(lt: LowTri, uv: vec2<f32>, fallback_uv: vec2<f32>) -> vec2<f32> {
    let a = lt.uv01.xy;
    let b = lt.uv01.zw;
    let c = lt.uv2.xy;
    let e0 = b - a;
    let e1 = c - a;
    let det = e0.x * e1.y - e0.y * e1.x;
    if abs(det) < 1e-10 {
        return fallback_uv;
    }
    let d = uv - a;
    let inv = 1.0 / det;
    let u = (d.x * e1.y - d.y * e1.x) * inv;
    let v = (e0.x * d.y - e0.y * d.x) * inv;
    if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
        return vec2<f32>(u, v);
    }
    return fallback_uv;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let n_texels = params.width * params.height;
    let flags = params.map_flags;
    let samp = samples[idx];
    if samp.tri_id == NO_HIT {
        out_normal[idx] = pack4x8unorm(vec4<f32>(0.5, 0.5, 1.0, 0.0));
        out_ao[idx] = pack4x8unorm(vec4<f32>(1.0, 1.0, 1.0, 0.0));
        out_curv[idx] = pack4x8unorm(vec4<f32>(0.5, 0.5, 0.5, 0.0));
        if (flags & 1u) != 0u { out_extra[idx] = pack4x8unorm(vec4<f32>(0.5, 0.5, 0.5, 0.0)); }
        if (flags & 2u) != 0u { out_extra[n_texels + idx] = pack4x8unorm(vec4<f32>(1.0, 1.0, 1.0, 0.0)); }
        if (flags & 4u) != 0u { out_extra[2u * n_texels + idx] = pack4x8unorm(vec4<f32>(0.5, 0.5, 1.0, 0.0)); }
        if (flags & 8u) != 0u { out_extra[3u * n_texels + idx] = pack4x8unorm(vec4<f32>(0.5, 0.5, 0.5, 0.0)); }
        if (flags & 16u) != 0u { out_extra[4u * n_texels + idx] = pack4x8unorm(vec4<f32>(0.0, 0.0, 0.0, 0.0)); }
        return;
    }

    let lt = low_tris[samp.tri_id];
    let ss = max(params.supersample, 1u);
    var tn_acc = vec3<f32>(0.0);
    var ao_acc = 0.0;
    var curv_acc = 0.0;
    var height_acc = 0.0;
    var thick_acc = 0.0;
    var bent_acc = vec3<f32>(0.0);
    var pos_acc = vec3<f32>(0.0);
    var col_acc = vec3<f32>(0.0);
    var count = 0.0;

    for (var sy = 0u; sy < ss; sy++) {
        for (var sx = 0u; sx < ss; sx++) {
            var buv = vec2<f32>(samp.u, samp.v);
            if ss > 1u && samp.coverage == 1u {
                let ox = (f32(sx) + 0.5) / f32(ss);
                let oy = (f32(sy) + 0.5) / f32(ss);
                let uv = vec2<f32>((f32(gid.x) + ox) / f32(params.width), (f32(gid.y) + oy) / f32(params.height));
                buv = bary_for_uv(lt, uv, buv);
            }
            let u = buv.x;
            let v = buv.y;
            let w = 1.0 - u - v;

            let pos_low = lt.p0.xyz * w + lt.p1.xyz * u + lt.p2.xyz * v;
            let n_low = normalize(lt.n0.xyz * w + lt.n1.xyz * u + lt.n2.xyz * v);
            let t_interp = lt.t0 * w + lt.t1 * u + lt.t2 * v;
            let t_raw = t_interp.xyz - n_low * dot(n_low, t_interp.xyz);
            let t_len = length(t_raw);
            let t_vec = select(onb_u(n_low), t_raw / t_len, t_len > 1e-6);
            let b_vec = cross(n_low, t_vec) * select(-1.0, 1.0, t_interp.w >= 0.0);

            let h = trace_cage(pos_low, n_low, params.cage_offset, params.max_ray_dist);
            let n_hi = h.normal;
            let tn_raw = vec3<f32>(dot(n_hi, t_vec), dot(n_hi, b_vec), max(dot(n_hi, n_low), 0.05));
            tn_acc += normalize(tn_raw);

            let sub_hash = pcg_hash(idx * 17u + sy * ss + sx + params.seed * 7919u);
            let ao_bn = eval_ao_bent(h.pos, n_hi, h.geo_normal, h.tri, sub_hash);
            ao_acc += ao_bn.w;
            curv_acc += eval_curvature(h.pos, n_hi);

            if (flags & 1u) != 0u {
                let disp = dot(h.pos - pos_low, n_low);
                let denom = max(2.0 * max(params.cage_offset, params.max_ray_dist), 1e-5);
                height_acc += clamp(0.5 + disp / denom, 0.0, 1.0);
            }
            if (flags & 2u) != 0u {
                thick_acc += eval_thickness(h.pos, n_hi, h.geo_normal, h.tri, sub_hash);
            }
            if (flags & 4u) != 0u {
                let bn_w = ao_bn.xyz;
                let bn_t = vec3<f32>(dot(bn_w, t_vec), dot(bn_w, b_vec), max(dot(bn_w, n_low), 0.05));
                bent_acc += normalize(bn_t);
            }
            if (flags & 8u) != 0u {
                pos_acc += clamp((h.pos - params.bmin.xyz) * params.inv_extent.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
            }
            if (flags & 16u) != 0u {
                if h.hit && h.tri != NO_HIT {
                    let htr = hi_tris[h.tri];
                    col_acc += clamp(vec3<f32>(htr.v0.w, htr.e1.w, htr.e2.w), vec3<f32>(0.0), vec3<f32>(1.0));
                } else {
                    col_acc += vec3<f32>(0.5);
                }
            }
            count += 1.0;
        }
    }

    let inv_c = 1.0 / max(count, 1.0);
    let tn = normalize(tn_acc * inv_c);
    let n_enc = clamp(tn * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    let ao = clamp(ao_acc * inv_c, 0.0, 1.0);
    let curv = clamp(curv_acc * inv_c, 0.0, 1.0);

    out_normal[idx] = pack4x8unorm(vec4<f32>(n_enc, 1.0));
    out_ao[idx] = pack4x8unorm(vec4<f32>(ao, ao, ao, 1.0));
    out_curv[idx] = pack4x8unorm(vec4<f32>(curv, curv, curv, 1.0));
    if (flags & 1u) != 0u {
        let hv = clamp(height_acc * inv_c, 0.0, 1.0);
        out_extra[idx] = pack4x8unorm(vec4<f32>(hv, hv, hv, 1.0));
    }
    if (flags & 2u) != 0u {
        let tv = clamp(thick_acc * inv_c, 0.0, 1.0);
        out_extra[n_texels + idx] = pack4x8unorm(vec4<f32>(tv, tv, tv, 1.0));
    }
    if (flags & 4u) != 0u {
        let bn = normalize(bent_acc * inv_c);
        let bn_enc = clamp(bn * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
        out_extra[2u * n_texels + idx] = pack4x8unorm(vec4<f32>(bn_enc, 1.0));
    }
    if (flags & 8u) != 0u {
        let pv = clamp(pos_acc * inv_c, vec3<f32>(0.0), vec3<f32>(1.0));
        out_extra[3u * n_texels + idx] = pack4x8unorm(vec4<f32>(pv, 1.0));
    }
    if (flags & 16u) != 0u {
        let cv = clamp(col_acc * inv_c, vec3<f32>(0.0), vec3<f32>(1.0));
        out_extra[4u * n_texels + idx] = pack4x8unorm(vec4<f32>(cv, 1.0));
    }
}
