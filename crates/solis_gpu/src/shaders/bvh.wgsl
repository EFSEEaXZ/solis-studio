// Flat BVH traversal (near-child first, explicit 32-entry stack).
// Mirrors solis_core::bvh::Bvh::intersect and solis_core::geometry.

fn safe_inv(d: vec3<f32>) -> vec3<f32> {
    let tiny = select(vec3<f32>(1e-8), vec3<f32>(-1e-8), d < vec3<f32>(0.0));
    return 1.0 / select(d, tiny, abs(d) < vec3<f32>(1e-8));
}

// Returns (t, u, v); t < 0 means no hit in (T_MIN, tmax).
fn hit_tri(ro: vec3<f32>, rd: vec3<f32>, i: u32, tmax: f32) -> vec3<f32> {
    let tr = tris[i];
    let p = cross(rd, tr.e2.xyz);
    let det = dot(tr.e1.xyz, p);
    if abs(det) < 1e-12 { return vec3<f32>(-1.0); }
    let inv = 1.0 / det;
    let s = ro - tr.v0;
    let u = dot(s, p) * inv;
    if u < 0.0 || u > 1.0 { return vec3<f32>(-1.0); }
    let q = cross(s, tr.e1.xyz);
    let v = dot(rd, q) * inv;
    if v < 0.0 || u + v > 1.0 { return vec3<f32>(-1.0); }
    let t = dot(tr.e2.xyz, q) * inv;
    if t <= T_MIN || t >= tmax { return vec3<f32>(-1.0); }
    return vec3<f32>(t, u, v);
}

fn hit_box(ro: vec3<f32>, inv: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, tmax: f32) -> f32 {
    let t0 = (bmin - ro) * inv;
    let t1 = (bmax - ro) * inv;
    let lo = min(t0, t1);
    let hi = max(t0, t1);
    let tn = max(max(lo.x, lo.y), lo.z);
    let tf = min(min(hi.x, hi.y), hi.z);
    if tf >= max(tn, 0.0) && tn < tmax { return tn; }
    return FAR;
}

// any_hit = true: shadow query, returns on the first hit.
fn trace(ro: vec3<f32>, rd: vec3<f32>, tmax: f32, any_hit: bool) -> Hit {
    ray_count += 1u;
    var hit = Hit(tmax, 0.0, 0.0, NO_HIT);
    let inv = safe_inv(rd);
    if hit_box(ro, inv, nodes[0].bmin, nodes[0].bmax, tmax) >= FAR { return hit; }
    var stack: array<u32, 32>;
    var sp = 0u;
    var node = 0u;
    loop {
        let n = nodes[node];
        if n.count > 0u {
            for (var i = 0u; i < n.count; i++) {
                let ti = n.left_first + i;
                let r = hit_tri(ro, rd, ti, hit.t);
                if r.x > 0.0 {
                    hit = Hit(r.x, r.y, r.z, ti);
                    if any_hit { return hit; }
                }
            }
            if sp == 0u { break; }
            sp -= 1u;
            node = stack[sp];
            continue;
        }
        let c0 = n.left_first;
        let c1 = c0 + 1u;
        let d0 = hit_box(ro, inv, nodes[c0].bmin, nodes[c0].bmax, hit.t);
        let d1 = hit_box(ro, inv, nodes[c1].bmin, nodes[c1].bmax, hit.t);
        var nn = c0;
        var ff = c1;
        var dn = d0;
        var df = d1;
        if d1 < d0 {
            nn = c1;
            ff = c0;
            dn = d1;
            df = d0;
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
    return hit;
}
