
// ---- 3x3 SVD: cyclic Jacobi eigen-decomposition of F^T F (McAdams et al. 2011 style
// Jacobi rotations, without the quaternion packing), then U by Gram-Schmidt on F V.
// Returns F = U diag(s) V^T with det(U) = det(V) = +1 (s.z carries the sign of det F).

struct Svd {
    u: mat3x3<f32>,
    s: vec3<f32>,
    v: mat3x3<f32>,
};

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    if l > 1e-12 {
        return v / l;
    }
    return fallback;
}

fn any_perp(a: vec3<f32>) -> vec3<f32> {
    if abs(a.x) < 0.9 {
        return normalize(cross(a, vec3<f32>(1.0, 0.0, 0.0)));
    }
    return normalize(cross(a, vec3<f32>(0.0, 1.0, 0.0)));
}

fn svd3(f: mat3x3<f32>) -> Svd {
    var a = transpose(f) * f;
    var v = IDENT;
    for (var sweep = 0; sweep < 6; sweep++) {
        for (var k = 0; k < 3; k++) {
            var p = 0;
            var q = 1;
            if k == 1 {
                q = 2;
            }
            if k == 2 {
                p = 1;
                q = 2;
            }
            let apq = a[q][p];
            if abs(apq) <= 1e-12 * (abs(a[p][p]) + abs(a[q][q])) + 1e-30 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
            let sg = select(-1.0, 1.0, theta >= 0.0);
            let t = sg / (abs(theta) + sqrt(theta * theta + 1.0));
            let c = inverseSqrt(t * t + 1.0);
            let s = t * c;
            var j = IDENT;
            j[p][p] = c;
            j[q][q] = c;
            j[q][p] = s;
            j[p][q] = -s;
            a = transpose(j) * a * j;
            v = v * j;
        }
    }
    // Sort eigenvalues descending (column swaps keep V orthonormal; fix det below).
    var ev = vec3<f32>(a[0][0], a[1][1], a[2][2]);
    if ev.x < ev.y {
        ev = ev.yxz;
        v = mat3x3<f32>(v[1], v[0], -v[2]);
    }
    if ev.x < ev.z {
        ev = ev.zyx;
        v = mat3x3<f32>(v[2], -v[1], v[0]);
    }
    if ev.y < ev.z {
        ev = ev.xzy;
        v = mat3x3<f32>(-v[0], v[2], v[1]);
    }
    if determinant(v) < 0.0 {
        v[2] = -v[2];
    }
    let fv0 = f * v[0];
    let fv1 = f * v[1];
    let u0 = safe_normalize(fv0, vec3<f32>(1.0, 0.0, 0.0));
    let u1 = safe_normalize(fv1 - dot(fv1, u0) * u0, any_perp(u0));
    let u2 = cross(u0, u1);
    var r: Svd;
    r.u = mat3x3<f32>(u0, u1, u2);
    r.s = vec3<f32>(dot(u0, fv0), dot(u1, fv1), dot(u2, f * v[2]));
    r.v = v;
    return r;
}

fn diag(s: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(
        vec3<f32>(s.x, 0.0, 0.0),
        vec3<f32>(0.0, s.y, 0.0),
        vec3<f32>(0.0, 0.0, s.z),
    );
}

// Klar et al. 2016 Drucker-Prager return mapping in Hencky strain (no cohesion).
fn project_dp(sig: vec3<f32>, mu: f32, lambda: f32, alpha: f32) -> vec3<f32> {
    let e = log(max(sig, vec3<f32>(1e-4)));
    let tr = e.x + e.y + e.z;
    if tr >= 0.0 {
        return vec3<f32>(1.0);
    }
    let eh = e - vec3<f32>(tr / 3.0);
    let n = length(eh);
    if n < 1e-10 {
        return exp(e);
    }
    let dg = n + (3.0 * lambda + 2.0 * mu) / (2.0 * mu) * tr * alpha;
    if dg <= 0.0 {
        return exp(e);
    }
    return exp(e - dg * eh / n);
}

fn trace3(m: mat3x3<f32>) -> f32 {
    return m[0].x + m[1].y + m[2].z;
}

@compute @workgroup_size(64)
fn g2p(@builtin(global_invocation_id) gid: vec3<u32>,
       @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = flat_id(gid, nwg, 64u);
    if i >= P.dims.w {
        return;
    }
    let dx = P.origin_dx.w;
    let dt = P.gravity_dt.w;
    let x = pos[i];
    var p = parts[i];
    let s = stencil(x.xyz);
    var v = vec3<f32>(0.0);
    var b = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    for (var a = 0; a < 3; a++) {
        for (var bb = 0; bb < 3; bb++) {
            for (var k = 0; k < 3; k++) {
                let off = vec3<i32>(a, bb, k);
                let w = weight_axis(s, a).x * weight_axis(s, bb).y * weight_axis(s, k).z;
                let dpos = (vec3<f32>(off) - s.fx) * dx;
                let g = gridv[cell_index(s.base + off)].xyz;
                v += w * g;
                b += w * mat3x3<f32>(g * dpos.x, g * dpos.y, g * dpos.z);
            }
        }
    }
    let c = b * (4.0 / (dx * dx));
    let speed = length(v);
    if speed > P.bounds.z {
        v *= P.bounds.z / speed;
    }
    let lo = P.origin_dx.xyz + vec3<f32>(dx);
    let hi = P.origin_dx.xyz + (vec3<f32>(P.dims.xyz) - 2.0) * dx;
    let nx = clamp(x.xyz + dt * v, lo, hi);

    let mat = p.c0.w;
    var j = p.v.w;
    var tau = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    if mat < 1.5 {
        // Water / viscous: tau = K (J - 1) J I + nu * dev(C + C^T).
        j = clamp(j * (1.0 + dt * trace3(c)), 0.5, 1.5);
        let prm = select(P.water, P.viscous, mat > 0.5);
        let sym = c + transpose(c);
        let dev = sym - (trace3(sym) / 3.0) * IDENT;
        tau = prm.y * dev + (prm.x * (j - 1.0) * j) * IDENT;
    } else {
        // Sand: F <- (I + dt C) F, Drucker-Prager projection, Hencky (StVK) stress.
        let f = (IDENT + dt * c) * mat3x3<f32>(p.f0.xyz, p.f1.xyz, p.f2.xyz);
        let d = svd3(f);
        let sp = project_dp(d.s, P.sand.x, P.sand.y, P.sand.z);
        let fp = d.u * diag(sp) * transpose(d.v);
        let e = log(sp);
        let le = P.sand.y * (e.x + e.y + e.z);
        tau = d.u * diag(2.0 * P.sand.x * e + vec3<f32>(le)) * transpose(d.u);
        p.f0 = vec4<f32>(fp[0], 0.0);
        p.f1 = vec4<f32>(fp[1], 0.0);
        p.f2 = vec4<f32>(fp[2], 0.0);
        j = sp.x * sp.y * sp.z;
    }
    p.v = vec4<f32>(v, j);
    p.c0 = vec4<f32>(c[0], mat);
    p.c1 = vec4<f32>(c[1], 0.0);
    p.c2 = vec4<f32>(c[2], 0.0);
    p.tau_d = vec4<f32>(tau[0].x, tau[1].y, tau[2].z, 0.0);
    p.tau_o = vec4<f32>(tau[1].x, tau[2].x, tau[2].y, 0.0);
    parts[i] = p;
    pos[i] = vec4<f32>(nx, x.w);
    atomicMax(&stats[0], bitcast<u32>(length(v)));
}
