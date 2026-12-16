// MLS-MPM (Hu et al. 2018) with APIC transfers and quadratic B-spline weights.
// Particle mass is normalised to 1; tau is the specific Kirchhoff stress (m^2/s^2),
// so the P2G affine term is C - dt * 4 / dx^2 * tau (D^-1 = 4 / dx^2).
// P2G scatters fixed-point momentum / mass with i32 atomics: integer sums are
// order independent, so the whole step is bitwise deterministic.

struct Params {
    origin_dx: vec4<f32>,
    dims: vec4<u32>,
    gravity_dt: vec4<f32>,
    water: vec4<f32>,
    viscous: vec4<f32>,
    sand: vec4<f32>,
    bounds: vec4<f32>,
    scale: vec4<f32>,
};

struct Particle {
    v: vec4<f32>,
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    f0: vec4<f32>,
    f1: vec4<f32>,
    f2: vec4<f32>,
    tau_d: vec4<f32>,
    tau_o: vec4<f32>,
};

struct Collider {
    kind: vec4<f32>,
    a: vec4<f32>,
    b: vec4<f32>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> parts: array<Particle>;
@group(0) @binding(3) var<storage, read_write> grid: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> gridv: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> colliders: array<Collider>;
@group(0) @binding(6) var<storage, read_write> stats: array<atomic<u32>>;

const BOUND: i32 = 3;
const IDENT = mat3x3<f32>(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);

fn flat_id(gid: vec3<u32>, nwg: vec3<u32>, wg: u32) -> u32 {
    return gid.y * nwg.x * wg + gid.x;
}

fn cell_count() -> u32 {
    return P.dims.x * P.dims.y * P.dims.z;
}

fn cell_index(c: vec3<i32>) -> u32 {
    let d = vec3<i32>(P.dims.xyz);
    return u32(c.x + d.x * (c.y + d.y * c.z));
}

struct Stencil {
    base: vec3<i32>,
    fx: vec3<f32>,
    w0: vec3<f32>,
    w1: vec3<f32>,
    w2: vec3<f32>,
};

fn stencil(x: vec3<f32>) -> Stencil {
    let xp = (x - P.origin_dx.xyz) / P.origin_dx.w;
    let base = vec3<i32>(floor(xp - 0.5));
    let fx = xp - vec3<f32>(base);
    var s: Stencil;
    s.base = base;
    s.fx = fx;
    s.w0 = 0.5 * (1.5 - fx) * (1.5 - fx);
    s.w1 = 0.75 - (fx - 1.0) * (fx - 1.0);
    s.w2 = 0.5 * (fx - 0.5) * (fx - 0.5);
    return s;
}

fn weight_axis(s: Stencil, i: i32) -> vec3<f32> {
    if i == 0 {
        return s.w0;
    }
    if i == 1 {
        return s.w1;
    }
    return s.w2;
}

fn tau_mat(p: Particle) -> mat3x3<f32> {
    let d = p.tau_d;
    let o = p.tau_o;
    return mat3x3<f32>(
        vec3<f32>(d.x, o.x, o.y),
        vec3<f32>(o.x, d.y, o.z),
        vec3<f32>(o.y, o.z, d.z),
    );
}

fn fixed(x: f32, s: f32) -> i32 {
    return i32(round(x * s));
}

@compute @workgroup_size(256)
fn clear_grid(@builtin(global_invocation_id) gid: vec3<u32>,
              @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = flat_id(gid, nwg, 256u);
    if i >= cell_count() * 4u {
        return;
    }
    atomicStore(&grid[i], 0);
}

@compute @workgroup_size(64)
fn p2g(@builtin(global_invocation_id) gid: vec3<u32>,
       @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = flat_id(gid, nwg, 64u);
    if i >= P.dims.w {
        return;
    }
    let x = pos[i].xyz;
    let p = parts[i];
    let dx = P.origin_dx.w;
    let dt = P.gravity_dt.w;
    let c = mat3x3<f32>(p.c0.xyz, p.c1.xyz, p.c2.xyz);
    let affine = c - (dt * 4.0 / (dx * dx)) * tau_mat(p);
    let s = stencil(x);
    let dims_i = vec3<i32>(P.dims.xyz);
    for (var a = 0; a < 3; a++) {
        for (var b = 0; b < 3; b++) {
            for (var k = 0; k < 3; k++) {
                let off = vec3<i32>(a, b, k);
                let cell = s.base + off;
                if any(cell < vec3<i32>(0)) || any(cell >= dims_i) {
                    continue;
                }
                let w = weight_axis(s, a).x * weight_axis(s, b).y * weight_axis(s, k).z;
                let dpos = (vec3<f32>(off) - s.fx) * dx;
                let mom = w * (p.v.xyz + affine * dpos);
                let ci = cell_index(cell) * 4u;
                atomicAdd(&grid[ci], fixed(mom.x, P.scale.y));
                atomicAdd(&grid[ci + 1u], fixed(mom.y, P.scale.y));
                atomicAdd(&grid[ci + 2u], fixed(mom.z, P.scale.y));
                atomicAdd(&grid[ci + 3u], fixed(w, P.scale.x));
            }
        }
    }
}

// Removes the velocity component into a surface with normal n (Coulomb friction).
fn contact(v: vec3<f32>, n: vec3<f32>, friction: f32, sticky: bool) -> vec3<f32> {
    let vn = dot(v, n);
    if vn >= 0.0 {
        return v;
    }
    if sticky {
        return vec3<f32>(0.0);
    }
    let vt = v - vn * n;
    let lt = length(vt);
    if lt <= 1e-12 {
        return vt;
    }
    return vt * max(0.0, 1.0 - friction * (-vn) / lt);
}

// xyz outward normal, w signed distance.
fn collider_sdf(c: Collider, x: vec3<f32>) -> vec4<f32> {
    let kind = i32(c.kind.x + 0.5);
    if kind == 0 {
        let n = c.a.xyz;
        return vec4<f32>(n, dot(x, n) - c.a.w);
    }
    if kind == 1 {
        let r = x - c.a.xyz;
        let l = length(r);
        var n = vec3<f32>(0.0, 1.0, 0.0);
        if l > 1e-9 {
            n = r / l;
        }
        return vec4<f32>(n, l - c.a.w);
    }
    let r = x - c.a.xyz;
    let q = abs(r) - c.b.xyz;
    let outside = length(max(q, vec3<f32>(0.0)));
    let inside = min(max(q.x, max(q.y, q.z)), 0.0);
    let sg = select(vec3<f32>(-1.0), vec3<f32>(1.0), r >= vec3<f32>(0.0));
    var n = vec3<f32>(0.0);
    if outside > 0.0 {
        n = sg * max(q, vec3<f32>(0.0)) / outside;
    } else if q.x >= q.y && q.x >= q.z {
        n = vec3<f32>(sg.x, 0.0, 0.0);
    } else if q.y >= q.z {
        n = vec3<f32>(0.0, sg.y, 0.0);
    } else {
        n = vec3<f32>(0.0, 0.0, sg.z);
    }
    return vec4<f32>(n, outside + inside);
}

@compute @workgroup_size(64)
fn grid_update(@builtin(global_invocation_id) gid: vec3<u32>,
               @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = flat_id(gid, nwg, 64u);
    if i >= cell_count() {
        return;
    }
    let m = f32(atomicLoad(&grid[i * 4u + 3u])) * P.scale.z;
    if m <= 0.0 {
        gridv[i] = vec4<f32>(0.0);
        return;
    }
    let mom = vec3<f32>(
        f32(atomicLoad(&grid[i * 4u])),
        f32(atomicLoad(&grid[i * 4u + 1u])),
        f32(atomicLoad(&grid[i * 4u + 2u])),
    ) * P.scale.w;
    var v = mom / m + P.gravity_dt.xyz * P.gravity_dt.w;
    let d = vec3<i32>(P.dims.xyz);
    let c = vec3<i32>(
        i32(i % P.dims.x),
        i32((i / P.dims.x) % P.dims.y),
        i32(i / (P.dims.x * P.dims.y)),
    );
    let fr = P.bounds.x;
    let sticky = P.bounds.y > 0.5;
    for (var axis = 0; axis < 3; axis++) {
        var n = vec3<f32>(0.0);
        n[axis] = 1.0;
        if c[axis] < BOUND {
            v = contact(v, n, fr, sticky);
        }
        if c[axis] >= d[axis] - BOUND {
            v = contact(v, -n, fr, sticky);
        }
    }
    let x = P.origin_dx.xyz + vec3<f32>(c) * P.origin_dx.w;
    let count = u32(P.bounds.w);
    for (var k = 0u; k < count; k++) {
        let col = colliders[k];
        let s = collider_sdf(col, x);
        if s.w < 0.0 {
            v = contact(v, s.xyz, col.kind.y, col.kind.z > 0.5);
        }
    }
    gridv[i] = vec4<f32>(v, m);
}
