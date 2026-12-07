// GPU refit for deforming meshes. Pass 1 (`write_tris`) rewrites the BVH-ordered
// triangles (v0, e1, e2) and their shading normals from the uploaded deformable vertex
// buffer. Pass 2 (`refit`) recomputes node bounds one tree level per dispatch, deepest
// level first (levels are precomputed on the CPU from the unchanged topology): leaves
// from their triangles, interior nodes from their two children.

struct Tri {
    v0: vec3<f32>,
    material: u32,
    e1: vec4<f32>,
    e2: vec4<f32>,
};

struct Attr {
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    t0: vec4<f32>,
    t1: vec4<f32>,
    t2: vec4<f32>,
    uv01: vec4<f32>,
    uv2: vec4<f32>,
};

struct Node {
    bmin: vec3<f32>,
    left_first: u32,
    bmax: vec3<f32>,
    count: u32,
};

struct Vert {
    p: vec4<f32>,
    n: vec4<f32>,
};

struct TriMap {
    slot: u32,
    a: u32,
    b: u32,
    c: u32,
};

struct Range {
    offset: u32,
    count: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<storage, read_write> tris: array<Tri>;
@group(0) @binding(1) var<storage, read_write> attrs: array<Attr>;
@group(0) @binding(2) var<storage, read_write> nodes: array<Node>;
@group(0) @binding(3) var<storage, read> verts: array<Vert>;
@group(0) @binding(4) var<storage, read> maps: array<TriMap>;
@group(0) @binding(5) var<storage, read> levels: array<u32>;
@group(0) @binding(6) var<uniform> range: Range;

@compute @workgroup_size(64)
fn write_tris(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= range.count) {
        return;
    }
    let m = maps[i];
    let a = verts[m.a];
    let b = verts[m.b];
    let c = verts[m.c];
    tris[m.slot].v0 = a.p.xyz;
    tris[m.slot].e1 = vec4<f32>(b.p.xyz - a.p.xyz, 0.0);
    tris[m.slot].e2 = vec4<f32>(c.p.xyz - a.p.xyz, 0.0);
    attrs[m.slot].n0 = vec4<f32>(a.n.xyz, 0.0);
    attrs[m.slot].n1 = vec4<f32>(b.n.xyz, 0.0);
    attrs[m.slot].n2 = vec4<f32>(c.n.xyz, 0.0);
}

@compute @workgroup_size(64)
fn refit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= range.count) {
        return;
    }
    let ni = levels[range.offset + k];
    let node = nodes[ni];
    var lo = vec3<f32>(3.4e38);
    var hi = vec3<f32>(-3.4e38);
    if (node.count > 0u) {
        for (var t = node.left_first; t < node.left_first + node.count; t = t + 1u) {
            let tri = tris[t];
            let p1 = tri.v0 + tri.e1.xyz;
            let p2 = tri.v0 + tri.e2.xyz;
            lo = min(lo, min(tri.v0, min(p1, p2)));
            hi = max(hi, max(tri.v0, max(p1, p2)));
        }
    } else {
        let l = nodes[node.left_first];
        let r = nodes[node.left_first + 1u];
        lo = min(l.bmin, r.bmin);
        hi = max(l.bmax, r.bmax);
    }
    nodes[ni].bmin = lo;
    nodes[ni].bmax = hi;
}
