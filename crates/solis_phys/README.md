solis_phys
==========

Deterministic CPU rigid body physics and Voronoi fracture for Solis Studio.
Depends only on glam. Y-up, right-handed, metres, CCW front faces (same as
solis_core). Meshes use the plain TriMesh { positions: Vec<Vec3>, indices:
Vec<u32> }; conversion to/from solis_core::Mesh belongs in solis_app.

Pipeline (World::step_fixed, default 1/120 s, configurable substeps)
--------------------------------------------------------------------
1. Broadphase: sweep and prune on x over world AABBs (sorted by min x, ties
   by body index). Infinite planes are paired with every finite body.
2. Narrowphase (contact normal A to B, midpoint contact points):
   - sphere/sphere, sphere/plane analytic;
   - box and convex hull share one polytope path: polytope/plane keeps
     penetrating vertices; sphere/polytope uses face separation or closest
     point on the face/edges;
   - polytope/polytope (box/box, box/convex, convex/convex): SAT with face
     queries on both shapes and Gauss-map pruned edge/edge queries
     (Gregorius). Face contacts clip the incident face against the reference
     face side planes (Sutherland-Hodgman); edge contacts use segment closest
     points. Manifolds are reduced to at most 4 points.
3. Contact persistence: manifolds keyed by sorted body pair; points inherit
   accumulated impulses by feature id, falling back to 1 cm proximity.
4. Solver: sequential impulses, accumulated impulse clamping, warm start,
   Coulomb friction on two tangents (box clamp, mu = sqrt(mu_a mu_b)),
   Baumgarte bias with slop, restitution (max of both bodies) above a
   velocity threshold. Semi-implicit Euler integration.
5. Sleeping: per-body timers, union-find islands over contacts; an island
   sleeps when all members were slow for time_to_sleep. Sleeping bodies are
   woken by contact with an awake body.

Mass properties: analytic for sphere and box; convex hulls use exact
tetrahedral decomposition (f64), recentred to the centroid. Convex bodies
are shifted so the body origin is the centre of mass.

Convex hull: incremental quickhull (most-visible face, BFS visible set,
horizon stitching) with relative epsilon, then coplanar triangles merged
into convex polygons with a face-adjacency edge list.

Voronoi fracture
----------------
fracture(mesh, seeds) clips the convex hull of the mesh by the bisector
half-space of each seed against every other seed. Each clip is done per
polygon (Sutherland-Hodgman) and the cut is capped with a polygon marked as
interior. Edge/plane intersections are computed in a canonical edge order so
neighbouring faces produce bit-identical points, then vertices are welded by
exact bit pattern, which makes every shard watertight. fracture_random uses
PCG32 seeds sampled in the AABB and kept only if inside the mesh (ray
parity). Each Shard has a welded mesh, per-triangle interior flags and flat
normals, centroid, volume and a centroid-local ConvexHull collider.

XPBD cloth and soft bodies (xpbd/)
----------------------------------
XpbdWorld::step(dt) runs `substeps` substeps (small steps, Macklin 2019), each:
forces (gravity, aerodynamic drag / lift per triangle against the wind, evaluated
once per step; velocity damping) -> predict -> one Gauss-Seidel pass over
distance (tension / compression compliance), isometric bending (Bergou 2006,
linear, cloth) or dihedral bending (Bridson 2003 gradients, soft bodies),
global volume `V - pressure * V0` and tethers, with XPBD multipliers reset per
substep -> particle collisions (radius = thickness) against planes, spheres,
capsules, boxes, convex hulls and StaticMesh (uniform grid, closest point on
triangle, front side push) with positional static / kinetic friction -> v =
(x - x_prev) / h. Builders: grid_mesh, weld, Deformable::cloth (pins +
tethers), Deformable::soft (closed mesh + pressure). Particle speed is capped
at 30 m/s and non-finite positions fall back to the previous substep.

Known XPBD limitations: no self-collision; very stiff cloth bending (< ~10)
with inextensible edges can pump energy with one iteration per substep, and
very soft bending needs compression compliance (buckling) to stay stable on
curved colliders; coupling with rigid bodies is one-way.

Determinism
-----------
Single-threaded, BTree maps only, stable sorts with index tie-breaks, fixed
timestep, no unseeded randomness. Same input gives bit-identical output on
the same build and platform (not guaranteed across compilers/CPUs).

Limitations
-----------
- Non-convex input meshes are fractured as their convex hull. Follow-up:
  clip the triangle soup per cell and build caps from cell polygons
  intersected with the mesh interior.
- No continuous collision detection: fast thin objects can tunnel.
- Baumgarte correction can add a little energy on deep penetrations; a
  split-impulse or soft-step solver is a possible upgrade.
- No joints, kinematic bodies, compound shapes or triangle mesh colliders.
- SAT edge queries are O(E_a * E_b); fine for boxes and shards, slow for
  hulls with hundreds of edges.
- Plane colliders are always static; bodies are addressed by index.
