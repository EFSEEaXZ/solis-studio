# solis_sculpt

Sparse brick SDF sculpting for Solis Studio.

## Design

- Adobe Medium / Oculus Medium: the clay is a signed distance field on a sparse voxel grid
  (fixed-size bricks allocated around the surface), tools write into the field, and the
  visible surface is re-extracted only where the field changed. Layers have their own
  resolution; "resample" changes it.
- Clayxels: the scene is a list of SDF primitives combined with smooth min, evaluated into
  a brick grid on the GPU; it shows that smooth union (polynomial smin) is the natural
  "add clay" operator.
- OpenVDB (Museth 2013): narrow-band level sets in sparse 8^3 leaf nodes, values clamped to
  a few voxels around the surface, re-normalisation / re-distancing after every
  advection so |grad phi| stays 1; meshToVolume = per-triangle exact distance in the band
  plus a sign from inside / outside classification.
- Blender sculpt mode: brushes Draw (offset along the area normal), Clay Strips (square
  footprint, fill up to a plane), Smooth (Laplacian), Inflate (offset along each vertex
  normal), Grab (move the region under the initial press with the cursor), Crease (dig plus
  pinch towards the stroke line), Flatten (towards the area plane). Ctrl inverts additive
  brushes, Shift is a temporary Smooth, [ ] change the radius, X / Y / Z mirror the stroke
  about the object origin. Dabs are spaced along the drag (spacing in percent of the
  radius, default about 10-25%); falloff curves (smooth, sphere, sharp) weight each dab.
  Voxel remesh rebuilds an even mesh at a chosen voxel size.
- Fast sweeping (Zhao 2005): Gauss-Seidel sweeps in the 8 diagonal orderings of the
  first-order Godunov upwind discretisation of |grad u| = 1 solve the eikonal equation in
  O(N); suits re-distancing a small block after each dab.
- Surface nets (Gibson 1998): one vertex per sign-changing cell, one quad per
  sign-changing lattice edge; closed and consistently oriented by construction. Already
  used by solis_model (see its tests).

## Numerical stability

- Field degrades after many edits (|grad| drifts, stair steps): local re-distance after
  every dab (crossing / gradient estimate next to the surface, fast sweeping elsewhere).
- Repeated re-distancing moves the surface even where nothing was edited: samples next to
  the surface that the dab did not touch keep their value exactly (a test showed the
  drift otherwise: normal noise 2x higher after 800 smooth dabs).
- Mirror strokes drift apart: the dab footprint test and the footprint orientation are
  mirrored exactly (lattice symmetric about the origin), so X symmetry is exact to float
  rounding.
- Seams between incremental mesh chunks: a vertex depends only on its cell's corners, so
  chunks remeshed alone equal a full remesh bit for bit (tested).

## Data structure

- `Volume`: `BTreeMap<[i32; 3], Box<[f32; 512]>>` of 8^3-sample bricks, samples at
  `g * voxel` in the object's local frame. Values are clamped to +-4 voxels (narrow band).
  A missing brick reads as outside; bricks inside the object are stored (at -clamp), so
  inside / outside is never ambiguous. Bricks that become entirely outside are dropped.
- Builders: `from_csg` (exact solis_model SDF), `from_fn`, `from_mesh` (per-triangle exact
  distance in the band, sign by +X ray parity per lattice column; needs a closed mesh),
  `resampled(voxel)` (trilinear resample + full re-distance).
- Serialisation (`to_bytes`): `SSV1`, voxel, count, then per brick key + tag; distances
  quantised to i16 of the band (resolution 4 voxels / 32767), solid interior bricks are one
  tag byte. `.solis` v5 stores it base64 per sculpted mesh next to the final mesh.

## Brushes

Each dab gathers a dense block (reach + 7 voxels margin), computes new values only inside
the brush footprint from a snapshot of the old values, re-distances the block with the
outer layer fixed, and scatters it back, saving every modified brick for undo.

| brush | operation |
|---|---|
| Draw / Carve | warp along the dab normal: d'(p) = d(p - n h w(p)), h = 0.12 r strength |
| Inflate | d' = d - h w (offset along each sample's own gradient) |
| Grab | warp by the drag vector: d'(p) = d(p - delta w(p)), centre = previous dab |
| Smooth | blend towards the 6-neighbour mean by strength w, then re-distance |
| Clay Strips | lerp towards min(d, plane - 2h) in a superellipse (exponent 4) footprint oriented along the stroke |
| Crease | pinch towards the stroke line (lateral warp) plus a narrow carve; default digs |
| Flatten | lerp towards the plane through the hit point (invert: contrast) |

Invert (Ctrl) flips the sign of additive brushes. Dabs are placed every radius / 4 along
the stroke; symmetry applies each dab in every enabled mirror octant.

## Incremental remesh

A chunk per brick key owns the surface-nets cells whose minimum corner lies in that brick
and the quads of the sign-changing edges starting there. Editing brick B marks the 27
chunks around B. Chunks are re-meshed in parallel (scoped threads, results in key order),
then assembled into one mesh: vertices in chunk order, quads resolved through a
cell-key hash map and split on the shorter diagonal. Normals are the trilinear
interpolation of central-difference gradients at the cell corners.

## Measured (release tests and Studio, GTX 1660 Ti PC)

- Test sphere r = 0.15 at voxel 1.8 mm: 261,852 triangles, 6,482 bricks, full mesh 32 ms;
  per dab (Draw r = 20 mm): brush 6.2 ms, incremental remesh 1.4 ms (286 chunks), assembly
  10.0 ms.
- Studio bust (194,680 triangles): brush 7.1-7.5 ms per dab with X symmetry, remesh
  2.6-2.9 ms per 10-dab stroke, assembly 10-11 ms, scene BVH full rebuild 166-168 ms.
- After 200 random dabs of all brushes: 100% of 45,867 band samples have |grad| in
  [0.8, 1.2]; the mesh stays watertight.

## Limitations

- The whole object mesh is re-assembled and the whole scene BVH rebuilt after a dab;
  only the chunk meshing is incremental.
- No dynamic topology or multires: detail is limited by the voxel size (thin parts below
  about 2 voxels vanish).
- `from_mesh` needs a closed mesh; open borders give wrong signs along their ray columns.
- Grab moves material incrementally per dab rather than holding the original snapshot.
