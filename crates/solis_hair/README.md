# solis_hair

Hair grooms for Solis Studio: guide curves rooted on a mesh, interpolated children,
styling brushes, stylised presets and tessellation into thin tubes for the path tracer.

## Model

- **Roots.** Guides are scattered over the emitter mesh by area inside a scalp mask (sphere,
  normal cone and minimum height along a tilted `up`, so the hairline sits higher on the
  forehead than at the nape). A root stores triangle id, barycentrics, position and
  interpolated normal, so children and re-tessellation follow the surface.
- **Growth.** A strand leaves the root along the normal, then gives way to gravity at a rate
  set by `droop`: above the head proxy's centre it slides along the proxy sphere (hair lies
  on the scalp), below it hangs straight down. Curl is a helix in rotation-minimising
  frames (double reflection, Wang et al. 2008); frizz is a seeded offset growing to the tip.
- **Head proxy.** A least-squares sphere fitted to the roots along their normals
  (`p_i = C + R n_i`). Every operation re-chains strands to their segment lengths and
  pushes points 1.. outside the proxy.
- **Children.** `guides x children` extra roots are scattered on the same scalp mask. Each
  child blends the root-relative shapes of its 3 nearest guides (inverse distance squared,
  jittered convex weights), then is pulled toward the nearest guide by
  `clump * t^clump_shape` (Blender-style clumping) and gets frizz.
- **Styling.** Comb, Cut, Puff, Smooth and Length brushes act on guides inside a sphere with
  a smooth falloff; roots never move, and X symmetry mirrors the dab at `x = 0`. Whole-groom
  operations: `cut_plane` and `scale_length`.
- **Presets.** Bangs, Ponytail, Short spiky and Long straight scale with the head radius and
  assume the usual character frame (+Y up, face toward +Z).
- **Tessellation.** Uniform Catmull-Rom through the control points (the curve Cycles
  evaluates for hair), then a tube per strand. A ring of N vertices at circumradius
  `R = r pi / (N sin(pi / N))` has the same mean projected width as a round fibre of radius
  `r`. The tangent lane carries the curve tangent and the uv lane carries (R, t), which the
  Chiang hair BSDF in `solis_gpu` reads.

Everything is deterministic: PCG32 streams seeded from the parameters give bit-identical
grooms for equal inputs.

## Tests

`cargo test -p solis_hair` grows grooms on a sphere head and checks determinism, the mask,
collision, length preservation under combing, cutting and scaling, children and tube
counts, and the presets.
