<div align="center">

<img src="docs/images/banner.jpg" alt="Solis Studio" width="100%" />

<h3>GPU path tracer and game-ready 3D studio in a single Rust executable.</h3>

<p>
  Model, sculpt, groom, rig, animate, generate worlds, bake PBR maps and export game-ready <code>.glb</code> assets, with a live MCP bridge that lets an agent edit the scene you have open.
</p>

<p>
  <a href="https://github.com/EFSEEaXZ/solis-studio/releases/latest"><img src="https://img.shields.io/badge/release-v1.5.0-d4a359?style=flat-square&labelColor=111113&logo=github&logoColor=ffffff" alt="Release v1.5.0" /></a>
  <img src="https://img.shields.io/badge/binary-18.0%20MiB-1c1c20?style=flat-square&labelColor=111113&logo=rust&logoColor=d4a359" alt="18.0 MiB Rust binary" />
  <img src="https://img.shields.io/badge/gpu-WGSL%20%C2%B7%20wgpu-1c1c20?style=flat-square&labelColor=111113&logo=vulkan&logoColor=d4a359" alt="WGSL wgpu" />
  <a href="#mcp"><img src="https://img.shields.io/badge/agents-112%20MCP%20Tools-1c1c20?style=flat-square&labelColor=111113&logo=modelcontextprotocol&logoColor=d4a359" alt="112 MCP Tools" /></a>
  <a href="COMMERCIAL_LICENSE.md"><img src="https://img.shields.io/badge/license-AGPL--3.0%20%2F%20Commercial-1c1c20?style=flat-square&labelColor=111113" alt="Dual License" /></a>
</p>

<p>
  <a href="#quick-start">Download</a> &nbsp;&middot;&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;&middot;&nbsp;
  <a href="#solis-forma-and-blender">Comparison</a> &nbsp;&middot;&nbsp;
  <a href="#mcp">MCP</a> &nbsp;&middot;&nbsp;
  <a href="PRIVACY.md">Privacy</a> &nbsp;&middot;&nbsp;
  <a href="SECURITY.md">Security</a> &nbsp;&middot;&nbsp;
  <a href="#license">License</a>
</p>

</div>

---

https://github.com/user-attachments/assets/88804635-769d-49f6-8797-44ed0ec53c3b

<div align="center">
  <sub>30-second launch trailer - every 3D clip rendered natively in Solis Studio at 60 fps (240 Hz physics slow motion).</sub>
</div>

<br />

<table>
  <tr>
    <td width="50%" valign="top">
      <p><img src="https://img.shields.io/badge/GPU%20Path%20Tracer-Cycles%20Validated-1c1c20?style=flat-square&labelColor=111113&logo=vulkan&logoColor=d4a359" alt="GPU Path Tracer" /></p>
      Principled BSDF subset with GGX energy compensation, smooth Beer-Lambert glass, Chiang hair BSDF, 2D CDF HDRI + NEE/MIS, Owen-scrambled Sobol, A-Trous denoiser.
    </td>
    <td width="50%" valign="top">
      <p><img src="https://img.shields.io/badge/Game%20Assets-QEM%20%2B%20UV%20%2B%20Smart%20PBR-1c1c20?style=flat-square&labelColor=111113&logo=rust&logoColor=d4a359" alt="Game Assets" /></p>
      Quadric Error Metrics decimation &amp; LOD chains, LSCM auto-UV unwrapping, MikkTSpace tangents, GPU Normal/AO/Curvature baking and procedural Smart PBR Materials (<code>WornSteel</code>, <code>MossyStone</code>, <code>PaintedArmor</code>, <code>StylizedWood</code>, <code>OrganicLeather</code>).
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <p><img src="https://img.shields.io/badge/Characters-Rig%20%2B%20IK%20%2B%20Morphs%20%2B%20Retarget-1c1c20?style=flat-square&labelColor=111113" alt="Characters" /></p>
      Auto-rigging (<code>Humanoid</code>, <code>Quadruped</code>, <code>Chain</code>), bone-heat skinning, LBS &amp; DQS, 2-Bone &amp; FABRIK IK, Foot-Locking, sockets, <code>-colonly</code> hull colliders, 8 facial blendshapes and cross-proportion Mixamo/VRM <code>.glb</code> retargeting.
    </td>
    <td width="50%" valign="top">
      <p><img src="https://img.shields.io/badge/World%20Kit-Terrain%20%2B%20Erosion%20%2B%20Scatter-1c1c20?style=flat-square&labelColor=111113" alt="World Kit" /></p>
      FBM &amp; ridged heightfields (5 biomes), hydraulic &amp; thermal erosion, 4-channel splatmaps, procedural terrain PBR, Bridson Poisson-disk scatter, modular level blockouts and <code>EXT_mesh_gpu_instancing</code> <code>.glb</code> export.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <p><img src="https://img.shields.io/badge/Modelling%20%26%20Sim-SDF%20%2B%20Hair%20%2B%20Physics-1c1c20?style=flat-square&labelColor=111113" alt="Modelling and Simulation" /></p>
      CSG primitives with round/chamfer booleans, sparse brick SDF sculpting (8 brushes, XYZ symmetry), scalp-masked Bezier hair grooms, Voronoi fracture, XPBD cloth/soft bodies and GPU MLS-MPM fluids.
    </td>
    <td width="50%" valign="top">
      <p><img src="https://img.shields.io/badge/Agents%20%26%20Ownership-112%20MCP%20Tools-d4a359?style=flat-square&labelColor=111113&logo=modelcontextprotocol&logoColor=ffffff" alt="112 MCP Tools" /></p>
      112 annotated MCP tools (3 offline + 109 live) sharing the interactive Studio undo stack (<code>Ctrl+Z</code> undoes agent edits), with optional bearer auth and rate limiting. Every render, <code>.glb</code> and <code>.solis</code> project belongs <strong>100% to you</strong> with zero royalties.
    </td>
  </tr>
</table>

<br />

<div align="center">
  <img src="docs/images/gamedev_v12.jpg" alt="QEM retopo and GPU bake, Smart PBR materials, Auto-rig IK and facial blendshapes, Eroded alpine terrain and ruins" width="100%" />
  <br />
  <sub>v1.2 Game-Ready Pipeline: QEM Retopo + GPU Normal/AO Bake &middot; Smart PBR (<code>WornSteel</code> / <code>MossyStone</code>) &middot; Auto-Rig + 2-Bone IK + Sword Socket + Facial Blendshapes &middot; Eroded Alpine Terrain + Scatter + Ruins.</sub>
</div>

<br />

<div align="center">
  <img src="docs/images/gallery.jpg" alt="Hero glass, Voronoi fracture, MLS-MPM water, character sculpt with hair" width="100%" />
  <br />
  <sub>Hero glass &middot; Voronoi fracture &middot; GPU MLS-MPM fluid &middot; SDF sculpt &amp; Chiang hair BSDF - every image on this page was rendered by Solis.</sub>
</div>

---

## Benchmarks

**NVIDIA GTX 1660 Ti 6 GB** &middot; Windows &middot; Solis on Vulkan (driver 610.88) vs **Blender 5.2.3 Cycles CUDA**. Identical sample counts, 12 bounces, no denoising, no clamping, Standard view transform.

| Scene | Resolution &middot; tris | spp | Solis | Cycles CUDA | Speed-up | PSNR vs Cycles | Noise floor | Energy ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cornell box | 512&times;512 &middot; 3,990 | 2048 | **11.0 s** | 38.3 s | **3.5&times;** | 36.96 dB | 36.60 dB | 1.0001 |
| PBR glTF | 768&times;512 &middot; 35,592 | 4096 | **28.5 s** | 99.4 s | **3.5&times;** | 48.24 dB | 48.32 dB | 1.0002 |
| HDRI studio | 768&times;512 &middot; 35,588 | 4096 | **23.3 s** | 58.5 s | **2.5&times;** | 42.20 dB | 42.60 dB | 1.0005 |
| Hero glass | 1280&times;720 &middot; 33,440 | 4096 | **88.4 s** | 218.1 s | **2.5&times;** | 45.50 dB | 47.54 dB | 1.0004 |

<div align="center">
  <img src="docs/images/compare_hero.jpg" alt="Solis, Cycles and absolute difference x8 on the hero scene" width="100%" />
  <br />
  <sub>Solis (left) &middot; Blender Cycles 5.2 CUDA (center) &middot; absolute difference &times;8 (right).</sub>
</div>

<br />

<details>
<summary>Methodology notes</summary>

- **Noise floor:** PSNR between two Solis renders with different seeds. PSNR vs Cycles at or near the floor means the remaining difference is sampling noise, not bias.
- **Energy ratio:** mean linear luminance of Solis divided by Cycles. On the hero scene every region is within 0.15% and every object within 0.6%.
- **Hardware:** the GTX 1660 Ti has no RT cores, so both renderers trace in software. On RTX cards Cycles uses OptiX hardware ray tracing and the ratio will change.
- **Scope:** Solis implements a subset of Cycles (`tools/cycles_*_reference.py`). Timings compare scenes restricted to that subset, not the two renderers in general.

</details>

---

## Solis, Forma and Blender

| | Solis Studio | Forma | Blender (headless) |
| --- | --- | --- | --- |
| Built for | rendering, game-asset &amp; world production, people + agents | agent-driven modelling | general 3D production |
| Agent interface | MCP (offline + 57 live tools in open editor) | MCP server, Forma-Pipe | Python (`bpy`) scripts |
| Renderer | GPU path tracer, validated against Cycles | CPU preview renderer | Cycles, EEVEE |
| Shared editor | yes, single undo history | no (headless) | no (separate process) |
| Game pipeline | QEM LODs, Auto-UV, GPU bake, Smart PBR, rig/IK/morphs, terrain | not covered | full suite |
| Distribution | single executable, **18.0 MiB** | single executable, ~1.7 MB | full install |
| GPU | required (Vulkan, DX12 or Metal via wgpu) | not required | optional |

<sub>The Forma column reflects its public README as of December 2026; it was not benchmarked here.</sub>

---

## Quick start

Download a prebuilt archive from **[Releases](https://github.com/EFSEEaXZ/solis-studio/releases/latest)** (`Windows x64`, `Linux x64`), or build from source with a stable Rust toolchain:

```bash
cargo build --release
py -3 tools/fetch_hdri.py        # CC0 studio HDRIs from Poly Haven into assets/hdri
```

```bash
solis                                    # open Studio (Demos menu at the top of the inspector)
solis --scene rig                        # rigged humanoid ready for skinning, IK and morphs
solis --headless --scene hero --hdri assets/hdri/brown_photostudio_02_2k.hdr --samples 1024 -o hero.png
solis game-asset --scene sculpt -o bust_game.glb --side-by-side compare.png
solis texture-asset --scene sculpt --preset worn_steel -o bust_pbr.glb --maps-sheet maps.png
solis rig-asset --scene rig -o anim.glb --contact-sheet poses.png
solis prefab-asset --scene rig --preset worn_steel -o prefab.glb --contact-sheet action.png
solis world-asset --preset alpine --blockout ruins -o world.glb --preview world.png --maps-sheet terrain.png
solis morph-retarget -o char.glb --head-sheet heads.png --retarget-sheet retarget.png
```

Built-in scenes: `cornell`, `lamp`, `hero`, `fracture`, `cloth`, `fluid`, `sculpt`, `hair`, `rig`, `banner`, `logo`, or any `.glb` / `.gltf` file. Run `solis --help` for all flags and hotkeys, or `solis sequence shot.json -o frames/` for Bezier camera paths and true slow-motion physics renders (`time_scale = 0.25` at 60 fps steps physics at 240 Hz). `tools/release_images.py` and `tools/release_images_v12.py` reproduce the banner, gallery and v1.2 showcase.

---

## MCP

**Offline renders** (`render`, `scene_info`, `diff`) over stdio:

```json
{
  "mcpServers": {
    "solis": { "command": "C:/path/to/solis.exe", "args": ["mcp"] }
  }
}
```

**Live editing:** launch Studio with `solis --live-mcp` (`127.0.0.1:7878`), then point your client at the forwarding server:

```json
{
  "mcpServers": {
    "solis-studio": { "command": "C:/path/to/solis.exe", "args": ["mcp", "--live"] }
  }
}
```

Requests run on the UI thread through the same editor as the mouse: `get_scene` returns what is on screen, `Ctrl+Z` undoes agent edits, and `render_preview` returns an image once the viewport hits the target sample count. All 112 tools include full MCP `ToolAnnotations` (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`). Optional security controls: `SOLIS_API_KEY` / `SOLIS_LIVE_TOKEN` / `SOLIS_MCP_TOKEN` for constant-time `Authorization: Bearer` / `X-API-Key` authentication, and `SOLIS_RATE_LIMIT` (default `120` req/s) for token-bucket rate limiting. See [PRIVACY.md](PRIVACY.md) and [SECURITY.md](SECURITY.md).

<details>
<summary>All 109 live MCP tools (+ 3 offline stdio tools = 112 total)</summary>

| Group | Tools |
| --- | --- |
| Scene &amp; CSG (24) | `get_scene`, `add_primitive`, `add_profile`, `csg_op`, `csg_modifier`, `set_transform`, `set_material`, `delete_node`, `duplicate_node`, `join_nodes`, `separate_loose`, `set_origin`, `apply_material_preset`, `apply_light_preset`, `set_hdri`, `set_camera`, `set_view_mode`, `render_preview`, `export_glb`, `save_project`, `open_project`, `select`, `undo`, `redo` |
| Quad Modeling &amp; UV (16) | `add_poly_mesh`, `add_quad_profile`, `add_curve_sweep`, `poly_modifier`, `poly_extrude`, `poly_inset`, `poly_bevel`, `poly_loop_cut`, `poly_knife`, `poly_select_loop`, `poly_mark_seam`, `poly_subdivide`, `poly_merge`, `poly_transform_verts`, `unwrap_uv_seams`, `transform_uv_island` |
| Render, Light &amp; Post 2.0 (7) | `set_sky`, `add_light`, `edit_light`, `clear_lights`, `set_post_process`, `set_camera_lens`, `render_turntable` |
| Smart PBR &amp; 3D Paint (9) | `apply_smart_material`, `set_material_layers`, `bake_smart_textures`, `export_textured_glb`, `export_texture_pack`, `paint_pbr_dab`, `paint_fill_island`, `paint_sample`, `paint_clear_canvas` |
| Game Asset (5) | `decimate_mesh`, `unwrap_uv`, `bake_maps`, `run_asset_pipeline`, `export_game_asset` |
| Rig &amp; Anim 2.0 (15) | `auto_rig`, `move_rig_joint`, `skin_mesh`, `create_anim_clip`, `set_keyframe`, `edit_bone`, `pose_joint`, `key_pose`, `delete_keyframe`, `mirror_pose_or_clip`, `blend_clips`, `paint_skin_weights`, `set_rig_ui`, `set_anim_time`, `export_animated_glb` |
| Prefab &amp; IK (7) | `solve_ik`, `add_socket`, `attach_to_socket`, `detach_rig_socket`, `bake_anim_pack`, `generate_colliders`, `export_game_prefab` |
| Morphs &amp; Retarget (5) | `generate_blendshapes`, `set_morph_weights`, `import_glb_animations`, `retarget_animation`, `export_character_glb` |
| Physics &amp; Fluids (9) | `add_physics_body`, `fracture_node`, `add_cloth`, `add_soft_body`, `add_fluid_emitter`, `step_physics`, `play_physics`, `reset_physics`, `set_physics_world` |
| Sculpt &amp; Hair (7) | `sculpt_convert`, `sculpt_stroke`, `sculpt_remesh`, `hair_generate`, `hair_style`, `hair_shading`, `hair_undo` |
| World &amp; Level (5) | `generate_terrain`, `erode_terrain`, `scatter_props`, `generate_level_blockout`, `export_world_glb` |

</details>

---

## Known limitations

- **Materials:** Principled subset only (no subsurface, sheen, coat, thin film, anisotropic metals or participating media). Rough glass has no energy compensation.
- **Lighting &amp; camera:** up to 8 analytic Point/Spot/Directional lights, procedural Physical Sky + Sun, triangle emitters, and one equirectangular HDRI (no many-light tree or motion blur).
- **Hair:** tessellated into thin triangle tubes rather than traced as curves (17,100 strands &asymp; 2M triangles). No hair dynamics.
- **Fluids &amp; denoiser:** Final fluid resolution (121k particles) takes ~77 ms per 1/60 s frame on a 1660 Ti (Studio previews lower, headless uses Final). Denoiser is a viewport-grade A-Trous filter, not OIDN/OptiX.
- **Hardware coverage:** tested on Windows + GTX 1660 Ti (Vulkan). Linux and macOS release builds come from CI and are untested on real hardware.

<details>
<summary>Workspace architecture (11 crates)</summary>

- `solis_core`: scene model, glTF loader, SAH BVH, Sobol sampler, microfacet LUTs, HDRI CDF, hair BSDF reference, tonemapping, image metrics.
- `solis_gpu`: wgpu context, buffer packing, WGSL kernels (traversal, BSDFs, NEE + MIS, denoiser, display).
- `solis_model`: SDF / CSG modeller, surface-nets mesher, glTF writer.
- `solis_sculpt`: sparse brick SDF sculpting.
- `solis_hair`: grooms, children, styling, tube tessellation.
- `solis_phys`, `solis_fluid`: rigid bodies, fracture and `-colonly` hull decomposition; XPBD cloth; GPU MLS-MPM.
- `solis_rig`: auto-rigging, bone-heat skinning, LBS/DQS, 2-Bone &amp; FABRIK IK, Foot-Locking, sockets, morph targets, `.glb` clip import &amp; retargeting.
- `solis_gamedev`: QEM decimation, LSCM auto-UV, MikkTSpace tangents, GPU Normal/AO/Curvature &amp; Smart PBR baking, `.glb` export (game/animated/prefab/world).
- `solis_world`: FBM/ridged terrain, hydraulic &amp; thermal erosion, 4-channel biome splatmaps, procedural terrain PBR, Poisson-disk scatter, modular blockouts.
- `solis_app`: the `solis` executable: Studio, headless renderer, Cycles diff, CLI asset pipelines, MCP server and live bridge.

Workspace lints deny `unwrap` and `expect` outside tests.

</details>

## License &amp; Policies

Dual-licensed under **[AGPL-3.0-or-later](LICENSE)** or a **[Commercial License](COMMERCIAL_LICENSE.md)** for closed-source use. See **[Privacy Policy](PRIVACY.md)** and **[Security Policy](SECURITY.md)**. Studio HDRIs are CC0 from Poly Haven and downloaded by `tools/fetch_hdri.py` rather than stored in the repository.
