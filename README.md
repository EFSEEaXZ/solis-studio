<div align="center">

<img src="docs/images/banner.jpg" alt="Solis Studio" width="100%" />

<h3>GPU path tracer and 3D studio in a single Rust executable.</h3>

<p>
  Model, sculpt, groom, simulate and render, with a live MCP bridge that lets an agent edit the scene you have open.
</p>

<p>
  <a href="https://github.com/EFSEEaXZ/solis-studio/releases/latest"><img src="https://img.shields.io/badge/release-v1.0.0-d4a359?style=flat-square&labelColor=111113&logo=github&logoColor=ffffff" alt="Release v1.0.0" /></a>
  <img src="https://img.shields.io/badge/binary-15.4%20MiB-1c1c20?style=flat-square&labelColor=111113&logo=rust&logoColor=d4a359" alt="15.4 MiB Rust binary" />
  <img src="https://img.shields.io/badge/gpu-WGSL%20%C2%B7%20wgpu-1c1c20?style=flat-square&labelColor=111113&logo=vulkan&logoColor=d4a359" alt="WGSL wgpu" />
  <a href="#mcp"><img src="https://img.shields.io/badge/agents-Live%20MCP-1c1c20?style=flat-square&labelColor=111113&logo=modelcontextprotocol&logoColor=d4a359" alt="Live MCP" /></a>
  <a href="COMMERCIAL_LICENSE.md"><img src="https://img.shields.io/badge/license-AGPL--3.0%20%2F%20Commercial-1c1c20?style=flat-square&labelColor=111113" alt="Dual License" /></a>
</p>

<p>
  <a href="#quick-start">Download</a> &nbsp;&middot;&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;&middot;&nbsp;
  <a href="#solis-forma-and-blender">Comparison</a> &nbsp;&middot;&nbsp;
  <a href="#mcp">MCP</a> &nbsp;&middot;&nbsp;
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
      <p><img src="https://img.shields.io/badge/Studio-Interactive%20Viewport-1c1c20?style=flat-square&labelColor=111113&logo=rust&logoColor=d4a359" alt="Interactive Studio" /></p>
      Transform gizmo, full undo/redo, Blender hotkeys, <code>.solis</code> projects, drag-and-drop glTF and HDRI loading, material &amp; lighting presets, and five built-in demos.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <p><img src="https://img.shields.io/badge/Modelling-CSG%20%26%20SDF%20Sculpt-1c1c20?style=flat-square&labelColor=111113" alt="Modelling and Sculpt" /></p>
      Parametric SDF/CSG primitives with round and chamfer booleans, binary glTF export, sparse brick SDF sculpting with eight brushes, XYZ symmetry and incremental remeshing.
    </td>
    <td width="50%" valign="top">
      <p><img src="https://img.shields.io/badge/Simulation-Hair%20%26%20GPU%20Physics-1c1c20?style=flat-square&labelColor=111113" alt="Hair and Physics" /></p>
      Scalp-masked hair grooms with clumped children and five styling brushes. Rigid bodies with Voronoi fracture, XPBD cloth &amp; soft bodies, and GPU MLS-MPM water and sand.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <p><img src="https://img.shields.io/badge/Agents-Live%20MCP%20Bridge-1c1c20?style=flat-square&labelColor=111113&logo=modelcontextprotocol&logoColor=d4a359" alt="Live MCP Bridge" /></p>
      Headless stdio MCP server for offline renders, plus a live bridge into the open Studio window sharing the exact same undo stack as the mouse (<code>Ctrl+Z</code> undoes agent edits).
    </td>
    <td width="50%" valign="top">
      <p><img src="https://img.shields.io/badge/Ownership-100%25%20Yours-d4a359?style=flat-square&labelColor=111113" alt="100% Yours" /></p>
      Every render, <code>.glb</code>, <code>.solis</code> project, sculpt, groom and simulation belongs <strong>100% to you</strong>: commercial or not, zero royalties, no attribution required. AGPL covers source code only.
    </td>
  </tr>
</table>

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
| Built for | rendering &amp; scene building, people + agents | agent-driven modelling | general 3D production |
| Agent interface | MCP (offline + live bridge into open editor) | MCP server, Forma-Pipe | Python (`bpy`) scripts |
| Renderer | GPU path tracer, validated against Cycles | CPU preview renderer | Cycles, EEVEE |
| Shared editor | yes, single undo history | no (headless) | no (separate process) |
| Sculpt, hair, physics | SDF sculpt, hair grooms, rigid, cloth, fluids | not covered | full suite |
| Distribution | single executable, **15.4 MiB** | single executable, ~1.7 MB | full install |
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
solis --scene hair                       # character bust with a hair groom
solis --headless --scene hero --hdri assets/hdri/brown_photostudio_02_2k.hdr --samples 1024 -o hero.png
solis --headless --scene fracture --sim-time 0.68 --samples 512 -o fracture.png
solis export-glb --scene lamp -o lamp.glb
```

Built-in scenes: `cornell`, `lamp`, `hero`, `fracture`, `cloth`, `fluid`, `sculpt`, `hair`, `banner`, `logo`, or any `.glb` / `.gltf` file. Run `solis --help` for all flags and hotkeys, or `solis sequence shot.json -o frames/` for Bezier camera paths and true slow-motion physics renders (`time_scale = 0.25` at 60 fps steps physics at 240 Hz). `tools/release_images.py` reproduces the banner and gallery above.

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

Requests run on the UI thread through the same editor as the mouse: `get_scene` returns what is on screen, `Ctrl+Z` undoes agent edits, and `render_preview` returns an image once the viewport hits the target sample count.

<details>
<summary>All 26 live MCP tools</summary>

| Group | Tools |
| --- | --- |
| Scene | `get_scene`, `add_primitive`, `csg_op`, `set_transform`, `set_material`, `set_hdri`, `set_camera`, `select`, `undo`, `redo`, `render_preview`, `export_glb` |
| Physics | `add_physics_body`, `fracture_node`, `add_cloth`, `add_soft_body`, `add_fluid_emitter`, `step_physics`, `play_physics`, `reset_physics` |
| Sculpt | `sculpt_convert`, `sculpt_stroke`, `sculpt_remesh` |
| Hair | `hair_generate`, `hair_style`, `hair_shading`, `hair_undo` |

</details>

---

## Known limitations

- **Materials:** Principled subset only (no subsurface, sheen, coat, thin film, anisotropic metals or participating media). Rough glass has no energy compensation.
- **Lighting &amp; camera:** triangle emitters and one equirectangular HDRI (no point/spot/sun lights, no light tree). Pinhole camera only (no DoF or motion blur).
- **Hair:** tessellated into thin triangle tubes rather than traced as curves (17,100 strands &asymp; 2M triangles). No hair dynamics.
- **Fluids &amp; denoiser:** Final fluid resolution (121k particles) takes ~77 ms per 1/60 s frame on a 1660 Ti (Studio previews lower, headless uses Final). Denoiser is a viewport-grade A-Trous filter, not OIDN/OptiX.
- **Hardware coverage:** tested on Windows + GTX 1660 Ti (Vulkan). Linux and macOS release builds come from CI and are untested on real hardware.

<details>
<summary>Workspace architecture</summary>

- `solis_core`: scene model, glTF loader, SAH BVH, Sobol sampler, microfacet LUTs, HDRI CDF, hair BSDF reference, tonemapping, image metrics.
- `solis_gpu`: wgpu context, buffer packing, WGSL kernels (traversal, BSDFs, NEE + MIS, denoiser, display).
- `solis_model`: SDF / CSG modeller, surface-nets mesher, glTF writer.
- `solis_sculpt`: sparse brick SDF sculpting.
- `solis_hair`: grooms, children, styling, tube tessellation.
- `solis_phys`, `solis_fluid`: rigid bodies and fracture; XPBD cloth; GPU MLS-MPM.
- `solis_app`: the `solis` executable: Studio, headless renderer, Cycles diff, MCP server and live bridge.

Workspace lints deny `unwrap` and `expect` outside tests.

</details>

## License

Dual-licensed under **[AGPL-3.0-or-later](LICENSE)** or a **[Commercial License](COMMERCIAL_LICENSE.md)** for closed-source use. Studio HDRIs are CC0 from Poly Haven and downloaded by `tools/fetch_hdri.py` rather than stored in the repository.
