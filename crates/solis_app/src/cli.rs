//! Hand-rolled argument parser (no clap: keeps the binary small).

use std::path::PathBuf;
use std::str::FromStr;

use anyhow::{anyhow, bail, Context, Result};
use solis_core::tonemap::ToneMap;
use solis_gpu::SamplerKind;

pub const USAGE: &str = "\
Solis Studio: GPU path tracer and 3D studio (wgpu + WGSL)

USAGE:
  solis [OPTIONS]                              interactive viewer
  solis --headless --samples N -o out.png      offline render (+ out.json stats)
  solis dump-scene [--scene cornell] -o scene.json
  solis export-glb [--scene lamp] -o scene.glb     scene (glTF, cornell, lamp) to binary glTF
  solis game-asset [--scene sculpt] -o asset.glb   decimate + UV + GPU bake + game-ready .glb
  solis texture-asset [--scene sculpt] -o out.glb  decimate + UV + GPU bake + Smart PBR + .glb
  solis rig-asset [--scene rig] -o anim.glb        auto-rig + bone-heat skin + starter clips + animated .glb
  solis prefab-asset [--scene rig] -o prefab.glb   full game prefab (Smart PBR + IK pack + sockets + -colonly)
  solis world-asset -o world.glb                   procedural terrain + erosion + biome PBR + blockout + scatter .glb
  solis morph-retarget -o char.glb                 facial blendshapes + cross-proportion retargeting + .glb
  solis sequence shot.json -o DIR              animated shot (camera path, physics, slow motion) to PNG frames
  solis diff ours.png reference.png -o diff.png [--compare side.png] [--stats diff.json] [--gain 4]
  solis mcp [--live]                           MCP server on stdio (render, scene_info, diff;
                                               --live adds the Studio tools of an open window)

OPTIONS:
  --scene NAME|PATH  built-in cornell, lamp, hero, fracture, cloth, fluid, sculpt, hair, rig or a .glb / .gltf file [default: cornell]
  --width W          image / window width                   [default: 512]
  --height H         image / window height                  [default: 512]
  --max-bounces D    path length limit                      [default: 12]
  --exposure EV      exposure in stops                      [default: 0]
  --tonemap MODE     aces | standard                        [default: aces]
  --samples N        headless samples per pixel             [default: 256]
  --spp-pass K       samples per GPU dispatch (headless)    [default: 4]
  --seed S           sample sequence seed (headless)        [default: 0]
  --sampler KIND     sobol | pcg                            [default: sobol]
  --exit-after N     viewer: save PNG and quit after N spp (smoke test)
  --pick X,Y         studio: ray-pick viewport pixel X,Y on the first frame
  --gizmo MODE       studio: move | rotate | scale              [default: move]
  --sculpt           studio: enter Sculpt mode on the node picked by --pick
  --live-mcp         studio: serve live MCP commands on 127.0.0.1 (solis mcp --live forwards)
  --live-port N      live bridge port                           [default: 7878]
  --sim-time T       simulate T seconds of physics first (fluids at Final res; --scene fluid --sim-time 0.21)
  --hdri PATH        equirectangular .hdr environment (replaces the scene background)
  --env-strength S   HDRI strength (Cycles Background strength)  [default: 1]
  --env-rotation DEG HDRI Z rotation (Blender Mapping node)     [default: 0]
  --denoise          viewer: start with the A-Trous denoiser on
  --env-nee-prob P   debug: HDRI next-event probability (0 = BSDF sampling only)
  --camera-pos X,Y,Z camera position override (scene units, Y-up)
  --camera-target X,Y,Z  camera look-at override
  --fov DEG          vertical field of view override

VIEWER: LMB orbit, RMB/MMB pan, wheel zoom, T tonemap, D denoiser, +/- exposure, R reset,
        P save PNG, Esc quit; inspector panel on the right
STUDIO: click selects; G/R/S move/rotate/scale gizmo; hold Ctrl while dragging to snap
        (0.1 grid, 15 deg, 0.1 scale); Shift+D duplicate; X / Del delete; F focus selection;
        H hide; Ctrl+Z / Ctrl+Y undo / redo; Ctrl+S save .solis, Ctrl+Shift+S save as,
        Ctrl+O open; drop .glb/.gltf (import), .hdr/.exr (HDRI) or .solis (open) on the
        window; inspector: material presets (Matte Plastic, Brushed Metal, Chrome, Clear
        Glass, Ceramic, Warm Wood) and lighting presets (Studio Soft, Studio Key+Rim,
        Product Bright); Space play / pause physics, Backspace reset simulation
SCULPT: Tab Object / Sculpt on a sculpt (Convert to sculpt in the panel); LMB drag strokes,
        Ctrl inverts, Shift smooths; [ ] radius; 1-8 brush; X / Y / Z symmetry;
        Ctrl+Z / Ctrl+Y undo / redo per stroke
HAIR:   select a head, Grow hair in the HAIR panel (presets, density, length, curl, clump,
        width); select the groom to comb, puff, smooth, resize, trim and shade it
";

#[derive(Debug, Clone, PartialEq)]
pub struct RenderOpts {
    pub scene: String,
    pub width: u32,
    pub height: u32,
    pub max_bounces: u32,
    pub exposure: f32,
    pub tonemap: ToneMap,
    pub sampler: SamplerKind,
    /// Viewer smoke test: save a PNG and quit after this many samples.
    pub exit_after: Option<u32>,
    pub hdri: Option<PathBuf>,
    pub env_strength: f32,
    pub env_rotation_deg: f32,
    pub denoise: bool,
    /// Debug: HDRI NEE probability override (MIS consistency checks).
    pub env_nee_prob: Option<f32>,
    /// Camera overrides (position, look-at target, vertical field of view).
    pub camera_pos: Option<[f32; 3]>,
    pub camera_target: Option<[f32; 3]>,
    pub fov_deg: Option<f32>,
    /// Studio: ray-pick the viewport pixel x,y on the first frame (scripted selection).
    pub pick: Option<[f32; 2]>,
    /// Studio: initial gizmo mode (move | rotate | scale).
    pub gizmo: String,
    /// Studio: enter Sculpt mode on the node selected by `pick`.
    pub sculpt: bool,
    /// Studio: serve the live MCP bridge on 127.0.0.1:`live_port`; `solis mcp`: forward to it.
    pub live_mcp: bool,
    pub live_port: u16,
    /// Pre-simulate this many seconds of physics (headless render / Studio start).
    pub sim_time: Option<f32>,
}

impl Default for RenderOpts {
    fn default() -> Self {
        Self {
            scene: "cornell".to_owned(),
            width: 512,
            height: 512,
            max_bounces: 12,
            exposure: 0.0,
            tonemap: ToneMap::Aces,
            sampler: SamplerKind::Sobol,
            exit_after: None,
            hdri: None,
            env_strength: 1.0,
            env_rotation_deg: 0.0,
            denoise: false,
            env_nee_prob: None,
            camera_pos: None,
            camera_target: None,
            fov_deg: None,
            pick: None,
            gizmo: "move".to_owned(),
            sculpt: false,
            live_mcp: false,
            live_port: crate::live::DEFAULT_PORT,
            sim_time: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeadlessOpts {
    pub samples: u32,
    pub spp_per_pass: u32,
    pub seed: u32,
    pub output: PathBuf,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DiffOpts {
    pub ours: PathBuf,
    pub reference: PathBuf,
    pub output: PathBuf,
    pub compare: Option<PathBuf>,
    pub stats: Option<PathBuf>,
    pub gain: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    View(RenderOpts),
    Headless(RenderOpts, HeadlessOpts),
    DumpScene(RenderOpts, PathBuf),
    ExportGlb(RenderOpts, PathBuf),
    GameAsset(RenderOpts, crate::gamedev_cmd::GameAssetOpts),
    TextureAsset(RenderOpts, crate::texture_cmd::TextureAssetOpts),
    RigAsset(RenderOpts, crate::rig_cmd::RigAssetOpts),
    PrefabAsset(RenderOpts, crate::prefab_cmd::PrefabAssetOpts),
    WorldAsset(RenderOpts, crate::world_cmd::WorldAssetOpts),
    MorphRetarget(RenderOpts, crate::morph_cmd::MorphRetargetOpts),
    /// Shot file and output directory of `solis sequence`.
    Sequence(PathBuf, PathBuf),
    Diff(DiffOpts),
    /// `Some(port)`: also forward the live Studio tools to the window on that port.
    Mcp(Option<u16>),
    Version,
    Help,
}

fn num<T: FromStr>(name: &str, s: &str) -> Result<T> {
    s.parse()
        .map_err(|_| anyhow!("{name}: invalid number '{s}'"))
}

/// Parses "x,y,z".
pub fn vec3(name: &str, s: &str) -> Result<[f32; 3]> {
    floats(name, s)
}

/// Parses N comma-separated numbers.
pub fn floats<const N: usize>(name: &str, s: &str) -> Result<[f32; N]> {
    let parts: Vec<f32> = s
        .split(',')
        .map(|p| num(name, p.trim()))
        .collect::<Result<_>>()?;
    parts
        .try_into()
        .map_err(|_| anyhow!("{name}: expected {N} comma-separated numbers, got '{s}'"))
}

pub fn parse<I: IntoIterator<Item = String>>(args: I) -> Result<Command> {
    let mut opts = RenderOpts::default();
    let mut headless = false;
    let mut samples = 256u32;
    let mut spp_pass = 4u32;
    let mut seed = 0u32;
    let mut gain = 4.0f32;
    let mut output: Option<PathBuf> = None;
    let mut compare: Option<PathBuf> = None;
    let mut stats: Option<PathBuf> = None;
    let mut node_name: Option<String> = None;
    let mut target_tris: usize = 3000;
    let mut lods: Vec<usize> = Vec::new();
    let mut resolution: u32 = 1024;
    let mut margin_px: u32 = 4;
    let mut ao_samples: u32 = 64;
    let mut maps_dir: Option<PathBuf> = None;
    let mut maps_sheet: Option<PathBuf> = None;
    let mut side_by_side: Option<PathBuf> = None;
    let mut preset_raw: Option<String> = None;
    let mut compare_preset_raw: Option<String> = None;
    let mut edge_wear = 1.0f32;
    let mut dirt = 1.0f32;
    let mut grunge = 1.0f32;
    let mut engine_target: Option<solis_gamedev::EngineTarget> = None;
    let mut rig_clip = solis_rig::StarterClip::Walk;
    let mut skin_mode = solis_rig::SkinMode::DualQuaternion;
    let mut contact_sheet: Option<PathBuf> = None;
    let mut weights_preview: Option<PathBuf> = None;
    let mut collider_preview: Option<PathBuf> = None;
    let mut collider_kind = solis_phys::ColliderKind::MultiHull;
    let mut max_hulls = 8usize;
    let mut max_verts = 32usize;
    let mut foot_lock = true;
    let mut ground_y = 0.0f32;
    let mut terrain_res = 192usize;
    let mut terrain_size = 64.0f32;
    let mut height_scale = 16.0f32;
    let mut tex_res = 512u32;
    let mut droplets = 60_000usize;
    let mut thermal_iters = 30usize;
    let mut blockout_raw: Option<String> = None;
    let mut preview: Option<PathBuf> = None;
    let mut head_sheet: Option<PathBuf> = None;
    let mut retarget_sheet: Option<PathBuf> = None;
    let mut posed_glb: Option<PathBuf> = None;
    let mut anim_dir: Option<PathBuf> = None;
    let mut gpu_instancing = true;
    let mut positional: Vec<String> = Vec::new();
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().with_context(|| format!("{name} expects a value"));
        match arg.as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "-V" | "--version" => return Ok(Command::Version),
            "--headless" => headless = true,
            "--scene" => opts.scene = value("--scene")?,
            "--width" | "-W" => opts.width = num("--width", &value("--width")?)?,
            "--height" | "-H" => opts.height = num("--height", &value("--height")?)?,
            "--max-bounces" => opts.max_bounces = num("--max-bounces", &value("--max-bounces")?)?,
            "--exposure" => opts.exposure = num("--exposure", &value("--exposure")?)?,
            "--samples" => samples = num("--samples", &value("--samples")?)?,
            "--spp-pass" => spp_pass = num("--spp-pass", &value("--spp-pass")?)?,
            "--seed" => seed = num("--seed", &value("--seed")?)?,
            "--exit-after" => opts.exit_after = Some(num("--exit-after", &value("--exit-after")?)?),
            "--gain" => gain = num("--gain", &value("--gain")?)?,
            "--hdri" => opts.hdri = Some(PathBuf::from(value("--hdri")?)),
            "--env-strength" => {
                opts.env_strength = num("--env-strength", &value("--env-strength")?)?
            }
            "--env-rotation" => {
                opts.env_rotation_deg = num("--env-rotation", &value("--env-rotation")?)?;
            }
            "--denoise" => opts.denoise = true,
            "--env-nee-prob" => {
                opts.env_nee_prob = Some(num("--env-nee-prob", &value("--env-nee-prob")?)?);
            }
            "--camera-pos" => {
                opts.camera_pos = Some(vec3("--camera-pos", &value("--camera-pos")?)?)
            }
            "--camera-target" => {
                opts.camera_target = Some(vec3("--camera-target", &value("--camera-target")?)?);
            }
            "--fov" => opts.fov_deg = Some(num("--fov", &value("--fov")?)?),
            "--pick" => opts.pick = Some(floats("--pick", &value("--pick")?)?),
            "--gizmo" => opts.gizmo = value("--gizmo")?,
            "--sculpt" => opts.sculpt = true,
            "--live-mcp" | "--live" => opts.live_mcp = true,
            "--live-port" => opts.live_port = num("--live-port", &value("--live-port")?)?,
            "--sim-time" => opts.sim_time = Some(num("--sim-time", &value("--sim-time")?)?),
            "--tonemap" => {
                let v = value("--tonemap")?;
                opts.tonemap =
                    ToneMap::parse(&v).with_context(|| format!("unknown tonemap '{v}'"))?;
            }
            "--sampler" => {
                let v = value("--sampler")?;
                opts.sampler =
                    SamplerKind::parse(&v).with_context(|| format!("unknown sampler '{v}'"))?;
            }
            "-o" | "--output" => output = Some(PathBuf::from(value("-o")?)),
            "--compare" => compare = Some(PathBuf::from(value("--compare")?)),
            "--stats" => stats = Some(PathBuf::from(value("--stats")?)),
            "--node" => node_name = Some(value("--node")?),
            "--target-tris" => target_tris = num("--target-tris", &value("--target-tris")?)?,
            "--lods" => {
                let s = value("--lods")?;
                lods = s
                    .split(',')
                    .filter(|p| !p.trim().is_empty())
                    .map(|p| num("--lods", p.trim()))
                    .collect::<Result<_>>()?;
            }
            "--resolution" => resolution = num("--resolution", &value("--resolution")?)?,
            "--margin" => margin_px = num("--margin", &value("--margin")?)?,
            "--ao-samples" => ao_samples = num("--ao-samples", &value("--ao-samples")?)?,
            "--maps-dir" => maps_dir = Some(PathBuf::from(value("--maps-dir")?)),
            "--maps-sheet" => maps_sheet = Some(PathBuf::from(value("--maps-sheet")?)),
            "--side-by-side" => side_by_side = Some(PathBuf::from(value("--side-by-side")?)),
            "--preset" => preset_raw = Some(value("--preset")?),
            "--compare-preset" => compare_preset_raw = Some(value("--compare-preset")?),
            "--edge-wear" => edge_wear = num("--edge-wear", &value("--edge-wear")?)?,
            "--engine" => {
                let v = value("--engine")?;
                engine_target = Some(
                    solis_gamedev::EngineTarget::parse(&v)
                        .with_context(|| format!("unknown engine '{v}' (godot|unity|unreal)"))?,
                );
            }
            "--dirt" => dirt = num("--dirt", &value("--dirt")?)?,
            "--grunge" => grunge = num("--grunge", &value("--grunge")?)?,
            "--clip" => {
                let v = value("--clip")?;
                rig_clip = solis_rig::StarterClip::parse(&v)
                    .with_context(|| format!("unknown clip '{v}' (idle|walk|wave)"))?;
            }
            "--skin-mode" => {
                let v = value("--skin-mode")?;
                skin_mode = solis_rig::SkinMode::parse(&v)
                    .with_context(|| format!("unknown skin mode '{v}' (lbs|dqs)"))?;
            }
            "--contact-sheet" => contact_sheet = Some(PathBuf::from(value("--contact-sheet")?)),
            "--weights-preview" => {
                weights_preview = Some(PathBuf::from(value("--weights-preview")?))
            }
            "--collider-preview" => {
                collider_preview = Some(PathBuf::from(value("--collider-preview")?))
            }
            "--collider-mode" => {
                let v = value("--collider-mode")?;
                collider_kind = solis_phys::ColliderKind::parse(&v)
                    .with_context(|| format!("unknown collider mode '{v}'"))?;
            }
            "--hulls" => max_hulls = num("--hulls", &value("--hulls")?)?,
            "--max-verts" => max_verts = num("--max-verts", &value("--max-verts")?)?,
            "--foot-lock" => foot_lock = true,
            "--no-foot-lock" => foot_lock = false,
            "--ground-y" => ground_y = num("--ground-y", &value("--ground-y")?)?,
            "--terrain-res" => terrain_res = num("--terrain-res", &value("--terrain-res")?)?,
            "--terrain-size" => terrain_size = num("--terrain-size", &value("--terrain-size")?)?,
            "--height-scale" => height_scale = num("--height-scale", &value("--height-scale")?)?,
            "--tex-res" => tex_res = num("--tex-res", &value("--tex-res")?)?,
            "--droplets" => droplets = num("--droplets", &value("--droplets")?)?,
            "--thermal" => thermal_iters = num("--thermal", &value("--thermal")?)?,
            "--blockout" => blockout_raw = Some(value("--blockout")?),
            "--preview" => preview = Some(PathBuf::from(value("--preview")?)),
            "--head-sheet" => head_sheet = Some(PathBuf::from(value("--head-sheet")?)),
            "--retarget-sheet" => retarget_sheet = Some(PathBuf::from(value("--retarget-sheet")?)),
            "--posed-glb" => posed_glb = Some(PathBuf::from(value("--posed-glb")?)),
            "--anim-dir" => anim_dir = Some(PathBuf::from(value("--anim-dir")?)),
            "--no-instancing" => gpu_instancing = false,
            s if s.starts_with('-') => bail!("unknown option '{s}'\n\n{USAGE}"),
            s => positional.push(s.to_owned()),
        }
    }
    if opts.width == 0 || opts.height == 0 {
        bail!("width and height must be > 0");
    }
    match positional.first().map(String::as_str) {
        Some("dump-scene") => {
            let out = output.context("dump-scene needs -o scene.json")?;
            Ok(Command::DumpScene(opts, out))
        }
        Some("export-glb") => {
            let out = output.context("export-glb needs -o scene.glb")?;
            Ok(Command::ExportGlb(opts, out))
        }
        Some("game-asset") => {
            let out = output.context("game-asset needs -o asset.glb")?;
            Ok(Command::GameAsset(
                opts,
                crate::gamedev_cmd::GameAssetOpts {
                    node: node_name,
                    target_tris,
                    lods,
                    resolution,
                    margin_px,
                    ao_samples,
                    samples: samples.max(1),
                    output: out,
                    maps_dir,
                    side_by_side,
                },
            ))
        }
        Some("texture-asset") => {
            let out = output.context("texture-asset needs -o asset.glb")?;
            let preset = match preset_raw.as_deref() {
                Some(v) => solis_gamedev::SmartPreset::parse(v).with_context(|| {
                    format!("unknown smart preset '{v}' (worn_steel|mossy_stone|painted_armor|stylized_wood|organic_leather)")
                })?,
                None => solis_gamedev::SmartPreset::WornSteel,
            };
            let compare_preset = match compare_preset_raw.as_deref() {
                Some(v) => Some(solis_gamedev::SmartPreset::parse(v).with_context(|| {
                    format!("unknown compare preset '{v}' (worn_steel|mossy_stone|painted_armor|stylized_wood|organic_leather)")
                })?),
                None => None,
            };
            Ok(Command::TextureAsset(
                opts,
                crate::texture_cmd::TextureAssetOpts {
                    node: node_name,
                    target_tris,
                    resolution,
                    margin_px,
                    ao_samples,
                    samples: samples.max(1),
                    preset,
                    compare_preset,
                    edge_wear,
                    dirt,
                    grunge,
                    output: out,
                    maps_dir,
                    maps_sheet,
                    side_by_side,
                    engine: engine_target,
                },
            ))
        }
        Some("rig-asset") => {
            let out = output.context("rig-asset needs -o animated.glb")?;
            let rig_preset = match preset_raw.as_deref() {
                Some(v) => solis_rig::RigPreset::parse(v).with_context(|| {
                    format!("unknown rig preset '{v}' (humanoid|quadruped|chain)")
                })?,
                None => solis_rig::RigPreset::Humanoid,
            };
            Ok(Command::RigAsset(
                opts,
                crate::rig_cmd::RigAssetOpts {
                    node: node_name,
                    preset: rig_preset,
                    clip: rig_clip,
                    skin_mode,
                    samples: samples.max(1),
                    output: out,
                    contact_sheet,
                    weights_preview,
                },
            ))
        }
        Some("prefab-asset") => {
            let out = output.context("prefab-asset needs -o prefab.glb")?;
            let smart_preset = match preset_raw.as_deref() {
                Some(v) => solis_gamedev::SmartPreset::parse(v)
                    .with_context(|| format!("unknown smart preset '{v}'"))?,
                None => solis_gamedev::SmartPreset::WornSteel,
            };
            Ok(Command::PrefabAsset(
                opts,
                crate::prefab_cmd::PrefabAssetOpts {
                    node: node_name,
                    smart_preset,
                    collider_kind,
                    max_hulls: max_hulls.clamp(2, 16),
                    max_verts: max_verts.clamp(8, 128),
                    foot_lock,
                    ground_y,
                    resolution,
                    samples: samples.max(1),
                    output: out,
                    contact_sheet,
                    collider_preview,
                    posed_glb,
                    anim_dir,
                },
            ))
        }
        Some("world-asset") => {
            let out = output.context("world-asset needs -o world.glb")?;
            let biome = match preset_raw.as_deref() {
                Some(v) => solis_world::BiomePreset::parse(v).with_context(|| {
                    format!(
                        "unknown biome preset '{v}' (alpine|canyon|highland|volcanic|archipelago)"
                    )
                })?,
                None => solis_world::BiomePreset::Alpine,
            };
            let blockout = match blockout_raw.as_deref() {
                Some(v) => solis_world::BlockoutPreset::parse(v).with_context(|| {
                    format!("unknown blockout preset '{v}' (arena|dungeon|ruins)")
                })?,
                None => solis_world::BlockoutPreset::Arena,
            };
            Ok(Command::WorldAsset(
                opts,
                crate::world_cmd::WorldAssetOpts {
                    biome,
                    blockout,
                    seed: u64::from(seed).max(1),
                    terrain_res: terrain_res.clamp(16, 512),
                    terrain_size: terrain_size.max(8.0),
                    height_scale: height_scale.max(1.0),
                    tex_res: tex_res.clamp(64, 2048),
                    droplets,
                    thermal_iters,
                    samples: samples.max(1),
                    output: out,
                    preview,
                    maps_sheet,
                    maps_dir,
                    gpu_instancing,
                    anim_dir,
                },
            ))
        }
        Some("morph-retarget") => {
            let out = output.context("morph-retarget needs -o char.glb")?;
            Ok(Command::MorphRetarget(
                opts,
                crate::morph_cmd::MorphRetargetOpts {
                    samples: samples.max(1),
                    output: out,
                    head_sheet,
                    retarget_sheet,
                    posed_glb,
                    anim_dir,
                },
            ))
        }
        Some("sequence") => {
            let [_, shot] = positional.as_slice() else {
                bail!("sequence expects a shot file\n\n{USAGE}");
            };
            let out = output.context("sequence needs -o DIR")?;
            Ok(Command::Sequence(PathBuf::from(shot), out))
        }
        Some("diff") => {
            let [_, ours, reference] = positional.as_slice() else {
                bail!("diff expects two images\n\n{USAGE}");
            };
            Ok(Command::Diff(DiffOpts {
                ours: PathBuf::from(ours),
                reference: PathBuf::from(reference),
                output: output.context("diff needs -o diff.png")?,
                compare,
                stats,
                gain,
            }))
        }
        Some("mcp") => Ok(Command::Mcp(opts.live_mcp.then_some(opts.live_port))),
        Some(other) => bail!("unknown command '{other}'\n\n{USAGE}"),
        None if headless => Ok(Command::Headless(
            opts,
            HeadlessOpts {
                samples: samples.max(1),
                spp_per_pass: spp_pass.clamp(1, 1024),
                seed,
                output: output.unwrap_or_else(|| PathBuf::from("out.png")),
            },
        )),
        None => Ok(Command::View(opts)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn parses_headless() {
        let cmd = parse(args(
            "--headless --samples 64 -o x.png --tonemap standard --sampler pcg",
        ))
        .unwrap();
        let Command::Headless(o, h) = cmd else {
            panic!("expected headless");
        };
        assert_eq!(h.samples, 64);
        assert_eq!(h.output, PathBuf::from("x.png"));
        assert_eq!(o.tonemap, ToneMap::Standard);
        assert_eq!(o.sampler, SamplerKind::Pcg);
        let Command::Headless(o, _) = parse(args(
            "--headless --hdri a.hdr --env-rotation 90 --env-strength 2",
        ))
        .unwrap() else {
            panic!("expected headless");
        };
        assert_eq!(o.hdri, Some(PathBuf::from("a.hdr")));
        assert_eq!(o.env_rotation_deg, 90.0);
        assert_eq!(o.env_strength, 2.0);
        let Command::View(o) =
            parse(args("--camera-pos 1,2,3 --camera-target 0,0.5,0 --fov 30")).unwrap()
        else {
            panic!("expected view");
        };
        assert_eq!(o.camera_pos, Some([1.0, 2.0, 3.0]));
        assert_eq!(o.camera_target, Some([0.0, 0.5, 0.0]));
        assert_eq!(o.fov_deg, Some(30.0));
        assert!(parse(args("--camera-pos 1,2")).is_err());
        assert_eq!(parse(args("mcp")).unwrap(), Command::Mcp(None));
        assert_eq!(parse(args("mcp --live")).unwrap(), Command::Mcp(Some(7878)));
    }

    #[test]
    fn parses_diff() {
        let cmd = parse(args("diff a.png b.png -o d.png --gain 8")).unwrap();
        let Command::Diff(d) = cmd else {
            panic!("expected diff");
        };
        assert_eq!(d.ours, PathBuf::from("a.png"));
        assert_eq!(d.gain, 8.0);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(parse(args("--width")).is_err());
        assert!(parse(args("--width abc")).is_err());
        assert!(parse(args("--bogus")).is_err());
        assert!(parse(args("--sampler halton")).is_err());
        assert!(parse(args("diff a.png")).is_err());
        assert_eq!(
            parse(args("")).unwrap(),
            Command::View(RenderOpts::default())
        );
    }
}
