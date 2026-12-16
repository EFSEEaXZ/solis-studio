//! Progressive GPU path tracer: one compute dispatch accumulates `spp` samples per pixel.

use anyhow::{Context, Result};
use bytemuck::Zeroable;
use solis_core::envmap::EnvMap;
use solis_core::scene::{Camera, Scene};
use wgpu::util::DeviceExt;

use crate::buffers::{
    create_accum, create_gbuf, make_bind_group, pack_env, EnvLayout, TraceBindings,
};
use crate::context::GpuContext;
use crate::gpu_types::{
    AnalyticLight, GpuAnalyticLights, GpuParams, SamplerKind, SkyConfig, MAX_ANALYTIC_LIGHTS,
    SKY_FLAG_PHYSICAL,
};
use crate::pack::pack_scene;
use crate::readback::{read_buffer, read_vec4};

/// Concatenated WGSL module (order matters: declarations first).
pub const SHADER: &str = concat!(
    include_str!("shaders/common.wgsl"),
    "\n",
    include_str!("shaders/sampler.wgsl"),
    "\n",
    include_str!("shaders/textures.wgsl"),
    "\n",
    include_str!("shaders/env.wgsl"),
    "\n",
    include_str!("shaders/bvh.wgsl"),
    "\n",
    include_str!("shaders/bsdf.wgsl"),
    "\n",
    include_str!("shaders/hair.wgsl"),
    "\n",
    include_str!("shaders/hair_path.wgsl"),
    "\n",
    include_str!("shaders/trace.wgsl"),
);
/// Storage buffers bound by the trace kernel.
const STORAGE_BUFFERS: u32 = 12;
const WORKGROUP: u32 = 8;

#[derive(Debug, Clone, Copy)]
pub struct SceneStats {
    pub triangles: usize,
    pub bvh_nodes: usize,
    pub lights: u32,
    pub textures: u32,
    pub texture_bytes: usize,
    pub bvh_build_ms: f64,
}

/// HDRI NEE probability: 0 without a sampleable map, 1 without triangle lights, else 0.5.
pub(crate) fn env_prob(sampleable: bool, light_count: u32) -> f32 {
    match (sampleable, light_count) {
        (false, _) => 0.0,
        (true, 0) => 1.0,
        (true, _) => 0.5,
    }
}

pub struct PathTracer {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    params_buf: wgpu::Buffer,
    /// triangles, nodes, materials, lights, attrs, tex_infos, texels, tables
    pub(crate) scene_bufs: [wgpu::Buffer; 8],
    accum: wgpu::Buffer,
    gbuf: wgpu::Buffer,
    env_buf: wgpu::Buffer,
    extra_lights_buf: wgpu::Buffer,
    extra_lights: GpuAnalyticLights,
    extra_lights_dirty: bool,
    pub(crate) env_layout: EnvLayout,
    counter: wgpu::Buffer,
    pub(crate) params: GpuParams,
    camera: Camera,
    samples: u32,
    seed: u32,
    ortho_half_h: Option<f32>,
    needs_clear: bool,
    pub(crate) stats: SceneStats,
}

pub(crate) fn storage(device: &wgpu::Device, label: &str, contents: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
    })
}

impl PathTracer {
    pub fn new(
        ctx: &GpuContext,
        scene: &Scene,
        width: u32,
        height: u32,
        max_bounces: u32,
    ) -> Result<Self> {
        let packed = pack_scene(scene)?;
        let device = &ctx.device;
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < STORAGE_BUFFERS {
            anyhow::bail!(
                "adapter allows {} storage buffers per stage, the tracer needs {STORAGE_BUFFERS}",
                limits.max_storage_buffers_per_shader_stage
            );
        }
        let texel_bytes = packed.texels.len() as u64 * 4;
        if texel_bytes > u64::from(limits.max_storage_buffer_binding_size) {
            anyhow::bail!(
                "textures need {texel_bytes} bytes, binding limit is {}",
                limits.max_storage_buffer_binding_size
            );
        }
        let pipeline = ctx.validated("trace pipeline", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("trace.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("trace"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        })?;
        let scene_bufs = [
            storage(device, "triangles", bytemuck::cast_slice(&packed.triangles)),
            storage(device, "bvh_nodes", bytemuck::cast_slice(&packed.nodes)),
            storage(device, "materials", bytemuck::cast_slice(&packed.materials)),
            storage(device, "lights", bytemuck::cast_slice(&packed.lights)),
            storage(device, "tri_attrs", bytemuck::cast_slice(&packed.attrs)),
            storage(device, "tex_infos", bytemuck::cast_slice(&packed.tex_infos)),
            storage(device, "texels", bytemuck::cast_slice(&packed.texels)),
            storage(device, "tables", bytemuck::cast_slice(&packed.tables)),
        ];
        let mut params = GpuParams::zeroed();
        params.width = width;
        params.height = height;
        // Cycles convention: max_bounces = 0 means direct lighting only, i.e. one
        // scattering vertex. The shader loop counts path vertices, hence +1
        // (measured: without it every Cornell region was 0.1-0.4% darker than Cycles).
        params.max_depth = max_bounces.saturating_add(1);
        params.env = scene.environment.to_array();
        params.light_count = packed.light_count;
        params.light_total_area = packed.light_area;
        params.spp = 1;
        params.sampler_kind = SamplerKind::Sobol.gpu_id();
        params.tex_count = packed.tex_count;
        params.env_strength = 1.0;
        params.env_rot_cos = 1.0;
        params.set_camera(&scene.camera);
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: std::mem::size_of::<GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (env_data, env_layout) = pack_env(None);
        let env_buf = storage(device, "env", bytemuck::cast_slice(&env_data));
        let extra_lights = GpuAnalyticLights::zeroed();
        let extra_lights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("extra_lights"),
            contents: bytemuck::bytes_of(&extra_lights),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let accum = create_accum(device, width, height);
        let gbuf = create_gbuf(device, width, height);
        let counter = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ray_counter"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = ctx.validated("trace bind group", || {
            make_bind_group(
                device,
                &pipeline,
                &TraceBindings {
                    params: &params_buf,
                    scene: &scene_bufs,
                    accum: &accum,
                    counter: &counter,
                    env: &env_buf,
                    gbuf: &gbuf,
                    extra_lights: &extra_lights_buf,
                },
            )
        })?;
        let stats = SceneStats {
            triangles: packed.triangles.len(),
            bvh_nodes: packed.nodes.len(),
            lights: packed.light_count,
            textures: packed.tex_count,
            texture_bytes: texel_bytes as usize,
            bvh_build_ms: packed.bvh_build_ms,
        };
        Ok(Self {
            pipeline,
            bind_group,
            params_buf,
            scene_bufs,
            accum,
            gbuf,
            env_buf,
            extra_lights_buf,
            extra_lights,
            extra_lights_dirty: false,
            env_layout,
            counter,
            params,
            camera: scene.camera,
            samples: 0,
            seed: 0,
            ortho_half_h: None,
            needs_clear: true,
            stats,
        })
    }

    pub(crate) fn rebind(&mut self, ctx: &GpuContext) -> Result<()> {
        self.bind_group = ctx.validated("trace bind group", || {
            make_bind_group(
                &ctx.device,
                &self.pipeline,
                &TraceBindings {
                    params: &self.params_buf,
                    scene: &self.scene_bufs,
                    accum: &self.accum,
                    counter: &self.counter,
                    env: &self.env_buf,
                    gbuf: &self.gbuf,
                    extra_lights: &self.extra_lights_buf,
                },
            )
        })?;
        Ok(())
    }

    pub fn stats(&self) -> SceneStats {
        self.stats
    }

    pub fn samples(&self) -> u32 {
        self.samples
    }

    pub fn size(&self) -> (u32, u32) {
        (self.params.width, self.params.height)
    }

    pub fn accum_buffer(&self) -> &wgpu::Buffer {
        &self.accum
    }

    /// Denoiser guide buffer (see `buffers::create_gbuf`).
    pub fn gbuf_buffer(&self) -> &wgpu::Buffer {
        &self.gbuf
    }

    pub fn camera(&self) -> Camera {
        self.camera
    }

    /// Restarts accumulation on the next `encode`.
    pub fn reset(&mut self) {
        self.needs_clear = true;
        self.samples = 0;
    }

    /// Decorrelates sample sequences between runs (noise-floor measurements).
    pub fn set_seed(&mut self, seed: u32) {
        self.seed = seed;
        self.reset();
    }

    /// Switches between PCG white noise and Owen-scrambled Sobol (restarts accumulation).
    pub fn set_sampler(&mut self, kind: SamplerKind) {
        self.params.sampler_kind = kind.gpu_id();
        self.reset();
    }

    pub fn set_camera(&mut self, cam: &Camera) {
        self.camera = *cam;
        self.params.set_camera(cam);
        if let Some(hh) = self.ortho_half_h {
            self.params.tan_half_fov = hh;
        }
        self.reset();
    }

    /// Switches viewport shading mode and GPU barycentric wireframe overlay.
    pub fn set_view_mode(&mut self, mode: crate::gpu_types::ViewMode, wireframe: bool) {
        let ortho = self.params.view_flags & crate::gpu_types::VIEW_FLAG_ORTHO;
        let wire = if wireframe {
            crate::gpu_types::VIEW_FLAG_WIREFRAME
        } else {
            0
        };
        let next = (mode.gpu_id() & 0xff) | wire | ortho;
        if self.params.view_flags != next {
            self.params.view_flags = next;
            self.reset();
        }
    }

    /// Enables orthographic projection with `Some(half_height_m)`, or perspective with `None`.
    pub fn set_ortho(&mut self, half_height: Option<f32>) {
        let hh = half_height.map(|v| v.max(1e-4));
        if self.ortho_half_h == hh {
            return;
        }
        self.ortho_half_h = hh;
        match hh {
            Some(v) => {
                self.params.view_flags |= crate::gpu_types::VIEW_FLAG_ORTHO;
                self.params.tan_half_fov = v;
            }
            None => {
                self.params.view_flags &= !crate::gpu_types::VIEW_FLAG_ORTHO;
                self.params.set_camera(&self.camera);
            }
        }
        self.reset();
    }

    /// Loads (or clears) the HDRI. Without one the scene's constant environment is used.
    pub fn set_environment(&mut self, ctx: &GpuContext, env: Option<&EnvMap>) -> Result<()> {
        let (data, layout) = pack_env(env);
        let bytes = data.len() as u64 * 4;
        let limit = u64::from(ctx.device.limits().max_storage_buffer_binding_size);
        if bytes > limit {
            anyhow::bail!("HDRI needs {bytes} bytes, binding limit is {limit}");
        }
        self.env_buf = storage(&ctx.device, "env", bytemuck::cast_slice(&data));
        self.env_layout = layout;
        self.params.env_w = layout.width;
        self.params.env_h = layout.height;
        self.params.env_marg_off = layout.marg_off;
        self.params.env_cond_off = layout.cond_off;
        self.params.env_prob = env_prob(layout.sampleable, self.params.light_count);
        self.rebind(ctx)?;
        self.reset();
        Ok(())
    }

    /// Blender Mapping-node Z rotation of the HDRI, degrees (restarts accumulation).
    pub fn set_env_rotation(&mut self, degrees: f32) {
        let (s, c) = degrees.to_radians().sin_cos();
        self.params.env_rot_sin = s;
        self.params.env_rot_cos = c;
        self.reset();
    }

    /// Background node strength (restarts accumulation).
    pub fn set_env_strength(&mut self, strength: f32) {
        self.params.env_strength = strength.max(0.0);
        self.reset();
    }

    pub fn has_env_map(&self) -> bool {
        self.env_layout.width > 0
    }

    /// Debug / MIS check: overrides the HDRI NEE probability (0 = BSDF sampling only).
    pub fn set_env_nee_prob(&mut self, p: f32) {
        if self.env_layout.sampleable {
            self.params.env_prob = p.clamp(0.0, 1.0);
            self.reset();
        }
    }

    /// Configures thin-lens Depth of Field (`aperture = 0` disables DoF / restores pinhole).
    pub fn set_dof(&mut self, aperture: f32, focus_dist: f32) {
        let a = aperture.max(0.0);
        let d = focus_dist.max(0.01);
        if (self.params.dof_aperture - a).abs() > 1e-6
            || (self.params.dof_focus_dist - d).abs() > 1e-4
        {
            self.params.dof_aperture = a;
            self.params.dof_focus_dist = d;
            self.reset();
        }
    }

    /// Clamps indirect bounce radiance to suppress fireflies (`0.0` = disabled / unbiased).
    pub fn set_firefly_clamp(&mut self, clamp: f32) {
        let c = clamp.max(0.0);
        if (self.params.firefly_clamp - c).abs() > 1e-4 {
            self.params.firefly_clamp = c;
            self.reset();
        }
    }

    /// Configures the procedural Rayleigh/Mie Physical Sky and Sun disk.
    pub fn set_physical_sky(&mut self, sky: SkyConfig) {
        let flags = if sky.enabled { SKY_FLAG_PHYSICAL } else { 0 };
        let dir = sky.sun_dir();
        let cos_h = sky.sun_cos_half();
        let rad = sky.sun_radiance();
        let turb = sky.turbidity.clamp(1.5, 8.0);
        if self.params.sky_flags != flags
            || self.params.sun_dir != dir
            || (self.params.sun_cos_half - cos_h).abs() > 1e-6
            || self.params.sun_radiance != rad
            || (self.params.sky_turbidity - turb).abs() > 1e-4
        {
            self.params.sky_flags = flags;
            self.params.sun_dir = dir;
            self.params.sun_cos_half = cos_h;
            self.params.sun_radiance = rad;
            self.params.sky_turbidity = turb;
            self.reset();
        }
    }

    /// Uploads up to `MAX_ANALYTIC_LIGHTS` analytic Point / Spot / Directional lights.
    pub fn set_analytic_lights(&mut self, lights: &[AnalyticLight]) {
        let mut next = GpuAnalyticLights::zeroed();
        let mut n = 0usize;
        for lt in lights {
            if !lt.enabled || lt.intensity <= 0.0 || n >= MAX_ANALYTIC_LIGHTS {
                continue;
            }
            next.lights[n] = lt.to_gpu();
            n += 1;
        }
        next.count = n as u32;
        if bytemuck::bytes_of(&self.extra_lights) != bytemuck::bytes_of(&next) {
            self.extra_lights = next;
            self.extra_lights_dirty = true;
            self.reset();
        }
    }

    pub fn resize(&mut self, ctx: &GpuContext, width: u32, height: u32) -> Result<()> {
        self.params.width = width.max(1);
        self.params.height = height.max(1);
        self.params.set_camera(&self.camera);
        if let Some(hh) = self.ortho_half_h {
            self.params.tan_half_fov = hh;
        }
        self.accum = create_accum(&ctx.device, self.params.width, self.params.height);
        self.gbuf = create_gbuf(&ctx.device, self.params.width, self.params.height);
        self.rebind(ctx)?;
        self.reset();
        Ok(())
    }

    /// Records one dispatch of `spp` samples per pixel (params upload happens at submit).
    pub fn encode(&mut self, ctx: &GpuContext, encoder: &mut wgpu::CommandEncoder, spp: u32) {
        let spp = spp.max(1);
        if self.needs_clear {
            encoder.clear_buffer(&self.accum, 0, None);
            encoder.clear_buffer(&self.gbuf, 0, None);
            self.samples = 0;
            self.needs_clear = false;
        }
        // Sobol needs the raw sample index; the seed only changes the scrambling.
        self.params.frame = self.samples;
        self.params.seed = self.seed;
        self.params.spp = spp;
        ctx.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
        if self.extra_lights_dirty {
            ctx.queue.write_buffer(
                &self.extra_lights_buf,
                0,
                bytemuck::bytes_of(&self.extra_lights),
            );
            self.extra_lights_dirty = false;
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("trace"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(
                self.params.width.div_ceil(WORKGROUP),
                self.params.height.div_ceil(WORKGROUP),
                1,
            );
        }
        self.samples += spp;
    }

    /// Submits one dispatch, waits, and returns the rays it traced.
    pub fn render_samples(&mut self, ctx: &GpuContext, spp: u32) -> Result<u64> {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        self.encode(ctx, &mut enc, spp);
        ctx.queue.submit([enc.finish()]);
        self.take_ray_count(ctx)
    }

    /// Reads and zeroes the GPU ray counter (blocking).
    pub fn take_ray_count(&self, ctx: &GpuContext) -> Result<u64> {
        let bytes = read_buffer(ctx, &self.counter, 4, true)?;
        let raw: [u8; 4] = bytes
            .get(..4)
            .and_then(|b| b.try_into().ok())
            .context("short ray counter readback")?;
        Ok(u64::from(u32::from_le_bytes(raw)))
    }

    /// Reads the accumulation buffer: rgb radiance sum, sample count in `w`.
    pub fn read_accum(&self, ctx: &GpuContext) -> Result<Vec<[f32; 4]>> {
        read_vec4(ctx, &self.accum)
    }
}
