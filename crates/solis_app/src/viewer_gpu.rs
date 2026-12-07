//! Window surface and egui renderer glue for the viewer.

use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use solis_gpu::GpuContext;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::window::Window;

/// Window + swapchain.
pub struct Frame {
    pub window: Arc<Window>,
    pub surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
    pub ctx: GpuContext,
}

impl Frame {
    pub fn new(window: Arc<Window>) -> Result<Self> {
        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(window.clone())
            .context("cannot create surface")?;
        let ctx = GpuContext::with_instance(instance, Some(&surface))?;
        let size = window.inner_size();
        let caps = surface.get_capabilities(&ctx.adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .context("surface reports no formats")?;
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps
                .alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Auto),
            view_formats: vec![],
        };
        surface.configure(&ctx.device, &config);
        Ok(Self {
            window,
            surface,
            config,
            ctx,
        })
    }

    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.ctx.device, &self.config);
    }

    /// Next swapchain image, or `None` when the frame should be skipped.
    pub fn acquire(&self) -> Result<Option<(wgpu::SurfaceTexture, wgpu::TextureView)>> {
        match self.surface.get_current_texture() {
            Ok(f) => {
                let view = f.texture.create_view(&Default::default());
                Ok(Some((f, view)))
            }
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.ctx.device, &self.config);
                Ok(None)
            }
            Err(wgpu::SurfaceError::Timeout) => Ok(None),
            Err(e) => Err(anyhow!("surface error: {e}")),
        }
    }
}

/// egui context, winit input state and wgpu renderer.
pub struct UiRenderer {
    ctx: egui::Context,
    state: egui_winit::State,
    renderer: egui_wgpu::Renderer,
}

impl UiRenderer {
    pub fn new(frame: &Frame) -> Result<Self> {
        let ctx = egui::Context::default();
        let max_side = frame.ctx.device.limits().max_texture_dimension_2d as usize;
        let state = egui_winit::State::new(
            ctx.clone(),
            egui::ViewportId::ROOT,
            &frame.window,
            Some(frame.window.scale_factor() as f32),
            None,
            Some(max_side),
        );
        let renderer =
            egui_wgpu::Renderer::new(&frame.ctx.device, frame.config.format, None, 1, false);
        Ok(Self {
            ctx,
            state,
            renderer,
        })
    }

    pub fn ctx(&self) -> &egui::Context {
        &self.ctx
    }

    /// Feeds a window event to egui; true when egui consumed it.
    pub fn on_event(&mut self, window: &Window, event: &WindowEvent) -> bool {
        self.state.on_window_event(window, event).consumed
    }

    /// Runs one UI frame (`R::default()` if egui skipped the closure, which it never does).
    pub fn run<R: Default>(
        &mut self,
        window: &Window,
        build: impl FnOnce(&egui::Context) -> R,
    ) -> (egui::FullOutput, R) {
        let input = self.state.take_egui_input(window);
        let mut result = None;
        let mut build = Some(build);
        let out = self.ctx.run(input, |ctx| {
            if let Some(f) = build.take() {
                result = Some(f(ctx));
            }
        });
        self.state
            .handle_platform_output(window, out.platform_output.clone());
        (out, result.unwrap_or_default())
    }

    /// Records the egui draw on top of `view`; returns command buffers to submit first.
    pub fn paint(
        &mut self,
        frame: &Frame,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        out: egui::FullOutput,
    ) -> Vec<wgpu::CommandBuffer> {
        let (device, queue) = (&frame.ctx.device, &frame.ctx.queue);
        let jobs = self.ctx.tessellate(out.shapes, out.pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [frame.config.width, frame.config.height],
            pixels_per_point: out.pixels_per_point,
        };
        for (id, delta) in &out.textures_delta.set {
            self.renderer.update_texture(device, queue, *id, delta);
        }
        let cmds = self
            .renderer
            .update_buffers(device, queue, encoder, &jobs, &screen);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut pass = pass.forget_lifetime();
            self.renderer.render(&mut pass, &jobs, &screen);
        }
        for id in &out.textures_delta.free {
            self.renderer.free_texture(id);
        }
        cmds
    }
}
