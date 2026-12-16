//! Solis Studio window: winit, orbit camera, progressive accumulation, optional A-Trous
//! denoiser, the egui inspector on the right and the editor (ray pick, gizmo, live edits).

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use solis_core::glam::Vec2;
use solis_core::scene::Scene;
use solis_gpu::{Denoiser, Display, PathTracer, ViewMode};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::ModifiersState;
use winit::window::{Window, WindowId};

use crate::cli::RenderOpts;
use crate::create_panel::CreateState;
use crate::editor::Editor;
use crate::inspector::{self, Settings, Stats};
use crate::orbit::Orbit;
use crate::scenes::{apply_env, load_studio_scene};
use crate::viewer_gpu::{Frame, UiRenderer};

#[path = "viewer_files.rs"]
mod files;
#[path = "camera_focus.rs"]
mod focus;
#[path = "viewer_input.rs"]
mod input;
#[path = "viewer_live.rs"]
mod live_bridge;
#[path = "viewer_sculpt.rs"]
mod sculpt_input;

pub fn run(opts: RenderOpts) -> Result<()> {
    let (scene, csg) = load_studio_scene(&opts)?;
    let event_loop = EventLoop::new().context("cannot create event loop")?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        opts,
        scene,
        csg,
        state: None,
        error: None,
    };
    event_loop.run_app(&mut app).context("event loop failed")?;
    app.error.map_or(Ok(()), Err)
}

struct App {
    opts: RenderOpts,
    scene: Scene,
    csg: Vec<Option<solis_model::Csg>>,
    state: Option<State>,
    error: Option<anyhow::Error>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        match State::new(el, &self.opts, &self.scene, &self.csg) {
            Ok(s) => self.state = Some(s),
            Err(e) => {
                self.error = Some(e);
                el.exit();
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        if let Err(e) = state.handle(el, event) {
            self.error = Some(e);
            el.exit();
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(s) = &self.state {
            s.gpu.window.request_redraw();
        }
    }
}

struct State {
    gpu: Frame,
    ui: UiRenderer,
    tracer: PathTracer,
    display: Display,
    denoiser: Denoiser,
    orbit: Orbit,
    home: Orbit,
    focus: Option<focus::Focus>,
    settings: Settings,
    applied: Settings,
    stats: Stats,
    editor: Editor,
    create: CreateState,
    files: files::Files,
    cursor: Option<(f64, f64)>,
    /// LMB press position when it did not grab a gizmo handle (click or orbit).
    press: Option<Vec2>,
    travel: f32,
    panning: bool,
    painting_mask: bool,
    mods: ModifiersState,
    /// `--pick`: viewport pixel to ray-pick on the first frame.
    pending_pick: Option<Vec2>,
    /// `--live-mcp`: requests from the TCP bridge and previews waiting for samples.
    live: Option<std::sync::mpsc::Receiver<crate::live::Request>>,
    previews: Vec<live_bridge::Preview>,
    turntable: Option<live_bridge::TurntableJob>,
    clock: Instant,
    pixel_samples: f64,
    exit_after: Option<u32>,
}

impl State {
    fn new(
        el: &ActiveEventLoop,
        opts: &RenderOpts,
        scene: &Scene,
        csg: &[Option<solis_model::Csg>],
    ) -> Result<Self> {
        let attrs = Window::default_attributes()
            .with_title("Solis Studio")
            .with_inner_size(PhysicalSize::new(opts.width, opts.height));
        let window = Arc::new(el.create_window(attrs).context("cannot create window")?);
        let gpu = Frame::new(window)?;
        let ui = UiRenderer::new(&gpu)?;
        inspector::apply_theme(ui.ctx());
        let (w, h) = gpu.size();
        let vw = viewport_width(w, gpu.window.scale_factor() as f32);
        let mut tracer = PathTracer::new(&gpu.ctx, scene, vw, h, opts.max_bounces)?;
        tracer.set_sampler(opts.sampler);
        apply_env(&gpu.ctx, &mut tracer, opts)?;
        let denoiser = Denoiser::new(&gpu.ctx, &tracer, 4)?;
        let source = if opts.denoise {
            denoiser.output()
        } else {
            tracer.accum_buffer()
        };
        let mut display = Display::new(
            &gpu.ctx,
            gpu.config.format,
            source,
            (vw, h),
            !gpu.config.format.is_srgb(),
        )?;
        display.set_tonemap(opts.exposure, opts.tonemap);
        let settings = Settings {
            exposure: opts.exposure,
            tonemap: opts.tonemap,
            env_rotation: opts.env_rotation_deg.rem_euclid(360.0),
            env_strength: opts.env_strength,
            denoise: opts.denoise,
            dn_iterations: denoiser.iterations(),
            view_mode: ViewMode::PathTraced,
            wireframe: false,
            tab: inspector::WorkspaceTab::Scene,
        };
        let stats = Stats {
            triangles: tracer.stats().triangles,
            adapter: gpu.ctx.adapter_label(),
            hdri: opts
                .hdri
                .as_ref()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned()),
            ..Stats::default()
        };
        let orbit = Orbit::from_camera(&scene.camera);
        let mut editor = Editor::with_csg(scene.clone(), csg);
        editor.phys.fluid.gpu = Some(crate::physics_fluid::GpuHandle::new(&gpu.ctx));
        crate::demo_fracture::setup_editor(opts, &mut editor);
        let live = if opts.live_mcp {
            let (rx, port) = crate::live::spawn_listener(opts.live_port)?;
            eprintln!("live MCP: listening on 127.0.0.1:{port}");
            Some(rx)
        } else {
            None
        };
        editor.mode = crate::gizmo::Mode::parse(&opts.gizmo).unwrap_or_default();
        Ok(Self {
            gpu,
            ui,
            tracer,
            display,
            denoiser,
            orbit,
            home: orbit,
            focus: None,
            applied: settings.clone(),
            settings,
            stats,
            editor,
            create: CreateState::default(),
            files: files::Files::new(opts),
            cursor: None,
            press: None,
            travel: 0.0,
            panning: false,
            painting_mask: false,
            mods: ModifiersState::empty(),
            pending_pick: opts.pick.map(Vec2::from),
            live,
            previews: Vec::new(),
            turntable: None,
            clock: Instant::now(),
            pixel_samples: 0.0,
            exit_after: opts.exit_after,
        })
    }

    fn handle(&mut self, el: &ActiveEventLoop, event: WindowEvent) -> Result<()> {
        let consumed = self.ui.on_event(&self.gpu.window, &event);
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(size) => self.gpu.resize(size),
            WindowEvent::RedrawRequested => {
                self.frame()?;
                if self.exit_after.is_some_and(|n| self.tracer.samples() >= n) {
                    self.save_png()?;
                    el.exit();
                }
            }
            WindowEvent::ModifiersChanged(m) => self.mods = m.state(),
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button,
                ..
            } => self.mouse_button(false, button),
            WindowEvent::CursorMoved { position, .. } => self.cursor_moved(position.x, position.y),
            WindowEvent::DroppedFile(path) => self.dropped(path)?,
            _ if consumed => {}
            WindowEvent::MouseInput { button, .. } => self.mouse_button(true, button),
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0,
                };
                self.orbit.zoom(lines);
                self.camera_changed();
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                self.key(el, &event)?
            }
            _ => {}
        }
        Ok(())
    }

    fn camera_changed(&mut self) {
        let cam = self.orbit.camera();
        self.editor.graph.camera = cam;
        self.tracer.set_camera(&cam);
        self.tracer
            .set_ortho(self.orbit.ortho.then(|| self.orbit.ortho_half_height()));
    }

    /// Pushes changed inspector settings to the tracer / denoiser / display.
    fn apply_settings(&mut self) -> Result<()> {
        let (s, a) = (&self.settings, &self.applied);
        if s == a {
            return Ok(());
        }
        let ctx = &self.gpu.ctx;
        self.display.set_tonemap(s.exposure, s.tonemap);
        if s.env_rotation != a.env_rotation {
            self.tracer.set_env_rotation(s.env_rotation);
        }
        if s.env_strength != a.env_strength {
            self.tracer.set_env_strength(s.env_strength);
        }
        if s.dn_iterations != a.dn_iterations {
            self.denoiser
                .set_iterations(ctx, &self.tracer, s.dn_iterations)?;
        }
        if s.view_mode != a.view_mode || s.wireframe != a.wireframe {
            self.tracer.set_view_mode(s.view_mode, s.wireframe);
        }
        let rebind = s.denoise != a.denoise;
        self.applied = self.settings.clone();
        if rebind {
            self.rebind_display()?;
        }
        Ok(())
    }

    fn source(&self) -> &wgpu::Buffer {
        if self.settings.denoise {
            self.denoiser.output()
        } else {
            self.tracer.accum_buffer()
        }
    }

    fn rebind_display(&mut self) -> Result<()> {
        let size = self.tracer.size();
        let src = if self.settings.denoise {
            self.denoiser.output()
        } else {
            self.tracer.accum_buffer()
        };
        self.display.rebind(&self.gpu.ctx, src, size)
    }

    fn frame(&mut self) -> Result<()> {
        let (w, h) = self.gpu.size();
        let ppp = self.gpu.window.scale_factor() as f32;
        let panel = inspector::panel_width(w, ppp);
        self.poll_live();
        self.step_focus();
        if let Some(p) = self.pending_pick.take() {
            let view = self.view();
            self.editor.click(&view, p);
            self.sculpt_after_pick(p);
        }
        let view = self.view();
        let before = self.editor.graph.edit_state();
        self.create.at = self.orbit.target;
        self.create.aspect = view.width / view.height.max(1.0);
        let (settings, stats) = (&mut self.settings, &self.stats);
        let (editor, create, files) = (&mut self.editor, &mut self.create, &mut self.files);
        let ortho = self.orbit.ortho;
        let focal_mm = crate::orbit::vfov_to_focal_mm(self.orbit.vfov_deg);
        let tt_prog = self.turntable.as_ref().map(|t| (t.current, t.frames));
        let (out, (actions, file_action)) = self.ui.run(&self.gpu.window, |ctx| {
            let a = inspector::panel(
                ctx, panel, settings, stats, editor, create, ortho, focal_mm, tt_prog,
            );
            crate::uv_viewer::draw_window(ctx, editor);
            crate::timeline::draw_window(ctx, editor);
            editor.draw_overlay(ctx, &view);
            (a, files.draw(ctx))
        });
        self.editor.commit(before);
        if let Some(a) = file_action {
            self.file_action(a)?;
        }
        let pointer_down = self.ui.ctx().input(|i| i.pointer.any_down());
        if !pointer_down && self.press.is_none() {
            self.editor.end_gesture();
        }
        if actions.save_png {
            self.save_png()?;
        }
        if actions.reset_camera {
            self.orbit = self.home;
            self.camera_changed();
        }
        if actions.toggle_ortho {
            self.orbit.ortho = !self.orbit.ortho;
            self.camera_changed();
        }
        if let Some(av) = actions.axis_view {
            self.focus = None;
            self.orbit.set_axis_view(av);
            self.camera_changed();
        }
        if let Some(mm) = actions.set_focal_mm {
            self.orbit.vfov_deg = crate::orbit::focal_mm_to_vfov(mm);
            self.camera_changed();
        }
        if actions.start_turntable {
            self.start_turntable_ui();
        }
        if actions.cancel_turntable {
            self.cancel_turntable();
        }
        if let Some(name) = actions.demo {
            self.open_demo(name)?;
        }
        self.apply_settings()?;
        let vw = w
            .saturating_sub((panel * out.pixels_per_point).ceil() as u32)
            .max(1);
        if (vw, h) != self.tracer.size() {
            self.tracer.resize(&self.gpu.ctx, vw, h)?;
            self.denoiser.resize(&self.gpu.ctx, &self.tracer)?;
            self.rebind_display()?;
        }
        self.editor.sync(&self.gpu.ctx, &mut self.tracer)?;
        let Some((frame, view)) = self.gpu.acquire()? else {
            return Ok(());
        };
        let mut enc = self
            .gpu
            .ctx
            .device
            .create_command_encoder(&Default::default());
        self.tracer.encode(&self.gpu.ctx, &mut enc, 1);
        if self.settings.denoise {
            self.denoiser.encode(&mut enc);
        }
        self.display.set_post(self.editor.render2.post);
        self.display.draw(&self.gpu.ctx, &mut enc, &view);
        let extra = self.ui.paint(&self.gpu, &mut enc, &view, out);
        self.gpu
            .ctx
            .queue
            .submit(extra.into_iter().chain([enc.finish()]));
        frame.present();
        self.finish_previews()?;
        self.step_turntable()?;
        self.pixel_samples += f64::from(vw) * f64::from(h);
        self.update_stats()
    }

    fn update_stats(&mut self) -> Result<()> {
        self.stats.spp = self.tracer.samples();
        self.stats.viewport = self.tracer.size();
        self.stats.triangles = self.tracer.stats().triangles;
        self.stats.bvh_ms = self.editor.bvh_ms;
        self.stats.update_ms = self.editor.update_ms;
        let dt = self.clock.elapsed().as_secs_f64();
        if dt < 0.5 {
            return Ok(());
        }
        let rays = self.tracer.take_ray_count(&self.gpu.ctx)? as f64;
        self.stats.mrays = rays / dt / 1e6;
        self.stats.msamples = self.pixel_samples / dt / 1e6;
        self.clock = Instant::now();
        self.pixel_samples = 0.0;
        Ok(())
    }
}

/// Initial viewport width before egui reports its scale (same rule as the panel).
fn viewport_width(window_w: u32, ppp: f32) -> u32 {
    let panel_px = (inspector::panel_width(window_w, ppp) * ppp).ceil() as u32;
    window_w.saturating_sub(panel_px).max(1)
}
