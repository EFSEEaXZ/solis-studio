//! Project files in the Studio window: Ctrl+S / Ctrl+Shift+S save, Ctrl+O open (an egui
//! path dialog), drag-and-drop of .glb / .gltf (import), .hdr / .exr (HDRI) and .solis
//! (open), the status line, the window title and the PNG snapshot.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::Result;
use solis_core::envmap::EnvMap;
use solis_core::tonemap::ToneMap;
use solis_gpu::{read_vec4, tonemap_rgba8_post, Denoiser, PathTracer, SamplerKind};

use super::State;
use crate::cli::RenderOpts;
use crate::editor::Editor;
use crate::headless::save_rgba;
use crate::project::{self, classify, DropKind, Environment, Project, Render};

const STATUS_SECS: u64 = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DialogKind {
    Save,
    Open,
}

struct Dialog {
    kind: DialogKind,
    text: String,
}

pub(super) enum FileAction {
    Save(PathBuf),
    Open(PathBuf),
}

/// Project path, HDRI path, dialog and status line of the Studio window.
pub(super) struct Files {
    path: Option<PathBuf>,
    pub(super) hdri: Option<PathBuf>,
    dialog: Option<Dialog>,
    status: Option<(String, bool, Instant)>,
    max_bounces: u32,
    sampler: SamplerKind,
}

fn default_path(name: &str) -> String {
    let cwd = std::env::current_dir().unwrap_or_default();
    cwd.join(name).display().to_string()
}

impl Files {
    pub(super) fn new(opts: &RenderOpts) -> Self {
        Self {
            path: None,
            hdri: opts.hdri.clone(),
            dialog: None,
            status: None,
            max_bounces: opts.max_bounces,
            sampler: opts.sampler,
        }
    }

    fn report(&mut self, msg: String, ok: bool) {
        eprintln!("{msg}");
        self.status = Some((msg, ok, Instant::now()));
    }

    fn ask(&mut self, kind: DialogKind) {
        let text = self.path.as_ref().map_or_else(
            || default_path("untitled.solis"),
            |p| p.display().to_string(),
        );
        self.dialog = Some(Dialog { kind, text });
    }

    /// Path dialog and status line (call inside the egui frame).
    pub(super) fn draw(&mut self, ctx: &egui::Context) -> Option<FileAction> {
        let mut action = None;
        if let Some(d) = &mut self.dialog {
            let title = match d.kind {
                DialogKind::Save => "Save project as",
                DialogKind::Open => "Open project",
            };
            let (mut ok, mut cancel) = (false, false);
            egui::Window::new(title)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label("Path to a .solis file:");
                    let r = ui.add(egui::TextEdit::singleline(&mut d.text).desired_width(420.0));
                    r.request_focus();
                    let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                    ui.horizontal(|ui| {
                        ok = ui.button("OK").clicked() || enter;
                        cancel = ui.button("Cancel").clicked() || esc;
                    });
                });
            if ok && !d.text.trim().is_empty() {
                let mut p = PathBuf::from(d.text.trim().trim_matches('"'));
                if d.kind == DialogKind::Save && p.extension().is_none() {
                    p.set_extension(project::EXTENSION);
                }
                action = Some(match d.kind {
                    DialogKind::Save => FileAction::Save(p),
                    DialogKind::Open => FileAction::Open(p),
                });
            }
            if ok || cancel {
                self.dialog = None;
            }
        }
        let expired = self
            .status
            .as_ref()
            .is_some_and(|s| s.2.elapsed() > Duration::from_secs(STATUS_SECS));
        if expired {
            self.status = None;
        }
        if let Some((msg, ok, _)) = &self.status {
            let color = if *ok {
                egui::Color32::from_rgb(150, 220, 150)
            } else {
                egui::Color32::from_rgb(240, 120, 110)
            };
            egui::Area::new(egui::Id::new("status_line"))
                .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(8.0, -8.0))
                .interactable(false)
                .show(ctx, |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.colored_label(color, msg.as_str());
                    });
                });
        }
        action
    }
}

fn file_name(p: &Path) -> String {
    p.file_name().map_or_else(
        || p.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    )
}

impl State {
    /// Ctrl+S (to the current project, or ask) / Ctrl+Shift+S (always ask).
    pub(super) fn save_shortcut(&mut self, save_as: bool) {
        match self.files.path.clone() {
            Some(p) if !save_as => self.save_project(&p),
            _ => self.files.ask(DialogKind::Save),
        }
    }

    pub(super) fn open_shortcut(&mut self) {
        self.files.ask(DialogKind::Open);
    }

    pub(super) fn file_action(&mut self, a: FileAction) -> Result<()> {
        match a {
            FileAction::Save(p) => {
                self.save_project(&p);
                Ok(())
            }
            FileAction::Open(p) => self.open_project(&p),
        }
    }

    fn project(&self) -> Project {
        let mut graph = self.editor.graph.clone();
        graph.camera = self.orbit.camera();
        let s = &self.settings;
        Project {
            mesh_csg: self.editor.mesh_csg(),
            mesh_sculpt: self.editor.sculpt_volumes(),
            orbit: self.orbit,
            env: Environment {
                hdri: self
                    .files
                    .hdri
                    .as_ref()
                    .map(|h| std::path::absolute(h).unwrap_or(h.clone())),
                strength: s.env_strength,
                rotation_deg: s.env_rotation,
                color: graph.environment.to_array(),
            },
            render: Render {
                exposure: s.exposure,
                tonemap: format!("{:?}", s.tonemap).to_ascii_lowercase(),
                denoise: s.denoise,
                denoise_iterations: s.dn_iterations,
            },
            extras: self.editor.export_project_extras(),
            graph,
        }
    }

    pub(super) fn save_project_checked(&mut self, path: &Path) -> Result<()> {
        project::save(&self.project(), path)?;
        self.files.path = Some(path.to_path_buf());
        self.update_title();
        self.files.report(format!("Saved {}", path.display()), true);
        Ok(())
    }

    fn save_project(&mut self, path: &Path) {
        if let Err(e) = self.save_project_checked(path) {
            self.files.report(format!("Save failed: {e:#}"), false);
        }
    }

    pub(super) fn open_project_loaded(&mut self, p: Project, path: &Path) -> Result<()> {
        self.editor = Editor::from_graph(p.graph, p.mesh_csg);
        self.editor.set_sculpt_volumes(p.mesh_sculpt);
        self.editor.import_project_extras(p.extras);
        self.editor.phys.fluid.gpu = Some(crate::physics_fluid::GpuHandle::new(&self.gpu.ctx));
        self.orbit = p.orbit;
        self.home = p.orbit;
        self.focus = None;
        let s = &mut self.settings;
        s.env_strength = p.env.strength.max(0.0);
        s.env_rotation = p.env.rotation_deg.rem_euclid(360.0);
        s.exposure = p.render.exposure;
        s.tonemap = ToneMap::parse(&p.render.tonemap).unwrap_or(s.tonemap);
        s.denoise = p.render.denoise;
        s.dn_iterations = p.render.denoise_iterations.max(1);
        self.files.hdri = p.env.hdri;
        self.rebuild_tracer()?;
        self.files.path = Some(path.to_path_buf());
        self.update_title();
        self.files
            .report(format!("Opened {}", path.display()), true);
        Ok(())
    }

    pub(super) fn open_project_checked(&mut self, path: &Path) -> Result<()> {
        let p = project::load(path)?;
        self.open_project_loaded(p, path)
    }

    /// Replaces the scene with the project at `path` (fresh history and accumulation).
    /// Read errors go to the status line; GPU errors are returned.
    fn open_project(&mut self, path: &Path) -> Result<()> {
        match project::load(path) {
            Ok(p) => self.open_project_loaded(p, path),
            Err(e) => {
                self.files.report(format!("Open failed: {e:#}"), false);
                Ok(())
            }
        }
    }

    /// Replaces the scene with a built-in demo from the Demos menu: fresh history, the
    /// demo's camera, live sculpt / hair / physics setup, and the studio HDRI for the hero.
    pub(super) fn open_demo(&mut self, name: &str) -> Result<()> {
        let opts = RenderOpts {
            scene: name.to_owned(),
            ..RenderOpts::default()
        };
        let (scene, csg) = match crate::scenes::load_studio_scene(&opts) {
            Ok(s) => s,
            Err(e) => {
                self.files.report(format!("Demo failed: {e:#}"), false);
                return Ok(());
            }
        };
        let camera = scene.camera;
        self.editor = Editor::with_csg(scene, &csg);
        self.editor.phys.fluid.gpu = Some(crate::physics_fluid::GpuHandle::new(&self.gpu.ctx));
        crate::demo_fracture::setup_editor(&opts, &mut self.editor);
        self.orbit = crate::orbit::Orbit::from_camera(&camera);
        self.home = self.orbit;
        self.focus = None;
        // The hero matches the Cycles reference: studio HDRI at strength 0.6, rotated 240 deg.
        let hero = name == crate::scenes::HERO;
        self.files.hdri = hero.then(crate::scenes::hero_hdri).flatten();
        self.settings.env_strength = if hero { 0.6 } else { 1.0 };
        self.settings.env_rotation = if hero { 240.0 } else { 0.0 };
        self.files.path = None;
        self.rebuild_tracer()?;
        self.update_title();
        let label = crate::scenes::DEMOS
            .iter()
            .find(|d| d.0 == name)
            .map_or(name, |d| d.1);
        self.files.report(format!("Demo: {label}"), true);
        Ok(())
    }

    /// New tracer and denoiser for the current graph (texture changes need a full upload).
    fn rebuild_tracer(&mut self) -> Result<()> {
        let ctx = &self.gpu.ctx;
        let (w, h) = self.tracer.size();
        let mut tracer =
            PathTracer::new(ctx, &self.editor.graph.bake(), w, h, self.files.max_bounces)?;
        tracer.set_sampler(self.files.sampler);
        self.stats.hdri = None;
        if let Some(path) = self.files.hdri.clone() {
            match EnvMap::load(&path) {
                Ok(env) => {
                    tracer.set_environment(ctx, Some(&env))?;
                    self.stats.hdri = Some(file_name(&path));
                }
                Err(e) => {
                    self.files.hdri = None;
                    self.files
                        .report(format!("HDRI not loaded: {}", e.0), false);
                }
            }
        }
        tracer.set_env_strength(self.settings.env_strength);
        tracer.set_env_rotation(self.settings.env_rotation);
        tracer.set_camera(&self.orbit.camera());
        self.denoiser = Denoiser::new(ctx, &tracer, self.settings.dn_iterations)?;
        self.tracer = tracer;
        self.display
            .set_tonemap(self.settings.exposure, self.settings.tonemap);
        self.display.set_post(self.editor.render2.post);
        self.applied = self.settings.clone();
        self.stats.triangles = self.tracer.stats().triangles;
        self.rebind_display()
    }

    /// A file dropped from Explorer.
    pub(super) fn dropped(&mut self, path: PathBuf) -> Result<()> {
        match classify(&path) {
            DropKind::Project => self.open_project(&path),
            DropKind::Model => match solis_core::gltf_load::load_gltf(&path) {
                Ok(scene) => {
                    let added = self.editor.import_scene(scene).len();
                    self.rebuild_tracer()?;
                    self.files.report(
                        format!("Imported {} ({added} objects)", file_name(&path)),
                        true,
                    );
                    Ok(())
                }
                Err(e) => {
                    self.files.report(format!("Import failed: {e}"), false);
                    Ok(())
                }
            },
            DropKind::Environment => {
                match EnvMap::load(&path) {
                    Ok(env) => {
                        self.tracer.set_environment(&self.gpu.ctx, Some(&env))?;
                        self.stats.hdri = Some(file_name(&path));
                        self.files
                            .report(format!("HDRI {}", file_name(&path)), true);
                        self.files.hdri = Some(path);
                    }
                    Err(e) => self.files.report(format!("HDRI failed: {}", e.0), false),
                }
                Ok(())
            }
            DropKind::Unsupported => {
                let msg = format!(
                    "Unsupported file: {} (use .glb, .gltf, .hdr, .exr, .solis)",
                    file_name(&path)
                );
                self.files.report(msg, false);
                Ok(())
            }
        }
    }

    fn update_title(&self) {
        let title = match &self.files.path {
            Some(p) => format!("{} - Solis Studio", file_name(p)),
            None => "Solis Studio".to_owned(),
        };
        self.gpu.window.set_title(&title);
    }

    pub(super) fn save_png(&mut self) -> Result<()> {
        let (w, h) = self.tracer.size();
        let data = read_vec4(&self.gpu.ctx, self.source())?;
        let rgba = tonemap_rgba8_post(
            &data,
            w,
            h,
            self.settings.exposure,
            self.settings.tonemap,
            self.editor.render2.post,
        );
        let tag = if self.settings.denoise { "_dn" } else { "" };
        let path = PathBuf::from(format!("solis_{}spp{tag}.png", self.tracer.samples()));
        save_rgba(&path, &rgba, w, h)?;
        println!("saved {}", path.display());
        self.stats.last_saved = Some(path.display().to_string());
        Ok(())
    }
}
