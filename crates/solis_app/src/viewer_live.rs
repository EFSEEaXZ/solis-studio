//! Live MCP requests inside the frame loop. Requests are applied at the start of a frame,
//! before the editor syncs the tracer, so a `render_preview` queued after an edit waits for
//! the restarted accumulation instead of returning the old image.

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use solis_core::envmap::EnvMap;
use solis_core::glam::Vec3;
use solis_core::tonemap::ToneMap;
use solis_gpu::{read_vec4, tonemap_rgba8_post, ViewMode};

use super::State;
use crate::headless::save_rgba;
use crate::live::{self, Request};
use crate::mcp::{base64, preview_png};
use crate::orbit::{focal_mm_to_vfov, vfov_to_focal_mm, AxisView, Orbit};

pub(super) struct Preview {
    req: Request,
    samples: u32,
    path: PathBuf,
}

pub(super) struct TurntableJob {
    pub dir: PathBuf,
    pub frames: u32,
    pub samples: u32,
    pub current: u32,
    pub start_yaw: f32,
    pub req: Option<Request>,
}

fn vec3(args: &Value, key: &str) -> Option<Vec3> {
    let a: Vec<f32> = args
        .get(key)?
        .as_array()?
        .iter()
        .filter_map(Value::as_f64)
        .map(|x| x as f32)
        .collect();
    <[f32; 3]>::try_from(a).ok().map(Vec3::from)
}

impl State {
    /// Applies pending live requests (call at the start of a frame).
    pub(super) fn poll_live(&mut self) {
        let Some(rx) = &self.live else { return };
        let reqs: Vec<Request> = rx.try_iter().take(64).collect();
        for req in reqs {
            if req.tool == "render_preview" {
                let samples = req
                    .args
                    .get("samples")
                    .and_then(Value::as_u64)
                    .unwrap_or(64)
                    .clamp(1, 8192) as u32;
                let path = req
                    .args
                    .get("path")
                    .and_then(Value::as_str)
                    .unwrap_or("solis_live_preview.png");
                let path = PathBuf::from(path);
                self.previews.push(Preview { req, samples, path });
                continue;
            }
            if req.tool == "render_turntable" {
                let Some(dir) = req.args.get("dir").and_then(Value::as_str) else {
                    req.answer(Err(anyhow::anyhow!("missing 'dir' output folder")));
                    continue;
                };
                let frames = req
                    .args
                    .get("frames")
                    .and_then(Value::as_u64)
                    .unwrap_or(24)
                    .clamp(2, 240) as u32;
                let samples = req
                    .args
                    .get("samples")
                    .and_then(Value::as_u64)
                    .unwrap_or(32)
                    .clamp(1, 2048) as u32;
                if let Err(e) = std::fs::create_dir_all(dir) {
                    req.answer(Err(anyhow::anyhow!("cannot create '{dir}': {e}")));
                    continue;
                }
                if let Some(prev) = self.turntable.take() {
                    if let Some(r) = prev.req {
                        r.answer(Err(anyhow::anyhow!("superseded by new turntable job")));
                    }
                }
                self.turntable = Some(TurntableJob {
                    dir: PathBuf::from(dir),
                    frames,
                    samples,
                    current: 0,
                    start_yaw: self.orbit.yaw,
                    req: Some(req),
                });
                self.tracer.reset();
                continue;
            }
            let at = self.orbit.target;
            let r = match live::editor_tool(&mut self.editor, &req.tool, &req.args, at) {
                // The viewport camera (orbit) is the live one; the graph keeps the file camera.
                Some(Ok(mut v)) if req.tool == "get_scene" => {
                    v["camera"] = self.camera_json();
                    Ok(v)
                }
                Some(Ok(v)) if req.tool == "apply_light_preset" => {
                    if let Some(s) = v.get("env_strength").and_then(Value::as_f64) {
                        self.settings.env_strength = s as f32;
                    }
                    if let Some(r) = v.get("env_rotation_deg").and_then(Value::as_f64) {
                        self.settings.env_rotation = (r as f32).rem_euclid(360.0);
                    }
                    Ok(v)
                }
                Some(r) => r,
                None => self.viewer_tool(&req.tool, &req.args),
            };
            req.answer(r);
        }
    }

    fn camera_json(&self) -> Value {
        let c = self.orbit.camera();
        json!({
            "position": c.position.to_array(),
            "target": c.target.to_array(),
            "fov_deg": c.vfov_deg,
            "ortho": self.orbit.ortho,
        })
    }

    fn viewer_tool(&mut self, tool: &str, args: &Value) -> Result<Value> {
        match tool {
            "set_camera" => {
                let mut cam = self.orbit.camera();
                cam.position = vec3(args, "position").unwrap_or(cam.position);
                cam.target = vec3(args, "target").unwrap_or(cam.target);
                if let Some(f) = args.get("fov_deg").and_then(Value::as_f64) {
                    cam.vfov_deg = (f as f32).clamp(1.0, 170.0);
                }
                let prev_ortho = self.orbit.ortho;
                self.orbit = Orbit::from_camera(&cam);
                self.orbit.ortho = args
                    .get("ortho")
                    .and_then(Value::as_bool)
                    .unwrap_or(prev_ortho);
                if let Some(av) = args
                    .get("axis_view")
                    .and_then(Value::as_str)
                    .and_then(AxisView::parse)
                {
                    self.orbit.set_axis_view(av);
                }
                self.camera_changed();
                Ok(self.camera_json())
            }
            "set_view_mode" => {
                if let Some(m) = args.get("mode").and_then(Value::as_str) {
                    self.settings.view_mode =
                        ViewMode::parse(m).with_context(|| format!("unknown view mode '{m}'"))?;
                }
                if let Some(w) = args.get("wireframe").and_then(Value::as_bool) {
                    self.settings.wireframe = w;
                }
                if let Some(g) = args.get("grid").and_then(Value::as_bool) {
                    self.editor.show_grid = g;
                }
                if let Some(o) = args.get("ortho").and_then(Value::as_bool) {
                    self.orbit.ortho = o;
                    self.camera_changed();
                }
                if let Some(av) = args
                    .get("axis_view")
                    .and_then(Value::as_str)
                    .and_then(AxisView::parse)
                {
                    self.orbit.set_axis_view(av);
                    self.camera_changed();
                }
                Ok(json!({
                    "mode": self.settings.view_mode.label(),
                    "wireframe": self.settings.wireframe,
                    "grid": self.editor.show_grid,
                    "ortho": self.orbit.ortho,
                }))
            }
            "set_camera_lens" => {
                if let Some(mm) = args.get("focal_mm").and_then(Value::as_f64) {
                    self.orbit.vfov_deg = focal_mm_to_vfov(mm as f32);
                    self.camera_changed();
                }
                if let Some(en) = args.get("dof_enabled").and_then(Value::as_bool) {
                    self.editor.render2.dof_enabled = en;
                }
                if let Some(fs) = args.get("fstop").and_then(Value::as_f64) {
                    self.editor.render2.dof_fstop = (fs as f32).clamp(0.7, 32.0);
                    if args.get("dof_enabled").is_none() {
                        self.editor.render2.dof_enabled = true;
                    }
                }
                if let Some(fd) = args.get("focus_dist").and_then(Value::as_f64) {
                    self.editor.render2.dof_focus_dist = (fd as f32).clamp(0.05, 500.0);
                }
                if let Some(fc) = args.get("firefly_clamp").and_then(Value::as_f64) {
                    self.editor.render2.firefly_clamp = (fc as f32).max(0.0);
                }
                if let Some(ev) = args.get("exposure").and_then(Value::as_f64) {
                    self.settings.exposure = (ev as f32).clamp(-10.0, 10.0);
                }
                if let Some(tm) = args.get("tonemap").and_then(Value::as_str) {
                    self.settings.tonemap = ToneMap::parse(tm)
                        .with_context(|| format!("unknown tonemap '{tm}' (standard|aces|agx)"))?;
                }
                if let Some(dn) = args.get("denoise").and_then(Value::as_bool) {
                    self.settings.denoise = dn;
                }
                if let Some(gz) = args.get("show_light_gizmos").and_then(Value::as_bool) {
                    self.editor.render2.show_light_gizmos = gz;
                }
                if let Some(tab) = args.get("tab").and_then(Value::as_str) {
                    use crate::inspector::WorkspaceTab as W;
                    if let Some(t) = match tab.to_ascii_lowercase().as_str() {
                        "scene" => Some(W::Scene),
                        "model" => Some(W::Model),
                        "sculpt" => Some(W::Sculpt),
                        "bake" => Some(W::Bake),
                        "rig" => Some(W::Rig),
                        "world" => Some(W::World),
                        "sim" => Some(W::Sim),
                        "render" => Some(W::Render),
                        _ => None,
                    } {
                        self.settings.tab = t;
                    }
                }
                Ok(json!({
                    "focal_mm": vfov_to_focal_mm(self.orbit.vfov_deg),
                    "vfov_deg": self.orbit.vfov_deg,
                    "dof_enabled": self.editor.render2.dof_enabled,
                    "fstop": self.editor.render2.dof_fstop,
                    "focus_dist": self.editor.render2.dof_focus_dist,
                    "firefly_clamp": self.editor.render2.firefly_clamp,
                    "exposure": self.settings.exposure,
                    "tonemap": self.settings.tonemap.name(),
                    "denoise": self.settings.denoise,
                }))
            }
            "set_hdri" => {
                if let Some(p) = args.get("path").and_then(Value::as_str) {
                    let path = PathBuf::from(p);
                    let env = EnvMap::load(&path)?;
                    self.tracer.set_environment(&self.gpu.ctx, Some(&env))?;
                    self.files.hdri = Some(path);
                    self.stats.hdri = Some(p.rsplit(['/', '\\']).next().unwrap_or(p).to_owned());
                }
                if let Some(s) = args.get("strength").and_then(Value::as_f64) {
                    self.settings.env_strength = (s as f32).max(0.0);
                }
                if let Some(r) = args.get("rotation_deg").and_then(Value::as_f64) {
                    self.settings.env_rotation = (r as f32).rem_euclid(360.0);
                }
                Ok(
                    json!({"hdri": self.stats.hdri, "strength": self.settings.env_strength,
                    "rotation_deg": self.settings.env_rotation}),
                )
            }
            "bake_maps" => {
                crate::live_gamedev::bake_maps_tool(&mut self.editor, &self.gpu.ctx, args)
            }
            "run_asset_pipeline" => {
                crate::live_gamedev::run_asset_pipeline_tool(&mut self.editor, &self.gpu.ctx, args)
            }
            "bake_smart_textures" => crate::live_smart_tex::bake_smart_textures_tool(
                &mut self.editor,
                &self.gpu.ctx,
                args,
            ),
            "save_project" => {
                let path = args
                    .get("path")
                    .and_then(Value::as_str)
                    .context("missing 'path' (.solis)")?;
                self.save_project_checked(std::path::Path::new(path))?;
                Ok(json!({"saved": path, "version": crate::project::VERSION}))
            }
            "open_project" => {
                let path = args
                    .get("path")
                    .and_then(Value::as_str)
                    .context("missing 'path' (.solis)")?;
                self.open_project_checked(std::path::Path::new(path))?;
                Ok(json!({"opened": path, "nodes": self.editor.graph.nodes.len()}))
            }
            other => bail!("unknown live tool '{other}'"),
        }
    }

    /// Answers previews whose sample target is reached (call after the frame is submitted).
    pub(super) fn finish_previews(&mut self) -> Result<()> {
        let spp = self.tracer.samples();
        if !self.previews.iter().any(|p| spp >= p.samples) {
            return Ok(());
        }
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
        let (ready, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut self.previews)
            .into_iter()
            .partition(|p| spp >= p.samples);
        self.previews = waiting;
        for p in ready {
            let r = save_rgba(&p.path, &rgba, w, h)
                .and_then(|()| preview_png(&rgba, w, h))
                .context("preview failed")
                .map(|png| json!({"path": p.path.display().to_string(), "spp": spp, "width": w,
                    "height": h, "denoised": self.settings.denoise, "preview_png_base64": base64(&png)}));
            p.req.answer(r);
        }
        Ok(())
    }

    /// Starts a UI-triggered 360-degree turntable sequence using `editor.render2` settings.
    pub(super) fn start_turntable_ui(&mut self) {
        let dir = PathBuf::from(&self.editor.render2.turntable_dir);
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.editor.render2.status = Some(format!("turntable dir error: {e}"));
            return;
        }
        self.turntable = Some(TurntableJob {
            dir,
            frames: self.editor.render2.turntable_frames.clamp(2, 240),
            samples: self.editor.render2.turntable_spp.clamp(1, 2048),
            current: 0,
            start_yaw: self.orbit.yaw,
            req: None,
        });
        self.tracer.reset();
        self.editor.render2.status = Some("rendering turntable...".to_owned());
    }

    pub(super) fn cancel_turntable(&mut self) {
        if let Some(job) = self.turntable.take() {
            self.orbit.yaw = job.start_yaw;
            self.camera_changed();
            if let Some(r) = job.req {
                r.answer(Err(anyhow::anyhow!("turntable cancelled")));
            }
            self.editor.render2.status = Some("turntable cancelled".to_owned());
        }
    }

    /// Advances an active 360-degree turntable render whenever the current frame reaches target SPP.
    pub(super) fn step_turntable(&mut self) -> Result<()> {
        let Some(target_spp) = self.turntable.as_ref().map(|t| t.samples) else {
            return Ok(());
        };
        if self.tracer.samples() < target_spp {
            return Ok(());
        }
        let Some(mut job) = self.turntable.take() else {
            return Ok(());
        };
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
        let frame_path = job.dir.join(format!("frame_{:03}.png", job.current));
        if let Err(e) = save_rgba(&frame_path, &rgba, w, h) {
            self.orbit.yaw = job.start_yaw;
            self.camera_changed();
            self.editor.render2.status = Some(format!("turntable error: {e}"));
            if let Some(r) = job.req {
                r.answer(Err(e));
            }
            return Ok(());
        }
        job.current += 1;
        if job.current < job.frames {
            self.orbit.yaw =
                job.start_yaw + std::f32::consts::TAU * (job.current as f32 / job.frames as f32);
            self.camera_changed();
            self.turntable = Some(job);
        } else {
            self.orbit.yaw = job.start_yaw;
            self.camera_changed();
            let dir_str = job.dir.display().to_string();
            self.editor.render2.status = Some(format!("saved {} frames to {dir_str}", job.frames));
            if let Some(r) = job.req {
                r.answer(Ok(json!({
                    "dir": dir_str,
                    "frames": job.frames,
                    "samples": job.samples,
                    "width": w,
                    "height": h,
                })));
            }
        }
        Ok(())
    }
}
