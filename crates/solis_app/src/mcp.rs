//! `solis mcp`: Model Context Protocol server on stdio (newline-delimited JSON-RPC 2.0).
//! Tools: `render` (glTF + HDRI + camera -> PNG + JSON metrics, optional preview image),
//! `scene_info` (triangles, materials, camera, bounds) and `diff` (PSNR / energy ratio).
//! The GPU context is created on the first render and reused.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use solis_core::tonemap::ToneMap;
use solis_gpu::GpuContext;

use crate::cli::{HeadlessOpts, RenderOpts};
use crate::diff_cmd::compare_files;
use crate::headless::render;
use crate::mcp_live::{is_live_tool, live_reply, live_tools, LiveClient};
use crate::mcp_security::{ApiKeyAuth, RateLimiter};
use crate::scenes::load_scene_for;

const PROTOCOLS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];
const PREVIEW_MAX: u32 = 384;

pub fn run(live: Option<u16>) -> Result<()> {
    let mut server = Server::with_live(live);
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line.context("stdin read failed")?;
        if line.trim().is_empty() {
            continue;
        }
        if let Some(reply) = server.handle_line(&line) {
            writeln!(out, "{reply}").context("stdout write failed")?;
            out.flush().context("stdout flush failed")?;
        }
    }
    Ok(())
}

pub struct Server {
    gpu: Option<GpuContext>,
    /// Forwards the live Studio tools to an open window (`solis mcp --live`).
    live: Option<LiveClient>,
    auth: ApiKeyAuth,
    rate_limiter: RateLimiter,
}

impl Default for Server {
    fn default() -> Self {
        Self::with_live(None)
    }
}

fn rpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

pub(crate) fn tool_text(value: &Value, is_error: bool) -> Value {
    let text = serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string());
    json!({"content": [{"type": "text", "text": text}], "structuredContent": value, "isError": is_error})
}

impl Server {
    /// Server that also forwards the live Studio tools to 127.0.0.1:`port`.
    pub fn with_live(port: Option<u16>) -> Self {
        Self {
            gpu: None,
            live: port.map(LiveClient::new),
            auth: ApiKeyAuth::from_env_vars(&["SOLIS_API_KEY", "SOLIS_MCP_TOKEN"]),
            rate_limiter: RateLimiter::from_env(),
        }
    }

    /// Handles one message; `None` for notifications.
    pub fn handle_line(&mut self, line: &str) -> Option<String> {
        let reply = match serde_json::from_str::<Value>(line) {
            Ok(msg) => self.handle(&msg),
            Err(e) => Some(rpc_error(Value::Null, -32700, &format!("parse error: {e}"))),
        };
        reply.map(|r| r.to_string())
    }

    fn handle(&mut self, msg: &Value) -> Option<Value> {
        let id = msg.get("id").cloned();
        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        let params = msg.get("params").cloned().unwrap_or(Value::Null);
        if method.starts_with("notifications/") {
            return None;
        }
        if method == "tools/call" {
            if let Err(err) = self.auth.authenticate_request(msg) {
                return id.map(|i| rpc_error(i, -32001, err));
            }
            if !self.rate_limiter.check_rate_limit() {
                return id.map(|i| rpc_error(i, -32029, "rate limit exceeded"));
            }
        }
        let result = match method {
            "initialize" => Ok(initialize(&params)),
            "ping" => Ok(json!({})),
            "tools/list" => {
                let mut list = tools();
                if let (Some(_), Some(a)) = (&self.live, list.as_array_mut()) {
                    a.extend(live_tools());
                }
                Ok(json!({"tools": list}))
            }
            "tools/call" => Ok(self.call(&params)),
            _ => Err("method not found"),
        };
        let id = id?;
        Some(match result {
            Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
            Err(m) => rpc_error(id, -32601, m),
        })
    }

    fn call(&mut self, params: &Value) -> Value {
        let name = params.get("name").and_then(Value::as_str).unwrap_or("");
        let args = params.get("arguments").cloned().unwrap_or(json!({}));
        let result = match name {
            n if is_live_tool(n) => match self.live.as_mut() {
                Some(c) => c.call(n, &args).map(|v| live_reply(n, v)),
                None => Err(anyhow!(
                    "'{n}' needs `solis mcp --live` and an open Studio window"
                )),
            },
            "render" => self.render(&args),
            "scene_info" => scene_info(&args),
            "diff" => diff(&args),
            other => Err(anyhow!("unknown tool '{other}'")),
        };
        match result {
            Ok(v) => v,
            Err(e) => tool_text(&json!({"error": format!("{e:#}")}), true),
        }
    }

    fn render(&mut self, args: &Value) -> Result<Value> {
        let (opts, h) = render_opts(args)?;
        if self.gpu.is_none() {
            self.gpu = Some(GpuContext::headless()?);
        }
        let ctx = self.gpu.as_ref().context("GPU context unavailable")?;
        let (report, rgba) = render(ctx, &opts, &h)?;
        let mut reply = tool_text(&report, false);
        if args
            .get("preview")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            let png = preview_png(&rgba, opts.width, opts.height)?;
            if let Some(content) = reply.get_mut("content").and_then(Value::as_array_mut) {
                content
                    .push(json!({"type": "image", "mimeType": "image/png", "data": base64(&png)}));
            }
        }
        Ok(reply)
    }
}

fn initialize(params: &Value) -> Value {
    let requested = params
        .get("protocolVersion")
        .and_then(Value::as_str)
        .unwrap_or("");
    let version = PROTOCOLS
        .iter()
        .find(|v| **v == requested)
        .copied()
        .unwrap_or(PROTOCOLS[0]);
    json!({
        "protocolVersion": version,
        "capabilities": {"tools": {"listChanged": false}},
        "serverInfo": {"name": "solis-studio", "version": env!("CARGO_PKG_VERSION")},
        "instructions": "GPU path tracer (wgpu). Call scene_info to inspect a .glb, render to write a PNG \
            plus JSON metrics (render_seconds, mrays_per_sec), diff to compare two PNGs. Paths are \
            local to the machine running the server. Y-up coordinates in metres."
    })
}

pub(crate) fn obj_schema(required: &[&str], props: Value) -> Value {
    json!({"type": "object", "required": required, "properties": props})
}

pub(crate) fn tools() -> Value {
    let vec3 = json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3});
    json!([
        {
            "name": "render",
            "description": "Path-trace a glTF/.glb scene (or 'cornell') to a PNG and return JSON metrics.",
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": {"type": "object", "required": ["scene", "output"], "properties": {
                "scene": {"type": "string", "description": "Path to .glb/.gltf or 'cornell'"},
                "output": {"type": "string", "description": "PNG path; stats go next to it as .json"},
                "width": {"type": "integer", "default": 768}, "height": {"type": "integer", "default": 512},
                "samples": {"type": "integer", "default": 256}, "max_bounces": {"type": "integer", "default": 12},
                "seed": {"type": "integer", "default": 0},
                "hdri": {"type": "string", "description": "Equirectangular .hdr environment"},
                "env_strength": {"type": "number", "default": 1.0},
                "env_rotation_deg": {"type": "number", "default": 0.0},
                "tonemap": {"type": "string", "enum": ["standard", "agx", "aces"], "default": "standard"},
                "exposure": {"type": "number", "default": 0.0},
                "camera": {"type": "object", "properties": {"position": vec3, "target": vec3,
                    "fov_deg": {"type": "number"}}},
                "denoise": {"type": "boolean", "default": false, "description": "Also write *_denoised.png"},
                "preview": {"type": "boolean", "default": false, "description": "Return a small PNG preview"}
            }}
        },
        {
            "name": "scene_info",
            "description": "Triangles, meshes, materials, emitters, camera and bounds of a scene.",
            "annotations": {"readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": {"type": "object", "required": ["scene"],
                "properties": {"scene": {"type": "string"}}}
        },
        {
            "name": "diff",
            "description": "PSNR, RMSE and energy ratio of two same-size PNGs (a = ours, b = reference).",
            "annotations": {"readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false},
            "inputSchema": {"type": "object", "required": ["a", "b"],
                "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}
        }
    ])
}

fn get_u32(args: &Value, key: &str, default: u32) -> Result<u32> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .with_context(|| format!("'{key}' must be a non-negative integer")),
    }
}

fn get_f32(args: &Value, key: &str, default: f32) -> Result<f32> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .map(|x| x as f32)
            .with_context(|| format!("'{key}' must be a number")),
    }
}

fn get_vec3(v: Option<&Value>, key: &str) -> Result<Option<[f32; 3]>> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let arr = v
        .as_array()
        .with_context(|| format!("'{key}' must be [x, y, z]"))?;
    let nums: Vec<f32> = arr
        .iter()
        .filter_map(Value::as_f64)
        .map(|x| x as f32)
        .collect();
    let xyz: [f32; 3] = nums
        .try_into()
        .map_err(|_| anyhow!("'{key}' must be [x, y, z]"))?;
    Ok(Some(xyz))
}

fn get_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .with_context(|| format!("missing string '{key}'"))
}

/// Maps tool arguments onto the CLI option structs (same defaults as the CLI).
pub fn render_opts(args: &Value) -> Result<(RenderOpts, HeadlessOpts)> {
    let mut o = RenderOpts {
        scene: get_str(args, "scene")?.to_owned(),
        tonemap: ToneMap::Standard,
        ..RenderOpts::default()
    };
    o.width = get_u32(args, "width", 768)?.clamp(1, 8192);
    o.height = get_u32(args, "height", 512)?.clamp(1, 8192);
    o.max_bounces = get_u32(args, "max_bounces", 12)?.min(64);
    o.exposure = get_f32(args, "exposure", 0.0)?;
    o.env_strength = get_f32(args, "env_strength", 1.0)?;
    o.env_rotation_deg = get_f32(args, "env_rotation_deg", 0.0)?;
    o.hdri = args.get("hdri").and_then(Value::as_str).map(PathBuf::from);
    o.denoise = args
        .get("denoise")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if let Some(t) = args.get("tonemap").and_then(Value::as_str) {
        o.tonemap = ToneMap::parse(t).with_context(|| format!("unknown tonemap '{t}'"))?;
    }
    let cam = args.get("camera");
    o.camera_pos = get_vec3(cam.and_then(|c| c.get("position")), "camera.position")?;
    o.camera_target = get_vec3(cam.and_then(|c| c.get("target")), "camera.target")?;
    o.fov_deg = cam
        .and_then(|c| c.get("fov_deg"))
        .and_then(Value::as_f64)
        .map(|f| f as f32);
    let h = HeadlessOpts {
        samples: get_u32(args, "samples", 256)?.clamp(1, 1 << 20),
        spp_per_pass: 8,
        seed: get_u32(args, "seed", 0)?,
        output: PathBuf::from(get_str(args, "output")?),
    };
    Ok((o, h))
}

fn scene_info(args: &Value) -> Result<Value> {
    let opts = RenderOpts {
        scene: get_str(args, "scene")?.to_owned(),
        ..RenderOpts::default()
    };
    let scene = load_scene_for(&opts)?;
    let tris = scene.triangles()?;
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for t in &tris {
        for v in t.v {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
    }
    let materials: Vec<Value> = scene
        .materials
        .iter()
        .map(|m| json!({"name": m.name, "kind": m.kind.name(), "base": m.albedo.to_array(),
            "metallic": m.metallic, "roughness": m.roughness, "transmission": m.transmission,
            "emission": m.emission.to_array(), "textured": m.base_tex.is_some() || m.normal_tex.is_some() || m.ao_tex.is_some()}))
        .collect();
    let info = json!({
        "scene": opts.scene,
        "triangles": tris.len(),
        "meshes": scene.meshes.iter().map(|m| m.name.clone()).collect::<Vec<_>>(),
        "materials": materials,
        "textures": scene.textures.len(),
        "camera": {"position": scene.camera.position.to_array(), "target": scene.camera.target.to_array(),
            "vfov_deg": scene.camera.vfov_deg},
        "bounds": {"min": lo, "max": hi},
    });
    Ok(tool_text(&info, false))
}

fn diff(args: &Value) -> Result<Value> {
    let stats = compare_files(
        Path::new(get_str(args, "a")?),
        Path::new(get_str(args, "b")?),
    )?;
    let mut v = serde_json::to_value(&stats)?;
    if let Some(obj) = v.as_object_mut() {
        obj.remove("regions");
    }
    Ok(tool_text(&v, false))
}

/// Box-downscaled PNG (longest side <= PREVIEW_MAX).
pub(crate) fn preview_png(rgba: &[u8], w: u32, h: u32) -> Result<Vec<u8>> {
    let f = w.max(h).div_ceil(PREVIEW_MAX).max(1);
    let (pw, ph) = (w / f, h / f);
    let mut out = Vec::with_capacity((pw * ph * 3) as usize);
    for y in 0..ph {
        for x in 0..pw {
            let mut acc = [0u32; 3];
            for dy in 0..f {
                for dx in 0..f {
                    let i = (((y * f + dy) * w + x * f + dx) * 4) as usize;
                    for (a, c) in acc.iter_mut().zip(&rgba[i..i + 3]) {
                        *a += u32::from(*c);
                    }
                }
            }
            out.extend(acc.map(|a| (a / (f * f)) as u8));
        }
    }
    let mut png = Vec::new();
    image::write_buffer_with_format(
        &mut std::io::Cursor::new(&mut png),
        &out,
        pw,
        ph,
        image::ExtendedColorType::Rgb8,
        image::ImageFormat::Png,
    )
    .context("preview encode failed")?;
    Ok(png)
}

/// Standard base64 with padding (RFC 4648).
pub fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for k in 0..4 {
            if k <= chunk.len() {
                s.push(char::from(T[((n >> (18 - 6 * k)) & 63) as usize]));
            } else {
                s.push('=');
            }
        }
    }
    s
}

#[cfg(test)]
#[path = "mcp_tests.rs"]
mod tests;
