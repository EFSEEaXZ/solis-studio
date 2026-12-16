//! Binary payloads inside `.solis` files: base64 of little-endian `f32` / `u32` arrays for
//! geometry and of lossless PNG for RGBA8 textures.

use std::io::Cursor;

use anyhow::{bail, Context, Result};
use solis_core::glam::{Vec2, Vec3, Vec4};

pub use crate::mcp::base64 as encode;

fn sextet(c: u8) -> Option<u32> {
    Some(match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => return None,
    } as u32)
}

/// Standard base64 (padding optional, whitespace not allowed).
pub fn decode(s: &str) -> Result<Vec<u8>> {
    let body = s.trim_end_matches('=');
    let mut out = Vec::with_capacity(body.len() * 3 / 4);
    for chunk in body.as_bytes().chunks(4) {
        if chunk.len() == 1 {
            bail!("truncated base64");
        }
        let mut acc = 0u32;
        for (i, &c) in chunk.iter().enumerate() {
            let v = sextet(c).context("invalid base64 character")?;
            acc |= v << (18 - 6 * i as u32);
        }
        let bytes = acc.to_be_bytes();
        out.extend_from_slice(&bytes[1..chunk.len()]);
    }
    Ok(out)
}

pub fn f32s(values: impl IntoIterator<Item = f32>) -> String {
    let bytes: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
    encode(&bytes)
}

pub fn u16s(values: impl IntoIterator<Item = u16>) -> String {
    let bytes: Vec<u8> = values.into_iter().flat_map(u16::to_le_bytes).collect();
    encode(&bytes)
}

pub fn u32s(values: &[u32]) -> String {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    encode(&bytes)
}

pub fn read_u16s(s: &str) -> Result<Vec<u16>> {
    let bytes = decode(s)?;
    let (pairs, rest) = bytes.as_chunks::<2>();
    if !rest.is_empty() {
        bail!("u16 array length is not a multiple of 2");
    }
    Ok(pairs.iter().copied().map(u16::from_le_bytes).collect())
}

pub fn read_f32s(s: &str) -> Result<Vec<f32>> {
    Ok(words(s)?.into_iter().map(f32::from_le_bytes).collect())
}

fn words(s: &str) -> Result<Vec<[u8; 4]>> {
    let bytes = decode(s)?;
    let (words, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        bail!("binary array length is not a multiple of 4");
    }
    Ok(words.to_vec())
}

pub fn read_u32s(s: &str) -> Result<Vec<u32>> {
    Ok(words(s)?.into_iter().map(u32::from_le_bytes).collect())
}

/// Decodes `f32`s grouped by `N` (e.g. 3 for positions).
fn read_groups<const N: usize>(s: &str) -> Result<Vec<[f32; N]>> {
    let floats: Vec<f32> = words(s)?.into_iter().map(f32::from_le_bytes).collect();
    let (groups, rest) = floats.as_chunks::<N>();
    if !rest.is_empty() {
        bail!("float array length is not a multiple of {N}");
    }
    Ok(groups.to_vec())
}

pub fn vec2s(v: &[Vec2]) -> String {
    f32s(v.iter().flat_map(|x| x.to_array()))
}

pub fn vec3s(v: &[Vec3]) -> String {
    f32s(v.iter().flat_map(|x| x.to_array()))
}

pub fn vec4s(v: &[Vec4]) -> String {
    f32s(v.iter().flat_map(|x| x.to_array()))
}

pub fn read_vec2s(s: &str) -> Result<Vec<Vec2>> {
    Ok(read_groups::<2>(s)?.into_iter().map(Vec2::from).collect())
}

pub fn read_vec3s(s: &str) -> Result<Vec<Vec3>> {
    Ok(read_groups::<3>(s)?.into_iter().map(Vec3::from).collect())
}

pub fn read_vec4s(s: &str) -> Result<Vec<Vec4>> {
    Ok(read_groups::<4>(s)?.into_iter().map(Vec4::from).collect())
}

/// RGBA8 pixels as base64 PNG.
pub fn png(width: u32, height: u32, rgba8: &[u8]) -> Result<String> {
    let img = image::RgbaImage::from_raw(width, height, rgba8.to_vec())
        .context("texture size does not match its pixel data")?;
    let mut bytes = Cursor::new(Vec::new());
    img.write_to(&mut bytes, image::ImageFormat::Png)
        .context("cannot encode texture as PNG")?;
    Ok(encode(bytes.get_ref()))
}

/// Base64 PNG back to `(width, height, rgba8)`.
pub fn read_png(s: &str) -> Result<(u32, u32, Vec<u8>)> {
    let bytes = decode(s)?;
    let img = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
        .context("cannot decode embedded PNG")?
        .to_rgba8();
    Ok((img.width(), img.height(), img.into_raw()))
}
