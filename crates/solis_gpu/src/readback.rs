//! Blocking buffer readback.

use anyhow::{Context, Result};

use crate::context::GpuContext;

/// Copies `size` bytes of `src` to a staging buffer and maps it.
/// With `clear_after`, `src` is zeroed in the same submission.
pub fn read_buffer(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    size: u64,
    clear_after: bool,
) -> Result<Vec<u8>> {
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, size);
    if clear_after {
        enc.clear_buffer(src, 0, None);
    }
    ctx.queue.submit([enc.finish()]);
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .context("map callback dropped")?
        .context("buffer map failed")?;
    let data = slice.get_mapped_range().to_vec();
    staging.unmap();
    Ok(data)
}

/// Reads any vec4<f32> storage buffer (accum, denoised output, guides).
pub fn read_vec4(ctx: &GpuContext, buf: &wgpu::Buffer) -> Result<Vec<[f32; 4]>> {
    let bytes = read_buffer(ctx, buf, buf.size(), false)?;
    Ok(bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|px| {
            let mut out = [0.0f32; 4];
            for (o, c) in out.iter_mut().zip(px.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
            out
        })
        .collect())
}
