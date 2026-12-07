//! `diff`: MSE / PSNR / energy ratios against a reference PNG, heatmap and side-by-side.

use std::path::Path;

use anyhow::{bail, Context, Result};
use image::RgbImage;
use solis_core::metrics::{compare_rgb8, diff_heatmap, DiffStats};

use crate::cli::DiffOpts;

fn load_pair(ours: &Path, reference: &Path) -> Result<(RgbImage, RgbImage)> {
    let a = image::open(ours)
        .with_context(|| format!("cannot open {}", ours.display()))?
        .to_rgb8();
    let b = image::open(reference)
        .with_context(|| format!("cannot open {}", reference.display()))?
        .to_rgb8();
    if a.dimensions() != b.dimensions() {
        bail!(
            "size mismatch: {:?} vs {:?}",
            a.dimensions(),
            b.dimensions()
        );
    }
    Ok((a, b))
}

/// PSNR / MSE / energy ratio of two same-size images.
pub fn compare_files(ours: &Path, reference: &Path) -> Result<DiffStats> {
    let (a, b) = load_pair(ours, reference)?;
    let (w, h) = a.dimensions();
    Ok(compare_rgb8(a.as_raw(), b.as_raw(), w, h)?)
}

pub fn run(d: &DiffOpts) -> Result<()> {
    let (a, b) = load_pair(&d.ours, &d.reference)?;
    let (w, h) = a.dimensions();
    let stats = compare_rgb8(a.as_raw(), b.as_raw(), w, h)?;
    let heat = RgbImage::from_raw(w, h, diff_heatmap(a.as_raw(), b.as_raw(), w, h, d.gain)?)
        .context("heatmap buffer size")?;
    heat.save(&d.output)
        .with_context(|| format!("cannot write {}", d.output.display()))?;
    if let Some(path) = &d.compare {
        let mut side = RgbImage::new(w * 3, h);
        for (i, img) in [&a, &b, &heat].into_iter().enumerate() {
            for (x, y, p) in img.enumerate_pixels() {
                side.put_pixel(x + w * i as u32, y, *p);
            }
        }
        side.save(path)
            .with_context(|| format!("cannot write {}", path.display()))?;
    }
    let json = serde_json::to_string_pretty(&stats)?;
    if let Some(path) = &d.stats {
        std::fs::write(path, &json).with_context(|| format!("cannot write {}", path.display()))?;
    }
    println!("{json}");
    Ok(())
}
