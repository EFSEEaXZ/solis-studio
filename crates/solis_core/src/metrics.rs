//! Image comparison against a reference render (Blender Cycles):
//! MSE / PSNR on encoded sRGB, linear-luminance energy ratios per 3x3 region, heatmap.

use std::fmt;

use serde::Serialize;

use crate::tonemap::srgb_eotf;

pub const PSNR_CAP_DB: f64 = 99.0;

const REGION_NAMES: [&str; 9] = [
    "top-left",
    "top",
    "top-right",
    "left",
    "center",
    "right",
    "bottom-left",
    "bottom",
    "bottom-right",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetricsError {
    pub expected: usize,
    pub a: usize,
    pub b: usize,
}

impl fmt::Display for MetricsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "rgb8 buffers must be {} bytes, got {} and {}",
            self.expected, self.a, self.b
        )
    }
}

impl std::error::Error for MetricsError {}

#[derive(Debug, Clone, Serialize)]
pub struct RegionStat {
    pub name: &'static str,
    pub mean_a: f64,
    pub mean_b: f64,
    pub ratio: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiffStats {
    pub width: u32,
    pub height: u32,
    pub mse: f64,
    pub rmse: f64,
    pub psnr_db: f64,
    pub max_abs_diff: f64,
    pub mean_luminance_a: f64,
    pub mean_luminance_b: f64,
    /// Linear luminance of A over B (1.0 = same energy).
    pub energy_ratio: f64,
    pub regions: Vec<RegionStat>,
}

fn check(a: &[u8], b: &[u8], width: u32, height: u32) -> Result<(), MetricsError> {
    let expected = width as usize * height as usize * 3;
    if a.len() != expected || b.len() != expected {
        return Err(MetricsError {
            expected,
            a: a.len(),
            b: b.len(),
        });
    }
    Ok(())
}

fn luminance(p: &[u8; 3]) -> f64 {
    let lin = |v: u8| f64::from(srgb_eotf(f32::from(v) / 255.0));
    0.2126 * lin(p[0]) + 0.7152 * lin(p[1]) + 0.0722 * lin(p[2])
}

fn ratio(a: f64, b: f64) -> f64 {
    if b > 1e-12 {
        a / b
    } else {
        0.0
    }
}

pub fn compare_rgb8(
    a: &[u8],
    b: &[u8],
    width: u32,
    height: u32,
) -> Result<DiffStats, MetricsError> {
    check(a, b, width, height)?;
    let (w, h) = (width as usize, height as usize);
    let mut se = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut sum_a = [0.0f64; 9];
    let mut sum_b = [0.0f64; 9];
    let mut count = [0u64; 9];
    for (idx, (pa, pb)) in a
        .as_chunks::<3>()
        .0
        .iter()
        .zip(b.as_chunks::<3>().0)
        .enumerate()
    {
        let (x, y) = (idx % w, idx / w);
        let region = (y * 3 / h) * 3 + x * 3 / w;
        for (&ca, &cb) in pa.iter().zip(pb) {
            let d = (f64::from(ca) - f64::from(cb)) / 255.0;
            se += d * d;
            max_abs = max_abs.max(d.abs());
        }
        sum_a[region] += luminance(pa);
        sum_b[region] += luminance(pb);
        count[region] += 1;
    }
    let n = (w * h) as f64;
    let mse = se / (n * 3.0);
    let psnr_db = if mse <= 0.0 {
        PSNR_CAP_DB
    } else {
        (10.0 * (1.0 / mse).log10()).min(PSNR_CAP_DB)
    };
    let total_a: f64 = sum_a.iter().sum();
    let total_b: f64 = sum_b.iter().sum();
    let regions = REGION_NAMES
        .iter()
        .enumerate()
        .map(|(r, &name)| {
            let c = count[r].max(1) as f64;
            let (ma, mb) = (sum_a[r] / c, sum_b[r] / c);
            RegionStat {
                name,
                mean_a: ma,
                mean_b: mb,
                ratio: ratio(ma, mb),
            }
        })
        .collect();
    Ok(DiffStats {
        width,
        height,
        mse,
        rmse: mse.sqrt(),
        psnr_db,
        max_abs_diff: max_abs,
        mean_luminance_a: total_a / n,
        mean_luminance_b: total_b / n,
        energy_ratio: ratio(total_a, total_b),
        regions,
    })
}

/// Absolute-difference heatmap (black -> red -> yellow -> white), `gain` scales the error.
pub fn diff_heatmap(
    a: &[u8],
    b: &[u8],
    width: u32,
    height: u32,
    gain: f32,
) -> Result<Vec<u8>, MetricsError> {
    check(a, b, width, height)?;
    let ramp = |x: f32| (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    Ok(a.as_chunks::<3>()
        .0
        .iter()
        .zip(b.as_chunks::<3>().0)
        .flat_map(|(pa, pb)| {
            let d: f32 = pa
                .iter()
                .zip(pb)
                .map(|(&x, &y)| (f32::from(x) - f32::from(y)).abs() / 255.0)
                .sum::<f32>()
                / 3.0;
            let t = d * gain;
            [ramp(3.0 * t), ramp(3.0 * t - 1.0), ramp(3.0 * t - 2.0)]
        })
        .collect())
}
