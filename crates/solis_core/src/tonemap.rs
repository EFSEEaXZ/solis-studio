//! Display transforms. `Standard` matches Blender's "Standard" view transform
//! (clip + sRGB OETF) and is used for Cycles diffs; `Aces` is the Hill ACES fit;
//! `Agx` is the Sobotka AgX base with the 6th-order contrast fit (Wrensch 2023),
//! an approximation of Blender's OCIO AgX, not bit-exact with it.
//! `solis_gpu/src/shaders/blit.wgsl` implements the same math.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToneMap {
    Standard,
    Aces,
    Agx,
}

impl ToneMap {
    pub const ALL: [ToneMap; 3] = [ToneMap::Agx, ToneMap::Aces, ToneMap::Standard];

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "standard" | "srgb" | "linear" => Some(Self::Standard),
            "aces" | "filmic" => Some(Self::Aces),
            "agx" => Some(Self::Agx),
            _ => None,
        }
    }

    pub fn gpu_id(self) -> u32 {
        match self {
            Self::Standard => 0,
            Self::Aces => 1,
            Self::Agx => 2,
        }
    }

    pub fn toggled(self) -> Self {
        match self {
            Self::Standard => Self::Aces,
            Self::Aces => Self::Agx,
            Self::Agx => Self::Standard,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Aces => "aces",
            Self::Agx => "agx",
        }
    }

    /// UI label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::Aces => "ACES (Hill fit)",
            Self::Agx => "AgX",
        }
    }
}

pub fn srgb_oetf(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

pub fn srgb_eotf(x: f32) -> f32 {
    if x <= 0.040_45 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

const ACES_IN: [[f32; 3]; 3] = [
    [0.59719, 0.35458, 0.04823],
    [0.07600, 0.90834, 0.01566],
    [0.02840, 0.13383, 0.83777],
];
const ACES_OUT: [[f32; 3]; 3] = [
    [1.60475, -0.53108, -0.07367],
    [-0.10208, 1.10813, -0.00605],
    [-0.00327, -0.07276, 1.07602],
];

fn mul(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2])
}

fn rrt_odt(x: f32) -> f32 {
    let a = x * (x + 0.024_578_6) - 0.000_090_537;
    let b = x * (0.983_729 * x + 0.432_951) + 0.238_081;
    a / b
}

/// Stephen Hill's fitted ACES RRT+ODT (linear in, display-linear out in [0, 1]).
pub fn aces_fitted(rgb: [f32; 3]) -> [f32; 3] {
    let v = mul(&ACES_IN, rgb).map(rrt_odt);
    mul(&ACES_OUT, v).map(|x| x.clamp(0.0, 1.0))
}

const AGX_IN: [[f32; 3]; 3] = [
    [0.842_479_06, 0.078_433_6, 0.079_223_745],
    [0.042_328_242, 0.878_468_6, 0.079_166_13],
    [0.042_375_654, 0.078_433_6, 0.879_143],
];
const AGX_OUT: [[f32; 3]; 3] = [
    [1.196_879, -0.098_020_88, -0.099_029_74],
    [-0.052_896_85, 1.151_903_1, -0.098_961_18],
    [-0.052_971_635, -0.098_043_45, 1.151_073_7],
];
const AGX_MIN_EV: f32 = -12.473_93;
const AGX_MAX_EV: f32 = 4.026_069;

fn agx_contrast(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
        - 0.002_32
}

/// AgX base (linear Rec.709 in, display-linear out in [0, 1]).
pub fn agx(rgb: [f32; 3]) -> [f32; 3] {
    let v = mul(&AGX_IN, rgb).map(|x| {
        let ev = x.max(1e-10).log2().clamp(AGX_MIN_EV, AGX_MAX_EV);
        agx_contrast((ev - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV))
    });
    mul(&AGX_OUT, v).map(|x| x.max(0.0).powf(2.2).clamp(0.0, 1.0))
}

/// Linear scene radiance -> encoded sRGB in [0, 1].
pub fn display_rgb(linear: [f32; 3], exposure: f32, mode: ToneMap) -> [f32; 3] {
    let scale = exposure.exp2();
    let c = linear.map(|x| (x * scale).max(0.0));
    let mapped = match mode {
        ToneMap::Standard => c.map(|x| x.min(1.0)),
        ToneMap::Aces => aces_fitted(c),
        ToneMap::Agx => agx(c),
    };
    mapped.map(srgb_oetf)
}

pub fn to_u8(x: f32) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Resolves an accumulation buffer (rgb sum, sample count in w) to RGBA8.
pub fn resolve_rgba8(accum: &[[f32; 4]], exposure: f32, mode: ToneMap) -> Vec<u8> {
    accum
        .iter()
        .flat_map(|a| {
            let w = a[3].max(1.0);
            let d = display_rgb([a[0] / w, a[1] / w, a[2] / w], exposure, mode);
            [to_u8(d[0]), to_u8(d[1]), to_u8(d[2]), 255]
        })
        .collect()
}
