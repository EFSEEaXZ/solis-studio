//! Built-in 2D profile generators for [`crate::Csg::Lathe`] and [`crate::Csg::Extrude`].
//! Lathe profiles live in `(radius >= 0, y)`; extrude profiles are closed XY polygons.

use std::f32::consts::TAU;

pub const LATHE_PRESETS: [&str; 5] = ["Vase", "Goblet", "Column", "WheelRim", "Pawn"];
pub const EXTRUDE_PRESETS: [&str; 5] = ["HexNut", "Gear", "Star", "Arch", "BracketL"];

/// Returns a closed 2D `(radius, y)` lathe profile scaled to overall size `s`.
pub fn lathe_preset(name: &str, s: f32) -> Option<Vec<[f32; 2]>> {
    let s = s.max(1e-3);
    let raw: Vec<[f32; 2]> = match name.trim().to_ascii_lowercase().as_str() {
        "vase" => vec![
            [0.0, -0.50],
            [0.24, -0.50],
            [0.27, -0.44],
            [0.22, -0.35],
            [0.36, -0.10],
            [0.34, 0.14],
            [0.18, 0.34],
            [0.24, 0.48],
            [0.20, 0.50],
            [0.14, 0.34],
            [0.28, 0.12],
            [0.30, -0.10],
            [0.18, -0.38],
            [0.0, -0.42],
        ],
        "goblet" => vec![
            [0.0, -0.50],
            [0.26, -0.50],
            [0.26, -0.45],
            [0.07, -0.41],
            [0.05, -0.04],
            [0.10, 0.04],
            [0.30, 0.22],
            [0.32, 0.48],
            [0.28, 0.50],
            [0.25, 0.24],
            [0.09, 0.08],
            [0.0, 0.06],
        ],
        "column" => vec![
            [0.0, -0.50],
            [0.32, -0.50],
            [0.32, -0.42],
            [0.24, -0.38],
            [0.20, -0.34],
            [0.18, 0.34],
            [0.24, 0.38],
            [0.32, 0.42],
            [0.32, 0.50],
            [0.0, 0.50],
        ],
        "wheelrim" | "wheel_rim" | "rim" => vec![
            [0.24, -0.22],
            [0.48, -0.22],
            [0.50, -0.16],
            [0.44, -0.14],
            [0.44, 0.14],
            [0.50, 0.16],
            [0.48, 0.22],
            [0.24, 0.22],
            [0.24, 0.14],
            [0.34, 0.10],
            [0.34, -0.10],
            [0.24, -0.14],
        ],
        "pawn" | "chess_pawn" => vec![
            [0.0, -0.50],
            [0.28, -0.50],
            [0.28, -0.42],
            [0.20, -0.36],
            [0.15, -0.18],
            [0.10, 0.12],
            [0.16, 0.17],
            [0.10, 0.22],
            [0.17, 0.32],
            [0.15, 0.43],
            [0.07, 0.49],
            [0.0, 0.50],
        ],
        _ => return None,
    };
    Some(raw.into_iter().map(|[r, y]| [r * s, y * s]).collect())
}

/// Returns a closed 2D `(x, y)` extrusion polygon scaled to overall size `s`.
pub fn extrude_preset(name: &str, s: f32) -> Option<Vec<[f32; 2]>> {
    let s = s.max(1e-3);
    let r = s * 0.5;
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "hexnut" | "hex_nut" | "hex" => (0..6)
            .map(|i| {
                let a = i as f32 * TAU / 6.0;
                [a.cos() * r, a.sin() * r]
            })
            .collect(),
        "gear" => {
            let teeth = 10usize;
            let mut pts = Vec::with_capacity(teeth * 4);
            let r_in = r * 0.76;
            let r_out = r;
            for i in 0..teeth {
                let a0 = (i as f32) * TAU / teeth as f32;
                let step = TAU / teeth as f32;
                let angles = [
                    (a0 + step * 0.08, r_in),
                    (a0 + step * 0.22, r_out),
                    (a0 + step * 0.52, r_out),
                    (a0 + step * 0.66, r_in),
                ];
                for (a, rad) in angles {
                    pts.push([a.cos() * rad, a.sin() * rad]);
                }
            }
            pts
        }
        "star" => {
            let tips = 5usize;
            (0..tips * 2)
                .map(|i| {
                    let a = i as f32 * TAU / (tips * 2) as f32 + std::f32::consts::FRAC_PI_2;
                    let rad = if i % 2 == 0 { r } else { r * 0.42 };
                    [a.cos() * rad, a.sin() * rad]
                })
                .collect()
        }
        "arch" => {
            let mut pts = vec![[-r, -r], [r, -r], [r, 0.0]];
            let segs = 10usize;
            for i in 1..segs {
                let a = (i as f32 / segs as f32) * std::f32::consts::PI;
                pts.push([a.cos() * r, a.sin() * r]);
            }
            pts.push([-r, 0.0]);
            pts
        }
        "bracketl" | "bracket_l" | "bracket" => {
            let t = r * 0.42;
            vec![
                [-r, -r],
                [r, -r],
                [r, -r + t],
                [-r + t, -r + t],
                [-r + t, r],
                [-r, r],
            ]
        }
        _ => return None,
    })
}
