//! Microfacet tables and the Sobol sampler (CPU mirrors of the WGSL code).

use solis_core::microfacet::{albedo, energy_scale, lookup_1d, lookup_2d, luts, N_E};
use solis_core::sobol::{
    owen_sobol, pcg, sobol, sobol_byte_tables, sobol_from_tables, SOBOL_DIRECTIONS,
};

#[test]
fn ggx_albedo_tables_are_physical() {
    let l = luts();
    // Smooth GGX with F = 1 reflects everything; rough GGX loses energy to multiple scattering.
    assert!(lookup_2d(&l.e, N_E, 0.0, 1.0) > 0.99);
    let rough = lookup_2d(&l.e, N_E, 1.0, 0.5);
    assert!(rough > 0.4 && rough < 0.9, "E(1, 0.5) = {rough}");
    for w in l.e_avg.windows(2) {
        assert!(w[1] <= w[0] + 1e-3, "E_avg must fall with roughness");
    }
    assert!(l.e_diel.iter().all(|&e| (0.0..=1.0).contains(&e)));
    // Dielectric Fresnel average at ior 1.5 (z = 0.447) is about 0.092.
    let favg = lookup_1d(&l.f_avg, (0.5f32 / 2.5).sqrt());
    assert!((favg - 0.092).abs() < 0.01, "F_avg(1.5) = {favg}");
}

#[test]
fn energy_compensation_restores_white_furnace() {
    let l = luts();
    for rough in [0.2f32, 0.5, 0.8, 1.0] {
        for mu in [0.2f32, 0.6, 1.0] {
            let e = albedo(mu, rough, |_| 1.0);
            let s = energy_scale(
                lookup_2d(&l.e, N_E, rough, mu),
                lookup_1d(&l.e_avg, rough),
                1.0,
            );
            assert!(
                (e * s - 1.0).abs() < 0.02,
                "rough {rough} mu {mu}: {}",
                e * s
            );
        }
    }
}

#[test]
fn sobol_directions_match_known_values() {
    // Dimension 1 is the Pascal matrix: v1 = 0b11 << 30.
    assert_eq!(SOBOL_DIRECTIONS[1][1], 0xC000_0000);
    // Joe-Kuo dimension 3 (s = 2, a = 1, m = 1, 3): points 0, .5, .75, .25, .375, ...
    assert_eq!(SOBOL_DIRECTIONS[2][1], 0xC000_0000);
    assert_eq!(SOBOL_DIRECTIONS[2][2], 0x6000_0000);
}

#[test]
fn owen_sobol_is_stratified_in_2d() {
    // Dimensions 0 and 1 of a Sobol (0,2)-sequence: 16 points fill a 4x4 grid exactly once.
    for seed in [1u32, 77, 0xdead_beef] {
        let mut cells = [0u32; 16];
        for i in 0..16 {
            let x = (owen_sobol(i, 0, seed) * 4.0) as usize;
            let y = (owen_sobol(i, 1, seed) * 4.0) as usize;
            cells[y * 4 + x] += 1;
        }
        assert!(cells.iter().all(|&c| c == 1), "seed {seed}: {cells:?}");
    }
}

#[test]
fn byte_tables_match_bit_loop() {
    let t = sobol_byte_tables();
    let mut x = 1u32;
    for _ in 0..10_000 {
        x = pcg(x);
        for d in 0..4 {
            assert_eq!(
                sobol_from_tables(&t, x, d),
                sobol(x, d),
                "index {x} dim {d}"
            );
        }
    }
}
