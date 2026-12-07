//! Owen-scrambled Sobol sequence (Burley 2020, "Practical Hash-based Owen Scrambling").
//!
//! The WGSL sampler in `solis_gpu/src/shaders/sampler.wgsl` is a line-by-line mirror:
//! 4D Sobol (Joe-Kuo direction numbers), nested-uniform-scrambled index (shuffle)
//! and per-dimension Owen scrambling, padded across bounces by hashing the set id.
//!
//! ```
//! use solis_core::sobol::{owen_sobol, sobol};
//! // Dimension 0 is the van der Corput sequence.
//! assert_eq!(sobol(1, 0), 0x8000_0000);
//! assert_eq!(sobol(3, 1), 0x4000_0000);
//! // Every scrambled 2^k prefix keeps one point per 1/2^k interval.
//! let mut hit = [false; 16];
//! for i in 0..16 {
//!     hit[(owen_sobol(i, 2, 0xabcd) * 16.0) as usize] = true;
//! }
//! assert!(hit.iter().all(|&h| h));
//! ```

/// Number of Sobol dimensions with real direction numbers (one "4D set").
pub const SOBOL_DIMS: usize = 4;

/// Joe-Kuo `new-joe-kuo-6.21201` parameters (s, a, m) for dimensions 2..4.
const JOE_KUO: [(u32, u32, [u32; 3]); 3] =
    [(1, 0, [1, 0, 0]), (2, 1, [1, 3, 0]), (3, 1, [1, 3, 1])];

const fn build_dirs() -> [[u32; 32]; SOBOL_DIMS] {
    let mut v = [[0u32; 32]; SOBOL_DIMS];
    let mut k = 0;
    while k < 32 {
        v[0][k] = 1u32 << (31 - k);
        k += 1;
    }
    let mut d = 1;
    while d < SOBOL_DIMS {
        let (s, a, m) = JOE_KUO[d - 1];
        let s = s as usize;
        let mut k = 0;
        while k < 32 {
            if k < s {
                v[d][k] = m[k] << (31 - k);
            } else {
                let mut x = v[d][k - s] ^ (v[d][k - s] >> s);
                let mut j = 1;
                while j < s {
                    if (a >> (s - 1 - j)) & 1 == 1 {
                        x ^= v[d][k - j];
                    }
                    j += 1;
                }
                v[d][k] = x;
            }
            k += 1;
        }
        d += 1;
    }
    v
}

/// Direction numbers (the GPU gets them byte-sliced, see [`sobol_byte_tables`]).
pub const SOBOL_DIRECTIONS: [[u32; 32]; SOBOL_DIMS] = build_dirs();

/// Unscrambled Sobol point `index` in dimension `dim` (0..4) as a 0.32 fixed-point value.
pub fn sobol(index: u32, dim: usize) -> u32 {
    let dirs = &SOBOL_DIRECTIONS[dim % SOBOL_DIMS];
    let mut r = 0u32;
    let mut i = index;
    let mut b = 0;
    while i != 0 {
        if i & 1 == 1 {
            r ^= dirs[b];
        }
        i >>= 1;
        b += 1;
    }
    r
}

/// Byte-sliced XOR tables for dimensions 1..4: `t[(d - 1) * 1024 + byte * 256 + value]`
/// is the XOR of the direction numbers selected by `value` in that byte of the index.
/// The GPU evaluates a Sobol point with 4 lookups instead of a 32-step bit loop.
pub fn sobol_byte_tables() -> Vec<u32> {
    let mut t = vec![0u32; (SOBOL_DIMS - 1) * 1024];
    for d in 1..SOBOL_DIMS {
        for byte in 0..4 {
            for value in 0..256u32 {
                t[(d - 1) * 1024 + byte * 256 + value as usize] = sobol(value << (8 * byte), d);
            }
        }
    }
    t
}

/// Table-driven Sobol, bit-identical to [`sobol`] (mirror of the WGSL `sobol`).
pub fn sobol_from_tables(t: &[u32], index: u32, dim: usize) -> u32 {
    if dim == 0 {
        return index.reverse_bits();
    }
    let base = (dim - 1) * 1024;
    (0..4).fold(0, |acc, byte| {
        acc ^ t[base + byte * 256 + ((index >> (8 * byte)) & 255) as usize]
    })
}

/// PCG hash, identical to `pcg()` in WGSL.
pub fn pcg(v: u32) -> u32 {
    let s = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277_803_737);
    (w >> 22) ^ w
}

/// Laine-Karras style permutation that only lets higher bits depend on lower bits.
pub fn laine_karras(x: u32, seed: u32) -> u32 {
    let mut v = x.wrapping_add(seed);
    v ^= v.wrapping_mul(0x6c50_b47c);
    v ^= v.wrapping_mul(0xb82f_1e52);
    v ^= v.wrapping_mul(0xc7af_e638);
    v ^= v.wrapping_mul(0x8d22_f6e6);
    v
}

/// Owen scramble of a 0.32 fixed-point value (or index shuffle when applied to an index).
pub fn nested_uniform_scramble(x: u32, seed: u32) -> u32 {
    laine_karras(x.reverse_bits(), seed).reverse_bits()
}

/// Scrambled, shuffled Sobol sample in [0, 1).
pub fn owen_sobol(index: u32, dim: usize, seed: u32) -> f32 {
    let shuffled = nested_uniform_scramble(index, seed);
    let dim_seed = pcg(seed ^ (dim as u32).wrapping_mul(0x9E37_79B9));
    let v = nested_uniform_scramble(sobol(shuffled, dim), dim_seed);
    (v >> 8) as f32 * (1.0 / 16_777_216.0)
}
