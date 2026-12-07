// Sample generators. params.sampler_kind: 0 = PCG white noise, 1 = Owen-scrambled Sobol.
// Sobol path mirrors solis_core::sobol (Burley 2020): padded 4D sets, shuffled index,
// per-dimension nested uniform scrambling. Set 0 = camera, 1 + 2k = BSDF, 2 + 2k = light.

var<private> rng_state: u32;
var<private> px_seed: u32;
var<private> sample_index: u32;

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn rand_pcg() -> f32 {
    rng_state = pcg(rng_state);
    return f32(rng_state >> 8u) * (1.0 / 16777216.0);
}

fn laine_karras(x: u32, seed: u32) -> u32 {
    var v = x + seed;
    v ^= v * 0x6c50b47cu;
    v ^= v * 0xb82f1e52u;
    v ^= v * 0xc7afe638u;
    v ^= v * 0x8d22f6e6u;
    return v;
}

fn nested_uniform_scramble(x: u32, seed: u32) -> u32 {
    return reverseBits(laine_karras(reverseBits(x), seed));
}

// Byte-sliced XOR tables (solis_core::sobol::sobol_byte_tables): 4 lookups, no bit loop.
fn sobol(index: u32, dim: u32) -> u32 {
    if dim == 0u { return reverseBits(index); }
    let b = TAB_SOBOL + (dim - 1u) * 1024u;
    return tables[b + (index & 255u)]
        ^ tables[b + 256u + ((index >> 8u) & 255u)]
        ^ tables[b + 512u + ((index >> 16u) & 255u)]
        ^ tables[b + 768u + (index >> 24u)];
}

fn owen_dim(idx: u32, dim: u32, seed: u32) -> f32 {
    let v = nested_uniform_scramble(sobol(idx, dim), pcg(seed ^ (dim * 0x9E3779B9u)));
    return f32(v >> 8u) * (1.0 / 16777216.0);
}

fn sample4(dim_set: u32) -> vec4<f32> {
    if params.sampler_kind == 0u {
        return vec4<f32>(rand_pcg(), rand_pcg(), rand_pcg(), rand_pcg());
    }
    let seed = pcg(px_seed ^ pcg(dim_set * 0x9E3779B9u + 0x632BE5ABu));
    let idx = nested_uniform_scramble(sample_index, seed);
    return vec4<f32>(
        owen_dim(idx, 0u, seed),
        owen_dim(idx, 1u, seed),
        owen_dim(idx, 2u, seed),
        owen_dim(idx, 3u, seed),
    );
}

fn start_sample(pixel: u32, s: u32) {
    sample_index = params.frame + s;
    px_seed = pcg(pixel ^ pcg(params.seed + 0x2545F491u));
    rng_state = pcg(pcg(pixel) ^ pcg(params.frame + params.seed * 0x9E3779B9u + s + 0x68bc21ebu));
}
