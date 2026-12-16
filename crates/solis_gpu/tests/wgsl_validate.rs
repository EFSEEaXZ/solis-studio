//! Parses and validates the WGSL modules with naga (no GPU needed), so shader
//! errors fail `cargo test` even on machines without an adapter.

fn validate(name: &str, src: &str) {
    let module = match naga::front::wgsl::parse_str(src) {
        Ok(m) => m,
        Err(e) => panic!("{name}: {}", e.emit_to_string(src)),
    };
    let mut v = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    if let Err(e) = v.validate(&module) {
        panic!("{name}: {}", e.emit_to_string(src));
    }
}

#[test]
fn trace_kernel_is_valid_wgsl() {
    validate("trace", solis_gpu::tracer::SHADER);
}

#[test]
fn blit_shader_is_valid_wgsl() {
    validate("blit", include_str!("../src/shaders/blit.wgsl"));
}

#[test]
fn bloom_shader_is_valid_wgsl() {
    validate("bloom", solis_gpu::display::BLOOM_SHADER);
}

#[test]
fn refit_shader_is_valid_wgsl() {
    validate("refit", solis_gpu::deform::SHADER);
}

#[test]
fn denoise_shader_is_valid_wgsl() {
    validate("denoise", solis_gpu::denoise::SHADER);
}
