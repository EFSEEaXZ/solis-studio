//! Scalp mask fitting and determinism of the editor groom.

use solis_core::glam::Vec3;
use solis_core::primitives::uv_sphere;

use super::auto_mask;

#[test]
fn auto_mask_fits_the_cranium() {
    let m = uv_sphere("Head", Vec3::ZERO, 0.1, 32, 16, 0);
    let mask = auto_mask(&m.positions);
    assert!((mask.center.x).abs() < 1e-3 && (mask.center.z).abs() < 1e-3);
    assert!(mask.radius > 0.1 && mask.radius < 0.15, "{mask:?}");
    // Hairline: crown inside, chin and face outside.
    assert!(mask.contains(Vec3::new(0.0, 0.1, 0.0), Vec3::Y));
    assert!(!mask.contains(Vec3::new(0.0, -0.1, 0.0), Vec3::NEG_Y));
    assert!(!mask.contains(Vec3::new(0.0, 0.0, 0.1), Vec3::Z));
    assert!(mask.contains(Vec3::new(0.0, 0.0, -0.1), Vec3::NEG_Z));
}

#[test]
fn auto_mask_of_empty_mesh_is_default() {
    assert_eq!(auto_mask(&[]), solis_hair::Mask::default());
}
