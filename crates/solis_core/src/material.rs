//! Materials and textures. The basic kinds (Lambert / mirror / smooth glass) stay
//! bit-exact; `Principled` is the simplified Blender Principled BSDF used for glTF.

use glam::Vec3;

pub use crate::hair_bsdf::HairShading;

/// Scattering model understood by the GPU tracer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialKind {
    /// Lambertian reflector (Cycles Diffuse BSDF, roughness 0).
    Diffuse,
    /// Perfect specular reflector without Fresnel (Cycles Glossy BSDF, roughness 0).
    Mirror,
    /// Smooth dielectric with exact Fresnel (Cycles Glass BSDF, roughness 0).
    Glass,
    /// Metallic / roughness / transmission model (Cycles Principled BSDF subset).
    Principled,
    /// Chiang 2016 hair fibre (Cycles Principled Hair BSDF, Chiang model, Melanin).
    Hair,
}

impl MaterialKind {
    pub fn gpu_id(self) -> u32 {
        match self {
            Self::Diffuse => 0,
            Self::Mirror => 1,
            Self::Glass => 2,
            Self::Principled => 3,
            Self::Hair => 4,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Diffuse => "diffuse",
            Self::Mirror => "mirror",
            Self::Glass => "glass",
            Self::Principled => "principled",
            Self::Hair => "hair",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        [
            Self::Diffuse,
            Self::Mirror,
            Self::Glass,
            Self::Principled,
            Self::Hair,
        ]
        .into_iter()
        .find(|k| k.name() == s)
    }
}

/// RGBA8 image. `srgb` marks colour data that is decoded after bilinear filtering
/// (Cycles filters byte images in their stored space, then converts).
#[derive(Debug, Clone, PartialEq)]
pub struct Texture {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub srgb: bool,
    pub rgba8: Vec<u8>,
}

/// Surface material. Emission is outgoing radiance (front face only unless
/// `two_sided_emission`, which is what Blender does for glTF emitters).
#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    pub name: String,
    pub kind: MaterialKind,
    /// Albedo (basic kinds) or base colour factor (principled).
    pub albedo: Vec3,
    pub emission: Vec3,
    pub ior: f32,
    pub metallic: f32,
    pub roughness: f32,
    pub transmission: f32,
    pub base_tex: Option<u32>,
    /// glTF metallicRoughness texture: G = roughness, B = metallic.
    pub mr_tex: Option<u32>,
    pub normal_tex: Option<u32>,
    pub normal_scale: f32,
    /// glTF occlusionTexture (red channel = ambient occlusion, linear).
    pub ao_tex: Option<u32>,
    /// Beer-Lambert absorption coefficient (1/m) inside transmissive volumes.
    pub absorption: Vec3,
    pub two_sided_emission: bool,
    /// Hair fibre inputs (used when `kind` is `Hair`; IOR comes from `ior`).
    pub hair: HairShading,
}

impl Material {
    pub fn diffuse(name: &str, albedo: Vec3) -> Self {
        Self {
            name: name.to_owned(),
            kind: MaterialKind::Diffuse,
            albedo,
            emission: Vec3::ZERO,
            ior: 1.0,
            metallic: 0.0,
            roughness: 1.0,
            transmission: 0.0,
            base_tex: None,
            mr_tex: None,
            normal_tex: None,
            normal_scale: 1.0,
            ao_tex: None,
            absorption: Vec3::ZERO,
            two_sided_emission: false,
            hair: HairShading::default(),
        }
    }

    /// Principled Hair (Chiang) material, IOR 1.55; `albedo` holds the display colour.
    pub fn hair(name: &str, hair: HairShading) -> Self {
        let sigma = crate::hair_bsdf::hair_sigma(&hair);
        Self {
            kind: MaterialKind::Hair,
            ior: 1.55,
            roughness: hair.roughness,
            hair,
            ..Self::diffuse(
                name,
                crate::hair_bsdf::hair_albedo(sigma, hair.radial_roughness),
            )
        }
    }

    /// Re-derives the display colour after editing `hair`.
    pub fn refresh_hair_albedo(&mut self) {
        let sigma = crate::hair_bsdf::hair_sigma(&self.hair);
        self.albedo = crate::hair_bsdf::hair_albedo(sigma, self.hair.radial_roughness);
    }

    pub fn mirror(name: &str, albedo: Vec3) -> Self {
        Self {
            kind: MaterialKind::Mirror,
            ..Self::diffuse(name, albedo)
        }
    }

    pub fn glass(name: &str, tint: Vec3, ior: f32) -> Self {
        Self {
            kind: MaterialKind::Glass,
            ior,
            ..Self::diffuse(name, tint)
        }
    }

    /// Principled material with the glTF defaults for everything not given.
    pub fn principled(name: &str, base: Vec3, metallic: f32, roughness: f32) -> Self {
        Self {
            kind: MaterialKind::Principled,
            ior: 1.5,
            metallic,
            roughness,
            ..Self::diffuse(name, base)
        }
    }

    /// Black one-sided emitter with the given radiance.
    pub fn emitter(name: &str, radiance: Vec3) -> Self {
        Self {
            emission: radiance,
            ..Self::diffuse(name, Vec3::ZERO)
        }
    }

    pub fn is_emissive(&self) -> bool {
        self.emission.max_element() > 0.0
    }

    pub fn textures(&self) -> impl Iterator<Item = u32> {
        [self.base_tex, self.mr_tex, self.normal_tex, self.ao_tex]
            .into_iter()
            .flatten()
    }
}
