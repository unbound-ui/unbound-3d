use core::fmt;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{MaterialHandle, PbrMaterial};
use unbound_3d_render::{BindlessResourcePool, PbrMaterialSlot, RenderResult, VulkanBindlessPool};

use crate::renderer::MaterialUniform;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PbrMaterialTextureFlags {
    pub has_base_color: bool,
    pub has_normal: bool,
    pub has_orm: bool,
    pub has_emissive: bool,
}

impl PbrMaterialTextureFlags {
    #[must_use]
    pub const fn from_material(mat: &PbrMaterial) -> Self {
        Self {
            has_base_color: mat.base_color_texture.is_some(),
            has_normal: mat.normal_texture.is_some(),
            has_orm: mat.orm_texture.is_some(),
            has_emissive: mat.emissive_texture.is_some(),
        }
    }
}

#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable, Serialize, Deserialize,
)]
pub struct PbrMaterialHandle(MaterialHandle);

impl Default for PbrMaterialHandle {
    #[inline]
    fn default() -> Self {
        Self(MaterialHandle::INVALID)
    }
}

impl PbrMaterialHandle {
    pub const INVALID: Self = Self(MaterialHandle::INVALID);

    #[inline]
    #[must_use]
    pub const fn from_material_handle(handle: MaterialHandle) -> Self {
        Self(handle)
    }

    #[inline]
    #[must_use]
    pub const fn as_material_handle(self) -> MaterialHandle {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0.raw()
    }

    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.0.is_valid()
    }

    #[must_use]
    pub fn encode_uniform(
        material: &PbrMaterial,
        flags: PbrMaterialTextureFlags,
    ) -> MaterialUniform {
        MaterialUniform::from_pbr_material(
            material,
            flags.has_base_color,
            flags.has_normal,
            flags.has_orm,
            flags.has_emissive,
        )
    }

    #[must_use]
    pub fn encode_slot(material: &PbrMaterial, flags: PbrMaterialTextureFlags) -> PbrMaterialSlot {
        PbrMaterialSlot::from_pbr_material(
            material,
            flags.has_base_color,
            flags.has_normal,
            flags.has_orm,
            flags.has_emissive,
        )
    }

    pub fn upload(
        pool: &mut VulkanBindlessPool,
        material: &PbrMaterial,
        flags: PbrMaterialTextureFlags,
    ) -> RenderResult<Self> {
        let slot = Self::encode_slot(material, flags);
        let handle = pool.upload_material(&slot)?;
        Ok(Self(handle))
    }

    pub fn update(
        self,
        pool: &mut VulkanBindlessPool,
        material: &PbrMaterial,
        flags: PbrMaterialTextureFlags,
    ) -> RenderResult<()> {
        let slot = Self::encode_slot(material, flags);
        pool.update_material(self.0, &slot)
    }

    pub fn destroy(self, pool: &mut VulkanBindlessPool) -> RenderResult<()> {
        pool.destroy_material(self.0)
    }

    #[must_use]
    pub fn is_alive_in(self, pool: &dyn BindlessResourcePool) -> bool {
        pool.is_material_valid(self.0)
    }
}

impl From<PbrMaterialHandle> for MaterialHandle {
    #[inline]
    fn from(value: PbrMaterialHandle) -> Self {
        value.0
    }
}

impl From<MaterialHandle> for PbrMaterialHandle {
    #[inline]
    fn from(value: MaterialHandle) -> Self {
        Self(value)
    }
}

impl fmt::Display for PbrMaterialHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PbrMaterialHandle({})", self.0)
    }
}
