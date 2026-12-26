//! 官方 PBR 材质在通用 [`MaterialHandle`] 之上的强类型封装（ADR-0003 平权契约）。
//!
//! [`PbrMaterial`] 不享有任何渲染底座私有特权：
//! - 通过 [`PbrMaterialHandle`] 将 [`PbrMaterial`] 编码为标准 80 字节 `#[repr(C)]` [`MaterialUniform`]；
//! - 经由底座公开 API [`VulkanBindlessPool::upload_material`] / [`VulkanBindlessPool::update_material`] /
//!   [`VulkanBindlessPool::destroy_material`] 与外部自定义风格化材质完全平权地共享全局材质 SSBO。

use core::fmt;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{MaterialHandle, PbrMaterial};
use unbound_3d_render::{BindlessResourcePool, PbrMaterialSlot, RenderResult, VulkanBindlessPool};

use crate::renderer::MaterialUniform;

/// 指示 [`PbrMaterial`] 对应四张标准贴图槽是否已绑定有效纹理的标志位。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PbrMaterialTextureFlags {
    /// 是否绑定有效 BaseColor 贴图。
    pub has_base_color: bool,
    /// 是否绑定有效切线空间 Normal 贴图。
    pub has_normal: bool,
    /// 是否绑定有效线性 ORM（R=AO, G=Roughness, B=Metallic）贴图。
    pub has_orm: bool,
    /// 是否绑定有效 Emissive 贴图。
    pub has_emissive: bool,
}

impl PbrMaterialTextureFlags {
    /// 根据 [`PbrMaterial`] 各纹理槽是否为 `Some(_)` 推导默认标志位。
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

/// 指向通用 Bindless 材质 SSBO 中 PBR 材质槽位的强类型句柄。
///
/// 底层仅为 [`MaterialHandle`] 的零开销透明封装，不持有任何私有 Vulkan 对象或特权槽位。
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
    /// 无效哨兵句柄（对应 [`MaterialHandle::INVALID`]）。
    pub const INVALID: Self = Self(MaterialHandle::INVALID);

    /// 从通用 [`MaterialHandle`] 构造强类型 [`PbrMaterialHandle`]。
    #[inline]
    #[must_use]
    pub const fn from_material_handle(handle: MaterialHandle) -> Self {
        Self(handle)
    }

    /// 取出底层画风中立的通用 [`MaterialHandle`]。
    #[inline]
    #[must_use]
    pub const fn as_material_handle(self) -> MaterialHandle {
        self.0
    }

    /// 返回底层原始 `u32` 槽位索引。
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0.raw()
    }

    /// 判断当前句柄是否为有效槽位。
    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.0.is_valid()
    }

    /// 将 [`PbrMaterial`] 编码为标准 std140 [`MaterialUniform`] 字节载荷。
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

    /// 将 [`PbrMaterial`] 编码为 256 字节静态内联 [`PbrMaterialSlot`] 载荷。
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

    /// 通过底座公开 Bindless 资源池上传 256B [`PbrMaterialSlot`] 并返回强类型 [`PbrMaterialHandle`]。
    pub fn upload(
        pool: &mut VulkanBindlessPool,
        material: &PbrMaterial,
        flags: PbrMaterialTextureFlags,
    ) -> RenderResult<Self> {
        let slot = Self::encode_slot(material, flags);
        let handle = pool.upload_material(&slot)?;
        Ok(Self(handle))
    }

    /// 原地更新通用 Bindless 材质 SSBO 中该 PBR 材质的 256B 载荷。
    pub fn update(
        self,
        pool: &mut VulkanBindlessPool,
        material: &PbrMaterial,
        flags: PbrMaterialTextureFlags,
    ) -> RenderResult<()> {
        let slot = Self::encode_slot(material, flags);
        pool.update_material(self.0, &slot)
    }

    /// 将该 PBR 材质槽位交由底座 Bindless 资源池按帧代数延迟销毁。
    pub fn destroy(self, pool: &mut VulkanBindlessPool) -> RenderResult<()> {
        pool.destroy_material(self.0)
    }

    /// 查询该 PBR 材质句柄在只读 [`BindlessResourcePool`] 中是否仍然存活。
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
