//! 单轨 Vulkan 1.3 Bindless 资源句柄与帧世代契约。
//!
//! 本模块仅定义画风中立、零裸 Vulkan 句柄泄漏的强类型索引与只读查询 trait，
//! 供全局贴图池、自定义 SSBO、通用材质载荷与延迟销毁机制对接。

use core::fmt;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
pub use unbound_3d_core::{MaterialHandle, RenderLayerMask};

/// 帧世代编号，用于 Bindless 资源池按已完成帧世代执行安全延迟销毁。
#[repr(transparent)]
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Pod,
    Zeroable,
    Serialize,
    Deserialize,
)]
pub struct FrameGeneration(pub u64);

impl FrameGeneration {
    /// 初始帧世代（`0`）。
    pub const ZERO: Self = Self(0);

    /// 从原始 `u64` 世代编号构造。
    #[inline]
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// 返回底层 `u64` 世代编号。
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// 返回下一个饱和递增的帧世代编号。
    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

impl fmt::Display for FrameGeneration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FrameGeneration({})", self.0)
    }
}

macro_rules! define_bindless_handle {
    ($(#[$meta:meta])* $name:ident, $label:literal) => {
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(
            Debug,
            Clone,
            Copy,
            PartialEq,
            Eq,
            PartialOrd,
            Ord,
            Hash,
            Pod,
            Zeroable,
            Serialize,
            Deserialize,
        )]
        pub struct $name(pub u32);

        impl Default for $name {
            /// 默认返回 [`Self::INVALID`]，避免未赋值句柄静默引用槽位 0。
            #[inline]
            fn default() -> Self {
                Self::INVALID
            }
        }

        impl $name {
            /// 无效/哨兵句柄（`u32::MAX`）。
            pub const INVALID: Self = Self(u32::MAX);

            /// 从原始 `u32` Bindless 槽位编号构造。
            #[inline]
            #[must_use]
            pub const fn new(raw: u32) -> Self {
                Self(raw)
            }

            /// 返回底层 `u32` Bindless 槽位编号。
            #[inline]
            #[must_use]
            pub const fn raw(self) -> u32 {
                self.0
            }

            /// 判断当前句柄是否为有效槽位（不等于 [`Self::INVALID`]）。
            #[inline]
            #[must_use]
            pub const fn is_valid(self) -> bool {
                self.0 != Self::INVALID.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                if self.is_valid() {
                    write!(f, "{}({})", $label, self.0)
                } else {
                    write!(f, "{}(INVALID)", $label)
                }
            }
        }
    };
}

define_bindless_handle!(
    /// Bindless 全局贴图槽位句柄（索引 `0` 为有效槽位，`u32::MAX` 为无效哨兵）。
    BindlessTextureHandle,
    "BindlessTextureHandle"
);

define_bindless_handle!(
    /// Bindless 全局存储缓冲（SSBO）槽位句柄（索引 `0` 为有效槽位，`u32::MAX` 为无效哨兵）。
    BindlessBufferHandle,
    "BindlessBufferHandle"
);

define_bindless_handle!(
    /// Bindless 全局采样器（Sampler）槽位句柄（索引 `0` 为有效槽位，`u32::MAX` 为无效哨兵）。
    BindlessSamplerHandle,
    "BindlessSamplerHandle"
);

define_bindless_handle!(
    /// Bindless 全局立方体贴图（`TextureCube[]`）槽位句柄（索引 `0` 为有效槽位，`u32::MAX` 为无效哨兵）。
    BindlessCubemapHandle,
    "BindlessCubemapHandle"
);

/// Bindless 资源句柄类别枚举（用于诊断、反射校验与资源生命周期追踪）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BindlessHandleKind {
    /// 全局贴图槽位。
    Texture,
    /// 全局存储缓冲（SSBO）槽位。
    Buffer,
    /// 全局采样器槽位。
    Sampler,
    /// 全局通用材质槽位。
    Material,
    /// 全局立方体贴图（`TextureCube[]`）槽位。
    Cubemap,
}

/// Bindless 资源池只读查询契约（供多视口共享资产池与策略构图期校验消费）。
pub trait BindlessResourcePool: Send + Sync {
    /// 返回资源池当前最新的帧世代编号。
    fn current_generation(&self) -> FrameGeneration;

    /// 判断指定贴图句柄当前是否仍处于有效存活状态。
    fn is_texture_valid(&self, handle: BindlessTextureHandle) -> bool;

    /// 判断指定缓冲句柄当前是否仍处于有效存活状态。
    fn is_buffer_valid(&self, handle: BindlessBufferHandle) -> bool;

    /// 判断指定采样器句柄当前是否仍处于有效存活状态。
    fn is_sampler_valid(&self, handle: BindlessSamplerHandle) -> bool;

    /// 判断指定材质句柄当前是否仍处于有效存活状态。
    fn is_material_valid(&self, handle: MaterialHandle) -> bool;

    /// 判断指定立方体贴图句柄当前是否仍处于有效存活状态。
    fn is_cubemap_valid(&self, _handle: BindlessCubemapHandle) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, size_of};

    use bytemuck::{Pod, Zeroable};

    use super::{
        BindlessBufferHandle, BindlessCubemapHandle, BindlessHandleKind, BindlessSamplerHandle,
        BindlessTextureHandle, FrameGeneration, MaterialHandle, RenderLayerMask,
    };

    #[test]
    fn bindless_handles_have_pod_layout_invalid_default_and_serde_roundtrip() {
        assert_eq!(size_of::<BindlessTextureHandle>(), 4);
        assert_eq!(align_of::<BindlessTextureHandle>(), 4);
        assert_eq!(size_of::<BindlessBufferHandle>(), 4);
        assert_eq!(size_of::<BindlessSamplerHandle>(), 4);
        assert_eq!(size_of::<BindlessCubemapHandle>(), 4);
        assert_eq!(size_of::<FrameGeneration>(), 8);

        assert_eq!(
            BindlessTextureHandle::default(),
            BindlessTextureHandle::INVALID
        );
        assert!(!BindlessTextureHandle::INVALID.is_valid());
        assert!(BindlessTextureHandle::new(0).is_valid());
        assert_eq!(
            BindlessTextureHandle::new(3).to_string(),
            "BindlessTextureHandle(3)"
        );
        assert_eq!(
            BindlessTextureHandle::INVALID.to_string(),
            "BindlessTextureHandle(INVALID)"
        );

        assert_eq!(
            BindlessBufferHandle::default(),
            BindlessBufferHandle::INVALID
        );
        assert!(BindlessBufferHandle::new(9).is_valid());
        assert_eq!(
            BindlessSamplerHandle::default(),
            BindlessSamplerHandle::INVALID
        );
        assert!(BindlessSamplerHandle::new(1).is_valid());
        assert_eq!(
            BindlessCubemapHandle::default(),
            BindlessCubemapHandle::INVALID
        );
        assert!(!BindlessCubemapHandle::INVALID.is_valid());
        assert!(BindlessCubemapHandle::new(0).is_valid());
        assert_eq!(
            BindlessCubemapHandle::new(2).to_string(),
            "BindlessCubemapHandle(2)"
        );
        assert_eq!(
            BindlessCubemapHandle::INVALID.to_string(),
            "BindlessCubemapHandle(INVALID)"
        );
        assert_ne!(BindlessHandleKind::Cubemap, BindlessHandleKind::Texture);

        assert_eq!(FrameGeneration::ZERO.next(), FrameGeneration::new(1));
        assert_eq!(
            FrameGeneration::new(u64::MAX).next(),
            FrameGeneration::new(u64::MAX)
        );
        assert_eq!(FrameGeneration::new(5).to_string(), "FrameGeneration(5)");

        #[repr(C)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
        struct TestPushPayload {
            tex: BindlessTextureHandle,
            buf: BindlessBufferHandle,
            sampler: BindlessSamplerHandle,
            material: MaterialHandle,
            layer: RenderLayerMask,
        }

        assert_eq!(size_of::<TestPushPayload>(), 24);
        let payload = TestPushPayload {
            tex: BindlessTextureHandle::new(1),
            buf: BindlessBufferHandle::new(2),
            sampler: BindlessSamplerHandle::new(3),
            material: MaterialHandle::new(4),
            layer: RenderLayerMask::layer(7),
        };
        let bytes = bytemuck::bytes_of(&payload);
        let roundtrip: &TestPushPayload = bytemuck::from_bytes(bytes);
        assert_eq!(*roundtrip, payload);

        let json = serde_json::to_string(&(
            payload.tex,
            payload.buf,
            payload.sampler,
            payload.material,
            payload.layer,
            BindlessHandleKind::Material,
        ))
        .expect("serialize bindless tuple");
        let decoded: (
            BindlessTextureHandle,
            BindlessBufferHandle,
            BindlessSamplerHandle,
            MaterialHandle,
            RenderLayerMask,
            BindlessHandleKind,
        ) = serde_json::from_str(&json).expect("deserialize bindless tuple");
        assert_eq!(decoded.0, payload.tex);
        assert_eq!(decoded.3, payload.material);
        assert_eq!(decoded.4, payload.layer);
        assert_eq!(decoded.5, BindlessHandleKind::Material);
    }
}
