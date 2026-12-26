use core::fmt;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
pub use unbound_3d_core::{MaterialHandle, RenderLayerMask};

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
    pub const ZERO: Self = Self(0);

    #[inline]
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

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
            #[inline]
            fn default() -> Self {
                Self::INVALID
            }
        }

        impl $name {
            pub const INVALID: Self = Self(u32::MAX);

            #[inline]
            #[must_use]
            pub const fn new(raw: u32) -> Self {
                Self(raw)
            }

            #[inline]
            #[must_use]
            pub const fn raw(self) -> u32 {
                self.0
            }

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

define_bindless_handle!(BindlessTextureHandle, "BindlessTextureHandle");

define_bindless_handle!(BindlessBufferHandle, "BindlessBufferHandle");

define_bindless_handle!(BindlessSamplerHandle, "BindlessSamplerHandle");

define_bindless_handle!(BindlessCubemapHandle, "BindlessCubemapHandle");

define_bindless_handle!(BindlessTexture3dHandle, "BindlessTexture3dHandle");

define_bindless_handle!(BindlessStorageImage2dHandle, "BindlessStorageImage2dHandle");

define_bindless_handle!(BindlessStorageImage3dHandle, "BindlessStorageImage3dHandle");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BindlessHandleKind {
    Texture,
    Buffer,
    Sampler,
    Material,
    Cubemap,
    Texture3d,
    StorageImage2d,
    StorageImage3d,
}

pub trait BindlessResourcePool: Send + Sync {
    fn current_generation(&self) -> FrameGeneration;

    fn is_texture_valid(&self, handle: BindlessTextureHandle) -> bool;

    fn is_buffer_valid(&self, handle: BindlessBufferHandle) -> bool;

    fn is_sampler_valid(&self, handle: BindlessSamplerHandle) -> bool;

    fn is_material_valid(&self, handle: MaterialHandle) -> bool;

    fn is_cubemap_valid(&self, _handle: BindlessCubemapHandle) -> bool {
        false
    }

    fn is_texture_3d_valid(&self, _handle: BindlessTexture3dHandle) -> bool {
        false
    }

    fn is_storage_image_2d_valid(&self, _handle: BindlessStorageImage2dHandle) -> bool {
        false
    }

    fn is_storage_image_3d_valid(&self, _handle: BindlessStorageImage3dHandle) -> bool {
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
