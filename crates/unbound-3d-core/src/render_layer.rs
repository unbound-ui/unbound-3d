use core::fmt;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable, Serialize, Deserialize,
)]
pub struct RenderLayerMask(pub u64);

impl Default for RenderLayerMask {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl RenderLayerMask {
    pub const MAX_LAYERS: u32 = u64::BITS;

    pub const EMPTY: Self = Self(0);

    pub const DEFAULT: Self = Self(1_u64);

    pub const ALL: Self = Self(u64::MAX);

    #[inline]
    #[must_use]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn from_layer_index(index: u32) -> Option<Self> {
        if index < Self::MAX_LAYERS {
            Some(Self(1_u64 << index))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn layer(index: u32) -> Self {
        if let Some(mask) = Self::from_layer_index(index) {
            mask
        } else {
            Self::EMPTY
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline]
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    #[inline]
    #[must_use]
    pub const fn complement(self) -> Self {
        Self(!self.0)
    }

    #[inline]
    #[must_use]
    pub const fn with_layer(self, index: u32) -> Self {
        if index < Self::MAX_LAYERS {
            Self(self.0 | (1_u64 << index))
        } else {
            self
        }
    }

    #[inline]
    #[must_use]
    pub const fn without_layer(self, index: u32) -> Self {
        if index < Self::MAX_LAYERS {
            Self(self.0 & !(1_u64 << index))
        } else {
            self
        }
    }

    #[inline]
    #[must_use]
    pub const fn layer_count(self) -> u32 {
        self.0.count_ones()
    }
}

impl BitOr for RenderLayerMask {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for RenderLayerMask {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for RenderLayerMask {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersection(rhs)
    }
}

impl BitAndAssign for RenderLayerMask {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl BitXor for RenderLayerMask {
    type Output = Self;

    #[inline]
    fn bitxor(self, rhs: Self) -> Self::Output {
        Self(self.0 ^ rhs.0)
    }
}

impl BitXorAssign for RenderLayerMask {
    #[inline]
    fn bitxor_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl Not for RenderLayerMask {
    type Output = Self;

    #[inline]
    fn not(self) -> Self::Output {
        self.complement()
    }
}

impl fmt::Display for RenderLayerMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#018x}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, size_of};

    use bytemuck::Zeroable;

    use super::RenderLayerMask;

    #[test]
    fn constants_defaults_and_bounds_behave_deterministically() {
        assert_eq!(RenderLayerMask::MAX_LAYERS, 64);
        assert_eq!(RenderLayerMask::EMPTY.raw(), 0);
        assert_eq!(RenderLayerMask::DEFAULT.raw(), 1);
        assert_eq!(RenderLayerMask::ALL.raw(), u64::MAX);
        assert_eq!(RenderLayerMask::default(), RenderLayerMask::DEFAULT);

        assert_eq!(
            RenderLayerMask::from_layer_index(0),
            Some(RenderLayerMask::DEFAULT)
        );
        assert_eq!(
            RenderLayerMask::from_layer_index(63),
            Some(RenderLayerMask::from_raw(1_u64 << 63))
        );
        assert_eq!(RenderLayerMask::from_layer_index(64), None);
        assert_eq!(RenderLayerMask::from_layer_index(u32::MAX), None);

        assert_eq!(RenderLayerMask::layer(64), RenderLayerMask::EMPTY);
        assert_eq!(RenderLayerMask::layer(u32::MAX), RenderLayerMask::EMPTY);
        assert_eq!(
            RenderLayerMask::DEFAULT.with_layer(64),
            RenderLayerMask::DEFAULT
        );
        assert_eq!(
            RenderLayerMask::DEFAULT.without_layer(64),
            RenderLayerMask::DEFAULT
        );
    }

    #[test]
    fn bitwise_operations_and_filtering_helpers_match_mask_semantics() {
        let character = RenderLayerMask::layer(1);
        let outline = RenderLayerMask::layer(63);
        let combined = character | outline;
        assert_eq!(combined, character.union(outline));
        assert_eq!(combined.layer_count(), 2);
        assert_eq!(RenderLayerMask::EMPTY.layer_count(), 0);
        assert_eq!(RenderLayerMask::ALL.layer_count(), 64);

        assert!(RenderLayerMask::EMPTY.is_empty());
        assert!(!combined.is_empty());
        assert!(combined.contains(character));
        assert!(combined.contains(outline));
        assert!(combined.contains(RenderLayerMask::EMPTY));
        assert!(!character.contains(combined));

        assert!(!RenderLayerMask::EMPTY.intersects(RenderLayerMask::ALL));
        assert!(!character.intersects(outline));
        assert!(combined.intersects(outline | RenderLayerMask::layer(5)));
        assert_eq!(combined & outline, outline);
        assert_eq!(combined.difference(character), outline);
        assert_eq!(!RenderLayerMask::EMPTY, RenderLayerMask::ALL);
        assert_eq!(combined ^ outline, character);

        let mut mutable = RenderLayerMask::EMPTY;
        mutable |= character;
        mutable |= outline;
        assert_eq!(mutable, combined);
        mutable &= outline;
        assert_eq!(mutable, outline);
        mutable ^= outline;
        assert_eq!(mutable, RenderLayerMask::EMPTY);

        let toggled = RenderLayerMask::EMPTY
            .with_layer(0)
            .with_layer(63)
            .without_layer(0);
        assert_eq!(toggled, outline);
    }

    #[test]
    fn pod_layout_and_display_formatting_are_stable() {
        assert_eq!(size_of::<RenderLayerMask>(), 8);
        assert_eq!(align_of::<RenderLayerMask>(), 8);
        assert_eq!(RenderLayerMask::zeroed(), RenderLayerMask::EMPTY);

        let mask = RenderLayerMask::from_raw(0x0123_4567_89ab_cdef);
        let bytes = bytemuck::bytes_of(&mask);
        assert_eq!(bytes.len(), 8);
        let roundtrip: &RenderLayerMask = bytemuck::from_bytes(bytes);
        assert_eq!(*roundtrip, mask);

        assert_eq!(RenderLayerMask::EMPTY.to_string(), "0x0000000000000000");
        assert_eq!(RenderLayerMask::ALL.to_string(), "0xffffffffffffffff");
    }
}
