//! Re-exports the canonical 112-byte [`GpuSh9Probe`] and 64-byte [`GpuSh9VolumeDesc`] ABI
//! from `unbound_3d_render::sh9` so `#215` (GPU Compute IBL) and `#220` (SH9 Light Probes)
//! share a single source of truth with zero ABI drift.

pub use unbound_3d_render::sh9::{
    GpuSh9Probe, GpuSh9VolumeDesc, MAX_SH9_VOLUME_PROBES, SH_C0, SH_C1, SH_C2_XX, SH_C2_XY,
    SH_C2_ZZ, SH9_VOLUME_FLAG_ENABLED, SH9_VOLUME_FLAG_WRAP_FALLBACK_SKY, Sh9VolumeDescInput,
    Sh9VolumeValidationError,
};
