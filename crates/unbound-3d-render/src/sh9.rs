//! Canonical L2 Spherical Harmonics (SH9) irradiance probe and 3D Uniform Grid volume ABI.
//!
//! This module is the single source of truth for:
//! - [`GpuSh9Probe`] (112 bytes, 16-byte aligned, matching `unbound.gi::GpuSh9Probe`),
//! - [`GpuSh9VolumeDesc`] (64 bytes, 16-byte aligned, matching `unbound.gi_sh9_volume::GpuSh9VolumeDesc`),
//! - Fail-Fast volume descriptor and probe buffer validation,
//! - CPU reference SH9 evaluation (irradiance, L0 ambient, dominant direction, and deringing).

use std::fmt;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

const PI: f32 = core::f32::consts::PI;

/// Real SH L0 basis normalization constant: `1 / (2 * sqrt(pi))`.
pub const SH_C0: f32 = 0.282_094_8;
/// Real SH L1 basis normalization constant: `sqrt(3 / (4 * pi))`.
pub const SH_C1: f32 = 0.488_602_52;
/// Real SH L2 (`xy`, `yz`, `xz`) basis normalization constant: `sqrt(15 / (4 * pi))`.
pub const SH_C2_XY: f32 = 1.092_548_4;
/// Real SH L2 (`3*z^2 - 1`) basis normalization constant: `sqrt(5 / (16 * pi))`.
pub const SH_C2_ZZ: f32 = 0.315_391_57;
/// Real SH L2 (`x^2 - y^2`) basis normalization constant: `sqrt(15 / (16 * pi))`.
pub const SH_C2_XX: f32 = 0.546_274_24;

/// Maximum probe count allowed in a single SH9 3D Uniform Grid volume (65,536 probes <= 7 MiB).
pub const MAX_SH9_VOLUME_PROBES: usize = 65_536;

/// Volume flag bit 0: volume is active and participates in sampling.
pub const SH9_VOLUME_FLAG_ENABLED: u32 = 1 << 0;
/// Volume flag bit 1: smoothly blend to global sky SH9 outside or near the volume boundary.
pub const SH9_VOLUME_FLAG_WRAP_FALLBACK_SKY: u32 = 1 << 1;

/// 112-byte channel-planar L2 SH9 irradiance probe (100% byte-aligned with `unbound.gi::GpuSh9Probe`).
///
/// Coefficients are pre-convolved with the Ramamoorthi-Hanrahan cosine kernel
/// `(A0 = pi, A1 = 2*pi/3, A2 = pi/4)`. Evaluating [`Self::eval_irradiance`] directly returns
/// physical hemispherical diffuse irradiance `E(n)` (for a uniform white furnace `L_i = 1`,
/// `E(n) = pi`, so PBR Lambertian diffuse must divide by `PI`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSh9Probe {
    /// Red channel L0 + L1 coefficients `(R0, R1, R2, R3)` for `(1, y, z, x)`.
    pub r_l0_l1: [f32; 4],
    /// Red channel L2 first 4 coefficients `(R4, R5, R6, R7)` for `(xy, yz, 3z^2-1, xz)`.
    pub r_l2_a: [f32; 4],
    /// Green channel L0 + L1 coefficients `(G0, G1, G2, G3)` for `(1, y, z, x)`.
    pub g_l0_l1: [f32; 4],
    /// Green channel L2 first 4 coefficients `(G4, G5, G6, G7)` for `(xy, yz, 3z^2-1, xz)`.
    pub g_l2_a: [f32; 4],
    /// Blue channel L0 + L1 coefficients `(B0, B1, B2, B3)` for `(1, y, z, x)`.
    pub b_l0_l1: [f32; 4],
    /// Blue channel L2 first 4 coefficients `(B4, B5, B6, B7)` for `(xy, yz, 3z^2-1, xz)`.
    pub b_l2_a: [f32; 4],
    /// RGB L2_8 (`x^2 - y^2`) coefficients and probe validity `(R8, G8, B8, validity)`.
    /// `validity == 0.0` marks an invalid probe (e.g. inside solid geometry) to prevent light leaking.
    pub rgb_l2_8_validity: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<GpuSh9Probe>() == 112);
    assert!(core::mem::align_of::<GpuSh9Probe>() == 16);
    assert!(core::mem::offset_of!(GpuSh9Probe, r_l0_l1) == 0x00);
    assert!(core::mem::offset_of!(GpuSh9Probe, r_l2_a) == 0x10);
    assert!(core::mem::offset_of!(GpuSh9Probe, g_l0_l1) == 0x20);
    assert!(core::mem::offset_of!(GpuSh9Probe, g_l2_a) == 0x30);
    assert!(core::mem::offset_of!(GpuSh9Probe, b_l0_l1) == 0x40);
    assert!(core::mem::offset_of!(GpuSh9Probe, b_l2_a) == 0x50);
    assert!(core::mem::offset_of!(GpuSh9Probe, rgb_l2_8_validity) == 0x60);
};

impl GpuSh9Probe {
    /// Constructs an analytical SH9 irradiance probe for a constant isotropic radiance field `L(w) = rgb`.
    #[must_use]
    pub fn uniform_radiance(rgb: [f32; 3]) -> Self {
        let scale = PI / SH_C0;
        Self {
            r_l0_l1: [rgb[0].max(0.0) * scale, 0.0, 0.0, 0.0],
            r_l2_a: [0.0; 4],
            g_l0_l1: [rgb[1].max(0.0) * scale, 0.0, 0.0, 0.0],
            g_l2_a: [0.0; 4],
            b_l0_l1: [rgb[2].max(0.0) * scale, 0.0, 0.0, 0.0],
            b_l2_a: [0.0; 4],
            rgb_l2_8_validity: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Constructs a zeroed invalid probe (`validity = 0.0`).
    #[must_use]
    pub const fn invalid() -> Self {
        Self {
            r_l0_l1: [0.0; 4],
            r_l2_a: [0.0; 4],
            g_l0_l1: [0.0; 4],
            g_l2_a: [0.0; 4],
            b_l0_l1: [0.0; 4],
            b_l2_a: [0.0; 4],
            rgb_l2_8_validity: [0.0; 4],
        }
    }

    /// Returns a copy of this probe with its validity weight set (clamped to `[0.0, 1.0]`).
    #[must_use]
    pub fn with_validity(mut self, validity: f32) -> Self {
        self.rgb_l2_8_validity[3] = if validity.is_finite() {
            validity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Evaluates physical hemispherical diffuse irradiance `E(n)` (clamped non-negative to prevent Gibbs ringing).
    ///
    /// Matches `unbound.gi::eval_sh9_irradiance` identically.
    #[must_use]
    pub fn eval_irradiance(&self, normal: Vec3) -> Vec3 {
        let n = if normal.length_squared() > 1e-12 {
            normal.normalize()
        } else {
            Vec3::Y
        };
        let b01 = [SH_C0, SH_C1 * n.y, SH_C1 * n.z, SH_C1 * n.x];
        let b2a = [
            SH_C2_XY * n.x * n.y,
            SH_C2_XY * n.y * n.z,
            SH_C2_ZZ * (3.0 * n.z * n.z - 1.0),
            SH_C2_XY * n.x * n.z,
        ];
        let b2_8 = SH_C2_XX * (n.x * n.x - n.y * n.y);

        let r = dot4(self.r_l0_l1, b01) + dot4(self.r_l2_a, b2a) + self.rgb_l2_8_validity[0] * b2_8;
        let g = dot4(self.g_l0_l1, b01) + dot4(self.g_l2_a, b2a) + self.rgb_l2_8_validity[1] * b2_8;
        let b = dot4(self.b_l0_l1, b01) + dot4(self.b_l2_a, b2a) + self.rgb_l2_8_validity[2] * b2_8;
        Vec3::new(r.max(0.0), g.max(0.0), b.max(0.0))
    }

    /// Returns the isotropic L0 ambient radiance (`E_0 / pi`, equal to `1.0` for a uniform white furnace `L_i = 1`).
    ///
    /// Designed for Toon shadow floor ambient so flat cel bands remain free of ringing blotches.
    #[must_use]
    pub fn eval_ambient_l0(&self) -> Vec3 {
        let factor = SH_C0 / PI;
        Vec3::new(
            (self.r_l0_l1[0] * factor).max(0.0),
            (self.g_l0_l1[0] * factor).max(0.0),
            (self.b_l0_l1[0] * factor).max(0.0),
        )
    }

    /// Extracts the dominant indirect light direction from the L1 luminance dipole (falls back to `+Y`).
    #[must_use]
    pub fn eval_dominant_direction(&self) -> Vec3 {
        self.eval_dominant_direction_with_fallback(Vec3::Y)
    }

    /// Extracts the dominant indirect light direction from the L1 luminance dipole with an explicit fallback direction.
    #[must_use]
    pub fn eval_dominant_direction_with_fallback(&self, fallback_dir: Vec3) -> Vec3 {
        let dy = 0.2126 * self.r_l0_l1[1] + 0.7152 * self.g_l0_l1[1] + 0.0722 * self.b_l0_l1[1];
        let dz = 0.2126 * self.r_l0_l1[2] + 0.7152 * self.g_l0_l1[2] + 0.0722 * self.b_l0_l1[2];
        let dx = 0.2126 * self.r_l0_l1[3] + 0.7152 * self.g_l0_l1[3] + 0.0722 * self.b_l0_l1[3];
        let dir = Vec3::new(dx, dy, dz);
        if dir.length_squared() < 1e-8 {
            if fallback_dir.length_squared() > 1e-12 {
                fallback_dir.normalize()
            } else {
                Vec3::Y
            }
        } else {
            dir.normalize()
        }
    }

    /// Extracts dominant indirect direction and bounce radiance color (`E(dir) / pi`) for Toon shading.
    #[must_use]
    pub fn eval_dominant_direction_and_color(&self, fallback_dir: Vec3) -> (Vec3, Vec3) {
        let dir = self.eval_dominant_direction_with_fallback(fallback_dir);
        let color = (self.eval_irradiance(dir) / PI).max(Vec3::ZERO);
        (dir, color)
    }

    /// Applies an optional Hanning deringing window to attenuate L1/L2 Gibbs ringing on sharp HDR lights.
    #[must_use]
    pub fn apply_hanning_deringing(&self, window_width: f32) -> Self {
        let w = window_width.max(2.0);
        let w1 = ((PI * 1.0) / w).cos().mul_add(0.5, 0.5);
        let w2 = ((PI * 2.0) / w).cos().mul_add(0.5, 0.5);
        Self {
            r_l0_l1: [
                self.r_l0_l1[0],
                self.r_l0_l1[1] * w1,
                self.r_l0_l1[2] * w1,
                self.r_l0_l1[3] * w1,
            ],
            r_l2_a: scale4(self.r_l2_a, w2),
            g_l0_l1: [
                self.g_l0_l1[0],
                self.g_l0_l1[1] * w1,
                self.g_l0_l1[2] * w1,
                self.g_l0_l1[3] * w1,
            ],
            g_l2_a: scale4(self.g_l2_a, w2),
            b_l0_l1: [
                self.b_l0_l1[0],
                self.b_l0_l1[1] * w1,
                self.b_l0_l1[2] * w1,
                self.b_l0_l1[3] * w1,
            ],
            b_l2_a: scale4(self.b_l2_a, w2),
            rgb_l2_8_validity: [
                self.rgb_l2_8_validity[0] * w2,
                self.rgb_l2_8_validity[1] * w2,
                self.rgb_l2_8_validity[2] * w2,
                self.rgb_l2_8_validity[3],
            ],
        }
    }

    /// Scales all 28 components by `factor`.
    #[must_use]
    pub fn scale(&self, factor: f32) -> Self {
        Self {
            r_l0_l1: scale4(self.r_l0_l1, factor),
            r_l2_a: scale4(self.r_l2_a, factor),
            g_l0_l1: scale4(self.g_l0_l1, factor),
            g_l2_a: scale4(self.g_l2_a, factor),
            b_l0_l1: scale4(self.b_l0_l1, factor),
            b_l2_a: scale4(self.b_l2_a, factor),
            rgb_l2_8_validity: scale4(self.rgb_l2_8_validity, factor),
        }
    }

    /// Component-wise sum of two probes.
    #[must_use]
    pub fn add(&self, other: &Self) -> Self {
        Self {
            r_l0_l1: add4(self.r_l0_l1, other.r_l0_l1),
            r_l2_a: add4(self.r_l2_a, other.r_l2_a),
            g_l0_l1: add4(self.g_l0_l1, other.g_l0_l1),
            g_l2_a: add4(self.g_l2_a, other.g_l2_a),
            b_l0_l1: add4(self.b_l0_l1, other.b_l0_l1),
            b_l2_a: add4(self.b_l2_a, other.b_l2_a),
            rgb_l2_8_validity: add4(self.rgb_l2_8_validity, other.rgb_l2_8_validity),
        }
    }

    /// Linearly interpolates between `self` and `other` with `t` clamped to `[0.0, 1.0]`.
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let k = t.clamp(0.0, 1.0);
        Self {
            r_l0_l1: lerp4(self.r_l0_l1, other.r_l0_l1, k),
            r_l2_a: lerp4(self.r_l2_a, other.r_l2_a, k),
            g_l0_l1: lerp4(self.g_l0_l1, other.g_l0_l1, k),
            g_l2_a: lerp4(self.g_l2_a, other.g_l2_a, k),
            b_l0_l1: lerp4(self.b_l0_l1, other.b_l0_l1, k),
            b_l2_a: lerp4(self.b_l2_a, other.b_l2_a, k),
            rgb_l2_8_validity: lerp4(self.rgb_l2_8_validity, other.rgb_l2_8_validity, k),
        }
    }

    /// Returns the validity weight (`1.0` = fully valid, `0.0` = invalid / inside solid geometry).
    #[must_use]
    pub const fn validity(&self) -> f32 {
        self.rgb_l2_8_validity[3]
    }

    /// Checks that all 28 float components are finite (no `NaN` or `Inf`).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        let all = [
            self.r_l0_l1,
            self.r_l2_a,
            self.g_l0_l1,
            self.g_l2_a,
            self.b_l0_l1,
            self.b_l2_a,
            self.rgb_l2_8_validity,
        ];
        all.iter().flatten().all(|v| v.is_finite())
    }

    /// Flattens the 7 `float4` vectors into a 28-element array in memory order.
    #[must_use]
    pub const fn to_raw_array(&self) -> [f32; 28] {
        [
            self.r_l0_l1[0],
            self.r_l0_l1[1],
            self.r_l0_l1[2],
            self.r_l0_l1[3],
            self.r_l2_a[0],
            self.r_l2_a[1],
            self.r_l2_a[2],
            self.r_l2_a[3],
            self.g_l0_l1[0],
            self.g_l0_l1[1],
            self.g_l0_l1[2],
            self.g_l0_l1[3],
            self.g_l2_a[0],
            self.g_l2_a[1],
            self.g_l2_a[2],
            self.g_l2_a[3],
            self.b_l0_l1[0],
            self.b_l0_l1[1],
            self.b_l0_l1[2],
            self.b_l0_l1[3],
            self.b_l2_a[0],
            self.b_l2_a[1],
            self.b_l2_a[2],
            self.b_l2_a[3],
            self.rgb_l2_8_validity[0],
            self.rgb_l2_8_validity[1],
            self.rgb_l2_8_validity[2],
            self.rgb_l2_8_validity[3],
        ]
    }

    /// Reconstructs a probe from 28 raw `f32` values in memory order.
    #[must_use]
    pub const fn from_raw_array(v: [f32; 28]) -> Self {
        Self {
            r_l0_l1: [v[0], v[1], v[2], v[3]],
            r_l2_a: [v[4], v[5], v[6], v[7]],
            g_l0_l1: [v[8], v[9], v[10], v[11]],
            g_l2_a: [v[12], v[13], v[14], v[15]],
            b_l0_l1: [v[16], v[17], v[18], v[19]],
            b_l2_a: [v[20], v[21], v[22], v[23]],
            rgb_l2_8_validity: [v[24], v[25], v[26], v[27]],
        }
    }
}

/// 64-byte SH9 3D Uniform Grid probe volume descriptor (100% byte-aligned with `unbound.gi_sh9_volume::GpuSh9VolumeDesc`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSh9VolumeDesc {
    /// World-space minimum corner of the probe grid AABB.
    pub aabb_min: [f32; 3],
    /// Interior edge fade distance in meters (`>= 0.0`).
    pub blend_distance: f32,
    /// Reciprocal cell size `(grid_dims - 1) / (aabb_max - aabb_min)`, with `0.0` for single-slice axes (`grid_dim == 1`).
    pub inv_cell_size: [f32; 3],
    /// Multi-volume blending priority (higher values take precedence).
    pub priority: i32,
    /// Probe grid dimensions `(nx, ny, nz)`, each `>= 1`.
    pub grid_dims: [u32; 3],
    /// Starting probe index inside the storage buffer referenced by `probe_buffer_handle`.
    pub probe_offset: u32,
    /// Bindless `set=0, binding=2` `STORAGE_BUFFER[]` handle.
    pub probe_buffer_handle: u32,
    /// Volume feature flags (`SH9_VOLUME_FLAG_*`).
    pub flags: u32,
    /// Reserved zero-initialized padding for 64-byte alignment.
    pub reserved: [u32; 2],
}

const _: () = {
    assert!(core::mem::size_of::<GpuSh9VolumeDesc>() == 64);
    assert!(core::mem::align_of::<GpuSh9VolumeDesc>() == 16);
    assert!(core::mem::offset_of!(GpuSh9VolumeDesc, aabb_min) == 0x00);
    assert!(core::mem::offset_of!(GpuSh9VolumeDesc, blend_distance) == 0x0C);
    assert!(core::mem::offset_of!(GpuSh9VolumeDesc, inv_cell_size) == 0x10);
    assert!(core::mem::offset_of!(GpuSh9VolumeDesc, priority) == 0x1C);
    assert!(core::mem::offset_of!(GpuSh9VolumeDesc, grid_dims) == 0x20);
    assert!(core::mem::offset_of!(GpuSh9VolumeDesc, probe_offset) == 0x2C);
    assert!(core::mem::offset_of!(GpuSh9VolumeDesc, probe_buffer_handle) == 0x30);
    assert!(core::mem::offset_of!(GpuSh9VolumeDesc, flags) == 0x34);
    assert!(core::mem::offset_of!(GpuSh9VolumeDesc, reserved) == 0x38);
};

/// Explicit, Fail-Fast input specification for constructing a [`GpuSh9VolumeDesc`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sh9VolumeDescInput {
    /// World-space minimum corner of the volume AABB.
    pub aabb_min: [f32; 3],
    /// World-space maximum corner of the volume AABB (must be strictly greater than `aabb_min` per axis).
    pub aabb_max: [f32; 3],
    /// Probe grid resolution `(nx, ny, nz)` (each axis `>= 1`, total `<= MAX_SH9_VOLUME_PROBES`).
    pub grid_dims: [u32; 3],
    /// Interior edge fade distance in meters (`>= 0.0`).
    pub blend_distance: f32,
    /// Multi-volume blending priority (higher values take precedence).
    pub priority: i32,
    /// Starting probe index inside the storage buffer.
    pub probe_offset: u32,
    /// Bindless `STORAGE_BUFFER[]` handle.
    pub probe_buffer_handle: u32,
    /// Volume flags (`SH9_VOLUME_FLAG_*`).
    pub flags: u32,
}

/// Fail-Fast validation errors for SH9 Light Probe volumes and probe buffers.
#[derive(Clone, Debug, PartialEq)]
pub enum Sh9VolumeValidationError {
    /// One or more grid dimensions are zero.
    ZeroGridDimension {
        /// The offending `(nx, ny, nz)` dimensions.
        grid_dims: [u32; 3],
    },
    /// Total probe count overflowed `usize` or exceeded [`MAX_SH9_VOLUME_PROBES`].
    ProbeCountExceedsLimit {
        /// Requested grid dimensions.
        grid_dims: [u32; 3],
        /// Maximum allowed probe count.
        max_probes: usize,
    },
    /// `aabb_min` or `aabb_max` contains non-finite values or `aabb_max <= aabb_min` on an axis.
    InvalidAabb {
        /// Minimum corner.
        aabb_min: [f32; 3],
        /// Maximum corner.
        aabb_max: [f32; 3],
    },
    /// `blend_distance` is negative or non-finite.
    InvalidBlendDistance {
        /// The invalid blend distance.
        blend_distance: f32,
    },
    /// Provided probe slice is too short for `probe_offset + probe_count`.
    ProbeSliceTooShort {
        /// Minimum required length.
        required: usize,
        /// Actual slice length.
        actual: usize,
    },
    /// A probe contains `NaN` or `Inf` in one or more components.
    NonFiniteProbe {
        /// Index of the invalid probe.
        index: usize,
    },
    /// Cubemap face size or slice length is invalid for SH9 projection.
    InvalidCubemapInput {
        /// Human-readable reason.
        reason: &'static str,
    },
}

impl fmt::Display for Sh9VolumeValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroGridDimension { grid_dims } => {
                write!(
                    f,
                    "SH9 volume grid_dims must all be >= 1, got {grid_dims:?}"
                )
            }
            Self::ProbeCountExceedsLimit {
                grid_dims,
                max_probes,
            } => write!(
                f,
                "SH9 volume grid_dims {grid_dims:?} exceeds max probe limit of {max_probes}"
            ),
            Self::InvalidAabb { aabb_min, aabb_max } => write!(
                f,
                "SH9 volume AABB must be finite with max > min on every axis, got min={aabb_min:?}, max={aabb_max:?}"
            ),
            Self::InvalidBlendDistance { blend_distance } => write!(
                f,
                "SH9 volume blend_distance must be finite and >= 0.0, got {blend_distance}"
            ),
            Self::ProbeSliceTooShort { required, actual } => write!(
                f,
                "SH9 probe slice length {actual} is smaller than required {required}"
            ),
            Self::NonFiniteProbe { index } => {
                write!(f, "SH9 probe at index {index} contains non-finite values")
            }
            Self::InvalidCubemapInput { reason } => {
                write!(f, "invalid SH9 cubemap projection input: {reason}")
            }
        }
    }
}

impl std::error::Error for Sh9VolumeValidationError {}

impl GpuSh9VolumeDesc {
    /// Validates `input` with Fail-Fast checks and builds a 64-byte [`GpuSh9VolumeDesc`].
    pub fn try_from_input(input: &Sh9VolumeDescInput) -> Result<Self, Sh9VolumeValidationError> {
        let [nx, ny, nz] = input.grid_dims;
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(Sh9VolumeValidationError::ZeroGridDimension {
                grid_dims: input.grid_dims,
            });
        }
        let total = (nx as usize)
            .checked_mul(ny as usize)
            .and_then(|v| v.checked_mul(nz as usize))
            .filter(|&v| v <= MAX_SH9_VOLUME_PROBES)
            .ok_or(Sh9VolumeValidationError::ProbeCountExceedsLimit {
                grid_dims: input.grid_dims,
                max_probes: MAX_SH9_VOLUME_PROBES,
            })?;
        let _ = total;

        let mut inv_cell_size = [0.0_f32; 3];
        for axis in 0..3 {
            let min_v = input.aabb_min[axis];
            let max_v = input.aabb_max[axis];
            let extent = max_v - min_v;
            if !min_v.is_finite() || !max_v.is_finite() || !extent.is_finite() || extent <= 0.0 {
                return Err(Sh9VolumeValidationError::InvalidAabb {
                    aabb_min: input.aabb_min,
                    aabb_max: input.aabb_max,
                });
            }
            let dim = input.grid_dims[axis];
            inv_cell_size[axis] = if dim == 1 {
                0.0
            } else {
                ((dim - 1) as f32) / extent
            };
        }

        if !input.blend_distance.is_finite() || input.blend_distance < 0.0 {
            return Err(Sh9VolumeValidationError::InvalidBlendDistance {
                blend_distance: input.blend_distance,
            });
        }

        Ok(Self {
            aabb_min: input.aabb_min,
            blend_distance: input.blend_distance,
            inv_cell_size,
            priority: input.priority,
            grid_dims: input.grid_dims,
            probe_offset: input.probe_offset,
            probe_buffer_handle: input.probe_buffer_handle,
            flags: input.flags,
            reserved: [0, 0],
        })
    }

    /// Returns total number of probes in this volume (`nx * ny * nz`).
    #[must_use]
    pub const fn probe_count(&self) -> usize {
        (self.grid_dims[0] as usize)
            .saturating_mul(self.grid_dims[1] as usize)
            .saturating_mul(self.grid_dims[2] as usize)
    }

    /// Computes the flat X-major, row-minor probe index `probe_offset + ix + iy * nx + iz * (nx * ny)`.
    #[must_use]
    pub const fn probe_index(&self, ix: u32, iy: u32, iz: u32) -> Option<usize> {
        if ix >= self.grid_dims[0] || iy >= self.grid_dims[1] || iz >= self.grid_dims[2] {
            return None;
        }
        let nx = self.grid_dims[0] as usize;
        let ny = self.grid_dims[1] as usize;
        let offset = self.probe_offset as usize;
        Some(offset + (ix as usize) + (iy as usize) * nx + (iz as usize) * nx * ny)
    }

    /// Computes the world-space position of probe `(ix, iy, iz)`.
    #[must_use]
    pub fn probe_world_position(&self, ix: u32, iy: u32, iz: u32) -> Vec3 {
        let cell_size = Vec3::new(
            if self.inv_cell_size[0] > 1e-8 {
                1.0 / self.inv_cell_size[0]
            } else {
                0.0
            },
            if self.inv_cell_size[1] > 1e-8 {
                1.0 / self.inv_cell_size[1]
            } else {
                0.0
            },
            if self.inv_cell_size[2] > 1e-8 {
                1.0 / self.inv_cell_size[2]
            } else {
                0.0
            },
        );
        Vec3::from_array(self.aabb_min) + Vec3::new(ix as f32, iy as f32, iz as f32) * cell_size
    }

    /// Validates that `probes` covers `probe_offset..probe_offset + probe_count` and every probe is finite.
    pub fn validate_probes(&self, probes: &[GpuSh9Probe]) -> Result<(), Sh9VolumeValidationError> {
        let start = self.probe_offset as usize;
        let required = start.saturating_add(self.probe_count());
        if probes.len() < required {
            return Err(Sh9VolumeValidationError::ProbeSliceTooShort {
                required,
                actual: probes.len(),
            });
        }
        for (idx, probe) in probes[start..required].iter().enumerate() {
            if !probe.is_finite() {
                return Err(Sh9VolumeValidationError::NonFiniteProbe { index: start + idx });
            }
        }
        Ok(())
    }
}

#[inline]
fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

#[inline]
fn scale4(a: [f32; 4], s: f32) -> [f32; 4] {
    [a[0] * s, a[1] * s, a[2] * s, a[3] * s]
}

#[inline]
fn add4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

#[inline]
fn lerp4(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sh9_channel_planar_roundtrip_1_to_28() {
        let mut expected = [0.0_f32; 28];
        for (i, slot) in expected.iter_mut().enumerate() {
            *slot = (i + 1) as f32;
        }
        let probe = GpuSh9Probe::from_raw_array(expected);
        assert_eq!(probe.r_l0_l1, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(probe.r_l2_a, [5.0, 6.0, 7.0, 8.0]);
        assert_eq!(probe.g_l0_l1, [9.0, 10.0, 11.0, 12.0]);
        assert_eq!(probe.g_l2_a, [13.0, 14.0, 15.0, 16.0]);
        assert_eq!(probe.b_l0_l1, [17.0, 18.0, 19.0, 20.0]);
        assert_eq!(probe.b_l2_a, [21.0, 22.0, 23.0, 24.0]);
        assert_eq!(probe.rgb_l2_8_validity, [25.0, 26.0, 27.0, 28.0]);
        assert_eq!(probe.to_raw_array(), expected);
        let bytes = bytemuck::bytes_of(&probe);
        assert_eq!(bytes.len(), 112);
        let decoded: GpuSh9Probe = bytemuck::pod_read_unaligned(bytes);
        assert_eq!(decoded, probe);
    }

    #[test]
    fn volume_desc_fail_fast_validation() {
        let valid_input = Sh9VolumeDescInput {
            aabb_min: [-2.0, 0.0, -2.0],
            aabb_max: [2.0, 4.0, 2.0],
            grid_dims: [2, 2, 2],
            blend_distance: 0.5,
            priority: 10,
            probe_offset: 0,
            probe_buffer_handle: 7,
            flags: SH9_VOLUME_FLAG_ENABLED | SH9_VOLUME_FLAG_WRAP_FALLBACK_SKY,
        };
        let desc = GpuSh9VolumeDesc::try_from_input(&valid_input).expect("valid volume desc");
        assert_eq!(desc.probe_count(), 8);
        assert_eq!(desc.inv_cell_size, [0.25, 0.25, 0.25]);
        assert_eq!(desc.probe_index(1, 0, 1), Some(5));
        assert_eq!(desc.probe_index(2, 0, 0), None);

        let mut zero_dim = valid_input;
        zero_dim.grid_dims = [2, 0, 2];
        assert!(matches!(
            GpuSh9VolumeDesc::try_from_input(&zero_dim),
            Err(Sh9VolumeValidationError::ZeroGridDimension { .. })
        ));

        let mut too_many = valid_input;
        too_many.grid_dims = [64, 64, 32];
        assert!(matches!(
            GpuSh9VolumeDesc::try_from_input(&too_many),
            Err(Sh9VolumeValidationError::ProbeCountExceedsLimit { .. })
        ));

        let mut inverted = valid_input;
        inverted.aabb_max[1] = inverted.aabb_min[1];
        assert!(matches!(
            GpuSh9VolumeDesc::try_from_input(&inverted),
            Err(Sh9VolumeValidationError::InvalidAabb { .. })
        ));

        let mut neg_blend = valid_input;
        neg_blend.blend_distance = -0.1;
        assert!(matches!(
            GpuSh9VolumeDesc::try_from_input(&neg_blend),
            Err(Sh9VolumeValidationError::InvalidBlendDistance { .. })
        ));
    }
}
