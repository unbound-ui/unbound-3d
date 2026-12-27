use std::fmt;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

pub const PIPELINE_CACHE_MAGIC: [u8; 8] = *b"U3DPCACH";
pub const PIPELINE_CACHE_FORMAT_VERSION: u32 = 1;
pub const PIPELINE_CACHE_HEADER_SIZE: usize = 40;

static ATOMIC_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

const CRC32_IEEE_POLY: u32 = 0xEDB8_8320;

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0_u32; 256];
    let mut i = 0_usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32_IEEE_POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = build_crc32_table();

#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in bytes {
        let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineCacheHeader {
    pub magic: [u8; 8],
    pub format_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub pipeline_cache_uuid: [u8; 16],
    pub payload_crc32: u32,
}

impl PipelineCacheHeader {
    #[must_use]
    pub fn from_device_properties(props: &vk::PhysicalDeviceProperties, payload: &[u8]) -> Self {
        Self {
            magic: PIPELINE_CACHE_MAGIC,
            format_version: PIPELINE_CACHE_FORMAT_VERSION,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            pipeline_cache_uuid: props.pipeline_cache_uuid,
            payload_crc32: crc32_ieee(payload),
        }
    }

    #[must_use]
    pub fn to_bytes(&self) -> [u8; PIPELINE_CACHE_HEADER_SIZE] {
        let mut out = [0_u8; PIPELINE_CACHE_HEADER_SIZE];
        out[0..8].copy_from_slice(&self.magic);
        out[8..12].copy_from_slice(&self.format_version.to_le_bytes());
        out[12..16].copy_from_slice(&self.vendor_id.to_le_bytes());
        out[16..20].copy_from_slice(&self.device_id.to_le_bytes());
        out[20..36].copy_from_slice(&self.pipeline_cache_uuid);
        out[36..40].copy_from_slice(&self.payload_crc32.to_le_bytes());
        out
    }

    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < PIPELINE_CACHE_HEADER_SIZE {
            return None;
        }
        let mut magic = [0_u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        let format_version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let vendor_id = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let device_id = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let mut pipeline_cache_uuid = [0_u8; 16];
        pipeline_cache_uuid.copy_from_slice(&bytes[20..36]);
        let payload_crc32 = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]);
        Some(Self {
            magic,
            format_version,
            vendor_id,
            device_id,
            pipeline_cache_uuid,
            payload_crc32,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineCacheInvalidateReason {
    MissingFile,
    IoError,
    EmptyInput,
    TruncatedHeader,
    InvalidMagic,
    UnsupportedFormatVersion { found: u32, expected: u32 },
    VendorIdMismatch { found: u32, expected: u32 },
    DeviceIdMismatch { found: u32, expected: u32 },
    PipelineCacheUuidMismatch,
    EmptyPayload,
    CrcMismatch { expected: u32, actual: u32 },
    DriverRejected,
}

impl fmt::Display for PipelineCacheInvalidateReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingFile => write!(f, "pipeline cache file does not exist"),
            Self::IoError => write!(f, "failed to read pipeline cache file"),
            Self::EmptyInput => write!(f, "pipeline cache bytes are empty"),
            Self::TruncatedHeader => write!(f, "pipeline cache header is truncated"),
            Self::InvalidMagic => write!(f, "pipeline cache magic mismatch"),
            Self::UnsupportedFormatVersion { found, expected } => {
                write!(
                    f,
                    "pipeline cache format version {found} does not match expected {expected}"
                )
            }
            Self::VendorIdMismatch { found, expected } => {
                write!(
                    f,
                    "pipeline cache vendor_id 0x{found:08x} does not match device 0x{expected:08x}"
                )
            }
            Self::DeviceIdMismatch { found, expected } => {
                write!(
                    f,
                    "pipeline cache device_id 0x{found:08x} does not match device 0x{expected:08x}"
                )
            }
            Self::PipelineCacheUuidMismatch => {
                write!(
                    f,
                    "pipeline cache UUID does not match current driver/device"
                )
            }
            Self::EmptyPayload => write!(f, "pipeline cache payload is empty"),
            Self::CrcMismatch { expected, actual } => {
                write!(
                    f,
                    "pipeline cache payload CRC32 mismatch (expected 0x{expected:08x}, actual 0x{actual:08x})"
                )
            }
            Self::DriverRejected => {
                write!(f, "Vulkan driver rejected persisted pipeline cache data")
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineCacheLoadOutcome {
    Loaded,
    Rebuilt(PipelineCacheInvalidateReason),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineCacheLoadResult {
    pub outcome: PipelineCacheLoadOutcome,
    pub header: Option<PipelineCacheHeader>,
    pub persisted_bytes: Option<Vec<u8>>,
    pub payload_bytes: Option<Vec<u8>>,
}

impl PipelineCacheLoadResult {
    #[must_use]
    pub const fn rebuilt(
        reason: PipelineCacheInvalidateReason,
        header: Option<PipelineCacheHeader>,
    ) -> Self {
        Self {
            outcome: PipelineCacheLoadOutcome::Rebuilt(reason),
            header,
            persisted_bytes: None,
            payload_bytes: None,
        }
    }

    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        matches!(self.outcome, PipelineCacheLoadOutcome::Loaded)
    }
}

#[must_use]
pub fn encode_persisted_pipeline_cache(
    props: &vk::PhysicalDeviceProperties,
    raw_vk_payload: &[u8],
) -> Vec<u8> {
    let header = PipelineCacheHeader::from_device_properties(props, raw_vk_payload);
    let mut out = Vec::with_capacity(PIPELINE_CACHE_HEADER_SIZE + raw_vk_payload.len());
    out.extend_from_slice(&header.to_bytes());
    out.extend_from_slice(raw_vk_payload);
    out
}

#[must_use]
pub fn validate_persisted_pipeline_cache(
    bytes: &[u8],
    props: &vk::PhysicalDeviceProperties,
) -> PipelineCacheLoadResult {
    if bytes.is_empty() {
        return PipelineCacheLoadResult::rebuilt(PipelineCacheInvalidateReason::EmptyInput, None);
    }
    let Some(header) = PipelineCacheHeader::from_bytes(bytes) else {
        return PipelineCacheLoadResult::rebuilt(
            PipelineCacheInvalidateReason::TruncatedHeader,
            None,
        );
    };
    if header.magic != PIPELINE_CACHE_MAGIC {
        return PipelineCacheLoadResult::rebuilt(
            PipelineCacheInvalidateReason::InvalidMagic,
            Some(header),
        );
    }
    if header.format_version != PIPELINE_CACHE_FORMAT_VERSION {
        return PipelineCacheLoadResult::rebuilt(
            PipelineCacheInvalidateReason::UnsupportedFormatVersion {
                found: header.format_version,
                expected: PIPELINE_CACHE_FORMAT_VERSION,
            },
            Some(header),
        );
    }
    if header.vendor_id != props.vendor_id {
        return PipelineCacheLoadResult::rebuilt(
            PipelineCacheInvalidateReason::VendorIdMismatch {
                found: header.vendor_id,
                expected: props.vendor_id,
            },
            Some(header),
        );
    }
    if header.device_id != props.device_id {
        return PipelineCacheLoadResult::rebuilt(
            PipelineCacheInvalidateReason::DeviceIdMismatch {
                found: header.device_id,
                expected: props.device_id,
            },
            Some(header),
        );
    }
    if header.pipeline_cache_uuid != props.pipeline_cache_uuid {
        return PipelineCacheLoadResult::rebuilt(
            PipelineCacheInvalidateReason::PipelineCacheUuidMismatch,
            Some(header),
        );
    }
    let payload = &bytes[PIPELINE_CACHE_HEADER_SIZE..];
    if payload.is_empty() {
        return PipelineCacheLoadResult::rebuilt(
            PipelineCacheInvalidateReason::EmptyPayload,
            Some(header),
        );
    }
    let actual_crc = crc32_ieee(payload);
    if actual_crc != header.payload_crc32 {
        return PipelineCacheLoadResult::rebuilt(
            PipelineCacheInvalidateReason::CrcMismatch {
                expected: header.payload_crc32,
                actual: actual_crc,
            },
            Some(header),
        );
    }
    PipelineCacheLoadResult {
        outcome: PipelineCacheLoadOutcome::Loaded,
        header: Some(header),
        persisted_bytes: Some(bytes.to_vec()),
        payload_bytes: Some(payload.to_vec()),
    }
}

pub fn save_pipeline_cache_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if path.as_os_str().is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "pipeline cache path must not be empty",
        ));
    }
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(dir) = parent {
        std::fs::create_dir_all(dir)?;
    }

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("pipeline_cache");
    let seq = ATOMIC_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_name = format!(".{file_name}.tmp.{pid}.{seq}");
    let tmp_path = match parent {
        Some(dir) => dir.join(tmp_name),
        None => PathBuf::from(tmp_name),
    };

    let write_result = (|| -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_result {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    Ok(())
}

#[must_use]
pub fn load_pipeline_cache_validated(
    path: &Path,
    props: &vk::PhysicalDeviceProperties,
) -> PipelineCacheLoadResult {
    let bytes = match std::fs::read(path) {
        Ok(data) => data,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return PipelineCacheLoadResult::rebuilt(
                PipelineCacheInvalidateReason::MissingFile,
                None,
            );
        }
        Err(_) => {
            return PipelineCacheLoadResult::rebuilt(PipelineCacheInvalidateReason::IoError, None);
        }
    };
    validate_persisted_pipeline_cache(&bytes, props)
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::{
        PIPELINE_CACHE_FORMAT_VERSION, PIPELINE_CACHE_HEADER_SIZE, PIPELINE_CACHE_MAGIC,
        PipelineCacheHeader, PipelineCacheInvalidateReason, PipelineCacheLoadOutcome, crc32_ieee,
        encode_persisted_pipeline_cache, load_pipeline_cache_validated, save_pipeline_cache_atomic,
        validate_persisted_pipeline_cache,
    };

    fn sample_props() -> vk::PhysicalDeviceProperties {
        vk::PhysicalDeviceProperties {
            vendor_id: 0x10DE,
            device_id: 0x2684,
            pipeline_cache_uuid: [
                0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0x10, 0x32, 0x54, 0x76, 0x98, 0xBA,
                0xDC, 0xFE,
            ],
            ..Default::default()
        }
    }

    #[test]
    fn crc32_matches_ieee_standard_check_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
    }

    #[test]
    fn header_round_trip_preserves_all_fields() {
        let props = sample_props();
        let payload = b"vulkan-driver-cache-blob";
        let header = PipelineCacheHeader::from_device_properties(&props, payload);
        assert_eq!(header.magic, PIPELINE_CACHE_MAGIC);
        assert_eq!(header.format_version, PIPELINE_CACHE_FORMAT_VERSION);
        assert_eq!(header.vendor_id, props.vendor_id);
        assert_eq!(header.device_id, props.device_id);
        assert_eq!(header.pipeline_cache_uuid, props.pipeline_cache_uuid);
        assert_eq!(header.payload_crc32, crc32_ieee(payload));

        let raw = header.to_bytes();
        assert_eq!(raw.len(), PIPELINE_CACHE_HEADER_SIZE);
        let decoded = PipelineCacheHeader::from_bytes(&raw).expect("decode header");
        assert_eq!(decoded, header);
    }

    #[test]
    fn validation_catches_all_invalidation_reasons() {
        let props = sample_props();
        let payload = b"valid-payload-bytes";
        let encoded = encode_persisted_pipeline_cache(&props, payload);

        let ok = validate_persisted_pipeline_cache(&encoded, &props);
        assert_eq!(ok.outcome, PipelineCacheLoadOutcome::Loaded);
        assert_eq!(ok.payload_bytes.as_deref(), Some(payload.as_slice()));

        assert_eq!(
            validate_persisted_pipeline_cache(&[], &props).outcome,
            PipelineCacheLoadOutcome::Rebuilt(PipelineCacheInvalidateReason::EmptyInput)
        );
        assert_eq!(
            validate_persisted_pipeline_cache(&encoded[..12], &props).outcome,
            PipelineCacheLoadOutcome::Rebuilt(PipelineCacheInvalidateReason::TruncatedHeader)
        );

        let mut bad_magic = encoded.clone();
        bad_magic[0] ^= 0xFF;
        assert_eq!(
            validate_persisted_pipeline_cache(&bad_magic, &props).outcome,
            PipelineCacheLoadOutcome::Rebuilt(PipelineCacheInvalidateReason::InvalidMagic)
        );

        let mut bad_version = encoded.clone();
        bad_version[8..12].copy_from_slice(&99_u32.to_le_bytes());
        assert_eq!(
            validate_persisted_pipeline_cache(&bad_version, &props).outcome,
            PipelineCacheLoadOutcome::Rebuilt(
                PipelineCacheInvalidateReason::UnsupportedFormatVersion {
                    found: 99,
                    expected: PIPELINE_CACHE_FORMAT_VERSION,
                }
            )
        );

        let mut other_vendor = props;
        other_vendor.vendor_id = 0x1002;
        assert_eq!(
            validate_persisted_pipeline_cache(&encoded, &other_vendor).outcome,
            PipelineCacheLoadOutcome::Rebuilt(PipelineCacheInvalidateReason::VendorIdMismatch {
                found: props.vendor_id,
                expected: 0x1002,
            })
        );

        let mut other_device = props;
        other_device.device_id = 0x9999;
        assert_eq!(
            validate_persisted_pipeline_cache(&encoded, &other_device).outcome,
            PipelineCacheLoadOutcome::Rebuilt(PipelineCacheInvalidateReason::DeviceIdMismatch {
                found: props.device_id,
                expected: 0x9999,
            })
        );

        let mut other_uuid = props;
        other_uuid.pipeline_cache_uuid[15] ^= 0x01;
        assert_eq!(
            validate_persisted_pipeline_cache(&encoded, &other_uuid).outcome,
            PipelineCacheLoadOutcome::Rebuilt(
                PipelineCacheInvalidateReason::PipelineCacheUuidMismatch
            )
        );

        let empty_payload = encode_persisted_pipeline_cache(&props, &[]);
        assert_eq!(
            validate_persisted_pipeline_cache(&empty_payload, &props).outcome,
            PipelineCacheLoadOutcome::Rebuilt(PipelineCacheInvalidateReason::EmptyPayload)
        );

        let mut bad_crc = encoded;
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0x55;
        assert!(matches!(
            validate_persisted_pipeline_cache(&bad_crc, &props).outcome,
            PipelineCacheLoadOutcome::Rebuilt(PipelineCacheInvalidateReason::CrcMismatch { .. })
        ));
    }

    #[test]
    fn atomic_save_and_validated_load_round_trip_on_disk() {
        let props = sample_props();
        let dir = std::env::temp_dir().join(format!("u3d_pcache_unit_{}", std::process::id()));
        let path = dir.join("nested").join("cache.bin");
        let _ = std::fs::remove_dir_all(&dir);

        let missing = load_pipeline_cache_validated(&path, &props);
        assert_eq!(
            missing.outcome,
            PipelineCacheLoadOutcome::Rebuilt(PipelineCacheInvalidateReason::MissingFile)
        );

        let payload_v1 = b"cache-payload-v1";
        let bytes_v1 = encode_persisted_pipeline_cache(&props, payload_v1);
        save_pipeline_cache_atomic(&path, &bytes_v1).expect("save v1");
        let loaded_v1 = load_pipeline_cache_validated(&path, &props);
        assert_eq!(loaded_v1.outcome, PipelineCacheLoadOutcome::Loaded);
        assert_eq!(
            loaded_v1.payload_bytes.as_deref(),
            Some(payload_v1.as_slice())
        );

        let payload_v2 = b"cache-payload-v2-longer";
        let bytes_v2 = encode_persisted_pipeline_cache(&props, payload_v2);
        save_pipeline_cache_atomic(&path, &bytes_v2).expect("overwrite v2");
        let loaded_v2 = load_pipeline_cache_validated(&path, &props);
        assert_eq!(loaded_v2.outcome, PipelineCacheLoadOutcome::Loaded);
        assert_eq!(
            loaded_v2.payload_bytes.as_deref(),
            Some(payload_v2.as_slice())
        );

        let leftover_tmps: Vec<_> = std::fs::read_dir(path.parent().expect("parent"))
            .expect("read_dir")
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftover_tmps.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
