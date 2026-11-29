// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed startup policy for confidential mode.

use std::path::Path;

use dynamo_runtime::config::env_is_truthy;
use dynamo_runtime::config::environment_names::{
    confidential as env, fips as env_fips, nats::tls as nats_tls, request_plane,
    tcp_response_stream::tls as tcp_tls,
};
use serde::{Deserialize, Serialize};

use super::{decode_lower_hex_32, hex_lower};

/// Hardware attestation mode, matching `ConfidentialHardwareMode` in the control plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HardwareMode {
    SevSnpH100,
    TdxH100,
    BlackwellCc,
    /// Synthetic evidence. Exists only in test builds.
    #[cfg(any(test, feature = "testing-confidential"))]
    Mock,
}

impl HardwareMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SevSnpH100 => "sev-snp-h100",
            Self::TdxH100 => "tdx-h100",
            Self::BlackwellCc => "blackwell-cc",
            #[cfg(any(test, feature = "testing-confidential"))]
            Self::Mock => "mock",
        }
    }

    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "sev-snp-h100" => Ok(Self::SevSnpH100),
            "tdx-h100" => Ok(Self::TdxH100),
            "blackwell-cc" => Ok(Self::BlackwellCc),
            #[cfg(any(test, feature = "testing-confidential"))]
            "mock" => Ok(Self::Mock),
            #[cfg(not(any(test, feature = "testing-confidential")))]
            "mock" => Err(format!(
                "{}=mock is refused: mock attestation exists only in test builds",
                env::DYN_CONFIDENTIAL_ATTESTATION_MODE
            )),
            other => Err(format!(
                "{}={other:?} is not one of sev-snp-h100, tdx-h100, blackwell-cc",
                env::DYN_CONFIDENTIAL_ATTESTATION_MODE
            )),
        }
    }

    /// True when the detected CPU TEE can produce evidence for this mode.
    fn accepts(&self, cpu_tee: Option<CpuTee>) -> bool {
        match self {
            Self::SevSnpH100 => cpu_tee == Some(CpuTee::SevSnp),
            Self::TdxH100 => cpu_tee == Some(CpuTee::Tdx),
            Self::BlackwellCc => cpu_tee.is_some(),
            #[cfg(any(test, feature = "testing-confidential"))]
            Self::Mock => true,
        }
    }
}

/// A CPU TEE guest device found on this host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuTee {
    /// AMD SEV-SNP (`/dev/sev-guest`).
    SevSnp,
    /// Intel TDX (`/dev/tdx_guest`).
    Tdx,
}

impl CpuTee {
    pub const SEV_GUEST_DEVICE: &'static str = "/dev/sev-guest";
    pub const TDX_GUEST_DEVICE: &'static str = "/dev/tdx_guest";

    /// Detect the CPU TEE guest device. Always `None` off Linux.
    pub fn detect() -> Option<Self> {
        if !cfg!(target_os = "linux") {
            return None;
        }
        if Path::new(Self::SEV_GUEST_DEVICE).exists() {
            Some(Self::SevSnp)
        } else if Path::new(Self::TDX_GUEST_DEVICE).exists() {
            Some(Self::Tdx)
        } else {
            None
        }
    }

    /// The configfs-tsm `provider` name the kernel reports for this TEE.
    pub fn tsm_provider(&self) -> &'static str {
        match self {
            Self::SevSnp => "sev_guest",
            Self::Tdx => "tdx_guest",
        }
    }
}

/// Where KV cache blocks may live, matching `kvOffloadMode` in the control plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum KvOffloadMode {
    Disabled,
    EncryptedEnclaveOnly,
}

/// Serving topology, matching `disaggregationMode` in the control plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DisaggregationMode {
    Aggregated,
    SingleCvm,
    BlackwellTeeIo,
}

/// Raw confidential-mode settings, read from the environment.
#[derive(Debug, Clone, Default)]
pub struct ConfidentialConfig {
    pub enabled: bool,
    pub fips_mode: bool,
    /// `DYN_FIPS_ALLOW_UNVALIDATED_DEV` is set. Only test builds may combine it with confidential mode.
    pub fips_allow_unvalidated_dev: bool,
    pub attestation_mode: Option<String>,
    pub model_manifest_sha256: Option<String>,
    pub image_digest: Option<String>,
    pub allow_disagg_blackwell: bool,
    pub kv_offload_mode: Option<String>,
    pub disaggregation_mode: Option<String>,
}

fn env_string(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

impl ConfidentialConfig {
    pub fn from_env() -> Self {
        Self {
            enabled: env_is_truthy(env::DYN_CONFIDENTIAL_MODE),
            fips_mode: env_is_truthy(env_fips::DYN_FIPS_MODE),
            fips_allow_unvalidated_dev: env_is_truthy(env_fips::DYN_FIPS_ALLOW_UNVALIDATED_DEV),
            attestation_mode: env_string(env::DYN_CONFIDENTIAL_ATTESTATION_MODE),
            model_manifest_sha256: env_string(env::DYN_CONFIDENTIAL_MODEL_MANIFEST_SHA256),
            image_digest: env_string(env::DYN_CONFIDENTIAL_IMAGE_DIGEST),
            allow_disagg_blackwell: env_is_truthy(env::DYN_CONFIDENTIAL_ALLOW_DISAGG_BLACKWELL),
            kv_offload_mode: env_string(env::DYN_CONFIDENTIAL_KV_OFFLOAD_MODE),
            disaggregation_mode: env_string(env::DYN_CONFIDENTIAL_DISAGGREGATION_MODE),
        }
    }
}

/// Facts about this process and host that the startup policy checks.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConfidentialRuntimeFlags {
    /// The client-facing listener serves TLS.
    pub external_tls_enabled: bool,
    /// Internal transports (TCP request/response planes, and NATS when it is
    /// the request plane) verify peers over TLS.
    pub internal_tls_enabled: bool,
    /// The CPU TEE guest device on this host.
    pub cpu_tee: Option<CpuTee>,
}

impl ConfidentialRuntimeFlags {
    pub fn from_env(external_tls_enabled: bool) -> Self {
        Self {
            external_tls_enabled,
            internal_tls_enabled: internal_transport_tls_from_env(),
            cpu_tee: CpuTee::detect(),
        }
    }
}

/// True when the internal transports carry TLS with peer verification: the TCP
/// planes have a server identity and a CA and are not in insecure mode, and
/// NATS (when it is the request plane) has a CA and is not in insecure mode.
fn internal_transport_tls_from_env() -> bool {
    let set = |name: &str| env_string(name).is_some();
    let tcp_tls = set(tcp_tls::DYN_TCP_TLS_CERT_PATH)
        && set(tcp_tls::DYN_TCP_TLS_KEY_PATH)
        && set(tcp_tls::DYN_TCP_TLS_CA_CERT_PATH)
        && !env_is_truthy(tcp_tls::DYN_TCP_TLS_INSECURE);
    let nats_is_request_plane = env_string(request_plane::DYN_REQUEST_PLANE)
        .is_some_and(|plane| plane.eq_ignore_ascii_case("nats"));
    let nats_tls = !nats_is_request_plane
        || (set(nats_tls::NATS_TLS_CA_CERT_PATH) && !env_is_truthy(nats_tls::NATS_TLS_INSECURE));
    tcp_tls && nats_tls
}

/// The validated confidential-mode policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfidentialPolicy {
    pub fips_mode: bool,
    pub hardware_mode: HardwareMode,
    pub model_manifest_sha256: [u8; 32],
    /// The 32 digest bytes of `sha256:<hex>`.
    pub image_digest: [u8; 32],
    pub kv_offload_mode: KvOffloadMode,
    pub disaggregation_mode: DisaggregationMode,
    pub lora_manifest_digests: Vec<String>,
}

impl ConfidentialPolicy {
    /// `sha256:<64 lowercase hex>`.
    pub fn image_digest_string(&self) -> String {
        format!("sha256:{}", hex_lower(&self.image_digest))
    }

    /// 64 lowercase hex characters.
    pub fn model_manifest_hex(&self) -> String {
        hex_lower(&self.model_manifest_sha256)
    }
}

fn parse_hex_32(value: &str) -> Option<[u8; 32]> {
    decode_lower_hex_32(&value.to_ascii_lowercase())
}

/// Check the confidential-mode startup policy.
///
/// Returns `Ok(None)` when confidential mode is off. When it is on, every
/// violation is collected and startup is refused with all of them listed.
pub fn validate_confidential_startup(
    config: &ConfidentialConfig,
    flags: &ConfidentialRuntimeFlags,
) -> anyhow::Result<Option<ConfidentialPolicy>> {
    validate_startup(
        config,
        flags,
        cfg!(any(test, feature = "testing-confidential")),
    )
}

/// `test_build` permits the unvalidated FIPS development override.
fn validate_startup(
    config: &ConfidentialConfig,
    flags: &ConfidentialRuntimeFlags,
    test_build: bool,
) -> anyhow::Result<Option<ConfidentialPolicy>> {
    if !config.enabled {
        return Ok(None);
    }
    let mut violations: Vec<String> = Vec::new();

    if config.fips_allow_unvalidated_dev && !test_build {
        violations.push(format!(
            "{} is refused in confidential mode: it lets an unvalidated crypto module run",
            env_fips::DYN_FIPS_ALLOW_UNVALIDATED_DEV
        ));
    }

    let hardware_mode = match config.attestation_mode.as_deref() {
        Some(raw) => match HardwareMode::parse(raw) {
            Ok(mode) if mode.accepts(flags.cpu_tee) => Some(mode),
            Ok(mode) => {
                violations.push(format!(
                    "attestation mode {} needs a matching hardware TEE guest device, found {:?}",
                    mode.as_str(),
                    flags.cpu_tee
                ));
                None
            }
            Err(error) => {
                violations.push(error);
                None
            }
        },
        None => match flags.cpu_tee {
            Some(CpuTee::SevSnp) => Some(HardwareMode::SevSnpH100),
            Some(CpuTee::Tdx) => Some(HardwareMode::TdxH100),
            None => {
                violations.push(format!(
                    "no hardware TEE guest device ({} or {}) is present",
                    CpuTee::SEV_GUEST_DEVICE,
                    CpuTee::TDX_GUEST_DEVICE
                ));
                None
            }
        },
    };

    let kv_offload_mode = match config.kv_offload_mode.as_deref().unwrap_or("disabled") {
        "disabled" => Some(KvOffloadMode::Disabled),
        "encrypted-enclave-only" => Some(KvOffloadMode::EncryptedEnclaveOnly),
        mode @ ("disk" | "external" | "s3" | "redis") => {
            violations.push(format!(
                "{}={mode} stores KV cache outside the enclave",
                env::DYN_CONFIDENTIAL_KV_OFFLOAD_MODE
            ));
            None
        }
        other => {
            violations.push(format!(
                "{}={other:?} is not one of disabled, encrypted-enclave-only",
                env::DYN_CONFIDENTIAL_KV_OFFLOAD_MODE
            ));
            None
        }
    };

    let disaggregation_mode = match config
        .disaggregation_mode
        .as_deref()
        .unwrap_or("aggregated")
    {
        "aggregated" => Some(DisaggregationMode::Aggregated),
        "single-cvm" => Some(DisaggregationMode::SingleCvm),
        mode @ ("disaggregated" | "blackwell-tee-io") => {
            if config.allow_disagg_blackwell && hardware_mode == Some(HardwareMode::BlackwellCc) {
                Some(DisaggregationMode::BlackwellTeeIo)
            } else {
                violations.push(format!(
                    "{}={mode} sends KV over multi-node NIXL; this needs {}=true and \
                     blackwell-cc hardware",
                    env::DYN_CONFIDENTIAL_DISAGGREGATION_MODE,
                    env::DYN_CONFIDENTIAL_ALLOW_DISAGG_BLACKWELL
                ));
                None
            }
        }
        other => {
            violations.push(format!(
                "{}={other:?} is not one of aggregated, single-cvm, disaggregated, \
                 blackwell-tee-io",
                env::DYN_CONFIDENTIAL_DISAGGREGATION_MODE
            ));
            None
        }
    };

    if !flags.external_tls_enabled {
        violations.push("the client-facing listener does not serve TLS".to_string());
    }
    if !flags.internal_tls_enabled {
        violations.push(format!(
            "internal transports are not TLS-verified: set {}, {} and {} (and {} when NATS is \
             the request plane), with {} and {} off",
            tcp_tls::DYN_TCP_TLS_CERT_PATH,
            tcp_tls::DYN_TCP_TLS_KEY_PATH,
            tcp_tls::DYN_TCP_TLS_CA_CERT_PATH,
            nats_tls::NATS_TLS_CA_CERT_PATH,
            tcp_tls::DYN_TCP_TLS_INSECURE,
            nats_tls::NATS_TLS_INSECURE
        ));
    }

    let image_digest = match config.image_digest.as_deref() {
        Some(raw) => match raw.strip_prefix("sha256:").and_then(parse_hex_32) {
            Some(digest) => Some(digest),
            None => {
                violations.push(format!(
                    "{} must be sha256:<64 hex chars>",
                    env::DYN_CONFIDENTIAL_IMAGE_DIGEST
                ));
                None
            }
        },
        None => {
            violations.push(format!("{} is not set", env::DYN_CONFIDENTIAL_IMAGE_DIGEST));
            None
        }
    };

    let model_manifest_sha256 = match config.model_manifest_sha256.as_deref() {
        Some(raw) => match parse_hex_32(raw) {
            Some(digest) => Some(digest),
            None => {
                violations.push(format!(
                    "{} must be 64 hex chars",
                    env::DYN_CONFIDENTIAL_MODEL_MANIFEST_SHA256
                ));
                None
            }
        },
        None => {
            violations.push(format!(
                "{} is not set",
                env::DYN_CONFIDENTIAL_MODEL_MANIFEST_SHA256
            ));
            None
        }
    };

    match (
        hardware_mode,
        kv_offload_mode,
        disaggregation_mode,
        image_digest,
        model_manifest_sha256,
    ) {
        (
            Some(hardware_mode),
            Some(kv_offload_mode),
            Some(disaggregation_mode),
            Some(image_digest),
            Some(model_manifest_sha256),
        ) if violations.is_empty() => Ok(Some(ConfidentialPolicy {
            fips_mode: config.fips_mode,
            hardware_mode,
            model_manifest_sha256,
            image_digest,
            kv_offload_mode,
            disaggregation_mode,
            lora_manifest_digests: Vec::new(),
        })),
        _ => anyhow::bail!(
            "{} is set but confidential startup checks failed:\n  - {}",
            env::DYN_CONFIDENTIAL_MODE,
            violations.join("\n  - ")
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const IMAGE: &str = "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn good_config() -> ConfidentialConfig {
        ConfidentialConfig {
            enabled: true,
            fips_mode: true,
            fips_allow_unvalidated_dev: false,
            attestation_mode: None,
            model_manifest_sha256: Some(MANIFEST.to_string()),
            image_digest: Some(IMAGE.to_string()),
            allow_disagg_blackwell: false,
            kv_offload_mode: None,
            disaggregation_mode: None,
        }
    }

    fn good_flags() -> ConfidentialRuntimeFlags {
        ConfidentialRuntimeFlags {
            external_tls_enabled: true,
            internal_tls_enabled: true,
            cpu_tee: Some(CpuTee::SevSnp),
        }
    }

    fn refused(config: &ConfidentialConfig, flags: &ConfidentialRuntimeFlags, needle: &str) {
        let error = validate_confidential_startup(config, flags)
            .expect_err("startup should be refused")
            .to_string();
        assert!(error.contains(needle), "{needle:?} not in: {error}");
    }

    #[test]
    fn disabled_is_a_no_op() {
        let config = ConfidentialConfig::default();
        let flags = ConfidentialRuntimeFlags::default();
        assert_eq!(
            validate_confidential_startup(&config, &flags).unwrap(),
            None
        );
    }

    #[test]
    fn good_config_on_sev_snp_passes_with_defaults() {
        let policy = validate_confidential_startup(&good_config(), &good_flags())
            .unwrap()
            .unwrap();
        assert_eq!(policy.hardware_mode, HardwareMode::SevSnpH100);
        assert_eq!(policy.kv_offload_mode, KvOffloadMode::Disabled);
        assert_eq!(policy.disaggregation_mode, DisaggregationMode::Aggregated);
        assert_eq!(policy.image_digest_string(), IMAGE);
        assert_eq!(policy.model_manifest_hex(), MANIFEST);
        assert!(policy.fips_mode);
    }

    #[test]
    fn digests_are_normalized_to_lowercase() {
        let mut config = good_config();
        config.model_manifest_sha256 = Some(MANIFEST.to_ascii_uppercase());
        config.image_digest = Some(format!("sha256:{}", "B".repeat(64)));
        let policy = validate_confidential_startup(&config, &good_flags())
            .unwrap()
            .unwrap();
        assert_eq!(policy.model_manifest_hex(), MANIFEST);
        assert_eq!(policy.image_digest_string(), IMAGE);
    }

    #[test]
    fn tdx_device_selects_tdx_mode() {
        let flags = ConfidentialRuntimeFlags {
            cpu_tee: Some(CpuTee::Tdx),
            ..good_flags()
        };
        let policy = validate_confidential_startup(&good_config(), &flags)
            .unwrap()
            .unwrap();
        assert_eq!(policy.hardware_mode, HardwareMode::TdxH100);
    }

    #[test]
    fn refuses_without_hardware_tee() {
        let flags = ConfidentialRuntimeFlags {
            cpu_tee: None,
            ..good_flags()
        };
        refused(&good_config(), &flags, "no hardware TEE guest device");
        let mut config = good_config();
        config.attestation_mode = Some("sev-snp-h100".to_string());
        refused(&config, &flags, "needs a matching hardware TEE");
    }

    #[test]
    fn refuses_mode_that_does_not_match_the_device() {
        let mut config = good_config();
        config.attestation_mode = Some("tdx-h100".to_string());
        refused(&config, &good_flags(), "needs a matching hardware TEE");
    }

    #[test]
    fn refuses_unknown_attestation_mode() {
        let mut config = good_config();
        config.attestation_mode = Some("sgx".to_string());
        refused(&config, &good_flags(), "is not one of sev-snp-h100");
    }

    #[test]
    fn mock_mode_needs_no_device_in_test_builds() {
        let mut config = good_config();
        config.attestation_mode = Some("mock".to_string());
        let flags = ConfidentialRuntimeFlags {
            cpu_tee: None,
            ..good_flags()
        };
        let policy = validate_confidential_startup(&config, &flags)
            .unwrap()
            .unwrap();
        assert_eq!(policy.hardware_mode, HardwareMode::Mock);
    }

    #[test]
    fn refuses_kv_offload_outside_the_enclave() {
        for mode in ["disk", "external", "s3", "redis"] {
            let mut config = good_config();
            config.kv_offload_mode = Some(mode.to_string());
            refused(
                &config,
                &good_flags(),
                "stores KV cache outside the enclave",
            );
        }
        let mut config = good_config();
        config.kv_offload_mode = Some("nvme".to_string());
        refused(&config, &good_flags(), "is not one of disabled");

        config.kv_offload_mode = Some("encrypted-enclave-only".to_string());
        let policy = validate_confidential_startup(&config, &good_flags())
            .unwrap()
            .unwrap();
        assert_eq!(policy.kv_offload_mode, KvOffloadMode::EncryptedEnclaveOnly);
    }

    #[test]
    fn refuses_disaggregation_without_blackwell_opt_in() {
        for mode in ["disaggregated", "blackwell-tee-io"] {
            let mut config = good_config();
            config.disaggregation_mode = Some(mode.to_string());
            refused(&config, &good_flags(), "multi-node NIXL");

            // The opt-in alone is not enough on Hopper hardware.
            config.allow_disagg_blackwell = true;
            refused(&config, &good_flags(), "multi-node NIXL");

            // Blackwell hardware alone is not enough without the opt-in.
            config.allow_disagg_blackwell = false;
            config.attestation_mode = Some("blackwell-cc".to_string());
            refused(&config, &good_flags(), "multi-node NIXL");
        }
    }

    #[test]
    fn allows_disaggregation_on_blackwell_with_opt_in() {
        let mut config = good_config();
        config.disaggregation_mode = Some("disaggregated".to_string());
        config.allow_disagg_blackwell = true;
        config.attestation_mode = Some("blackwell-cc".to_string());
        let policy = validate_confidential_startup(&config, &good_flags())
            .unwrap()
            .unwrap();
        assert_eq!(policy.hardware_mode, HardwareMode::BlackwellCc);
        assert_eq!(
            policy.disaggregation_mode,
            DisaggregationMode::BlackwellTeeIo
        );
    }

    #[test]
    fn refuses_plaintext_transports() {
        let flags = ConfidentialRuntimeFlags {
            external_tls_enabled: false,
            ..good_flags()
        };
        refused(
            &good_config(),
            &flags,
            "client-facing listener does not serve TLS",
        );
        let flags = ConfidentialRuntimeFlags {
            internal_tls_enabled: false,
            ..good_flags()
        };
        refused(
            &good_config(),
            &flags,
            "internal transports are not TLS-verified",
        );
    }

    #[test]
    fn refuses_missing_or_malformed_image_digest() {
        let mut config = good_config();
        config.image_digest = None;
        refused(
            &config,
            &good_flags(),
            "DYN_CONFIDENTIAL_IMAGE_DIGEST is not set",
        );
        for bad in [
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "sha256:abc",
            "sha512:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "sha256:zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
        ] {
            config.image_digest = Some(bad.to_string());
            refused(&config, &good_flags(), "must be sha256:<64 hex chars>");
        }
    }

    #[test]
    fn refuses_missing_or_malformed_model_manifest() {
        let mut config = good_config();
        config.model_manifest_sha256 = None;
        refused(
            &config,
            &good_flags(),
            "DYN_CONFIDENTIAL_MODEL_MANIFEST_SHA256 is not set",
        );
        config.model_manifest_sha256 = Some("abc".to_string());
        refused(&config, &good_flags(), "must be 64 hex chars");
    }

    #[test]
    fn refuses_the_unvalidated_fips_override_outside_test_builds() {
        let mut config = good_config();
        config.fips_allow_unvalidated_dev = true;
        let error = validate_startup(&config, &good_flags(), false)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("DYN_FIPS_ALLOW_UNVALIDATED_DEV is refused"),
            "{error}"
        );
        assert!(validate_startup(&config, &good_flags(), true).is_ok());
        assert!(validate_startup(&good_config(), &good_flags(), false).is_ok());
    }

    #[test]
    fn lists_every_violation() {
        let config = ConfidentialConfig {
            enabled: true,
            kv_offload_mode: Some("disk".to_string()),
            ..Default::default()
        };
        let error = validate_confidential_startup(&config, &ConfidentialRuntimeFlags::default())
            .unwrap_err()
            .to_string();
        for needle in [
            "no hardware TEE",
            "outside the enclave",
            "does not serve TLS",
            "not TLS-verified",
            "IMAGE_DIGEST is not set",
            "MANIFEST_SHA256 is not set",
        ] {
            assert!(error.contains(needle), "{needle:?} not in: {error}");
        }
    }

    #[test]
    fn hardware_mode_serializes_like_the_control_plane() {
        assert_eq!(
            serde_json::to_string(&HardwareMode::SevSnpH100).unwrap(),
            "\"sev-snp-h100\""
        );
        assert_eq!(
            serde_json::to_string(&KvOffloadMode::EncryptedEnclaveOnly).unwrap(),
            "\"encrypted-enclave-only\""
        );
        assert_eq!(
            serde_json::to_string(&DisaggregationMode::BlackwellTeeIo).unwrap(),
            "\"blackwell-tee-io\""
        );
    }
}
