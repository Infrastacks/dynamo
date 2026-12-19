// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed startup policy for confidential mode.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::Path;
use std::time::Duration;

use super::peer_attestation::{DEFAULT_PEER_ATTESTATION_TTL_SECS, PEER_TTL_RANGE};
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
    pub peer_attestation_ttl_secs: Option<String>,
    pub require_peer_attestation: Option<String>,
}

fn env_string(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

// Preserve empty and non-Unicode values so validation cannot silently use a default.
fn peer_setting(name: &str) -> Option<String> {
    std::env::var_os(name).map(|raw| raw.to_string_lossy().into_owned())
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
            peer_attestation_ttl_secs: peer_setting(
                env::DYN_CONFIDENTIAL_PEER_ATTESTATION_TTL_SECS,
            ),
            require_peer_attestation: peer_setting(env::DYN_CONFIDENTIAL_REQUIRE_PEER_ATTESTATION),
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

/// Raw relay, receipt, and guardrail settings, read from the environment.
#[derive(Debug, Clone)]
pub struct ConfidentialFeatureConfig {
    pub key_rotation_interval_secs: Option<u64>,
    pub key_overlap_secs: u64,
    pub cluster_id: Option<String>,
    pub deployment_id: Option<String>,
    pub allow_direct_tls: bool,
    pub require_akr: bool,
    pub require_pq_hpke: bool,
    pub require_signed_receipts: bool,
    pub require_pq_receipts: bool,
    pub guardrail_enabled: bool,
    pub guardrail_model: Option<String>,
    pub guardrail_image_digest: Option<String>,
    pub guardrail_manifest_sha256: Option<String>,
    pub guardrail_mode: Option<String>,
    pub guardrail_failure_policy: Option<String>,
    pub guardrail_endpoint: Option<String>,
    pub guardrail_timeout_ms: Option<String>,
}
impl Default for ConfidentialFeatureConfig {
    fn default() -> Self {
        Self {
            key_rotation_interval_secs: None,
            key_overlap_secs: 300,
            cluster_id: Default::default(),
            deployment_id: Default::default(),
            allow_direct_tls: Default::default(),
            require_akr: Default::default(),
            require_pq_hpke: Default::default(),
            require_signed_receipts: Default::default(),
            require_pq_receipts: Default::default(),
            guardrail_enabled: Default::default(),
            guardrail_model: Default::default(),
            guardrail_image_digest: Default::default(),
            guardrail_manifest_sha256: Default::default(),
            guardrail_mode: Default::default(),
            guardrail_failure_policy: Default::default(),
            guardrail_endpoint: Default::default(),
            guardrail_timeout_ms: Default::default(),
        }
    }
}

fn parse_seconds(name: &str, value: Option<std::ffi::OsString>) -> anyhow::Result<Option<u64>> {
    value
        .map(|v| {
            v.to_str()
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or_else(|| anyhow::anyhow!("{name} must be an unsigned integer"))
        })
        .transpose()
}

impl ConfidentialFeatureConfig {
    pub fn from_env() -> anyhow::Result<Self> {
        let seconds = |name: &str| parse_seconds(name, std::env::var_os(name));
        Ok(Self {
            key_rotation_interval_secs: seconds(env::DYN_CONFIDENTIAL_KEY_ROTATION_INTERVAL_SECS)?
                .filter(|&v| v != 0),
            key_overlap_secs: seconds(env::DYN_CONFIDENTIAL_KEY_OVERLAP_SECS)?.unwrap_or(300),
            cluster_id: env_string(env::DYN_CONFIDENTIAL_CLUSTER_ID),
            deployment_id: env_string(env::DYN_CONFIDENTIAL_DEPLOYMENT_ID),
            allow_direct_tls: env_is_truthy(env::DYN_CONFIDENTIAL_ALLOW_DIRECT_TLS),
            require_akr: env_is_truthy(env::DYN_CONFIDENTIAL_REQUIRE_AKR),
            require_pq_hpke: env_is_truthy(env::DYN_CONFIDENTIAL_REQUIRE_PQ_HPKE),
            require_signed_receipts: env_is_truthy(env::DYN_CONFIDENTIAL_REQUIRE_SIGNED_RECEIPTS),
            require_pq_receipts: env_is_truthy(env::DYN_CONFIDENTIAL_REQUIRE_PQ_RECEIPTS),
            guardrail_enabled: env_is_truthy(env::DYN_CONFIDENTIAL_GUARDRAIL_ENABLED),
            guardrail_model: env_string(env::DYN_CONFIDENTIAL_GUARDRAIL_MODEL),
            guardrail_image_digest: env_string(env::DYN_CONFIDENTIAL_GUARDRAIL_IMAGE_DIGEST),
            guardrail_manifest_sha256: env_string(env::DYN_CONFIDENTIAL_GUARDRAIL_MANIFEST_SHA256),
            guardrail_mode: env_string(env::DYN_CONFIDENTIAL_GUARDRAIL_MODE),
            guardrail_failure_policy: env_string(env::DYN_CONFIDENTIAL_GUARDRAIL_FAILURE_POLICY),
            guardrail_endpoint: env_string(env::DYN_CONFIDENTIAL_GUARDRAIL_ENDPOINT),
            guardrail_timeout_ms: env_string(env::DYN_CONFIDENTIAL_GUARDRAIL_TIMEOUT_MS),
        })
    }

    /// `(name, value)` of every `DYN_CONFIDENTIAL_GUARDRAIL_*` setting except the switch.
    fn guardrail_settings(&self) -> [(&'static str, Option<&str>); 7] {
        [
            (
                env::DYN_CONFIDENTIAL_GUARDRAIL_MODEL,
                self.guardrail_model.as_deref(),
            ),
            (
                env::DYN_CONFIDENTIAL_GUARDRAIL_IMAGE_DIGEST,
                self.guardrail_image_digest.as_deref(),
            ),
            (
                env::DYN_CONFIDENTIAL_GUARDRAIL_MANIFEST_SHA256,
                self.guardrail_manifest_sha256.as_deref(),
            ),
            (
                env::DYN_CONFIDENTIAL_GUARDRAIL_MODE,
                self.guardrail_mode.as_deref(),
            ),
            (
                env::DYN_CONFIDENTIAL_GUARDRAIL_FAILURE_POLICY,
                self.guardrail_failure_policy.as_deref(),
            ),
            (
                env::DYN_CONFIDENTIAL_GUARDRAIL_ENDPOINT,
                self.guardrail_endpoint.as_deref(),
            ),
            (
                env::DYN_CONFIDENTIAL_GUARDRAIL_TIMEOUT_MS,
                self.guardrail_timeout_ms.as_deref(),
            ),
        ]
    }
}

/// In-enclave guardrail mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GuardrailMode {
    /// Block on `block` or on any evaluation error.
    Enforce,
    /// Record `block` in the receipt and release; still block on any evaluation error.
    Audit,
}

impl GuardrailMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Enforce => "enforce",
            Self::Audit => "audit",
        }
    }
}

/// Default guardrail sidecar address.
pub const DEFAULT_GUARDRAIL_ENDPOINT: &str = "http://127.0.0.1:8085";
/// Default guardrail sidecar timeout.
pub const DEFAULT_GUARDRAIL_TIMEOUT_MS: u64 = 5_000;
/// Accepted guardrail sidecar timeout range.
pub const GUARDRAIL_TIMEOUT_RANGE_MS: std::ops::RangeInclusive<u64> = 100..=30_000;

/// The validated guardrail sidecar configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardrailPolicy {
    pub model: String,
    pub image_digest: [u8; 32],
    pub manifest_sha256: [u8; 32],
    pub mode: GuardrailMode,
    pub endpoint: SocketAddr,
    pub timeout: Duration,
}

impl GuardrailPolicy {
    /// `sha256:<64 lowercase hex>`.
    pub fn image_digest_string(&self) -> String {
        format!("sha256:{}", hex_lower(&self.image_digest))
    }

    /// 64 lowercase hex characters.
    pub fn manifest_hex(&self) -> String {
        hex_lower(&self.manifest_sha256)
    }
}

/// The validated relay, receipt, and guardrail policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfidentialFeatures {
    pub key_rotation_interval_secs: Option<u64>,
    pub key_overlap_secs: u64,
    pub cluster_id: Option<String>,
    pub deployment_id: Option<String>,
    pub allow_direct_tls: bool,
    pub require_akr: bool,
    pub require_pq_hpke: bool,
    pub require_signed_receipts: bool,
    pub require_pq_receipts: bool,
    pub guardrail: Option<GuardrailPolicy>,
}
impl Default for ConfidentialFeatures {
    fn default() -> Self {
        Self {
            key_rotation_interval_secs: None,
            key_overlap_secs: 300,
            cluster_id: Default::default(),
            deployment_id: Default::default(),
            allow_direct_tls: Default::default(),
            require_akr: Default::default(),
            require_pq_hpke: Default::default(),
            require_signed_receipts: Default::default(),
            require_pq_receipts: Default::default(),
            guardrail: Default::default(),
        }
    }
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
    pub peer_attestation_ttl_secs: u64,
    pub require_peer_attestation: bool,
    pub lora_manifest_digests: Vec<String>,
    pub features: ConfidentialFeatures,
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

/// `^[A-Za-z0-9_-]{1,64}$`.
pub fn is_authoritative_id(value: &str) -> bool {
    (1..=64).contains(&value.len())
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}/[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`.
pub fn is_guardrail_model_id(value: &str) -> bool {
    let part = |p: &str| {
        let bytes = p.as_bytes();
        (1..=64).contains(&bytes.len())
            && bytes[0].is_ascii_alphanumeric()
            && bytes[1..]
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    match value.split_once('/') {
        Some((org, model)) => part(org) && part(model),
        None => false,
    }
}

/// Parse `http://127.0.0.1:<port>` or `http://[::1]:<port>`: a literal loopback
/// socket address, no hostname, userinfo, path, query, or fragment, port 1..=65535.
pub fn parse_loopback_endpoint(value: &str) -> Option<SocketAddr> {
    let rest = value.strip_prefix("http://")?;
    let addr: SocketAddr = rest.parse().ok()?;
    let literal_loopback = match addr.ip() {
        IpAddr::V4(ip) => ip == Ipv4Addr::LOCALHOST,
        IpAddr::V6(ip) => ip == Ipv6Addr::LOCALHOST,
    };
    // Re-formatting rejects leading zeros, scope IDs, and other non-canonical spellings.
    (literal_loopback && addr.port() != 0 && addr.to_string() == rest).then_some(addr)
}

/// A non-zero digest from `sha256:<64 hex>`.
fn parse_image_digest(raw: &str) -> Option<[u8; 32]> {
    raw.strip_prefix("sha256:")
        .and_then(parse_hex_32)
        .filter(|digest| digest != &[0u8; 32])
}

/// A non-zero digest from `<64 hex>`.
fn parse_manifest_digest(raw: &str) -> Option<[u8; 32]> {
    parse_hex_32(raw).filter(|digest| digest != &[0u8; 32])
}

/// Check the relay, receipt, and guardrail settings. Violations are appended.
fn validate_features(
    config: &ConfidentialFeatureConfig,
    violations: &mut Vec<String>,
) -> ConfidentialFeatures {
    let mut id = |name: &str, value: &Option<String>| -> Option<String> {
        let value = value.as_ref()?;
        if is_authoritative_id(value) {
            Some(value.clone())
        } else {
            violations.push(format!("{name} must match ^[A-Za-z0-9_-]{{1,64}}$"));
            None
        }
    };
    let cluster_id = id(env::DYN_CONFIDENTIAL_CLUSTER_ID, &config.cluster_id);
    let deployment_id = id(env::DYN_CONFIDENTIAL_DEPLOYMENT_ID, &config.deployment_id);
    // HPKE needs the deployment ID. Without it, Direct TLS is the only transport.
    if config.deployment_id.is_none() && !config.allow_direct_tls {
        violations.push(format!(
            "{} is not set and {} is off: no inference transport is usable",
            env::DYN_CONFIDENTIAL_DEPLOYMENT_ID,
            env::DYN_CONFIDENTIAL_ALLOW_DIRECT_TLS
        ));
    }
    let has_ids = config.cluster_id.is_some() && config.deployment_id.is_some();
    if config.cluster_id.is_some() && config.deployment_id.is_none() {
        violations.push(format!(
            "{} is set without {}",
            env::DYN_CONFIDENTIAL_CLUSTER_ID,
            env::DYN_CONFIDENTIAL_DEPLOYMENT_ID
        ));
    }
    let needs_ids = |feature: &str, violations: &mut Vec<String>| {
        if !has_ids {
            violations.push(format!(
                "{feature} needs both {} and {}",
                env::DYN_CONFIDENTIAL_CLUSTER_ID,
                env::DYN_CONFIDENTIAL_DEPLOYMENT_ID
            ));
        }
    };

    if config.require_signed_receipts {
        needs_ids(env::DYN_CONFIDENTIAL_REQUIRE_SIGNED_RECEIPTS, violations);
    }
    if config.require_pq_receipts {
        needs_ids(env::DYN_CONFIDENTIAL_REQUIRE_PQ_RECEIPTS, violations);
        if !config.require_signed_receipts {
            violations.push(format!(
                "{} needs {}=true",
                env::DYN_CONFIDENTIAL_REQUIRE_PQ_RECEIPTS,
                env::DYN_CONFIDENTIAL_REQUIRE_SIGNED_RECEIPTS
            ));
        }
    }
    if config.require_pq_hpke {
        needs_ids(env::DYN_CONFIDENTIAL_REQUIRE_PQ_HPKE, violations);
        if config.allow_direct_tls {
            violations.push(format!(
                "{}=true contradicts {}=true",
                env::DYN_CONFIDENTIAL_ALLOW_DIRECT_TLS,
                env::DYN_CONFIDENTIAL_REQUIRE_PQ_HPKE
            ));
        }
    }

    let guardrail = if config.guardrail_enabled {
        needs_ids(env::DYN_CONFIDENTIAL_GUARDRAIL_ENABLED, violations);
        validate_guardrail(config, violations)
    } else {
        let set: Vec<&str> = config
            .guardrail_settings()
            .into_iter()
            .filter_map(|(name, value)| value.map(|_| name))
            .collect();
        if !set.is_empty() {
            violations.push(format!(
                "{} is off but {} is set",
                env::DYN_CONFIDENTIAL_GUARDRAIL_ENABLED,
                set.join(", ")
            ));
        }
        None
    };

    let key_overlap_secs = config.key_overlap_secs;
    let key_rotation_interval_secs = config.key_rotation_interval_secs.filter(|&v| v != 0);
    if !(30..=3600).contains(&key_overlap_secs) {
        violations.push(format!(
            "{} must be in 30..=3600",
            env::DYN_CONFIDENTIAL_KEY_OVERLAP_SECS
        ));
    }
    if let Some(interval) = key_rotation_interval_secs
        && (!(60..=604_800).contains(&interval) || interval <= key_overlap_secs)
    {
        violations.push(format!(
            "{} must be in 60..=604800 and exceed {}",
            env::DYN_CONFIDENTIAL_KEY_ROTATION_INTERVAL_SECS,
            env::DYN_CONFIDENTIAL_KEY_OVERLAP_SECS
        ));
    }
    ConfidentialFeatures {
        key_overlap_secs,
        key_rotation_interval_secs,
        cluster_id,
        deployment_id,
        allow_direct_tls: config.allow_direct_tls,
        require_akr: config.require_akr,
        require_pq_hpke: config.require_pq_hpke,
        require_signed_receipts: config.require_signed_receipts,
        require_pq_receipts: config.require_pq_receipts,
        guardrail,
    }
}

fn validate_guardrail(
    config: &ConfidentialFeatureConfig,
    violations: &mut Vec<String>,
) -> Option<GuardrailPolicy> {
    let before = violations.len();
    let mut require = |name: &str, value: &Option<String>| -> Option<String> {
        if value.is_none() {
            violations.push(format!("{name} is not set"));
        }
        value.clone()
    };
    let model = require(
        env::DYN_CONFIDENTIAL_GUARDRAIL_MODEL,
        &config.guardrail_model,
    );
    let image = require(
        env::DYN_CONFIDENTIAL_GUARDRAIL_IMAGE_DIGEST,
        &config.guardrail_image_digest,
    );
    let manifest = require(
        env::DYN_CONFIDENTIAL_GUARDRAIL_MANIFEST_SHA256,
        &config.guardrail_manifest_sha256,
    );
    let mode = require(env::DYN_CONFIDENTIAL_GUARDRAIL_MODE, &config.guardrail_mode);

    let model = model.filter(|model| {
        let ok = is_guardrail_model_id(model);
        if !ok {
            violations.push(format!(
                "{} must be <org>/<model>",
                env::DYN_CONFIDENTIAL_GUARDRAIL_MODEL
            ));
        }
        ok
    });
    let image_digest = image.and_then(|raw| {
        let digest = parse_image_digest(&raw);
        if digest.is_none() {
            violations.push(format!(
                "{} must be a non-zero sha256:<64 hex chars>",
                env::DYN_CONFIDENTIAL_GUARDRAIL_IMAGE_DIGEST
            ));
        }
        digest
    });
    let manifest_sha256 = manifest.and_then(|raw| {
        let digest = parse_manifest_digest(&raw);
        if digest.is_none() {
            violations.push(format!(
                "{} must be a non-zero 64 hex chars",
                env::DYN_CONFIDENTIAL_GUARDRAIL_MANIFEST_SHA256
            ));
        }
        digest
    });
    let mode = mode.and_then(|raw| match raw.as_str() {
        "enforce" => Some(GuardrailMode::Enforce),
        "audit" => Some(GuardrailMode::Audit),
        _ => {
            violations.push(format!(
                "{} must be enforce or audit",
                env::DYN_CONFIDENTIAL_GUARDRAIL_MODE
            ));
            None
        }
    });
    if let Some(policy) = config.guardrail_failure_policy.as_deref()
        && policy != "fail_closed"
    {
        violations.push(format!(
            "{} must be fail_closed",
            env::DYN_CONFIDENTIAL_GUARDRAIL_FAILURE_POLICY
        ));
    }
    let endpoint = parse_loopback_endpoint(
        config
            .guardrail_endpoint
            .as_deref()
            .unwrap_or(DEFAULT_GUARDRAIL_ENDPOINT),
    );
    if endpoint.is_none() {
        violations.push(format!(
            "{} must be http://127.0.0.1:<port> or http://[::1]:<port>",
            env::DYN_CONFIDENTIAL_GUARDRAIL_ENDPOINT
        ));
    }
    let timeout_ms = match config.guardrail_timeout_ms.as_deref() {
        None => Some(DEFAULT_GUARDRAIL_TIMEOUT_MS),
        Some(raw) => raw
            .bytes()
            .all(|b| b.is_ascii_digit())
            .then(|| raw.parse::<u64>().ok())
            .flatten()
            .filter(|ms| GUARDRAIL_TIMEOUT_RANGE_MS.contains(ms)),
    };
    if timeout_ms.is_none() {
        violations.push(format!(
            "{} must be an integer in 100..=30000",
            env::DYN_CONFIDENTIAL_GUARDRAIL_TIMEOUT_MS
        ));
    }
    match (
        model,
        image_digest,
        manifest_sha256,
        mode,
        endpoint,
        timeout_ms,
    ) {
        (
            Some(model),
            Some(image_digest),
            Some(manifest_sha256),
            Some(mode),
            Some(endpoint),
            Some(timeout_ms),
        ) if violations.len() == before => Some(GuardrailPolicy {
            model,
            image_digest,
            manifest_sha256,
            mode,
            endpoint,
            timeout: Duration::from_millis(timeout_ms),
        }),
        _ => None,
    }
}

/// Check the confidential-mode startup policy.
///
/// Returns `Ok(None)` when confidential mode is off. When it is on, every
/// violation is collected and startup is refused with all of them listed.
pub fn validate_confidential_startup(
    config: &ConfidentialConfig,
    flags: &ConfidentialRuntimeFlags,
) -> anyhow::Result<Option<ConfidentialPolicy>> {
    validate_confidential_startup_with_features(
        config,
        &ConfidentialFeatureConfig::default(),
        flags,
    )
}

/// [`validate_confidential_startup`] plus the relay, receipt, and guardrail settings.
pub fn validate_confidential_startup_with_features(
    config: &ConfidentialConfig,
    features: &ConfidentialFeatureConfig,
    flags: &ConfidentialRuntimeFlags,
) -> anyhow::Result<Option<ConfidentialPolicy>> {
    validate_startup_with_features(
        config,
        features,
        flags,
        cfg!(any(test, feature = "testing-confidential")),
    )
}

/// `test_build` permits the unvalidated FIPS development override.
fn validate_startup_with_features(
    config: &ConfidentialConfig,
    feature_config: &ConfidentialFeatureConfig,
    flags: &ConfidentialRuntimeFlags,
    test_build: bool,
) -> anyhow::Result<Option<ConfidentialPolicy>> {
    if !config.enabled {
        return Ok(None);
    }
    let mut violations: Vec<String> = Vec::new();
    let features = validate_features(feature_config, &mut violations);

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

    let peer_attestation_ttl_secs = match config.peer_attestation_ttl_secs.as_deref() {
        None => DEFAULT_PEER_ATTESTATION_TTL_SECS,
        Some(raw) => raw
            .parse::<u64>()
            .ok()
            .filter(|ttl| raw.bytes().all(|b| b.is_ascii_digit()) && PEER_TTL_RANGE.contains(ttl))
            .unwrap_or_else(|| {
                violations.push(format!(
                    "{} must be an integer in 30..=3600",
                    env::DYN_CONFIDENTIAL_PEER_ATTESTATION_TTL_SECS
                ));
                DEFAULT_PEER_ATTESTATION_TTL_SECS
            }),
    };
    let require_peer_attestation = match config.require_peer_attestation.as_deref() {
        None => disaggregation_mode == Some(DisaggregationMode::BlackwellTeeIo),
        Some("true" | "1") => true,
        Some("false" | "0") => false,
        Some(_) => {
            violations.push(format!(
                "{} must be true, false, 1 or 0",
                env::DYN_CONFIDENTIAL_REQUIRE_PEER_ATTESTATION
            ));
            true
        }
    };

    if disaggregation_mode == Some(DisaggregationMode::BlackwellTeeIo) && !require_peer_attestation
    {
        violations.push(format!(
            "{} cannot be disabled for Blackwell TEE-IO",
            env::DYN_CONFIDENTIAL_REQUIRE_PEER_ATTESTATION
        ));
    }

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
            Some(digest) if digest == [0u8; 32] => {
                violations.push(format!(
                    "{} must not be all zeros",
                    env::DYN_CONFIDENTIAL_IMAGE_DIGEST
                ));
                None
            }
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
            Some(digest) if digest == [0u8; 32] => {
                violations.push(format!(
                    "{} must not be all zeros",
                    env::DYN_CONFIDENTIAL_MODEL_MANIFEST_SHA256
                ));
                None
            }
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
            peer_attestation_ttl_secs,
            require_peer_attestation,
            lora_manifest_digests: Vec::new(),
            features,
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
            ..Default::default()
        }
    }

    fn good_flags() -> ConfidentialRuntimeFlags {
        ConfidentialRuntimeFlags {
            external_tls_enabled: true,
            internal_tls_enabled: true,
            cpu_tee: Some(CpuTee::SevSnp),
        }
    }

    /// Phase 1 checks start with an explicit deployment ID, so a usable
    /// inference transport exists and each test isolates its own violation.
    fn phase1_features() -> ConfidentialFeatureConfig {
        ConfidentialFeatureConfig {
            deployment_id: Some("env_1".into()),
            ..Default::default()
        }
    }

    fn startup(
        config: &ConfidentialConfig,
        flags: &ConfidentialRuntimeFlags,
    ) -> anyhow::Result<Option<ConfidentialPolicy>> {
        validate_confidential_startup_with_features(config, &phase1_features(), flags)
    }

    fn refused(config: &ConfidentialConfig, flags: &ConfidentialRuntimeFlags, needle: &str) {
        let error = startup(config, flags)
            .expect_err("startup should be refused")
            .to_string();
        assert!(error.contains(needle), "{needle:?} not in: {error}");
    }

    #[test]
    fn rotation_settings_fail_closed() {
        for name in [
            env::DYN_CONFIDENTIAL_KEY_ROTATION_INTERVAL_SECS,
            env::DYN_CONFIDENTIAL_KEY_OVERLAP_SECS,
        ] {
            for bad in ["", "-1", "1.5", "bad", "18446744073709551616"] {
                assert!(parse_seconds(name, Some(bad.into())).is_err());
            }
            assert_eq!(parse_seconds(name, None).unwrap(), None);
        }
        assert_eq!(features_ok(&ids()).key_overlap_secs, 300);
        for (interval, overlap) in [
            (59, 30),
            (604801, 300),
            (301, 29),
            (0, 3601),
            (300, 300),
            (60, 61),
        ] {
            features_refused(
                &ConfidentialFeatureConfig {
                    key_rotation_interval_secs: Some(interval),
                    key_overlap_secs: overlap,
                    ..ids()
                },
                &["DYN_CONFIDENTIAL_KEY_"],
            );
        }
        for (interval, overlap) in [(0, 300), (60, 30), (604800, 3600)] {
            let f = features_ok(&ConfidentialFeatureConfig {
                key_rotation_interval_secs: Some(interval),
                key_overlap_secs: overlap,
                ..ids()
            });
            assert_eq!(
                f.key_rotation_interval_secs,
                (interval != 0).then_some(interval)
            );
        }
    }

    fn ids() -> ConfidentialFeatureConfig {
        ConfidentialFeatureConfig {
            cluster_id: Some("cls_1".into()),
            deployment_id: Some("env_1".into()),
            ..Default::default()
        }
    }

    fn good_guardrail() -> ConfidentialFeatureConfig {
        ConfidentialFeatureConfig {
            guardrail_enabled: true,
            guardrail_model: Some("meta-llama/Llama-Guard-3-8B".into()),
            guardrail_image_digest: Some(format!("sha256:{}", "c".repeat(64))),
            guardrail_manifest_sha256: Some("d".repeat(64)),
            guardrail_mode: Some("enforce".into()),
            ..ids()
        }
    }

    fn features_ok(features: &ConfidentialFeatureConfig) -> ConfidentialFeatures {
        validate_confidential_startup_with_features(&good_config(), features, &good_flags())
            .unwrap()
            .unwrap()
            .features
    }

    fn features_refused(features: &ConfidentialFeatureConfig, needles: &[&str]) {
        let error =
            validate_confidential_startup_with_features(&good_config(), features, &good_flags())
                .expect_err("startup should be refused")
                .to_string();
        for needle in needles {
            assert!(error.contains(needle), "{needle:?} not in: {error}");
        }
    }

    #[test]
    fn feature_defaults_add_nothing() {
        let features = features_ok(&phase1_features());
        assert!(features.cluster_id.is_none());
        assert_eq!(features.deployment_id.as_deref(), Some("env_1"));
        assert!(features.guardrail.is_none());
        assert!(!features.allow_direct_tls && !features.require_pq_hpke);
        assert!(!features.require_signed_receipts && !features.require_pq_receipts);
    }

    /// Audit B8: startup refuses a policy with no usable inference transport.
    #[test]
    fn startup_requires_a_usable_inference_transport() {
        let needle = "no inference transport is usable";
        // Defaults: no deployment ID (HPKE refused) and Direct TLS off.
        features_refused(
            &ConfidentialFeatureConfig::default(),
            &[needle, env::DYN_CONFIDENTIAL_DEPLOYMENT_ID],
        );
        // An invalid deployment ID is no transport either.
        features_refused(
            &ConfidentialFeatureConfig {
                deployment_id: Some("bad id".into()),
                ..Default::default()
            },
            &[env::DYN_CONFIDENTIAL_DEPLOYMENT_ID],
        );
        // Either transport is enough.
        let direct = features_ok(&ConfidentialFeatureConfig {
            allow_direct_tls: true,
            ..Default::default()
        });
        assert!(direct.allow_direct_tls && direct.deployment_id.is_none());
        assert_eq!(
            features_ok(&phase1_features()).deployment_id.as_deref(),
            Some("env_1")
        );
        // The public entry point uses default features, so it fails closed.
        let error = validate_confidential_startup(&good_config(), &good_flags())
            .unwrap_err()
            .to_string();
        assert!(error.contains(needle), "{error}");
    }

    #[test]
    fn ids_must_be_authoritative_and_paired() {
        let features = features_ok(&ids());
        assert_eq!(features.cluster_id.as_deref(), Some("cls_1"));
        assert_eq!(features.deployment_id.as_deref(), Some("env_1"));
        // deployment_id alone is allowed (Enclave Binding v2).
        features_ok(&ConfidentialFeatureConfig {
            deployment_id: Some("env_1".into()),
            ..Default::default()
        });
        for bad in ["", "a b", "x/y", &"a".repeat(65), "é"] {
            features_refused(
                &ConfidentialFeatureConfig {
                    cluster_id: Some(bad.to_string()),
                    deployment_id: Some("env_1".into()),
                    ..Default::default()
                },
                &[env::DYN_CONFIDENTIAL_CLUSTER_ID],
            );
        }
        features_refused(
            &ConfidentialFeatureConfig {
                cluster_id: Some("cls_1".into()),
                ..Default::default()
            },
            &["is set without", env::DYN_CONFIDENTIAL_DEPLOYMENT_ID],
        );
    }

    #[test]
    fn receipts_and_pq_need_ids_and_consistent_flags() {
        let needs_ids = "needs both";
        for config in [
            ConfidentialFeatureConfig {
                require_signed_receipts: true,
                ..Default::default()
            },
            ConfidentialFeatureConfig {
                require_signed_receipts: true,
                require_pq_receipts: true,
                ..Default::default()
            },
            ConfidentialFeatureConfig {
                require_pq_hpke: true,
                ..Default::default()
            },
            ConfidentialFeatureConfig {
                guardrail_enabled: true,
                cluster_id: None,
                deployment_id: None,
                ..good_guardrail()
            },
        ] {
            features_refused(&config, &[needs_ids]);
        }
        features_refused(
            &ConfidentialFeatureConfig {
                require_pq_receipts: true,
                ..ids()
            },
            &[env::DYN_CONFIDENTIAL_REQUIRE_PQ_RECEIPTS, "=true"],
        );
        features_refused(
            &ConfidentialFeatureConfig {
                require_pq_hpke: true,
                allow_direct_tls: true,
                ..ids()
            },
            &["contradicts"],
        );
        let features = features_ok(&ConfidentialFeatureConfig {
            require_signed_receipts: true,
            require_pq_receipts: true,
            require_pq_hpke: true,
            ..ids()
        });
        assert!(features.require_signed_receipts && features.require_pq_receipts);
        assert!(features.require_pq_hpke);
    }

    #[test]
    fn guardrail_policy_is_parsed_and_defaults_are_applied() {
        let guardrail = features_ok(&good_guardrail()).guardrail.unwrap();
        assert_eq!(guardrail.model, "meta-llama/Llama-Guard-3-8B");
        assert_eq!(guardrail.image_digest, [0xcc; 32]);
        assert_eq!(guardrail.manifest_sha256, [0xdd; 32]);
        assert_eq!(guardrail.mode, GuardrailMode::Enforce);
        assert_eq!(guardrail.endpoint.to_string(), "127.0.0.1:8085");
        assert_eq!(guardrail.timeout, Duration::from_millis(5000));
        let audit = features_ok(&ConfidentialFeatureConfig {
            guardrail_mode: Some("audit".into()),
            guardrail_failure_policy: Some("fail_closed".into()),
            guardrail_endpoint: Some("http://[::1]:9000".into()),
            guardrail_timeout_ms: Some("100".into()),
            ..good_guardrail()
        })
        .guardrail
        .unwrap();
        assert_eq!(audit.mode, GuardrailMode::Audit);
        assert_eq!(audit.endpoint.to_string(), "[::1]:9000");
        assert_eq!(audit.timeout, Duration::from_millis(100));
    }

    #[test]
    fn guardrail_settings_are_all_validated() {
        let cases: [(ConfidentialFeatureConfig, &str); 9] = [
            (
                ConfidentialFeatureConfig {
                    guardrail_model: None,
                    ..good_guardrail()
                },
                env::DYN_CONFIDENTIAL_GUARDRAIL_MODEL,
            ),
            (
                ConfidentialFeatureConfig {
                    guardrail_model: Some("no-slash".into()),
                    ..good_guardrail()
                },
                "<org>/<model>",
            ),
            (
                ConfidentialFeatureConfig {
                    guardrail_image_digest: Some(format!("sha256:{}", "0".repeat(64))),
                    ..good_guardrail()
                },
                env::DYN_CONFIDENTIAL_GUARDRAIL_IMAGE_DIGEST,
            ),
            (
                ConfidentialFeatureConfig {
                    guardrail_manifest_sha256: Some("0".repeat(64)),
                    ..good_guardrail()
                },
                env::DYN_CONFIDENTIAL_GUARDRAIL_MANIFEST_SHA256,
            ),
            (
                ConfidentialFeatureConfig {
                    guardrail_mode: Some("monitor".into()),
                    ..good_guardrail()
                },
                "enforce or audit",
            ),
            (
                ConfidentialFeatureConfig {
                    guardrail_failure_policy: Some("fail_open".into()),
                    ..good_guardrail()
                },
                "fail_closed",
            ),
            (
                ConfidentialFeatureConfig {
                    guardrail_endpoint: Some("http://10.0.0.1:8085".into()),
                    ..good_guardrail()
                },
                env::DYN_CONFIDENTIAL_GUARDRAIL_ENDPOINT,
            ),
            (
                ConfidentialFeatureConfig {
                    guardrail_timeout_ms: Some("99".into()),
                    ..good_guardrail()
                },
                env::DYN_CONFIDENTIAL_GUARDRAIL_TIMEOUT_MS,
            ),
            (
                ConfidentialFeatureConfig {
                    guardrail_enabled: false,
                    ..good_guardrail()
                },
                "is off but",
            ),
        ];
        for (config, needle) in cases {
            features_refused(&config, &[needle]);
        }
    }

    #[test]
    fn loopback_endpoint_accepts_only_literal_loopback() {
        assert!(parse_loopback_endpoint("http://127.0.0.1:8085").is_some());
        assert!(parse_loopback_endpoint("http://[::1]:1").is_some());
        for bad in [
            "http://localhost:8085",
            "http://127.0.0.2:8085",
            "http://0.0.0.0:8085",
            "http://127.0.0.1:0",
            "http://127.0.0.1",
            "http://127.0.0.1:8085/",
            "http://127.0.0.1:08085",
            "http://user@127.0.0.1:8085",
            "https://127.0.0.1:8085",
            "127.0.0.1:8085",
            "http://[::ffff:127.0.0.1]:8085",
            "http://[fe80::1%1]:8085",
        ] {
            assert!(parse_loopback_endpoint(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn refuses_all_zero_digests() {
        let mut config = good_config();
        config.image_digest = Some(format!("sha256:{}", "0".repeat(64)));
        config.model_manifest_sha256 = Some("0".repeat(64));
        let error = startup(&config, &good_flags()).unwrap_err().to_string();
        assert_eq!(error.matches("must not be all zeros").count(), 2, "{error}");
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
        let policy = startup(&good_config(), &good_flags()).unwrap().unwrap();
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
        let policy = startup(&config, &good_flags()).unwrap().unwrap();
        assert_eq!(policy.model_manifest_hex(), MANIFEST);
        assert_eq!(policy.image_digest_string(), IMAGE);
    }

    #[test]
    fn tdx_device_selects_tdx_mode() {
        let flags = ConfidentialRuntimeFlags {
            cpu_tee: Some(CpuTee::Tdx),
            ..good_flags()
        };
        let policy = startup(&good_config(), &flags).unwrap().unwrap();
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
        let policy = startup(&config, &flags).unwrap().unwrap();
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
        let policy = startup(&config, &good_flags()).unwrap().unwrap();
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
    fn validates_peer_settings() {
        let mut config = good_config();
        let policy = startup(&config, &good_flags()).unwrap().unwrap();
        assert_eq!(policy.peer_attestation_ttl_secs, 300);
        assert!(!policy.require_peer_attestation);
        for raw in [
            "",
            "abc",
            "+30",
            " 300",
            "29",
            "3601",
            "18446744073709551616",
        ] {
            config.peer_attestation_ttl_secs = Some(raw.into());
            refused(
                &config,
                &good_flags(),
                env::DYN_CONFIDENTIAL_PEER_ATTESTATION_TTL_SECS,
            );
        }
        for ttl in [30, 3600] {
            config.peer_attestation_ttl_secs = Some(ttl.to_string());
            assert_eq!(
                startup(&config, &good_flags())
                    .unwrap()
                    .unwrap()
                    .peer_attestation_ttl_secs,
                ttl
            );
        }
        config.require_peer_attestation = Some("true".into());
        assert!(
            startup(&config, &good_flags())
                .unwrap()
                .unwrap()
                .require_peer_attestation
        );
        config.require_peer_attestation = Some("invalid".into());
        refused(
            &config,
            &good_flags(),
            env::DYN_CONFIDENTIAL_REQUIRE_PEER_ATTESTATION,
        );
    }

    #[test]
    fn allows_disaggregation_on_blackwell_with_opt_in() {
        let mut config = good_config();
        config.disaggregation_mode = Some("disaggregated".to_string());
        config.allow_disagg_blackwell = true;
        config.attestation_mode = Some("blackwell-cc".to_string());
        let policy = startup(&config, &good_flags()).unwrap().unwrap();
        assert!(policy.require_peer_attestation);
        for value in ["false", "0"] {
            config.require_peer_attestation = Some(value.into());
            refused(
                &config,
                &good_flags(),
                env::DYN_CONFIDENTIAL_REQUIRE_PEER_ATTESTATION,
            );
        }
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
        let error =
            validate_startup_with_features(&config, &phase1_features(), &good_flags(), false)
                .unwrap_err()
                .to_string();
        assert!(
            error.contains("DYN_FIPS_ALLOW_UNVALIDATED_DEV is refused"),
            "{error}"
        );
        assert!(
            validate_startup_with_features(&config, &phase1_features(), &good_flags(), true)
                .is_ok()
        );
        assert!(
            validate_startup_with_features(
                &good_config(),
                &phase1_features(),
                &good_flags(),
                false
            )
            .is_ok()
        );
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
            "no inference transport is usable",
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
