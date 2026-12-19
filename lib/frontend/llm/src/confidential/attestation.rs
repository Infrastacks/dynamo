// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hardware attestation and `GET /.well-known/attestation`.
//!
//! The bundle schema matches `AttestationBundle` in the control plane
//! (`shared/src/models/cluster.ts`). See [`super::identity`] for the binding
//! and `reportDataHash` byte layout.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::Context;
use axum::Json;
use axum::extract::Query;
use axum::extract::rejection::QueryRejection;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use serde::{Deserialize, Serialize};

use super::guardrails::{
    ConfidentialPolicy, ConfidentialRuntimeFlags, CpuTee, DisaggregationMode, HardwareMode,
    KvOffloadMode,
};
use super::identity::compute_report_data_hash;
use super::{ConfidentialState, decode_lower_hex_32, hex_lower};
use crate::http::service::frontend_extension::FrontendRouteSet;

/// Path of the attestation endpoint.
pub const ATTESTATION_PATH: &str = "/.well-known/attestation";

/// `schemaVersion` of [`AttestationBundle`].
pub const SCHEMA_VERSION: &str = "1";

/// configfs-tsm report directory (Linux 6.7+), shared by SEV-SNP and TDX guests.
pub const TSM_REPORT_ROOT: &str = "/sys/kernel/config/tsm/report";

/// Hardware evidence in an [`AttestationBundle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareAttestationEvidence {
    pub hardware_mode: HardwareMode,
    /// 64 lowercase hex characters (32 bytes) echoed into the report data.
    pub nonce: String,
    /// Standard base64 of the SEV-SNP report or TDX quote.
    pub cpu_quote_base64: String,
    /// Standard base64 of the NVIDIA GPU CC evidence.
    pub gpu_evidence_base64: String,
    /// Lowercase hex `SHA-256(enclave_pubkey_binding || nonce)`.
    pub report_data_hash: String,
}

fn default_key_epoch() -> u64 {
    1
}

/// The response body of `GET /.well-known/attestation`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AttestationBundle {
    /// Advisory monotonic key-rotation epoch (starts at 1). Not hashed into the
    /// v1–v4 hardware binding; clients must verify `evidence.report_data_hash`
    /// and treat `key_epoch` as a refresh hint rather than a hard monotonicity gate.
    #[serde(default = "default_key_epoch")]
    pub key_epoch: u64,
    /// Advisory previous enclave binding hex during an active overlap window.
    /// Not hashed into the v1–v4 hardware binding; clients pin verified bindings
    /// from earlier attested bundles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_enclave_binding: Option<String>,
    pub schema_version: String,
    pub confidential_mode: bool,
    pub fips_mode: bool,
    /// `sha256:<64 lowercase hex>`.
    pub image_digest: String,
    /// 64 lowercase hex characters.
    pub model_manifest_sha256: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lora_manifest_digests: Vec<String>,
    pub kv_offload_mode: KvOffloadMode,
    pub disaggregation_mode: DisaggregationMode,
    pub tls_cert_pem: String,
    /// Lowercase hex SHA-256 of the TLS SubjectPublicKeyInfo DER.
    pub tls_spki_sha256: String,
    /// Standard base64 of the raw 32-byte X25519 public key.
    pub hpke_public_key_base64: String,
    /// Binding v2+ fields. Each is present iff it is hashed into the binding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deployment_id: Option<String>,
    /// `sha256:<64 lowercase hex>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guardrail_image_digest: Option<String>,
    /// 64 lowercase hex characters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guardrail_manifest_sha256: Option<String>,
    /// `enforce` or `audit`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guardrail_mode: Option<String>,
    /// Standard base64 of the 65-byte uncompressed SEC1 P-256 receipt key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_signing_public_key_base64: Option<String>,
    /// Standard base64 of the 1216-byte X-Wing public key (`ek_M || pk_X`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pq_hpke_public_key_base64: Option<String>,
    /// Standard base64 of the 1952-byte ML-DSA-65 receipt key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pq_receipt_signing_public_key_base64: Option<String>,
    pub evidence: HardwareAttestationEvidence,
    /// RFC 3339 UTC timestamp.
    pub issued_at: String,
}

/// Raw evidence from an [`AttestationProvider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollectedEvidence {
    pub cpu_quote: Vec<u8>,
    pub gpu_evidence: Vec<u8>,
}

/// The 64-byte TEE `report_data` field: `reportDataHash || 32 zero bytes`.
pub fn tee_report_data(report_data_hash: &[u8; 32]) -> [u8; 64] {
    let mut report_data = [0u8; 64];
    report_data[..32].copy_from_slice(report_data_hash);
    report_data
}

/// The evidence step that failed. These are the only stage values that are logged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvidenceStage {
    CpuQuote,
    GpuEvidence,
}

impl EvidenceStage {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::CpuQuote => "cpu_quote",
            Self::GpuEvidence => "gpu_evidence",
        }
    }
}

/// A failed evidence collection, reduced to a stage and a fixed error code.
///
/// The collector's own error is dropped where this is made, so its text
/// (which can carry device or driver detail) never reaches a log or a response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvidenceError {
    pub stage: EvidenceStage,
    pub code: &'static str,
}

impl EvidenceError {
    pub const COLLECTION_FAILED: &'static str = "collection_failed";
    pub const EMPTY: &'static str = "empty";
    pub const UNAVAILABLE: &'static str = "unavailable";

    pub fn new(stage: EvidenceStage, code: &'static str) -> Self {
        Self { stage, code }
    }
}

impl std::fmt::Display for EvidenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} evidence failed: {}", self.stage.as_str(), self.code)
    }
}

impl std::error::Error for EvidenceError {}

/// A source of fresh hardware evidence.
pub trait AttestationProvider: Send + Sync + std::fmt::Debug {
    fn hardware_mode(&self) -> HardwareMode;

    /// False when GPU evidence cannot be collected, so a request fails before
    /// the CPU quote is requested.
    fn gpu_evidence_available(&self) -> bool;

    /// Collect evidence bound to `report_data_hash`. The CPU report carries
    /// [`tee_report_data`]; the GPU evidence uses `report_data_hash` as its nonce.
    /// Blocking: call from a blocking thread.
    fn collect(&self, report_data_hash: &[u8; 32]) -> Result<CollectedEvidence, EvidenceError>;
}

/// A source of NVIDIA GPU confidential-computing evidence.
pub trait GpuEvidenceCollector: Send + Sync + std::fmt::Debug {
    /// False when [`Self::collect`] cannot succeed in this build or on this host.
    fn is_available(&self) -> bool;

    /// Collect GPU CC evidence bound to the 32-byte `nonce`. Blocking.
    fn collect(&self, nonce: &[u8; 32]) -> anyhow::Result<Vec<u8>>;
}

/// Collect the CPU quote and then the GPU evidence. Each collector error is
/// reduced to an [`EvidenceError`]; its text is dropped here.
pub fn collect_evidence(
    report_data_hash: &[u8; 32],
    cpu_quote: impl FnOnce(&[u8; 64]) -> anyhow::Result<Vec<u8>>,
    gpu: &dyn GpuEvidenceCollector,
) -> Result<CollectedEvidence, EvidenceError> {
    use EvidenceStage::{CpuQuote, GpuEvidence};
    if !gpu.is_available() {
        return Err(EvidenceError::new(GpuEvidence, EvidenceError::UNAVAILABLE));
    }
    let cpu_quote = cpu_quote(&tee_report_data(report_data_hash))
        .map_err(|_| EvidenceError::new(CpuQuote, EvidenceError::COLLECTION_FAILED))?;
    if cpu_quote.is_empty() {
        return Err(EvidenceError::new(CpuQuote, EvidenceError::EMPTY));
    }
    let gpu_evidence = gpu
        .collect(report_data_hash)
        .map_err(|_| EvidenceError::new(GpuEvidence, EvidenceError::COLLECTION_FAILED))?;
    if gpu_evidence.is_empty() {
        return Err(EvidenceError::new(GpuEvidence, EvidenceError::EMPTY));
    }
    Ok(CollectedEvidence {
        cpu_quote,
        gpu_evidence,
    })
}

/// The GPU evidence collector for a build with no NVIDIA CC integration.
/// It always fails, so attestation fails closed instead of omitting GPU evidence.
#[derive(Debug, Default)]
pub struct UnavailableGpuEvidence;

impl GpuEvidenceCollector for UnavailableGpuEvidence {
    fn is_available(&self) -> bool {
        false
    }

    fn collect(&self, _nonce: &[u8; 32]) -> anyhow::Result<Vec<u8>> {
        anyhow::bail!(
            "NVIDIA GPU confidential-computing evidence collection is not available in this build"
        )
    }
}

/// Collects a SEV-SNP report or TDX quote through configfs-tsm, plus GPU
/// evidence from a [`GpuEvidenceCollector`]. Fails closed when any part is missing.
#[derive(Debug)]
pub struct LinuxHardwareAttestationProvider {
    mode: HardwareMode,
    cpu_tee: CpuTee,
    tsm_report_root: PathBuf,
    gpu: Arc<dyn GpuEvidenceCollector>,
    // configfs-tsm entries are not safe to drive concurrently from one process.
    quote_lock: Mutex<()>,
}

impl LinuxHardwareAttestationProvider {
    /// Fails when this is not Linux, no CPU TEE guest device is present, or
    /// configfs-tsm is not mounted.
    pub fn new(
        mode: HardwareMode,
        cpu_tee: Option<CpuTee>,
        gpu: Arc<dyn GpuEvidenceCollector>,
    ) -> anyhow::Result<Self> {
        Self::with_tsm_root(mode, cpu_tee, gpu, Path::new(TSM_REPORT_ROOT))
    }

    fn with_tsm_root(
        mode: HardwareMode,
        cpu_tee: Option<CpuTee>,
        gpu: Arc<dyn GpuEvidenceCollector>,
        tsm_report_root: &Path,
    ) -> anyhow::Result<Self> {
        if !cfg!(target_os = "linux") {
            anyhow::bail!("hardware attestation needs a Linux confidential VM guest");
        }
        let Some(cpu_tee) = cpu_tee else {
            anyhow::bail!(
                "no hardware TEE guest device ({} or {}) is present",
                CpuTee::SEV_GUEST_DEVICE,
                CpuTee::TDX_GUEST_DEVICE
            );
        };
        if !tsm_report_root.is_dir() {
            anyhow::bail!(
                "configfs-tsm ({}) is not available, so no {:?} report can be requested",
                tsm_report_root.display(),
                cpu_tee
            );
        }
        Ok(Self {
            mode,
            cpu_tee,
            tsm_report_root: tsm_report_root.to_path_buf(),
            gpu,
            quote_lock: Mutex::new(()),
        })
    }

    fn cpu_quote(&self, report_data: &[u8; 64]) -> anyhow::Result<Vec<u8>> {
        let _guard = self
            .quote_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut suffix = [0u8; 8];
        aws_lc_rs::rand::fill(&mut suffix)
            .map_err(|_| anyhow::anyhow!("generating a configfs-tsm entry name"))?;
        let entry = self
            .tsm_report_root
            .join(format!("dynamo-{}", hex_lower(&suffix)));
        std::fs::create_dir(&entry)
            .with_context(|| format!("creating configfs-tsm entry {}", entry.display()))?;
        let quote = self.cpu_quote_in(&entry, report_data);
        let _ = std::fs::remove_dir(&entry);
        quote
    }

    fn cpu_quote_in(&self, entry: &Path, report_data: &[u8; 64]) -> anyhow::Result<Vec<u8>> {
        let read_trimmed = |name: &str| -> anyhow::Result<String> {
            Ok(std::fs::read_to_string(entry.join(name))
                .with_context(|| format!("reading configfs-tsm {name}"))?
                .trim()
                .to_string())
        };
        let provider = read_trimmed("provider")?;
        if provider != self.cpu_tee.tsm_provider() {
            anyhow::bail!(
                "configfs-tsm provider is {provider:?}, expected {:?}",
                self.cpu_tee.tsm_provider()
            );
        }
        std::fs::write(entry.join("inblob"), report_data).context("writing configfs-tsm inblob")?;
        let generation = read_trimmed("generation")?;
        let quote = std::fs::read(entry.join("outblob")).context("reading configfs-tsm outblob")?;
        if read_trimmed("generation")? != generation {
            anyhow::bail!("configfs-tsm entry changed while the report was generated");
        }
        if quote.is_empty() {
            anyhow::bail!("configfs-tsm returned an empty report");
        }
        Ok(quote)
    }
}

impl AttestationProvider for LinuxHardwareAttestationProvider {
    fn hardware_mode(&self) -> HardwareMode {
        self.mode
    }

    fn gpu_evidence_available(&self) -> bool {
        self.gpu.is_available()
    }

    fn collect(&self, report_data_hash: &[u8; 32]) -> Result<CollectedEvidence, EvidenceError> {
        collect_evidence(
            report_data_hash,
            |report_data| self.cpu_quote(report_data),
            self.gpu.as_ref(),
        )
    }
}

/// Synthetic evidence for tests. Not compiled into a production build.
#[cfg(any(test, feature = "testing-confidential"))]
#[derive(Debug, Default)]
pub struct MockAttestationProvider;

#[cfg(any(test, feature = "testing-confidential"))]
impl AttestationProvider for MockAttestationProvider {
    fn hardware_mode(&self) -> HardwareMode {
        HardwareMode::Mock
    }

    fn gpu_evidence_available(&self) -> bool {
        true
    }

    fn collect(&self, report_data_hash: &[u8; 32]) -> Result<CollectedEvidence, EvidenceError> {
        let mut cpu_quote = b"MOCK-CPU-QUOTE/NOT-HARDWARE-EVIDENCE/".to_vec();
        cpu_quote.extend_from_slice(&tee_report_data(report_data_hash));
        let mut gpu_evidence = b"MOCK-GPU-EVIDENCE/NOT-HARDWARE-EVIDENCE/".to_vec();
        gpu_evidence.extend_from_slice(report_data_hash);
        Ok(CollectedEvidence {
            cpu_quote,
            gpu_evidence,
        })
    }
}

/// The evidence provider for a validated policy.
pub(crate) fn provider_for(
    policy: &ConfidentialPolicy,
    flags: &ConfidentialRuntimeFlags,
) -> anyhow::Result<Arc<dyn AttestationProvider>> {
    match policy.hardware_mode {
        #[cfg(any(test, feature = "testing-confidential"))]
        HardwareMode::Mock => {
            tracing::warn!("confidential mode is using MOCK attestation evidence");
            Ok(Arc::new(MockAttestationProvider))
        }
        mode => {
            let provider = LinuxHardwareAttestationProvider::new(
                mode,
                flags.cpu_tee,
                Arc::new(UnavailableGpuEvidence),
            )?;
            tracing::warn!(
                path = ATTESTATION_PATH,
                "no NVIDIA GPU evidence collector is configured; attestation requests will fail"
            );
            Ok(Arc::new(provider))
        }
    }
}

/// Collect fresh evidence for `nonce` and assemble the bundle. Blocking.
///
/// `fipsMode` reports the crypto provider that serves TLS, not the requested
/// `DYN_FIPS_MODE`: it is true only when that provider is a validated module.
pub fn build_attestation_bundle(
    state: &ConfidentialState,
    nonce: [u8; 32],
) -> Result<AttestationBundle, EvidenceError> {
    let (identity, previous_enclave_binding) = state.attestation_snapshot();
    let policy = state.policy();
    let report_data_hash = compute_report_data_hash(identity.binding(), &nonce);
    let evidence = state.provider().collect(&report_data_hash)?;
    let b64 = &base64::engine::general_purpose::STANDARD;
    // Publish exactly the inputs the identity hashed into its binding.
    let options = identity.options();
    let guardrail = options.guardrail.as_ref();
    Ok(AttestationBundle {
        key_epoch: identity.key_epoch(),
        previous_enclave_binding,
        schema_version: SCHEMA_VERSION.to_string(),
        confidential_mode: true,
        fips_mode: dynamo_runtime::tls_utils::crypto_provider().fips(),
        image_digest: policy.image_digest_string(),
        model_manifest_sha256: policy.model_manifest_hex(),
        lora_manifest_digests: policy.lora_manifest_digests.clone(),
        kv_offload_mode: policy.kv_offload_mode,
        disaggregation_mode: policy.disaggregation_mode,
        tls_cert_pem: identity.tls_cert_pem().to_string(),
        tls_spki_sha256: identity.tls_spki_sha256_hex(),
        hpke_public_key_base64: identity.hpke_public_key_base64(),
        cluster_id: options.cluster_id.clone(),
        deployment_id: options.deployment_id.clone(),
        guardrail_image_digest: guardrail.map(|g| format!("sha256:{}", hex_lower(&g.0))),
        guardrail_manifest_sha256: guardrail.map(|g| hex_lower(&g.1)),
        guardrail_mode: guardrail.map(|g| g.2.to_string()),
        receipt_signing_public_key_base64: identity.receipt_public_key().map(|k| b64.encode(k)),
        pq_hpke_public_key_base64: identity.pq_hpke_key().map(|k| b64.encode(k.public_key())),
        pq_receipt_signing_public_key_base64: identity
            .pq_receipt_public_key()
            .map(|k| b64.encode(k)),
        evidence: HardwareAttestationEvidence {
            hardware_mode: state.provider().hardware_mode(),
            nonce: hex_lower(&nonce),
            cpu_quote_base64: b64.encode(&evidence.cpu_quote),
            gpu_evidence_base64: b64.encode(&evidence.gpu_evidence),
            report_data_hash: hex_lower(&report_data_hash),
        },
        issued_at: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
    })
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AttestationQuery {
    nonce: Option<String>,
}

#[derive(Debug, Serialize)]
struct AttestationError {
    error: &'static str,
}

fn attestation_error(status: StatusCode, error: &'static str) -> Response {
    (
        status,
        [(header::CACHE_CONTROL, "no-store")],
        Json(AttestationError { error }),
    )
        .into_response()
}

/// The caller's nonce, which must be exactly 64 lowercase hex characters.
/// The server never picks a nonce, so every bundle answers a caller's challenge.
fn parse_nonce(
    query: Result<Query<AttestationQuery>, QueryRejection>,
) -> Result<[u8; 32], &'static str> {
    let Query(query) = query.map_err(|_| "only a `nonce` query parameter is accepted")?;
    let nonce = query
        .nonce
        .ok_or("the `nonce` query parameter (64 lowercase hex characters) is required")?;
    decode_lower_hex_32(&nonce).ok_or("nonce must be 64 lowercase hex characters")
}

fn evidence_unavailable(error: EvidenceError) -> Response {
    tracing::error!(
        stage = error.stage.as_str(),
        error_code = error.code,
        "attestation evidence collection failed"
    );
    attestation_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "attestation evidence unavailable",
    )
}

async fn attestation_handler(
    state: Arc<ConfidentialState>,
    query: Result<Query<AttestationQuery>, QueryRejection>,
) -> Response {
    let nonce = match parse_nonce(query) {
        Ok(nonce) => nonce,
        Err(error) => return attestation_error(StatusCode::BAD_REQUEST, error),
    };
    if !state.provider().gpu_evidence_available() {
        return evidence_unavailable(EvidenceError::new(
            EvidenceStage::GpuEvidence,
            EvidenceError::UNAVAILABLE,
        ));
    }
    let Ok(permit) = state.attestation_permits().try_acquire_owned() else {
        return attestation_error(
            StatusCode::TOO_MANY_REQUESTS,
            "too many attestation requests in progress",
        );
    };
    let task = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        build_attestation_bundle(&state, nonce)
    });
    match task.await {
        Ok(Ok(bundle)) => (
            StatusCode::OK,
            [(header::CACHE_CONTROL, "no-store")],
            Json(bundle),
        )
            .into_response(),
        Ok(Err(error)) => evidence_unavailable(error),
        Err(error) => {
            let error_code = if error.is_panic() {
                "panic"
            } else {
                "cancelled"
            };
            tracing::error!(error_code, "attestation task failed");
            attestation_error(StatusCode::INTERNAL_SERVER_ERROR, "attestation failed")
        }
    }
}

/// The route set that mounts `GET /.well-known/attestation`.
pub fn attestation_route_set(state: Arc<ConfidentialState>) -> anyhow::Result<FrontendRouteSet> {
    Ok(FrontendRouteSet::builder()
        .get(
            ATTESTATION_PATH,
            move |query: Result<Query<AttestationQuery>, QueryRejection>| {
                let state = state.clone();
                async move { attestation_handler(state, query).await }
            },
        )?
        .build())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::confidential::identity::{compute_enclave_binding, sha256};
    use crate::confidential::test_support::{IMAGE, MANIFEST, mock_policy, mock_state};
    use crate::confidential::{EnclaveIdentity, MAX_CONCURRENT_ATTESTATIONS, decode_lower_hex_32};
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt as _;
    use tower::ServiceExt as _;

    const NONCE: &str = "4444444444444444444444444444444444444444444444444444444444444444";
    const SENTINEL: &str = "SENTINEL-SECRET-7f3a9c";

    fn with_nonce() -> String {
        format!("{ATTESTATION_PATH}?nonce={NONCE}")
    }

    /// A GPU collector with a fixed availability and outcome.
    #[derive(Debug)]
    struct TestGpu {
        available: bool,
        fail_with: Option<&'static str>,
    }

    impl GpuEvidenceCollector for TestGpu {
        fn is_available(&self) -> bool {
            self.available
        }
        fn collect(&self, nonce: &[u8; 32]) -> anyhow::Result<Vec<u8>> {
            match self.fail_with {
                Some(message) => anyhow::bail!("{message}"),
                None => Ok(nonce.to_vec()),
            }
        }
    }

    /// Runs [`collect_evidence`], the code path of the Linux provider, with test collectors.
    /// Counts CPU quote requests.
    #[derive(Debug)]
    struct TestProvider {
        cpu_fail_with: Option<&'static str>,
        gpu: TestGpu,
        cpu_calls: std::sync::atomic::AtomicUsize,
    }

    impl TestProvider {
        fn new(cpu_fail_with: Option<&'static str>, gpu: TestGpu) -> Self {
            Self {
                cpu_fail_with,
                gpu,
                cpu_calls: Default::default(),
            }
        }
    }

    impl AttestationProvider for TestProvider {
        fn hardware_mode(&self) -> HardwareMode {
            HardwareMode::SevSnpH100
        }
        fn gpu_evidence_available(&self) -> bool {
            self.gpu.is_available()
        }
        fn collect(&self, report_data_hash: &[u8; 32]) -> Result<CollectedEvidence, EvidenceError> {
            collect_evidence(
                report_data_hash,
                |report_data| {
                    self.cpu_calls
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    match self.cpu_fail_with {
                        Some(message) => anyhow::bail!("{message}"),
                        None => Ok(report_data.to_vec()),
                    }
                },
                &self.gpu,
            )
        }
    }

    #[test]
    fn rotation_during_evidence_collection_keeps_the_original_snapshot() {
        #[derive(Debug)]
        struct RotateOnCollect(std::sync::Weak<ConfidentialState>);
        impl AttestationProvider for RotateOnCollect {
            fn hardware_mode(&self) -> HardwareMode {
                HardwareMode::Mock
            }
            fn gpu_evidence_available(&self) -> bool {
                true
            }
            fn collect(&self, hash: &[u8; 32]) -> Result<CollectedEvidence, EvidenceError> {
                self.0.upgrade().unwrap().rotate_identity().unwrap();
                MockAttestationProvider.collect(hash)
            }
        }
        let state = Arc::new_cyclic(|weak| {
            let mut policy = mock_policy();
            policy.features.cluster_id = Some("cluster".into());
            policy.features.deployment_id = Some("deployment".into());
            policy.features.require_signed_receipts = true;
            policy.features.require_pq_hpke = true;
            let identity = EnclaveIdentity::generate_for_policy(&policy).unwrap();
            ConfidentialState::new(policy, identity, Arc::new(RotateOnCollect(weak.clone())))
        });
        let first = state.identity();
        let bundle = build_attestation_bundle(&state, [7; 32]).unwrap();
        assert_eq!(state.identity().key_epoch(), 2);
        assert_eq!(bundle.key_epoch, 1);
        assert!(bundle.previous_enclave_binding.is_none());
        assert_eq!(bundle.tls_cert_pem, first.tls_cert_pem());
        assert_eq!(
            bundle.hpke_public_key_base64,
            first.hpke_public_key_base64()
        );
        assert_eq!(
            bundle.pq_hpke_public_key_base64.unwrap(),
            base64::engine::general_purpose::STANDARD
                .encode(first.pq_hpke_key().unwrap().public_key())
        );
        assert_eq!(
            bundle.evidence.report_data_hash,
            hex_lower(&compute_report_data_hash(first.binding(), &[7; 32]))
        );
    }

    #[test]
    fn bundle_tracks_epoch_and_expiry() {
        let state = mock_state();
        let old = state.identity();
        let mut legacy =
            serde_json::to_value(build_attestation_bundle(&state, [1; 32]).unwrap()).unwrap();
        legacy.as_object_mut().unwrap().remove("keyEpoch");
        assert_eq!(
            serde_json::from_value::<AttestationBundle>(legacy)
                .unwrap()
                .key_epoch,
            1
        );
        state.rotate_identity().unwrap();
        let current = state.identity();
        let bundle = build_attestation_bundle(&state, [2; 32]).unwrap();
        assert_eq!(bundle.key_epoch, 2);
        assert_eq!(
            bundle.previous_enclave_binding.as_deref(),
            Some(old.binding_hex())
        );
        assert_eq!(bundle.tls_cert_pem, current.tls_cert_pem());
        assert_eq!(
            bundle.hpke_public_key_base64,
            current.hpke_public_key_base64()
        );
        assert_eq!(
            bundle.evidence.report_data_hash,
            hex_lower(&compute_report_data_hash(current.binding(), &[2; 32]))
        );
        state
            .ring
            .write()
            .unwrap()
            .previous
            .as_mut()
            .unwrap()
            .expires_at_ms = 0;
        assert!(
            build_attestation_bundle(&state, [3; 32])
                .unwrap()
                .previous_enclave_binding
                .is_none()
        );
        assert!(!state.purge_expired_previous());
    }

    fn state_with(provider: Arc<dyn AttestationProvider>) -> Arc<ConfidentialState> {
        let identity = EnclaveIdentity::generate(&MANIFEST, &IMAGE).unwrap();
        Arc::new(ConfidentialState::new(mock_policy(), identity, provider))
    }

    /// Collects every formatted log line written while it is the default subscriber.
    #[derive(Clone, Default)]
    struct LogCapture(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for LogCapture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogCapture {
        type Writer = Self;
        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    impl LogCapture {
        fn text(&self) -> String {
            String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
        }
    }

    async fn get(state: Arc<ConfidentialState>, uri: &str) -> (StatusCode, serde_json::Value) {
        let (_, router) = attestation_route_set(state).unwrap().into_parts();
        let response = router
            .oneshot(Request::get(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = response.status();
        assert_eq!(
            response.headers().get(header::CACHE_CONTROL).unwrap(),
            "no-store"
        );
        let body = response.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&body).unwrap())
    }

    #[test]
    fn bundle_json_matches_control_plane_schema() {
        let state = mock_state();
        let bundle = build_attestation_bundle(&state, [0x44; 32]).unwrap();
        let json = serde_json::to_value(&bundle).unwrap();
        let mut keys: Vec<&str> = json
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "confidentialMode",
                "disaggregationMode",
                "evidence",
                "fipsMode",
                "hpkePublicKeyBase64",
                "imageDigest",
                "issuedAt",
                "keyEpoch",
                "kvOffloadMode",
                "modelManifestSha256",
                "schemaVersion",
                "tlsCertPem",
                "tlsSpkiSha256",
            ]
        );
        let mut evidence_keys: Vec<&str> = json["evidence"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        evidence_keys.sort_unstable();
        assert_eq!(
            evidence_keys,
            [
                "cpuQuoteBase64",
                "gpuEvidenceBase64",
                "hardwareMode",
                "nonce",
                "reportDataHash",
            ]
        );
        assert_eq!(json["schemaVersion"], "1");
        assert_eq!(json["confidentialMode"], true);
        assert_eq!(json["kvOffloadMode"], "disabled");
        assert_eq!(json["disaggregationMode"], "aggregated");
        assert_eq!(json["evidence"]["hardwareMode"], "mock");
        assert_eq!(json["evidence"]["nonce"], NONCE);
        assert_eq!(json["imageDigest"], format!("sha256:{}", hex_lower(&IMAGE)));
        assert_eq!(json["modelManifestSha256"], hex_lower(&MANIFEST));
        let issued_at = json["issuedAt"].as_str().unwrap();
        assert!(chrono::DateTime::parse_from_rfc3339(issued_at).is_ok());

        let mut with_lora = bundle.clone();
        with_lora.lora_manifest_digests = vec![hex_lower(&MANIFEST)];
        let json = serde_json::to_value(&with_lora).unwrap();
        assert_eq!(json["loraManifestDigests"][0], hex_lower(&MANIFEST));
    }

    /// Recompute the binding the way an external verifier does: from the
    /// published fields plus the SPKI, never from server-internal state.
    #[test]
    fn report_data_hash_verifies_from_published_fields() {
        let state = mock_state();
        let bundle = build_attestation_bundle(&state, [0x44; 32]).unwrap();
        let identity = state.identity();
        let spki = identity.tls_spki_der();
        assert_eq!(bundle.tls_spki_sha256, hex_lower(&sha256(spki)));

        let hpke: [u8; 32] = base64::engine::general_purpose::STANDARD
            .decode(&bundle.hpke_public_key_base64)
            .unwrap()
            .try_into()
            .unwrap();
        let manifest = decode_lower_hex_32(&bundle.model_manifest_sha256).unwrap();
        let image =
            decode_lower_hex_32(bundle.image_digest.strip_prefix("sha256:").unwrap()).unwrap();
        let nonce = decode_lower_hex_32(&bundle.evidence.nonce).unwrap();
        let binding = compute_enclave_binding(spki, &hpke, &manifest, &image);
        let expected = compute_report_data_hash(&binding, &nonce);
        assert_eq!(bundle.evidence.report_data_hash, hex_lower(&expected));

        // The CPU evidence carries report_data = reportDataHash || 32 zero bytes.
        let cpu = base64::engine::general_purpose::STANDARD
            .decode(&bundle.evidence.cpu_quote_base64)
            .unwrap();
        assert!(cpu.len() >= 64);
        assert!(cpu.ends_with(&tee_report_data(&expected)));
        // The mock GPU evidence is a fixed prefix followed by reportDataHash.
        let gpu = base64::engine::general_purpose::STANDARD
            .decode(&bundle.evidence.gpu_evidence_base64)
            .unwrap();
        let prefix = b"MOCK-GPU-EVIDENCE/NOT-HARDWARE-EVIDENCE/";
        assert_eq!(gpu.len(), prefix.len() + expected.len());
        assert_eq!(&gpu[..prefix.len()], prefix);
        assert_eq!(&gpu[prefix.len()..], &expected);
    }

    /// A v4 identity publishes every bound field, and an external verifier
    /// recomputes the v4 binding from the published fields alone.
    #[test]
    fn v4_bundle_publishes_every_bound_field() {
        use crate::confidential::identity::{
            BindingInputs, GuardrailBinding, IdentityOptions, compute_enclave_binding_versioned,
        };
        let options = IdentityOptions {
            cluster_id: Some("cls_1".into()),
            deployment_id: Some("env_1".into()),
            guardrail: Some(([0x33; 32], [0x44; 32], "enforce")),
            signed_receipts: true,
            pq_hpke: true,
            pq_receipts: true,
        };
        let identity = EnclaveIdentity::generate_with(&MANIFEST, &IMAGE, options).unwrap();
        let state =
            ConfidentialState::new(mock_policy(), identity, Arc::new(MockAttestationProvider));
        let bundle = build_attestation_bundle(&state, [0x44; 32]).unwrap();
        let json = serde_json::to_value(&bundle).unwrap();
        for key in [
            "clusterId",
            "deploymentId",
            "guardrailImageDigest",
            "guardrailManifestSha256",
            "guardrailMode",
            "receiptSigningPublicKeyBase64",
            "pqHpkePublicKeyBase64",
            "pqReceiptSigningPublicKeyBase64",
        ] {
            assert!(json.get(key).is_some(), "{key} missing");
        }
        assert_eq!(
            json["guardrailImageDigest"],
            format!("sha256:{}", "33".repeat(32))
        );
        assert_eq!(json["guardrailManifestSha256"], "44".repeat(32));
        assert_eq!(json["guardrailMode"], "enforce");

        let b64 = &base64::engine::general_purpose::STANDARD;
        let decode = |v: &Option<String>| b64.decode(v.as_ref().unwrap()).unwrap();
        let hpke: [u8; 32] = b64
            .decode(&bundle.hpke_public_key_base64)
            .unwrap()
            .try_into()
            .unwrap();
        let receipt = decode(&bundle.receipt_signing_public_key_base64);
        let pq_hpke = decode(&bundle.pq_hpke_public_key_base64);
        let pq_receipt = decode(&bundle.pq_receipt_signing_public_key_base64);
        assert_eq!(
            (receipt.len(), pq_hpke.len(), pq_receipt.len()),
            (65, 1216, 1952)
        );
        let manifest = decode_lower_hex_32(&bundle.model_manifest_sha256).unwrap();
        let image =
            decode_lower_hex_32(bundle.image_digest.strip_prefix("sha256:").unwrap()).unwrap();
        let g_image = decode_lower_hex_32(
            bundle
                .guardrail_image_digest
                .as_deref()
                .unwrap()
                .strip_prefix("sha256:")
                .unwrap(),
        )
        .unwrap();
        let g_manifest =
            decode_lower_hex_32(bundle.guardrail_manifest_sha256.as_deref().unwrap()).unwrap();
        let identity = state.identity();
        let mut inputs = BindingInputs::v1(identity.tls_spki_der(), &hpke, &manifest, &image);
        inputs.deployment_id = bundle.deployment_id.as_deref();
        inputs.cluster_id = bundle.cluster_id.as_deref();
        inputs.guardrail = Some(GuardrailBinding {
            image_digest: &g_image,
            manifest_sha256: &g_manifest,
            mode: bundle.guardrail_mode.as_deref().unwrap(),
        });
        inputs.receipt_public_key = Some(&receipt);
        inputs.pq_hpke_public_key = Some(&pq_hpke);
        inputs.pq_receipt_public_key = Some(&pq_receipt);
        let binding = compute_enclave_binding_versioned(&inputs).unwrap();
        assert_eq!(&binding, state.identity().binding());
        let nonce = decode_lower_hex_32(&bundle.evidence.nonce).unwrap();
        assert_eq!(
            bundle.evidence.report_data_hash,
            hex_lower(&compute_report_data_hash(&binding, &nonce))
        );
    }

    #[test]
    fn report_data_hash_depends_on_nonce() {
        let state = mock_state();
        let a = build_attestation_bundle(&state, [0x01; 32]).unwrap();
        let b = build_attestation_bundle(&state, [0x02; 32]).unwrap();
        assert_ne!(a.evidence.report_data_hash, b.evidence.report_data_hash);
        assert_eq!(a.tls_spki_sha256, b.tls_spki_sha256);

        let gpu_suffix = |bundle: &AttestationBundle| {
            let gpu = base64::engine::general_purpose::STANDARD
                .decode(&bundle.evidence.gpu_evidence_base64)
                .unwrap();
            let hash = decode_lower_hex_32(&bundle.evidence.report_data_hash).unwrap();
            assert!(gpu.len() > hash.len());
            assert_eq!(&gpu[gpu.len() - hash.len()..], &hash);
            gpu
        };
        assert_ne!(
            gpu_suffix(&a),
            gpu_suffix(&b),
            "a different nonce must change the GPU evidence"
        );
    }

    #[test]
    fn bundle_fips_mode_reports_the_runtime_provider_not_the_request() {
        let identity = EnclaveIdentity::generate(&MANIFEST, &IMAGE).unwrap();
        let mut policy = mock_policy();
        policy.fips_mode = true;
        let state = ConfidentialState::new(policy, identity, Arc::new(MockAttestationProvider));
        let bundle = build_attestation_bundle(&state, [0x44; 32]).unwrap();
        let provider_is_fips = dynamo_runtime::tls_utils::crypto_provider().fips();
        assert_eq!(bundle.fips_mode, provider_is_fips);
        if !provider_is_fips {
            assert!(
                !bundle.fips_mode,
                "requested FIPS must not be reported as validated"
            );
        }
    }

    #[cfg(feature = "fips")]
    #[test]
    fn fips_build_bundle_reports_a_validated_module_without_a_dev_override() {
        use dynamo_runtime::tls_utils::{TlsPolicy, crypto_provider};
        let strict = TlsPolicy {
            fips_mode: true,
            confidential_mode: true,
            allow_unvalidated_dev: false,
        };
        let result = strict.check_provider(&crypto_provider());
        assert!(result.is_ok(), "{result:?}");

        let identity = EnclaveIdentity::generate(&MANIFEST, &IMAGE).unwrap();
        let mut policy = mock_policy();
        policy.fips_mode = true;
        let state = ConfidentialState::new(policy, identity, Arc::new(MockAttestationProvider));
        let bundle = build_attestation_bundle(&state, [0x44; 32]).unwrap();
        assert!(bundle.fips_mode);
        let json = serde_json::to_value(&bundle).unwrap();
        assert_eq!(json["fipsMode"], serde_json::Value::Bool(true));
    }

    #[tokio::test]
    async fn route_echoes_a_valid_nonce() {
        let (status, json) = get(mock_state(), &with_nonce()).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["evidence"]["nonce"], NONCE);
    }

    #[tokio::test]
    async fn route_requires_a_caller_nonce() {
        let (status, json) = get(mock_state(), ATTESTATION_PATH).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(json.get("evidence").is_none());
        assert!(json["error"].as_str().unwrap().contains("required"));
    }

    #[tokio::test]
    async fn route_rejects_invalid_nonces() {
        let state = mock_state();
        for query in [
            "nonce=abc".to_string(),
            format!("nonce={}", "AB".repeat(32)),
            format!("nonce={}", "g".repeat(64)),
            format!("nonce={NONCE}00"),
            "nonce=".to_string(),
            format!("nonce={NONCE}&nonce={NONCE}"),
            format!("nonce={NONCE}&extra=1"),
        ] {
            let (status, json) = get(state.clone(), &format!("{ATTESTATION_PATH}?{query}")).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "query {query:?}");
            assert!(json["error"].is_string());
        }
    }

    #[tokio::test]
    async fn route_fails_closed_when_evidence_is_unavailable() {
        let state = state_with(Arc::new(TestProvider::new(
            Some("no evidence"),
            TestGpu {
                available: true,
                fail_with: None,
            },
        )));
        let (status, json) = get(state, &with_nonce()).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(json.get("evidence").is_none());
    }

    #[tokio::test]
    async fn route_refuses_before_the_cpu_quote_when_gpu_evidence_is_unavailable() {
        let provider = Arc::new(TestProvider::new(
            None,
            TestGpu {
                available: false,
                fail_with: None,
            },
        ));
        let (status, json) = get(state_with(provider.clone()), &with_nonce()).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(json.get("evidence").is_none());
        assert_eq!(
            provider.cpu_calls.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        // The provider itself also refuses before the CPU quote.
        assert_eq!(
            provider.collect(&[0u8; 32]).unwrap_err(),
            EvidenceError::new(EvidenceStage::GpuEvidence, EvidenceError::UNAVAILABLE)
        );
        assert_eq!(
            provider.cpu_calls.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
    }

    #[tokio::test]
    async fn route_returns_429_when_every_attestation_permit_is_taken() {
        let state = mock_state();
        let held: Vec<_> = (0..MAX_CONCURRENT_ATTESTATIONS)
            .map(|_| state.attestation_permits().try_acquire_owned().unwrap())
            .collect();
        let (status, json) = get(state.clone(), &with_nonce()).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert!(json.get("evidence").is_none());

        drop(held);
        let (status, _) = get(state.clone(), &with_nonce()).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            state.attestation_permits().available_permits(),
            MAX_CONCURRENT_ATTESTATIONS
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn collector_error_text_reaches_no_log_or_response() {
        let capture = LogCapture::default();
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .with_writer(capture.clone())
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);

        let cases = [
            (Some(SENTINEL), None, EvidenceStage::CpuQuote),
            (None, Some(SENTINEL), EvidenceStage::GpuEvidence),
        ];
        for (cpu_fail_with, gpu_fail_with, stage) in cases {
            let provider = Arc::new(TestProvider::new(
                cpu_fail_with,
                TestGpu {
                    available: true,
                    fail_with: gpu_fail_with,
                },
            ));
            let error = provider.collect(&[0u8; 32]).unwrap_err();
            assert_eq!(error.stage, stage);
            assert!(!format!("{error} {error:?}").contains(SENTINEL));

            let (_, router) = attestation_route_set(state_with(provider))
                .unwrap()
                .into_parts();
            let response = router
                .oneshot(Request::get(with_nonce()).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            let body = response.into_body().collect().await.unwrap().to_bytes();
            assert!(!String::from_utf8_lossy(&body).contains(SENTINEL));
        }

        let logs = capture.text();
        assert!(
            !logs.contains(SENTINEL),
            "sentinel leaked into logs: {logs}"
        );
        assert!(logs.contains("stage=\"cpu_quote\""), "{logs}");
        assert!(logs.contains("stage=\"gpu_evidence\""), "{logs}");
        assert!(logs.contains("error_code=\"collection_failed\""), "{logs}");
    }

    #[test]
    fn route_set_documents_the_endpoint() {
        let set = attestation_route_set(mock_state()).unwrap();
        let docs = set.route_docs();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].path(), ATTESTATION_PATH);
    }

    #[test]
    fn linux_provider_fails_closed_without_hardware() {
        let error = LinuxHardwareAttestationProvider::new(
            HardwareMode::SevSnpH100,
            None,
            Arc::new(UnavailableGpuEvidence),
        )
        .unwrap_err()
        .to_string();
        if cfg!(target_os = "linux") {
            assert!(error.contains("no hardware TEE guest device"), "{error}");
        } else {
            assert!(error.contains("Linux"), "{error}");
        }
    }

    #[test]
    fn linux_provider_fails_closed_without_configfs_tsm() {
        if !cfg!(target_os = "linux") {
            return;
        }
        let missing = std::env::temp_dir().join("dynamo-no-such-tsm-root");
        let error = LinuxHardwareAttestationProvider::with_tsm_root(
            HardwareMode::SevSnpH100,
            Some(CpuTee::SevSnp),
            Arc::new(UnavailableGpuEvidence),
            &missing,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("configfs-tsm"), "{error}");
    }

    #[test]
    fn unavailable_gpu_evidence_fails_closed() {
        assert!(!UnavailableGpuEvidence.is_available());
        assert!(UnavailableGpuEvidence.collect(&[0u8; 32]).is_err());
    }
}
