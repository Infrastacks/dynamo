// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Confidential (TEE) mode for the HTTP frontend.
//!
//! When `DYN_CONFIDENTIAL_MODE` is set, the frontend:
//! - refuses to start unless the [`guardrails`] pass (hardware TEE present,
//!   TLS on every transport, pinned image and model digests, no KV offload
//!   outside the enclave, no unattested disaggregation);
//! - serves TLS 1.3 with an ephemeral in-memory [`identity`] whose keys never
//!   touch disk;
//! - publishes `GET /.well-known/attestation` ([`attestation`]), which binds
//!   that identity to fresh hardware evidence;
//! - logs no prompt, response, or error-body content;
//! - replaces any client-chosen `cache_salt` with a server-derived salt: a
//!   tenant salt for a signed tenant header, otherwise a fresh random salt;
//! - opens RFC 9180 HPKE relay envelopes ([`hpke`], [`padding`]), runs the
//!   in-enclave guardrail sidecar ([`enclave_guardrail`]), signs metadata-only
//!   receipts ([`receipts`]), and serves only the five inference routes through
//!   [`middleware`].

pub mod attestation;
pub mod enclave_guardrail;
pub mod guardrails;
pub mod hpke;
pub mod identity;
pub mod middleware;
pub mod padding;
pub mod receipts;
#[cfg(test)]
mod test_vectors;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::http::HeaderMap;
use dynamo_runtime::config::environment_names::confidential as env;
use rustls::server::ResolvesServerCert;
use tokio::sync::Semaphore;
use zeroize::Zeroizing;

#[cfg(any(test, feature = "testing-confidential"))]
pub use attestation::MockAttestationProvider;
pub use attestation::{
    ATTESTATION_PATH, AttestationBundle, AttestationProvider, CollectedEvidence, EvidenceError,
    EvidenceStage, GpuEvidenceCollector, HardwareAttestationEvidence,
    LinuxHardwareAttestationProvider, UnavailableGpuEvidence, attestation_route_set,
    build_attestation_bundle, collect_evidence,
};
pub use enclave_guardrail::{BufferBudget, GuardrailClient, InferenceRoute};
pub use guardrails::{
    ConfidentialConfig, ConfidentialFeatureConfig, ConfidentialFeatures, ConfidentialPolicy,
    ConfidentialRuntimeFlags, CpuTee, DisaggregationMode, GuardrailMode, GuardrailPolicy,
    HardwareMode, KvOffloadMode, validate_confidential_startup,
    validate_confidential_startup_with_features,
};
pub use hpke::ReplayGuard;
pub use identity::{
    EnclaveIdentity, IdentityOptions, compute_enclave_binding, compute_enclave_binding_versioned,
    compute_report_data_hash,
};
pub use middleware::confidential_middleware;

use crate::protocols::common::extensions::{NvExt, enforce_confidential_cache_salt};

/// Header that carries the InfraStacks tenant (organization) ID. It is trusted
/// only with a valid [`TENANT_SIGNATURE_HEADER`].
pub const TENANT_ID_HEADER: &str = "x-infrastacks-org-id";

/// Header that carries lowercase hex `HMAC-SHA256(DYN_CONFIDENTIAL_TENANT_HMAC_KEY, org_id)`.
pub const TENANT_SIGNATURE_HEADER: &str = "x-infrastacks-org-sig";

/// Most `GET /.well-known/attestation` requests that collect evidence at once.
pub const MAX_CONCURRENT_ATTESTATIONS: usize = 4;

static CONTENT_LOG_REDACTION: AtomicBool = AtomicBool::new(false);

/// True once confidential mode is active in this process. Log sites that have
/// no service state in scope use this to drop request, response, and error-body
/// content. It never turns off again.
pub fn content_logging_redacted() -> bool {
    CONTENT_LOG_REDACTION.load(Ordering::Relaxed)
}

fn enable_content_log_redaction() {
    CONTENT_LOG_REDACTION.store(true, Ordering::Relaxed);
}

/// Lowercase hex encoding.
pub fn hex_lower(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Decode exactly 64 lowercase hex characters into 32 bytes.
pub fn decode_lower_hex_32(value: &str) -> Option<[u8; 32]> {
    let raw = value.as_bytes();
    if raw.len() != 64 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut out = [0u8; 32];
    for (byte, [high, low]) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
        *byte = (nibble(*high)? << 4) | nibble(*low)?;
    }
    Some(out)
}

/// The value of `name`, when exactly one non-empty value is present.
/// Repeated headers are ambiguous, so they count as absent.
fn single_header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    let mut values = headers
        .get_all(name)
        .iter()
        .map(|value| value.to_str().ok().map(str::trim));
    let first = values.next()??;
    if values.next().is_some() || first.is_empty() {
        return None;
    }
    Some(first)
}

/// The unverified tenant ID from [`TENANT_ID_HEADER`]. Use
/// [`authenticated_tenant_id`] for anything that isolates tenants.
pub fn tenant_id_from_headers(headers: &HeaderMap) -> Option<&str> {
    single_header(headers, TENANT_ID_HEADER)
}

/// The tenant ID from [`TENANT_ID_HEADER`], only when `key` is configured and
/// [`TENANT_SIGNATURE_HEADER`] holds its valid HMAC-SHA256 as 64 lowercase hex
/// characters. The comparison is constant-time.
pub fn authenticated_tenant_id<'a>(
    headers: &'a HeaderMap,
    key: Option<&aws_lc_rs::hmac::Key>,
) -> Option<&'a str> {
    let key = key?;
    let tenant = tenant_id_from_headers(headers)?;
    let signature = decode_lower_hex_32(single_header(headers, TENANT_SIGNATURE_HEADER)?)?;
    aws_lc_rs::hmac::verify(key, tenant.as_bytes(), &signature).ok()?;
    Some(tenant)
}

/// Parse a tenant HMAC key: exactly 64 hex characters (32 bytes), either case.
fn parse_tenant_hmac_key(value: &str) -> anyhow::Result<aws_lc_rs::hmac::Key> {
    let lower = Zeroizing::new(value.trim().to_ascii_lowercase());
    let bytes = Zeroizing::new(decode_lower_hex_32(&lower).ok_or_else(|| {
        anyhow::anyhow!(
            "{} must be 64 hex characters",
            env::DYN_CONFIDENTIAL_TENANT_HMAC_KEY
        )
    })?);
    Ok(aws_lc_rs::hmac::Key::new(
        aws_lc_rs::hmac::HMAC_SHA256,
        &bytes[..],
    ))
}

/// Live confidential-mode state: the validated policy, the ephemeral identity,
/// and the hardware evidence source.
pub struct ConfidentialState {
    policy: ConfidentialPolicy,
    identity: EnclaveIdentity,
    provider: Arc<dyn AttestationProvider>,
    attestation_permits: Arc<Semaphore>,
    tenant_hmac_key: Option<aws_lc_rs::hmac::Key>,
    replay_guard: ReplayGuard,
    guardrail: Option<GuardrailClient>,
    buffer_budget: Arc<BufferBudget>,
}

impl std::fmt::Debug for ConfidentialState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConfidentialState")
            .field("policy", &self.policy)
            .field("identity", &self.identity)
            .field("provider", &self.provider)
            .field(
                "tenant_hmac_key_configured",
                &self.tenant_hmac_key.is_some(),
            )
            .field("guardrail_configured", &self.guardrail.is_some())
            .finish_non_exhaustive()
    }
}

impl ConfidentialState {
    /// Build the state. Panics only if the loopback guardrail HTTP client
    /// cannot be built; [`Self::try_new`] returns that error instead.
    pub fn new(
        policy: ConfidentialPolicy,
        identity: EnclaveIdentity,
        provider: Arc<dyn AttestationProvider>,
    ) -> Self {
        Self::try_new(policy, identity, provider).expect("building the guardrail sidecar client")
    }

    pub fn try_new(
        policy: ConfidentialPolicy,
        identity: EnclaveIdentity,
        provider: Arc<dyn AttestationProvider>,
    ) -> anyhow::Result<Self> {
        enable_content_log_redaction();
        let guardrail = policy
            .features
            .guardrail
            .as_ref()
            .map(GuardrailClient::new)
            .transpose()?;
        Ok(Self {
            policy,
            identity,
            provider,
            attestation_permits: Arc::new(Semaphore::new(MAX_CONCURRENT_ATTESTATIONS)),
            tenant_hmac_key: None,
            replay_guard: ReplayGuard::default(),
            guardrail,
            buffer_budget: Arc::new(BufferBudget::default()),
        })
    }

    /// Trust [`TENANT_ID_HEADER`] when [`TENANT_SIGNATURE_HEADER`] verifies under `key`.
    pub fn with_tenant_hmac_key(mut self, key: aws_lc_rs::hmac::Key) -> Self {
        self.tenant_hmac_key = Some(key);
        self
    }

    /// Start confidential mode from the environment. Returns `Ok(None)` when
    /// `DYN_CONFIDENTIAL_MODE` is off, and an error when any guardrail fails.
    ///
    /// `external_tls_enabled` reports whether the frontend listener serves TLS.
    pub fn from_env(external_tls_enabled: bool) -> anyhow::Result<Option<Arc<Self>>> {
        let config = ConfidentialConfig::from_env();
        if !config.enabled {
            return Ok(None);
        }
        let flags = ConfidentialRuntimeFlags::from_env(external_tls_enabled);
        let features = ConfidentialFeatureConfig::from_env();
        let Some(policy) = validate_confidential_startup_with_features(&config, &features, &flags)?
        else {
            return Ok(None);
        };
        let provider = attestation::provider_for(&policy, &flags)?;
        let tenant_hmac_key = match std::env::var(env::DYN_CONFIDENTIAL_TENANT_HMAC_KEY) {
            Ok(value) => {
                let value = Zeroizing::new(value);
                if value.trim().is_empty() {
                    None
                } else {
                    Some(parse_tenant_hmac_key(&value)?)
                }
            }
            Err(_) => None,
        };
        let identity = EnclaveIdentity::generate_for_policy(&policy)?;
        let features = &policy.features;
        if features.deployment_id.is_none() {
            tracing::warn!(
                "{} is not set; HPKE relay requests will be refused with 503",
                env::DYN_CONFIDENTIAL_DEPLOYMENT_ID
            );
        }
        tracing::info!(
            hardware_mode = policy.hardware_mode.as_str(),
            fips_requested = policy.fips_mode,
            fips_validated = dynamo_runtime::tls_utils::crypto_provider().fips(),
            tenant_hmac_key_configured = tenant_hmac_key.is_some(),
            tls_spki_sha256 = %identity.tls_spki_sha256_hex(),
            enclave_binding = identity.binding_hex(),
            allow_direct_tls = features.allow_direct_tls,
            require_pq_hpke = features.require_pq_hpke,
            signed_receipts = features.require_signed_receipts,
            pq_receipts = features.require_pq_receipts,
            guardrail_mode = features.guardrail.as_ref().map(|g| g.mode.as_str()),
            "confidential mode active"
        );
        let mut state = Self::try_new(policy, identity, provider)?;
        state.tenant_hmac_key = tenant_hmac_key;
        Ok(Some(Arc::new(state)))
    }

    pub fn policy(&self) -> &ConfidentialPolicy {
        &self.policy
    }

    pub fn identity(&self) -> &EnclaveIdentity {
        &self.identity
    }

    pub fn provider(&self) -> &Arc<dyn AttestationProvider> {
        &self.provider
    }

    /// The per-replica HPKE replay cache.
    pub fn replay_guard(&self) -> &ReplayGuard {
        &self.replay_guard
    }

    /// The loopback guardrail sidecar client, when guardrails are enabled.
    pub fn guardrail(&self) -> Option<&GuardrailClient> {
        self.guardrail.as_ref()
    }

    /// The process-wide budget for output held back for guardrail evaluation.
    pub fn buffer_budget(&self) -> &Arc<BufferBudget> {
        &self.buffer_budget
    }

    #[cfg(test)]
    pub(crate) fn set_buffer_budget(&mut self, budget: Arc<BufferBudget>) {
        self.buffer_budget = budget;
    }

    /// Permits for concurrent evidence collection ([`MAX_CONCURRENT_ATTESTATIONS`]).
    pub(crate) fn attestation_permits(&self) -> Arc<Semaphore> {
        self.attestation_permits.clone()
    }

    /// The in-memory certificate resolver for the frontend TLS listener.
    pub fn cert_resolver(&self) -> Arc<dyn ResolvesServerCert> {
        self.identity.cert_resolver()
    }

    /// Replace any client-chosen cache salt with the server-derived salt for
    /// the authenticated tenant in `headers`. An unsigned, badly signed, or
    /// unverifiable tenant header is ignored and the request gets a fresh random salt.
    pub fn enforce_cache_salt(
        &self,
        nvext: Option<NvExt>,
        headers: &HeaderMap,
    ) -> anyhow::Result<NvExt> {
        enforce_confidential_cache_salt(
            nvext,
            authenticated_tenant_id(headers, self.tenant_hmac_key.as_ref()),
            self.identity.cache_salt_hmac_key(),
        )
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    pub(crate) const MANIFEST: [u8; 32] = [0x11; 32];
    pub(crate) const IMAGE: [u8; 32] = [0x22; 32];

    pub(crate) fn mock_policy() -> ConfidentialPolicy {
        ConfidentialPolicy {
            fips_mode: false,
            hardware_mode: HardwareMode::Mock,
            model_manifest_sha256: MANIFEST,
            image_digest: IMAGE,
            kv_offload_mode: KvOffloadMode::Disabled,
            disaggregation_mode: DisaggregationMode::Aggregated,
            lora_manifest_digests: Vec::new(),
            features: ConfidentialFeatures::default(),
        }
    }

    pub(crate) fn mock_state() -> Arc<ConfidentialState> {
        let identity = EnclaveIdentity::generate(&MANIFEST, &IMAGE).unwrap();
        Arc::new(ConfidentialState::new(
            mock_policy(),
            identity,
            Arc::new(MockAttestationProvider),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn hex_roundtrip() {
        let bytes: Vec<u8> = (0u8..32).collect();
        let hex = hex_lower(&bytes);
        assert_eq!(&hex[..8], "00010203");
        assert_eq!(decode_lower_hex_32(&hex).unwrap().to_vec(), bytes);
    }

    #[test]
    fn decode_rejects_non_canonical_hex() {
        assert!(decode_lower_hex_32(&"A".repeat(64)).is_none());
        assert!(decode_lower_hex_32(&"a".repeat(63)).is_none());
        assert!(decode_lower_hex_32(&"a".repeat(65)).is_none());
        assert!(decode_lower_hex_32(&"g".repeat(64)).is_none());
        assert!(decode_lower_hex_32(&"0".repeat(64)).is_some());
    }

    #[test]
    fn tenant_header_requires_exactly_one_value() {
        let mut headers = HeaderMap::new();
        assert_eq!(tenant_id_from_headers(&headers), None);
        headers.insert(TENANT_ID_HEADER, HeaderValue::from_static("  org_a  "));
        assert_eq!(tenant_id_from_headers(&headers), Some("org_a"));
        headers.append(TENANT_ID_HEADER, HeaderValue::from_static("org_b"));
        assert_eq!(tenant_id_from_headers(&headers), None);
        let mut blank = HeaderMap::new();
        blank.insert(TENANT_ID_HEADER, HeaderValue::from_static("   "));
        assert_eq!(tenant_id_from_headers(&blank), None);
    }

    #[test]
    fn state_activates_content_log_redaction() {
        let _state = test_support::mock_state();
        assert!(content_logging_redacted());
    }

    const TENANT_KEY_HEX: &str = "0707070707070707070707070707070707070707070707070707070707070707";

    fn tenant_key() -> aws_lc_rs::hmac::Key {
        parse_tenant_hmac_key(TENANT_KEY_HEX).unwrap()
    }

    fn sign(tenant: &str) -> String {
        hex_lower(aws_lc_rs::hmac::sign(&tenant_key(), tenant.as_bytes()).as_ref())
    }

    fn signed_headers(tenant: &'static str, signature: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(TENANT_ID_HEADER, HeaderValue::from_static(tenant));
        headers.insert(
            TENANT_SIGNATURE_HEADER,
            HeaderValue::from_str(signature).unwrap(),
        );
        headers
    }

    fn signed_state() -> ConfidentialState {
        let identity =
            EnclaveIdentity::generate(&test_support::MANIFEST, &test_support::IMAGE).unwrap();
        ConfidentialState::new(
            test_support::mock_policy(),
            identity,
            Arc::new(MockAttestationProvider),
        )
        .with_tenant_hmac_key(tenant_key())
    }

    fn salt(state: &ConfidentialState, headers: &HeaderMap) -> String {
        state
            .enforce_cache_salt(None, headers)
            .unwrap()
            .cache_salt
            .unwrap()
    }

    /// Golden vector computed independently with Python `hmac` + `hashlib`:
    /// key = 0x07 * 32, message = b"org_golden".
    #[test]
    fn tenant_signature_matches_hmac_golden_vector() {
        assert_eq!(
            sign("org_golden"),
            "346ddc494e69a376c4218b0bee076b09aec78ac4cc0c9c47e64f790f4539e3c1"
        );
        let headers = signed_headers(
            "org_golden",
            "346ddc494e69a376c4218b0bee076b09aec78ac4cc0c9c47e64f790f4539e3c1",
        );
        assert_eq!(
            authenticated_tenant_id(&headers, Some(&tenant_key())),
            Some("org_golden")
        );
    }

    #[test]
    fn tenant_hmac_key_must_be_64_hex_characters() {
        assert!(parse_tenant_hmac_key(TENANT_KEY_HEX).is_ok());
        assert!(parse_tenant_hmac_key(&TENANT_KEY_HEX.to_ascii_uppercase()).is_ok());
        for bad in ["", "07", &"0".repeat(63), &"g".repeat(64), &"0".repeat(65)] {
            let error = parse_tenant_hmac_key(bad).unwrap_err().to_string();
            assert!(
                error.contains("DYN_CONFIDENTIAL_TENANT_HMAC_KEY"),
                "{error}"
            );
        }
    }

    #[test]
    fn authenticated_tenant_requires_key_and_valid_signature() {
        let key = tenant_key();
        let good = signed_headers("org_a", &sign("org_a"));
        assert_eq!(authenticated_tenant_id(&good, Some(&key)), Some("org_a"));
        // No key configured: the header is never trusted.
        assert_eq!(authenticated_tenant_id(&good, None), None);

        let mut unsigned = HeaderMap::new();
        unsigned.insert(TENANT_ID_HEADER, HeaderValue::from_static("org_a"));
        let other_tenant = sign("org_b");
        let uppercase = sign("org_a").to_ascii_uppercase();
        let mut flipped = sign("org_a").into_bytes();
        flipped[0] = if flipped[0] == b'0' { b'1' } else { b'0' };
        let flipped = String::from_utf8(flipped).unwrap();
        for headers in [
            unsigned,
            signed_headers("org_a", &other_tenant),
            signed_headers("org_a", &uppercase),
            signed_headers("org_a", &flipped),
            signed_headers("org_a", "abc"),
        ] {
            assert_eq!(authenticated_tenant_id(&headers, Some(&key)), None);
        }

        let mut repeated = signed_headers("org_a", &sign("org_a"));
        repeated.append(
            TENANT_SIGNATURE_HEADER,
            HeaderValue::from_str(&sign("org_a")).unwrap(),
        );
        assert_eq!(authenticated_tenant_id(&repeated, Some(&key)), None);
    }

    #[test]
    fn signed_tenant_gets_a_stable_salt_and_spoofs_get_random_salts() {
        let state = signed_state();
        let a = signed_headers("org_a", &sign("org_a"));
        let b = signed_headers("org_b", &sign("org_b"));
        assert_eq!(salt(&state, &a), salt(&state, &a));
        assert_ne!(salt(&state, &a), salt(&state, &b));

        // A direct client that names org_a without its signature cannot match org_a's salt,
        // and two such requests do not match each other.
        let mut spoof = HeaderMap::new();
        spoof.insert(TENANT_ID_HEADER, HeaderValue::from_static("org_a"));
        let forged = signed_headers("org_a", &sign("org_b"));
        for headers in [&spoof, &forged] {
            let first = salt(&state, headers);
            assert_eq!(first.len(), 64);
            assert_ne!(first, salt(&state, &a));
            assert_ne!(first, salt(&state, headers));
        }
    }

    #[test]
    fn state_without_tenant_key_ignores_the_tenant_header() {
        let state = test_support::mock_state();
        let headers = signed_headers("org_a", &sign("org_a"));
        assert_ne!(salt(&state, &headers), salt(&state, &headers));
    }

    #[test]
    fn state_debug_does_not_print_the_tenant_key() {
        let debug = format!("{:?}", signed_state());
        assert!(
            debug.contains("tenant_hmac_key_configured: true"),
            "{debug}"
        );
        assert!(!debug.contains(TENANT_KEY_HEX));
    }

    #[test]
    fn state_overrides_client_cache_salt_per_tenant() {
        let state = signed_state();
        let forged = NvExt {
            cache_salt: Some("victim-salt".to_string()),
            ..Default::default()
        };
        let a = signed_headers("org_a", &sign("org_a"));
        let b = signed_headers("org_b", &sign("org_b"));

        let salt_a = state
            .enforce_cache_salt(Some(forged.clone()), &a)
            .unwrap()
            .cache_salt
            .unwrap();
        let salt_a_again = state.enforce_cache_salt(None, &a).unwrap().cache_salt;
        let salt_b = state
            .enforce_cache_salt(Some(forged), &b)
            .unwrap()
            .cache_salt
            .unwrap();
        assert_ne!(salt_a, "victim-salt");
        assert_eq!(Some(salt_a.clone()), salt_a_again);
        assert_ne!(salt_a, salt_b);
    }
}
