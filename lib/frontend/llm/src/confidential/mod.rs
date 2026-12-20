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
pub mod peer_admission;
pub mod peer_attestation;
pub mod peer_tls;
pub mod peer_transport;
pub mod receipts;
pub mod replay_nats;
#[cfg(feature = "silex-confidential")]
pub(crate) mod silex_ffi;
#[cfg(test)]
mod test_vectors;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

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
pub use peer_admission::{
    PEER_ADMIT_PATH, PEER_CHALLENGE_PATH, PEER_REVOKE_PATH, peer_admission_route_set,
};
pub use peer_attestation::{
    FailClosedPeerEvidenceVerifier, PeerAttestationRegistry, PeerEnclavePolicy, PeerEnclaveRecord,
    PeerEvidenceVerifier, PeerReject, PeerRole, SignedHardwareQuoteVerifier, VerifiedPeerEvidence,
};
pub use peer_tls::{
    PeerSpkiClientCertVerifier, PeerSpkiServerCertVerifier, peer_client_tls_config,
    peer_server_tls_config,
};
pub use peer_transport::{
    AttestedPeerStream, DEFAULT_MAX_CONCURRENT_PEER_HANDSHAKES, DEFAULT_PEER_HANDSHAKE_TIMEOUT,
    MAX_PEER_CONNECTION_LIFETIME_SECS, MAX_PEER_HANDSHAKE_TIMEOUT, MAX_PEER_ID_LEN,
    MIN_PEER_HANDSHAKE_TIMEOUT, PeerTcpDialer, PeerTcpListener, PeerTlsAcceptor, PeerTlsConnector,
    PeerTransportConfig,
};
pub use replay_nats::{NatsKvReplayStore, ensure_replay_bucket};

fn optional_env(name: &str) -> anyhow::Result<Option<String>> {
    std::env::var_os(name)
        .map(|value| {
            value
                .into_string()
                .map_err(|_| anyhow::anyhow!("{name} must be valid UTF-8"))
        })
        .transpose()
}

fn reject_disabled_peer_settings() -> anyhow::Result<()> {
    for name in [
        env::DYN_CONFIDENTIAL_PEER_ADMISSION_HMAC_KEY,
        env::DYN_CONFIDENTIAL_PEER_SNP_VCEK_PUBKEY_HEX,
        env::DYN_CONFIDENTIAL_PEER_NRAS_PUBKEY_HEX,
        env::DYN_CONFIDENTIAL_PEER_ALLOWED_SNP_MEASUREMENTS,
    ] {
        anyhow::ensure!(
            std::env::var_os(name).is_none(),
            "peer settings require peer attestation ({name})"
        );
    }
    Ok(())
}

use dynamo_frontend_protocols::nvext::{NvExt, enforce_confidential_cache_salt};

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
fn parse_tenant_key_bytes(value: &str) -> anyhow::Result<Zeroizing<[u8; 32]>> {
    let lower = Zeroizing::new(value.trim().to_ascii_lowercase());
    let bytes = Zeroizing::new(decode_lower_hex_32(&lower).ok_or_else(|| {
        anyhow::anyhow!(
            "{} must be 64 hex characters",
            env::DYN_CONFIDENTIAL_TENANT_HMAC_KEY
        )
    })?);
    Ok(bytes)
}

fn tenant_key_from_bytes(bytes: &[u8; 32]) -> aws_lc_rs::hmac::Key {
    aws_lc_rs::hmac::Key::new(aws_lc_rs::hmac::HMAC_SHA256, bytes)
}

struct PreviousEpoch {
    identity: Arc<EnclaveIdentity>,
    expires_at_ms: i64,
    deadline: tokio::time::Instant,
}

impl PreviousEpoch {
    // A wall clock rollback must never extend the acceptance window.
    fn expired(&self, now_ms: i64) -> bool {
        now_ms >= self.expires_at_ms || tokio::time::Instant::now() >= self.deadline
    }
}

struct EnclaveKeyRing {
    current: Arc<EnclaveIdentity>,
    previous: Option<PreviousEpoch>,
}

#[derive(Clone)]
struct RotatingCertResolver(Arc<RwLock<EnclaveKeyRing>>);

impl std::fmt::Debug for RotatingCertResolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RotatingCertResolver")
    }
}

impl rustls::client::ResolvesClientCert for RotatingCertResolver {
    fn resolve(
        &self,
        _: &[&[u8]],
        schemes: &[rustls::SignatureScheme],
    ) -> Option<Arc<rustls::sign::CertifiedKey>> {
        let key = self.0.read().ok()?.current.certified_key();
        key.key.choose_scheme(schemes)?;
        Some(key)
    }

    fn has_certs(&self) -> bool {
        true
    }
}

impl ResolvesServerCert for RotatingCertResolver {
    fn resolve(
        &self,
        _: rustls::server::ClientHello<'_>,
    ) -> Option<Arc<rustls::sign::CertifiedKey>> {
        let current = self.0.read().ok()?.current.clone();
        Some(current.certified_key())
    }
}

/// Live confidential-mode state: the validated policy, the ephemeral identity,
/// and the hardware evidence source.
pub struct ConfidentialState {
    policy: ConfidentialPolicy,
    peer_admission_hmac_key: Option<Zeroizing<[u8; 32]>>,
    admission_limits: peer_admission::AdmissionLimits,
    peer_registry: Option<Arc<PeerAttestationRegistry>>,
    ring: Arc<RwLock<EnclaveKeyRing>>,
    // Only rotators contend here. Readers never wait for key generation.
    rotation: Mutex<()>,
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
            .field("identity", &self.identity())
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
    pub fn peer_admission_hmac_key(&self) -> Option<&[u8; 32]> {
        self.peer_admission_hmac_key.as_deref()
    }

    pub fn peer_registry(&self) -> Option<&Arc<PeerAttestationRegistry>> {
        self.peer_registry.as_ref()
    }

    /// Build the state. Panics if the guardrail client or peer registry
    /// cannot be built; [`Self::try_new`] returns that error instead.
    pub fn new(
        policy: ConfidentialPolicy,
        identity: EnclaveIdentity,
        provider: Arc<dyn AttestationProvider>,
    ) -> Self {
        Self::try_new(policy, identity, provider).expect("building confidential state")
    }

    pub fn try_new(
        policy: ConfidentialPolicy,
        identity: EnclaveIdentity,
        provider: Arc<dyn AttestationProvider>,
    ) -> anyhow::Result<Self> {
        Self::build(
            policy,
            identity,
            provider,
            Arc::new(FailClosedPeerEvidenceVerifier),
        )
    }

    /// Use an explicitly provisioned verifier for peer admission.
    pub fn try_new_with_peer_verifier(
        policy: ConfidentialPolicy,
        identity: EnclaveIdentity,
        provider: Arc<dyn AttestationProvider>,
        peer_verifier: Arc<dyn PeerEvidenceVerifier>,
    ) -> anyhow::Result<Arc<Self>> {
        Self::build(policy, identity, provider, peer_verifier).map(Arc::new)
    }

    fn build(
        policy: ConfidentialPolicy,
        identity: EnclaveIdentity,
        provider: Arc<dyn AttestationProvider>,
        peer_verifier: Arc<dyn PeerEvidenceVerifier>,
    ) -> anyhow::Result<Self> {
        enable_content_log_redaction();
        let guardrail = policy
            .features
            .guardrail
            .as_ref()
            .map(GuardrailClient::new)
            .transpose()?;
        let peer_registry = policy
            .require_peer_attestation
            .then(|| {
                PeerAttestationRegistry::new(PeerEnclavePolicy::from(&policy), peer_verifier)
                    .map(Arc::new)
            })
            .transpose()?;
        Ok(Self {
            peer_registry,
            peer_admission_hmac_key: None,
            admission_limits: Default::default(),
            policy,
            ring: Arc::new(RwLock::new(EnclaveKeyRing {
                current: Arc::new(identity),
                previous: None,
            })),
            rotation: Mutex::new(()),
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
    /// Shared replay requires [`Self::from_env_async`].
    pub fn from_env(external_tls_enabled: bool) -> anyhow::Result<Option<Arc<Self>>> {
        anyhow::ensure!(
            std::env::var_os(env::DYN_CONFIDENTIAL_REPLAY_NATS_BUCKET).is_none(),
            "DYN_CONFIDENTIAL_REPLAY_NATS_BUCKET requires from_env_async"
        );
        Self::build_from_env(external_tls_enabled)?
            .map(Self::start)
            .transpose()
    }

    /// Attach shared replay protection before starting rotation or serving requests.
    pub async fn from_env_async(external_tls_enabled: bool) -> anyhow::Result<Option<Arc<Self>>> {
        let bucket = optional_env(env::DYN_CONFIDENTIAL_REPLAY_NATS_BUCKET)?;
        let Some(mut state) = Self::build_from_env(external_tls_enabled)? else {
            anyhow::ensure!(bucket.is_none(), "NATS replay requires confidential mode");
            return Ok(None);
        };
        if let Some(bucket) = bucket {
            state = state.with_replay_store(Arc::new(replay_nats::connect(&bucket).await?));
        }
        Ok(Some(state.start()?))
    }

    fn build_from_env(external_tls_enabled: bool) -> anyhow::Result<Option<Self>> {
        anyhow::ensure!(
            std::env::var_os(env::DYN_CONFIDENTIAL_REPLAY_NATS_URL).is_none()
                || std::env::var_os(env::DYN_CONFIDENTIAL_REPLAY_NATS_BUCKET).is_some(),
            "DYN_CONFIDENTIAL_REPLAY_NATS_URL requires DYN_CONFIDENTIAL_REPLAY_NATS_BUCKET"
        );
        let config = ConfidentialConfig::from_env();
        if !config.enabled {
            reject_disabled_peer_settings()?;
            return Ok(None);
        }
        let flags = ConfidentialRuntimeFlags::from_env(external_tls_enabled);
        let features = ConfidentialFeatureConfig::from_env()?;
        let Some(policy) = validate_confidential_startup_with_features(&config, &features, &flags)?
        else {
            return Ok(None);
        };
        let mut verifier: Arc<dyn PeerEvidenceVerifier> = Arc::new(FailClosedPeerEvidenceVerifier);
        if policy.require_peer_attestation {
            if let Some(pins) = SignedHardwareQuoteVerifier::from_env(policy.hardware_mode)? {
                pins.check_policy(&PeerEnclavePolicy::from(&policy))?;
                verifier = Arc::new(pins);
            } else {
                tracing::warn!(
                    "Peer attestation is active in fail-closed deny-all mode until hardware pins are configured"
                );
            }
        } else {
            reject_disabled_peer_settings()?;
        }
        let provider = attestation::provider_for(&policy, &flags)?;
        let tenant_hmac_key = match std::env::var(env::DYN_CONFIDENTIAL_TENANT_HMAC_KEY) {
            Ok(value) => {
                let value = Zeroizing::new(value);
                if value.trim().is_empty() {
                    None
                } else {
                    Some(parse_tenant_key_bytes(&value)?)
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
            key_rotation_interval_secs = features.key_rotation_interval_secs,
            key_overlap_secs = features.key_overlap_secs,
            "confidential mode active"
        );
        let mut state = Self::build(policy, identity, provider, verifier)?;
        state.tenant_hmac_key = tenant_hmac_key.as_deref().map(tenant_key_from_bytes);
        let name = env::DYN_CONFIDENTIAL_PEER_ADMISSION_HMAC_KEY;
        state.peer_admission_hmac_key = match std::env::var(name) {
            Ok(value) => {
                let mut value = Zeroizing::new(value);
                value.make_ascii_lowercase();
                Some(Zeroizing::new(decode_lower_hex_32(&value).ok_or_else(
                    || anyhow::anyhow!("{name} must be 64 hex characters"),
                )?))
            }
            Err(std::env::VarError::NotPresent) => None,
            Err(_) => anyhow::bail!("{name} must be 64 hex characters"),
        };
        if let Some(peer) = state.peer_admission_hmac_key() {
            if let Some(tenant) = tenant_hmac_key.as_deref() {
                anyhow::ensure!(
                    aws_lc_rs::constant_time::verify_slices_are_equal(peer, tenant).is_err(),
                    "peer and tenant HMAC keys must be distinct"
                );
            }
            anyhow::ensure!(
                state.policy.features.deployment_id.is_some()
                    && state.policy.features.cluster_id.is_some(),
                "peer admission requires deployment and cluster IDs"
            );
        }
        Ok(Some(state))
    }

    fn start(self) -> anyhow::Result<Arc<Self>> {
        let state = Arc::new(self);
        if state.policy.features.key_rotation_interval_secs.is_some() {
            tokio::runtime::Handle::try_current()?;
            state.spawn_key_rotation_task();
        }
        Ok(state)
    }

    pub fn policy(&self) -> &ConfidentialPolicy {
        &self.policy
    }

    pub fn identity(&self) -> Arc<EnclaveIdentity> {
        self.ring.read().unwrap().current.clone()
    }

    /// Snapshot under one guard. Release any evicted private keys outside the lock.
    fn snapshot(&self, now_ms: i64) -> (Arc<EnclaveIdentity>, Option<Arc<EnclaveIdentity>>) {
        loop {
            let ring = self.ring.read().unwrap();
            let now = now_ms.max(middleware::now_ms());
            match ring.previous.as_ref() {
                Some(prev) if prev.expired(now) => {
                    drop(ring);
                    Self::purge_at(&self.ring, now);
                }
                previous => return (ring.current.clone(), previous.map(|p| p.identity.clone())),
            }
        }
    }

    fn attestation_snapshot(&self) -> (Arc<EnclaveIdentity>, Option<String>) {
        let (current, previous) = self.snapshot(middleware::now_ms());
        (current, previous.map(|id| id.binding_hex().to_owned()))
    }

    pub fn resolve_identity_for_binding(
        &self,
        binding_hex: &str,
        now_ms: i64,
    ) -> Option<Arc<EnclaveIdentity>> {
        let (current, previous) = self.snapshot(now_ms);
        std::iter::once(current)
            .chain(previous)
            .find(|id| id.binding_hex().eq_ignore_ascii_case(binding_hex))
    }

    fn purge_at(ring: &RwLock<EnclaveKeyRing>, now: i64) -> bool {
        let mut ring = ring.write().unwrap();
        if ring.previous.as_ref().is_some_and(|p| p.expired(now)) {
            let expired = ring.previous.take();
            drop(ring);
            drop(expired);
            true
        } else {
            false
        }
    }

    pub fn purge_expired_previous(&self) -> bool {
        Self::purge_at(&self.ring, middleware::now_ms())
    }

    pub fn rotate_identity(&self) -> anyhow::Result<u64> {
        let _rotation = self
            .rotation
            .lock()
            .map_err(|_| anyhow::anyhow!("rotation lock poisoned"))?;
        let new_epoch = self
            .identity()
            .key_epoch()
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("epoch exhausted"))?;
        let mut next = EnclaveIdentity::generate_for_policy(&self.policy)?;
        let now = middleware::now_ms();
        next.set_epoch(new_epoch, now);
        let next = Arc::new(next);
        let overlap = Duration::from_secs(self.policy.features.key_overlap_secs);
        let deadline = tokio::time::Instant::now()
            .checked_add(overlap)
            .ok_or_else(|| anyhow::anyhow!("overlap deadline overflow"))?;
        let previous_expires_at_ms = now
            .checked_add(i64::try_from(overlap.as_millis())?)
            .ok_or_else(|| anyhow::anyhow!("overlap deadline overflow"))?;
        let evicted = {
            let mut ring = self.ring.write().unwrap();
            let identity = std::mem::replace(&mut ring.current, next.clone());
            ring.previous.replace(PreviousEpoch {
                identity,
                expires_at_ms: previous_expires_at_ms,
                deadline,
            })
        };
        drop(evicted);
        // Manual rotations in a runtime also get a purge timer. An older
        // timer must recheck the currently installed slot before eviction.
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            let ring = Arc::downgrade(&self.ring);
            runtime.spawn(async move {
                tokio::time::sleep_until(deadline).await;
                if let Some(ring) = ring.upgrade() {
                    Self::purge_at(&ring, middleware::now_ms());
                }
            });
        }
        tracing::info!(
            new_epoch,
            enclave_binding = next.binding_hex(),
            previous_expires_at_ms,
            "rotated enclave identity"
        );
        Ok(new_epoch)
    }

    pub fn spawn_key_rotation_task(self: &Arc<Self>) -> Option<tokio::task::JoinHandle<()>> {
        let interval = Duration::from_secs(self.policy.features.key_rotation_interval_secs?);
        let weak = Arc::downgrade(self);
        Some(tokio::spawn(async move {
            let mut ticks =
                tokio::time::interval_at(tokio::time::Instant::now() + interval, interval);
            ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                ticks.tick().await;
                let Some(state) = weak.upgrade() else { break };
                if !matches!(
                    tokio::task::spawn_blocking(move || state.rotate_identity()).await,
                    Ok(Ok(_))
                ) {
                    tracing::error!("enclave key rotation failed");
                }
            }
        }))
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

    fn tls_registry(&self, peer_id: &str) -> anyhow::Result<Arc<PeerAttestationRegistry>> {
        peer_attestation::validate_id(peer_id)?;
        self.peer_registry
            .clone()
            .ok_or_else(|| anyhow::anyhow!("peer TLS requires peer attestation"))
    }

    fn peer_tls_provider(&self) -> anyhow::Result<Arc<rustls::crypto::CryptoProvider>> {
        let provider = dynamo_runtime::tls_utils::crypto_provider();
        dynamo_runtime::tls_utils::TlsPolicy {
            confidential_mode: true,
            fips_mode: self.policy.fips_mode,
            allow_unvalidated_dev: false,
        }
        .check_provider(&provider)?;
        Ok(provider)
    }

    fn check_peer_tls_fips(&self, is_fips: bool) -> anyhow::Result<()> {
        anyhow::ensure!(
            !(cfg!(feature = "fips") || self.policy.fips_mode) || is_fips,
            "peer TLS config does not report FIPS mode"
        );
        Ok(())
    }

    pub fn peer_client_tls_config(
        &self,
        peer_id: String,
        expected_role: PeerRole,
    ) -> anyhow::Result<rustls::ClientConfig> {
        let config = peer_tls::peer_client_tls_config(
            self.tls_registry(&peer_id)?,
            peer_id,
            expected_role,
            Arc::new(RotatingCertResolver(self.ring.clone())),
            self.peer_tls_provider()?,
        )?;
        self.check_peer_tls_fips(config.fips())?;
        Ok(config)
    }

    pub fn peer_server_tls_config(
        &self,
        peer_id: String,
        expected_role: PeerRole,
    ) -> anyhow::Result<rustls::ServerConfig> {
        let config = peer_tls::peer_server_tls_config(
            self.tls_registry(&peer_id)?,
            peer_id,
            expected_role,
            self.cert_resolver(),
            self.peer_tls_provider()?,
        )?;
        self.check_peer_tls_fips(config.fips())?;
        Ok(config)
    }

    /// The in-memory certificate resolver for the frontend TLS listener.
    pub fn cert_resolver(&self) -> Arc<dyn ResolvesServerCert> {
        Arc::new(RotatingCertResolver(self.ring.clone()))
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
            self.identity().cache_salt_hmac_key(),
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
            require_peer_attestation: false,
            peer_attestation_ttl_secs: peer_attestation::DEFAULT_PEER_ATTESTATION_TTL_SECS,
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

    #[tokio::test(start_paused = true)]
    async fn automatic_rotation_waits_one_full_interval() {
        let mut state = test_support::mock_state();
        let features = &mut Arc::get_mut(&mut state).unwrap().policy.features;
        features.key_rotation_interval_secs = Some(60);
        features.key_overlap_secs = 30;
        let task = state.spawn_key_rotation_task().unwrap();
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_secs(59)).await;
        tokio::task::yield_now().await;
        assert_eq!(state.identity().key_epoch(), 1);
        tokio::time::advance(Duration::from_secs(1)).await;
        tokio::time::resume();
        tokio::time::timeout(Duration::from_secs(5), async {
            while state.identity().key_epoch() == 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(state.identity().key_epoch(), 2);
        task.abort();
    }

    #[tokio::test(start_paused = true)]
    async fn timer_purges_even_when_wall_clock_lags() {
        let state = test_support::mock_state();
        state.rotate_identity().unwrap();
        tokio::time::advance(Duration::from_secs(299)).await;
        assert!(state.ring.read().unwrap().previous.is_some());
        tokio::time::advance(Duration::from_secs(1)).await;
        tokio::task::yield_now().await;
        assert!(state.ring.read().unwrap().previous.is_none());
    }

    #[test]
    fn concurrent_rotations_are_serialized() {
        let state = test_support::mock_state();
        assert!(state.spawn_key_rotation_task().is_none());
        let old = state.identity();
        let other = state.clone();
        let worker = std::thread::spawn(move || other.rotate_identity().unwrap());
        let mut epochs = [state.rotate_identity().unwrap(), worker.join().unwrap()];
        epochs.sort();
        assert_eq!(epochs, [2, 3]);
        assert_eq!(state.identity().key_epoch(), 3);
        assert!(
            state
                .resolve_identity_for_binding(old.binding_hex(), middleware::now_ms())
                .is_none()
        );
        let (prev, deadline) = {
            let ring = state.ring.read().unwrap();
            let p = ring.previous.as_ref().unwrap();
            (Arc::downgrade(&p.identity), p.expires_at_ms)
        };
        let binding = prev.upgrade().unwrap().binding_hex().to_owned();
        assert!(
            state
                .resolve_identity_for_binding(&binding, deadline - 1)
                .is_some()
        );
        assert!(
            state
                .resolve_identity_for_binding(&binding, deadline)
                .is_none()
        );
        assert!(prev.upgrade().is_none());
    }

    #[test]
    fn peer_tls_requires_registry_and_peer_id() {
        let check = |state: &ConfidentialState, id: &str, valid: bool| {
            assert_eq!(
                state
                    .peer_client_tls_config(id.into(), PeerRole::Decode)
                    .is_ok(),
                valid
            );
            let server = state.peer_server_tls_config(id.into(), PeerRole::Prefill);
            assert_eq!(server.is_ok(), valid);
            if let Ok(config) = server {
                assert_eq!(config.send_tls13_tickets, 0);
                assert!(!config.session_storage.can_cache());
            }
        };
        check(&test_support::mock_state(), "worker", false);
        let mut policy = test_support::mock_policy();
        policy.require_peer_attestation = true;
        let identity = EnclaveIdentity::generate_for_policy(&policy).unwrap();
        let state = ConfidentialState::try_new(policy, identity, Arc::new(MockAttestationProvider))
            .unwrap();
        check(&state, "", false);
        check(&state, "   ", false);
        check(&state, "worker", true);
        for id in [" worker", "worker ", "bad\nid", &"x".repeat(129)] {
            check(&state, id, false);
        }
    }

    #[test]
    fn peer_tls_requires_fips_provider_and_configs() {
        let mut policy = test_support::mock_policy();
        policy.require_peer_attestation = true;
        let identity = EnclaveIdentity::generate_for_policy(&policy).unwrap();
        policy.fips_mode = true;
        let state = ConfidentialState::try_new(policy, identity, Arc::new(MockAttestationProvider))
            .unwrap();
        let client = state.peer_client_tls_config("worker".into(), PeerRole::Decode);
        let server = state.peer_server_tls_config("worker".into(), PeerRole::Prefill);
        if dynamo_runtime::tls_utils::crypto_provider().fips() {
            assert!(client.unwrap().fips());
            assert!(server.unwrap().fips());
        } else {
            assert!(client.unwrap_err().to_string().contains("FIPS"));
            assert!(server.unwrap_err().to_string().contains("FIPS"));
        }
    }

    #[tokio::test]
    async fn startup_rejects_disabled_peer_settings_and_replay_downgrades() {
        // Isolate the process environment from parallel tests.
        use dynamo_runtime::config::environment_names::tcp_response_stream::tls as tcp_tls;
        const CHILD: &str = "TEST_CONFIDENTIAL_STARTUP_CASE";
        if let Ok(case) = std::env::var(CHILD) {
            if case == "valid_key" {
                let state = ConfidentialState::from_env(true).unwrap().unwrap();
                assert_eq!(state.peer_admission_hmac_key(), Some(&[0xab; 32]));
                assert!(!format!("{state:?}").contains(&"AB".repeat(32)));
                return;
            }
            if case == "ttl" {
                assert!(ConfidentialState::from_env(true).unwrap().is_some());
                return;
            }
            let expected = match case.as_str() {
                "peer" | "disabled" | "no_peer" => "require peer attestation",
                "same_key" => "must be distinct",
                "missing_cluster" => "deployment and cluster IDs",
                "bad_key" => "64 hex characters",
                "pins" => "peer_hardware_denied",
                "url" => "DYN_CONFIDENTIAL_REPLAY_NATS_BUCKET",
                "plaintext" => "tls://",
                "ca" => "NATS_TLS_CA_CERT_PATH",
                _ => unreachable!(),
            };
            let err = ConfidentialState::from_env(true).unwrap_err();
            let sync_expected = if matches!(case.as_str(), "plaintext" | "ca") {
                "from_env_async"
            } else {
                expected
            };
            assert!(err.to_string().contains(sync_expected), "{err}");
            let err = ConfidentialState::from_env_async(true).await.unwrap_err();
            assert!(err.to_string().contains(expected), "{err}");
            assert!(!format!("{err:#}").contains("secret"));
            return;
        }
        for case in [
            "disabled",
            "no_peer",
            "bad_key",
            "valid_key",
            "same_key",
            "missing_cluster",
            "peer",
            "plaintext",
            "ca",
            "url",
            "ttl",
            "pins",
        ] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact","confidential::tests::startup_rejects_disabled_peer_settings_and_replay_downgrades"])
                .env_clear()
                .env(CHILD,case)
                .env(env::DYN_CONFIDENTIAL_MODE,"true")
                .env(env::DYN_CONFIDENTIAL_ATTESTATION_MODE,"mock")
                .env(env::DYN_CONFIDENTIAL_MODEL_MANIFEST_SHA256,"ab".repeat(32))
                .env(env::DYN_CONFIDENTIAL_IMAGE_DIGEST,format!("sha256:{}","cd".repeat(32)))
                .env(env::DYN_CONFIDENTIAL_DEPLOYMENT_ID,"test")
                .env(tcp_tls::DYN_TCP_TLS_CERT_PATH,"mock")
                .env(tcp_tls::DYN_TCP_TLS_KEY_PATH,"mock")
                .env(tcp_tls::DYN_TCP_TLS_CA_CERT_PATH,"mock");
            match case {
                "disabled" | "no_peer" | "bad_key" | "valid_key" | "same_key"
                | "missing_cluster" => {
                    child.env(
                        env::DYN_CONFIDENTIAL_PEER_ADMISSION_HMAC_KEY,
                        if case == "bad_key" {
                            "ZZ".repeat(32)
                        } else {
                            "AB".repeat(32)
                        },
                    );
                    if case == "disabled" {
                        child.env(env::DYN_CONFIDENTIAL_MODE, "false");
                    }
                    if case == "same_key" {
                        child.env(env::DYN_CONFIDENTIAL_TENANT_HMAC_KEY, "ab".repeat(32));
                    }
                    if case != "missing_cluster" {
                        child.env(env::DYN_CONFIDENTIAL_CLUSTER_ID, "cls_1");
                    }
                    if matches!(
                        case,
                        "valid_key" | "bad_key" | "same_key" | "missing_cluster"
                    ) {
                        child.env(env::DYN_CONFIDENTIAL_REQUIRE_PEER_ATTESTATION, "true");
                    }
                }
                "peer" => {
                    child.env(env::DYN_CONFIDENTIAL_PEER_NRAS_PUBKEY_HEX, "");
                }
                "ttl" => {
                    child.env(env::DYN_CONFIDENTIAL_PEER_ATTESTATION_TTL_SECS, "60");
                }
                "pins" => {
                    use aws_lc_rs::signature::{
                        ECDSA_P384_SHA384_FIXED_SIGNING, EcdsaKeyPair, KeyPair,
                    };
                    let key = EcdsaKeyPair::generate(&ECDSA_P384_SHA384_FIXED_SIGNING).unwrap();
                    let hex = hex_lower(key.public_key().as_ref());
                    child
                        .env(env::DYN_CONFIDENTIAL_REQUIRE_PEER_ATTESTATION, "true")
                        .env(env::DYN_CONFIDENTIAL_PEER_SNP_VCEK_PUBKEY_HEX, &hex)
                        .env(env::DYN_CONFIDENTIAL_PEER_NRAS_PUBKEY_HEX, &hex)
                        .env(
                            env::DYN_CONFIDENTIAL_PEER_ALLOWED_SNP_MEASUREMENTS,
                            "ab".repeat(48),
                        );
                }
                _ => {
                    if case != "url" {
                        child.env(env::DYN_CONFIDENTIAL_REPLAY_NATS_BUCKET, "dynamo_replay_v1");
                    }
                    let scheme = if case == "plaintext" { "nats" } else { "tls" };
                    child.env(
                        env::DYN_CONFIDENTIAL_REPLAY_NATS_URL,
                        format!("{scheme}://user:secret@localhost:4222"),
                    );
                }
            }
            let output = child.output().unwrap();
            assert!(output.status.success(), "{output:?}");
        }
    }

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
        tenant_key_from_bytes(&parse_tenant_key_bytes(TENANT_KEY_HEX).unwrap())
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
        assert!(parse_tenant_key_bytes(TENANT_KEY_HEX).is_ok());
        assert!(parse_tenant_key_bytes(&TENANT_KEY_HEX.to_ascii_uppercase()).is_ok());
        for bad in ["", "07", &"0".repeat(63), &"g".repeat(64), &"0".repeat(65)] {
            let error = parse_tenant_key_bytes(bad).unwrap_err().to_string();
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
