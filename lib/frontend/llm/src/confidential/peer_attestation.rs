// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Short-lived peer pins for confidential transports.
//! Callers must authenticate the peer ID and role before issuing challenges
//! or submitting evidence. Failed admissions revoke the named peer's pin.

use std::collections::HashMap;
use std::sync::{Arc, PoisonError, RwLock};
use std::time::{Duration, Instant};

use aws_lc_rs::constant_time::verify_slices_are_equal;
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use aws_lc_rs::signature::{ECDSA_P384_SHA384_FIXED, UnparsedPublicKey};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use rustls::{pki_types::CertificateDer, server::ParsedCertificate};

use super::hpke::decode_base64_strict;
use super::identity::{BindingInputs, GuardrailBinding, sha256};
use super::{
    AttestationBundle, ConfidentialPolicy, DisaggregationMode, HardwareMode,
    compute_enclave_binding_versioned, compute_report_data_hash, decode_lower_hex_32,
};

pub(super) const MAX_PENDING_NONCES: usize = 256;
pub(super) const NONCE_TTL: Duration = Duration::from_secs(60);
const MAX_TLS_CERT_PEM_BYTES: usize = 8 * 1024;
const MAX_EVIDENCE_BYTES: usize = MAX_EVIDENCE_BASE64_BYTES / 4 * 3;
const MAX_EVIDENCE_BASE64_BYTES: usize = 128 * 1024;
pub const MAX_ATTESTED_PEERS: usize = 256;
pub const DEFAULT_PEER_ATTESTATION_TTL_SECS: u64 = 300;
pub(super) const PEER_TTL_RANGE: std::ops::RangeInclusive<u64> = 30..=3600;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PeerRole {
    Prefill,
    Decode,
    Router,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PeerReject {
    #[error("peer_invalid_policy")]
    InvalidPolicy,
    #[error("peer_invalid_ttl")]
    InvalidTtl,
    #[error("peer_invalid_id")]
    InvalidId,
    #[error("peer_not_confidential")]
    NotConfidential,
    #[error("peer_fips_required")]
    FipsRequired,
    #[error("peer_hardware_denied")]
    HardwareDenied,
    #[error("peer_image_denied")]
    ImageDenied,
    #[error("peer_manifest_denied")]
    ManifestDenied,
    #[error("peer_invalid_nonce")]
    InvalidNonce,
    #[error("peer_nonce_mismatch")]
    NonceMismatch,
    #[error("peer_nonce_generation_failed")]
    NonceGenerationFailed,
    #[error("peer_spki_already_pinned")]
    SpkiAlreadyPinned,
    #[error("peer_evidence_verifier_unconfigured")]
    EvidenceVerifierUnconfigured,
    #[error("peer_invalid_evidence")]
    InvalidEvidence,
    #[error("peer_invalid_certificate")]
    InvalidCertificate,
    #[error("peer_role_mismatch")]
    RoleMismatch,
    #[error("peer_spki_mismatch")]
    SpkiMismatch,
    #[error("peer_invalid_binding")]
    InvalidBinding,
    #[error("peer_registry_full")]
    RegistryFull,
    #[error("peer_unknown")]
    UnknownPeer,
    #[error("peer_expired")]
    Expired,
}

#[derive(Clone, Debug)]
pub struct PeerEnclavePolicy {
    pub required_hardware_modes: Vec<HardwareMode>,
    pub require_blackwell_tee_io: bool,
    pub require_fips: bool,
    pub allowed_image_digests: Vec<[u8; 32]>,
    pub allowed_model_manifests: Vec<[u8; 32]>,
    pub ttl_secs: u64,
}

impl From<&ConfidentialPolicy> for PeerEnclavePolicy {
    fn from(policy: &ConfidentialPolicy) -> Self {
        Self {
            required_hardware_modes: vec![policy.hardware_mode],
            require_blackwell_tee_io: policy.disaggregation_mode
                == DisaggregationMode::BlackwellTeeIo,
            require_fips: policy.fips_mode,
            allowed_image_digests: vec![policy.image_digest],
            allowed_model_manifests: vec![policy.model_manifest_sha256],
            ttl_secs: policy.peer_attestation_ttl_secs,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PeerEnclaveRecord {
    pub peer_id: String,
    pub role: PeerRole,
    pub tls_spki_sha256: [u8; 32],
    pub expires_at_ms: i64,
    pub expires_at_instant: Instant,
}

impl PeerEnclaveRecord {
    fn expired(&self, now_ms: i64, now: Instant) -> bool {
        #[cfg(feature = "silex-confidential")]
        {
            let now_wall = (now_ms as u64) ^ (1u64 << 63);
            let exp_wall = (self.expires_at_ms as u64) ^ (1u64 << 63);
            let now_mono = u64::from(now >= self.expires_at_instant);
            super::silex_ffi::record_expired(now_wall, exp_wall, now_mono, 1)
        }
        #[cfg(not(feature = "silex-confidential"))]
        {
            now_ms >= self.expires_at_ms || now >= self.expires_at_instant
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedPeerEvidence {
    pub report_data: [u8; 64],
    pub hardware_mode: HardwareMode,
    pub gpu_nonce: [u8; 32],
}

/// Implementations must authenticate both hardware reports against trusted
/// roots and return only claims verified from those reports.
/// Configure the verifier for the registry's policy. It must independently
/// enforce required FIPS and TEE-IO settings from authenticated measurements
/// and reject evidence that cannot establish them. The bundle flags are
/// unbound consistency checks and cannot prove these settings.
pub trait PeerEvidenceVerifier: Send + Sync + std::fmt::Debug {
    /// Reject policy requirements this verifier cannot establish.
    fn check_policy(&self, policy: &PeerEnclavePolicy) -> Result<(), PeerReject>;

    fn verify_evidence(
        &self,
        cpu_quote: &[u8],
        gpu_evidence: &[u8],
    ) -> Result<VerifiedPeerEvidence, PeerReject>;
}

#[derive(Debug)]
pub struct FailClosedPeerEvidenceVerifier;

impl PeerEvidenceVerifier for FailClosedPeerEvidenceVerifier {
    fn check_policy(&self, _: &PeerEnclavePolicy) -> Result<(), PeerReject> {
        Err(PeerReject::EvidenceVerifierUnconfigured)
    }

    fn verify_evidence(&self, _: &[u8], _: &[u8]) -> Result<VerifiedPeerEvidence, PeerReject> {
        Err(PeerReject::EvidenceVerifierUnconfigured)
    }
}

/// Pin keys from a trusted provisioning path. The NRAS key must be scoped
/// to the configured GPU class. Blackwell always requires TEE-IO evidence.
#[derive(Debug)]
pub struct SignedHardwareQuoteVerifier {
    snp_vcek_p384_sec1: Vec<u8>,
    nras_p384_sec1: Vec<u8>,
    hardware_mode: HardwareMode,
    allowed_snp_measurements: Vec<[u8; 48]>,
}

impl SignedHardwareQuoteVerifier {
    /// Only a completely absent pin configuration selects the deny-all default.
    pub fn from_env(hardware_mode: HardwareMode) -> anyhow::Result<Option<Self>> {
        use dynamo_runtime::config::environment_names::confidential as env;
        Self::parse_config(
            hardware_mode,
            super::optional_env(env::DYN_CONFIDENTIAL_PEER_SNP_VCEK_PUBKEY_HEX)?.as_deref(),
            super::optional_env(env::DYN_CONFIDENTIAL_PEER_NRAS_PUBKEY_HEX)?.as_deref(),
            super::optional_env(env::DYN_CONFIDENTIAL_PEER_ALLOWED_SNP_MEASUREMENTS)?.as_deref(),
        )
    }

    fn parse_config(
        mode: HardwareMode,
        cpu: Option<&str>,
        gpu: Option<&str>,
        list: Option<&str>,
    ) -> anyhow::Result<Option<Self>> {
        fn decode<const N: usize>(value: &str) -> anyhow::Result<[u8; N]> {
            anyhow::ensure!(
                value.len() == 2 * N && value.bytes().all(|b| b.is_ascii_hexdigit()),
                "expected {} hex characters in peer configuration",
                2 * N
            );
            let mut out = [0; N];
            for (i, byte) in out.iter_mut().enumerate() {
                *byte = u8::from_str_radix(&value[2 * i..2 * i + 2], 16)?;
            }
            Ok(out)
        }
        fn key(value: &str) -> anyhow::Result<Vec<u8>> {
            let bytes = decode::<97>(value)?;
            anyhow::ensure!(
                bytes[0] == 4
                    && aws_lc_rs::signature::ParsedPublicKey::new(&ECDSA_P384_SHA384_FIXED, bytes)
                        .is_ok(),
                "expected an uncompressed P-384 peer public key"
            );
            Ok(bytes.to_vec())
        }
        let (cpu, gpu, list) = match (cpu, gpu, list) {
            (None, None, None) => return Ok(None),
            (Some(cpu), Some(gpu), Some(list)) => (key(cpu)?, key(gpu)?, list),
            _ => anyhow::bail!(
                "peer verification requires both SNP VCEK and NRAS public keys and allowed SNP measurements"
            ),
        };
        let mut measurements = Vec::new();
        for entry in list.split(',') {
            anyhow::ensure!(
                measurements.len() < 64,
                "at most 64 SNP measurements are allowed"
            );
            let measurement = decode::<48>(entry.trim())?;
            anyhow::ensure!(
                !measurements.contains(&measurement),
                "duplicate SNP measurement"
            );
            measurements.push(measurement);
        }
        Ok(Some(Self::new(cpu, gpu, mode, measurements)?))
    }

    pub fn new(
        snp_vcek_p384_sec1: Vec<u8>,
        nras_p384_sec1: Vec<u8>,
        hardware_mode: HardwareMode,
        allowed_snp_measurements: Vec<[u8; 48]>,
    ) -> Result<Self, PeerReject> {
        if allowed_snp_measurements.is_empty() {
            return Err(PeerReject::InvalidPolicy);
        }
        Ok(Self {
            snp_vcek_p384_sec1,
            nras_p384_sec1,
            hardware_mode,
            allowed_snp_measurements,
        })
    }

    fn verify_signature(key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), PeerReject> {
        if key.len() != 97 || key[0] != 4 || signature.len() != 96 {
            return Err(PeerReject::InvalidEvidence);
        }
        UnparsedPublicKey::new(&ECDSA_P384_SHA384_FIXED, key)
            .verify(message, signature)
            .map_err(|_| PeerReject::InvalidEvidence)
    }

    fn verify_snp(&self, report: &[u8]) -> Result<[u8; 64], PeerReject> {
        #[cfg(feature = "silex-confidential")]
        {
            let mut report_data = [0u8; 64];
            let allowed = self.allowed_snp_measurements.as_flattened();
            if super::silex_ffi::verify_snp_report(
                report,
                allowed,
                &self.snp_vcek_p384_sec1,
                &mut report_data,
            ) == 0
            {
                Ok(report_data)
            } else {
                Err(PeerReject::InvalidEvidence)
            }
        }
        #[cfg(not(feature = "silex-confidential"))]
        {
            if report.len() != 0x4a0 {
                return Err(PeerReject::InvalidEvidence);
            }
            let version = u32::from_le_bytes(report[..4].try_into().unwrap());
            let policy = u64::from_le_bytes(report[8..16].try_into().unwrap());
            let algorithm = u32::from_le_bytes(report[0x34..0x38].try_into().unwrap());
            let vmpl = u32::from_le_bytes(report[0x30..0x34].try_into().unwrap());
            const MIGRATE_MA: u64 = 1 << 18;
            const DEBUG: u64 = 1 << 19;
            if !matches!(version, 2 | 3)
                || vmpl != 0
                || policy & (MIGRATE_MA | DEBUG) != 0
                || algorithm != 1
            {
                return Err(PeerReject::InvalidEvidence);
            }
            // SNP encodes each scalar as a zero-extended 72-byte little-endian integer.
            let mut signature = [0; 96];
            for (scalar, out) in report[0x2a0..0x330]
                .chunks_exact(72)
                .zip(signature.chunks_exact_mut(48))
            {
                if scalar[48..] != [0; 24] {
                    return Err(PeerReject::InvalidEvidence);
                }
                out.copy_from_slice(&scalar[..48]);
                out.reverse();
            }
            Self::verify_signature(&self.snp_vcek_p384_sec1, &report[..0x2a0], &signature)?;
            // Visit every entry, even after a match.
            let measurement = &report[0x90..0xc0];
            let mut allowed = false;
            for expected in &self.allowed_snp_measurements {
                allowed |= verify_slices_are_equal(measurement, expected).is_ok();
            }
            if !allowed {
                return Err(PeerReject::InvalidEvidence);
            }
            Ok(report[0x50..0x90].try_into().unwrap())
        }
    }

    fn verify_nras(&self, token: &[u8]) -> Result<(HardwareMode, [u8; 32]), PeerReject> {
        use PeerReject::InvalidEvidence;
        #[derive(serde::Deserialize)]
        struct Header {
            alg: String,
            crit: Option<Vec<String>>,
            b64: Option<bool>,
        }
        #[derive(serde::Deserialize)]
        struct Claims {
            secboot: bool,
            dbgstat: String,
            eat_nonce: String,
            #[serde(rename = "x-nvidia-gpu-tee-io")]
            tee_io: Option<bool>,
            measres: String,
            hwmodel: String,
        }
        if token.len() > MAX_EVIDENCE_BYTES {
            return Err(InvalidEvidence);
        }
        let token = std::str::from_utf8(token).map_err(|_| InvalidEvidence)?;
        let (input, signature) = token.rsplit_once('.').ok_or(InvalidEvidence)?;
        let (header, payload) = input.split_once('.').ok_or(InvalidEvidence)?;
        let decode = |part: &str| URL_SAFE_NO_PAD.decode(part).map_err(|_| InvalidEvidence);
        let object = |part: &str| {
            let bytes = decode(part)?;
            if bytes.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'{') {
                return Err(InvalidEvidence);
            }
            Ok(bytes)
        };
        let header: Header =
            serde_json::from_slice(&object(header)?).map_err(|_| InvalidEvidence)?;
        if header.alg != "ES384" || header.crit.is_some() || header.b64 == Some(false) {
            return Err(InvalidEvidence);
        }
        Self::verify_signature(&self.nras_p384_sec1, input.as_bytes(), &decode(signature)?)?;
        let claims: Claims =
            serde_json::from_slice(&object(payload)?).map_err(|_| InvalidEvidence)?;
        if !claims.secboot || claims.dbgstat != "disabled" || claims.measres != "success" {
            return Err(InvalidEvidence);
        }
        let mut mode = None;
        for token in claims.hwmodel.split(|c: char| !c.is_ascii_alphanumeric()) {
            let family = match token.to_ascii_uppercase().as_str() {
                "B100" | "B200" | "GB200" | "BLACKWELL" => HardwareMode::BlackwellCc,
                "H100" | "H200" => HardwareMode::SevSnpH100,
                _ => continue,
            };
            if mode.is_some_and(|previous| previous != family) {
                return Err(InvalidEvidence);
            }
            mode = Some(family);
        }
        let mode = mode.ok_or(InvalidEvidence)?;
        if mode == HardwareMode::BlackwellCc && claims.tee_io != Some(true) {
            return Err(InvalidEvidence);
        }
        if self.hardware_mode == HardwareMode::BlackwellCc && mode != HardwareMode::BlackwellCc {
            return Err(PeerReject::HardwareDenied);
        }
        Ok((
            mode,
            decode_lower_hex_32(&claims.eat_nonce).ok_or(InvalidEvidence)?,
        ))
    }
}

impl PeerEvidenceVerifier for SignedHardwareQuoteVerifier {
    fn check_policy(&self, policy: &PeerEnclavePolicy) -> Result<(), PeerReject> {
        #[cfg(feature = "silex-confidential")]
        {
            let hardware_allowed =
                matches!(
                    self.hardware_mode,
                    HardwareMode::SevSnpH100 | HardwareMode::BlackwellCc
                ) && policy.required_hardware_modes.contains(&self.hardware_mode);
            match super::silex_ffi::check_policy(
                hardware_allowed,
                policy.require_blackwell_tee_io,
                self.hardware_mode == HardwareMode::BlackwellCc,
                policy.require_fips,
                false,
            ) {
                0 => Ok(()),
                1 | 2 => Err(PeerReject::HardwareDenied),
                _ => Err(PeerReject::FipsRequired),
            }
        }
        #[cfg(not(feature = "silex-confidential"))]
        {
            if !matches!(
                self.hardware_mode,
                HardwareMode::SevSnpH100 | HardwareMode::BlackwellCc
            ) || !policy.required_hardware_modes.contains(&self.hardware_mode)
                || (policy.require_blackwell_tee_io
                    && self.hardware_mode != HardwareMode::BlackwellCc)
            {
                return Err(PeerReject::HardwareDenied);
            }
            // Neither signed report in this profile attests FIPS mode.
            if policy.require_fips {
                return Err(PeerReject::FipsRequired);
            }
            Ok(())
        }
    }

    fn verify_evidence(
        &self,
        cpu_quote: &[u8],
        gpu_evidence: &[u8],
    ) -> Result<VerifiedPeerEvidence, PeerReject> {
        if !matches!(
            self.hardware_mode,
            HardwareMode::SevSnpH100 | HardwareMode::BlackwellCc
        ) {
            return Err(PeerReject::HardwareDenied);
        }
        let report_data = self.verify_snp(cpu_quote)?;
        let (hardware_mode, gpu_nonce) = self.verify_nras(gpu_evidence)?;
        Ok(VerifiedPeerEvidence {
            report_data,
            hardware_mode,
            gpu_nonce,
        })
    }
}

#[derive(Default)]
struct RegistryState {
    // A weak reference lets a session detect revoke + re-admit even if
    // the watch channel coalesces both changes before the next poll.
    peers: HashMap<String, (PeerEnclaveRecord, Arc<()>)>,
    pending: HashMap<(String, PeerRole, [u8; 32]), (i64, Instant)>,
}

impl RegistryState {
    fn purge_nonces(&mut self, now_ms: i64, now: Instant) {
        self.pending
            .retain(|_, (wall, monotonic)| now_ms < *wall && now < *monotonic);
    }
}

pub(super) fn validate_id(peer_id: &str) -> Result<(), PeerReject> {
    #[cfg(feature = "silex-confidential")]
    {
        if super::silex_ffi::validate_peer_id(peer_id.as_bytes()) != 0 {
            return Err(PeerReject::InvalidId);
        }
        Ok(())
    }
    #[cfg(not(feature = "silex-confidential"))]
    {
        if peer_id.trim() != peer_id
            || !(1..=128).contains(&peer_id.len())
            || !peer_id.bytes().all(|b| (0x20..=0x7e).contains(&b))
        {
            return Err(PeerReject::InvalidId);
        }
        Ok(())
    }
}

pub struct PeerAttestationRegistry {
    policy: PeerEnclavePolicy,
    verifier: Arc<dyn PeerEvidenceVerifier>,
    state: RwLock<RegistryState>,
    changes: tokio::sync::watch::Sender<u64>,
}

impl PeerAttestationRegistry {
    pub fn new(
        policy: PeerEnclavePolicy,
        verifier: Arc<dyn PeerEvidenceVerifier>,
    ) -> Result<Self, PeerReject> {
        if !PEER_TTL_RANGE.contains(&policy.ttl_secs) {
            return Err(PeerReject::InvalidTtl);
        }
        Ok(Self {
            policy,
            verifier,
            state: RwLock::default(),
            changes: tokio::sync::watch::channel(0).0,
        })
    }

    pub fn subscribe_changes(&self) -> tokio::sync::watch::Receiver<u64> {
        self.changes.subscribe()
    }

    fn notify_changes(&self) {
        self.changes
            .send_modify(|version| *version = version.wrapping_add(1));
    }

    pub fn issue_nonce(
        &self,
        peer_id: &str,
        role: PeerRole,
        now_ms: i64,
    ) -> Result<String, PeerReject> {
        validate_id(peer_id)?;
        let wall = now_ms
            .checked_add(NONCE_TTL.as_millis() as i64)
            .ok_or(PeerReject::InvalidTtl)?;
        let mut nonce = [0; 32];
        SystemRandom::new()
            .fill(&mut nonce)
            .map_err(|_| PeerReject::NonceGenerationFailed)?;
        let mut state = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let now = Instant::now();
        state.purge_nonces(now_ms, now);
        state
            .pending
            .retain(|(id, pending_role, _), _| id != peer_id || *pending_role != role);
        if state.pending.len() >= MAX_PENDING_NONCES {
            return Err(PeerReject::RegistryFull);
        }
        state
            .pending
            .insert((peer_id.into(), role, nonce), (wall, now + NONCE_TTL));
        Ok(super::hex_lower(&nonce))
    }

    pub fn admit_peer(
        &self,
        peer_id: &str,
        role: PeerRole,
        bundle: &AttestationBundle,
        expected_nonce_hex: &str,
        now_ms: i64,
    ) -> Result<PeerEnclaveRecord, PeerReject> {
        validate_id(peer_id)?;
        let start = Instant::now();
        let nonce = decode_lower_hex_32(expected_nonce_hex).ok_or(PeerReject::InvalidNonce);
        // Run the potentially slow verifier before locking, but defer all
        // errors until the previous pin has been removed.
        let result =
            nonce.and_then(|bytes| self.policy.verify(bundle, &bytes, self.verifier.as_ref()));
        let mut state = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let previous = state.peers.remove(peer_id);
        // Failed refreshes also invalidate the old pin. Keep all early
        // returns inside this closure so they cannot skip notification.
        let outcome = (|| {
            let now = Instant::now();
            state.purge_nonces(now_ms, now);
            let issued = state
                .pending
                .remove(&(peer_id.into(), role, nonce?))
                .is_some();
            let tls_spki_sha256 = result?;
            if !issued {
                return Err(PeerReject::NonceMismatch);
            }
            let ttl = Duration::from_secs(self.policy.ttl_secs);
            let expires_at_instant = start + ttl;
            let expires_at_ms = now_ms
                .checked_add(ttl.as_millis() as i64)
                .ok_or(PeerReject::InvalidTtl)?;
            let record = PeerEnclaveRecord {
                peer_id: peer_id.into(),
                role,
                tls_spki_sha256,
                expires_at_ms,
                expires_at_instant,
            };
            let peers = &mut state.peers;
            if record.expired(now_ms, now) {
                return Err(PeerReject::Expired);
            }
            peers.retain(|_, (peer, _)| !peer.expired(now_ms, now));
            if peers
                .values()
                .any(|(peer, _)| peer.tls_spki_sha256 == tls_spki_sha256)
            {
                return Err(PeerReject::SpkiAlreadyPinned);
            }
            if peers.len() >= MAX_ATTESTED_PEERS {
                return Err(PeerReject::RegistryFull);
            }
            let continuity = previous
                .filter(|(old, _)| {
                    !old.expired(now_ms, now)
                        && old.role == role
                        && old.tls_spki_sha256 == tls_spki_sha256
                })
                .map(|(_, token)| token)
                .unwrap_or_default();
            peers.insert(record.peer_id.clone(), (record.clone(), continuity));
            Ok(record)
        })();
        drop(state);
        self.notify_changes();
        outcome
    }

    /// Compare the pin with the SPKI hash from the authenticated TLS handshake.
    pub fn verify_peer_spki(
        &self,
        peer_id: &str,
        presented_spki_sha256: &[u8; 32],
        now_ms: i64,
    ) -> Result<PeerRole, PeerReject> {
        self.verified_peer(peer_id, presented_spki_sha256, now_ms, |peer, _| peer.role)
    }

    pub fn peer_expires_at_ms(
        &self,
        peer_id: &str,
        expected_spki: &[u8; 32],
        expected_role: PeerRole,
        now_ms: i64,
    ) -> Result<i64, PeerReject> {
        self.verified_peer(peer_id, expected_spki, now_ms, |peer, _| {
            (peer.role == expected_role)
                .then_some(peer.expires_at_ms)
                .ok_or(PeerReject::RoleMismatch)
        })?
    }

    pub(super) fn session_pin(
        &self,
        peer_id: &str,
        pin: &[u8; 32],
        role: PeerRole,
        now_ms: i64,
    ) -> Result<(Instant, std::sync::Weak<()>), PeerReject> {
        self.verified_peer(peer_id, pin, now_ms, |peer, token| {
            (peer.role == role)
                .then(|| (peer.expires_at_instant, Arc::downgrade(token)))
                .ok_or(PeerReject::RoleMismatch)
        })?
    }

    fn verified_peer<T>(
        &self,
        peer_id: &str,
        presented_spki_sha256: &[u8; 32],
        now_ms: i64,
        inspect: impl FnOnce(&PeerEnclaveRecord, &Arc<()>) -> T,
    ) -> Result<T, PeerReject> {
        let state = self.state.read().unwrap_or_else(PoisonError::into_inner);
        let (peer, token) = state.peers.get(peer_id).ok_or(PeerReject::UnknownPeer)?;
        if peer.expired(now_ms, Instant::now()) {
            // Remove observed expirations so a wall-clock rollback cannot revive them.
            drop(state);
            self.purge_expired(now_ms);
            return Err(PeerReject::Expired);
        }
        verify_slices_are_equal(&peer.tls_spki_sha256, presented_spki_sha256)
            .map_err(|_| PeerReject::SpkiMismatch)?;
        Ok(inspect(peer, token))
    }

    pub fn revoke_peer(&self, peer_id: &str) -> bool {
        let removed = self
            .state
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .peers
            .remove(peer_id)
            .is_some();
        if removed {
            self.notify_changes();
        }
        removed
    }

    pub fn purge_expired(&self, now_ms: i64) -> usize {
        let mut state = self.state.write().unwrap_or_else(PoisonError::into_inner);
        state.purge_nonces(now_ms, Instant::now());
        let peers = &mut state.peers;
        let before = peers.len();
        let now = Instant::now();
        peers.retain(|_, (peer, _)| !peer.expired(now_ms, now));
        let removed = before - peers.len();
        drop(state);
        if removed != 0 {
            self.notify_changes();
        }
        removed
    }
}

fn image_digest(value: &str) -> Option<[u8; 32]> {
    decode_lower_hex_32(value.strip_prefix("sha256:")?)
}

impl PeerEnclavePolicy {
    fn verify(
        &self,
        bundle: &AttestationBundle,
        nonce: &[u8; 32],
        verifier: &dyn PeerEvidenceVerifier,
    ) -> Result<[u8; 32], PeerReject> {
        let evidence = &bundle.evidence;
        if !bundle.confidential_mode {
            return Err(PeerReject::NotConfidential);
        }
        if self.require_fips && !bundle.fips_mode {
            return Err(PeerReject::FipsRequired);
        }
        let image = image_digest(&bundle.image_digest)
            .filter(|d| self.allowed_image_digests.contains(d))
            .ok_or(PeerReject::ImageDenied)?;
        let manifest = decode_lower_hex_32(&bundle.model_manifest_sha256)
            .filter(|d| self.allowed_model_manifests.contains(d))
            .ok_or(PeerReject::ManifestDenied)?;
        if decode_lower_hex_32(&evidence.nonce).as_ref() != Some(nonce) {
            return Err(PeerReject::InvalidNonce);
        }
        if bundle.tls_cert_pem.len() > MAX_TLS_CERT_PEM_BYTES {
            return Err(PeerReject::InvalidCertificate);
        }
        if evidence.cpu_quote_base64.len() > MAX_EVIDENCE_BASE64_BYTES
            || evidence.gpu_evidence_base64.len() > MAX_EVIDENCE_BASE64_BYTES
        {
            return Err(PeerReject::InvalidEvidence);
        }
        let cpu =
            decode_base64_strict(&evidence.cpu_quote_base64).ok_or(PeerReject::InvalidEvidence)?;
        let gpu = decode_base64_strict(&evidence.gpu_evidence_base64)
            .ok_or(PeerReject::InvalidEvidence)?;
        verifier.check_policy(self)?;
        let verified = verifier.verify_evidence(&cpu, &gpu)?;
        if verified.hardware_mode != evidence.hardware_mode
            || !self
                .required_hardware_modes
                .contains(&verified.hardware_mode)
            || (self.require_blackwell_tee_io
                && (verified.hardware_mode != HardwareMode::BlackwellCc
                    || bundle.disaggregation_mode != DisaggregationMode::BlackwellTeeIo))
        {
            return Err(PeerReject::HardwareDenied);
        }
        let spki = certificate_spki(&bundle.tls_cert_pem).ok_or(PeerReject::InvalidCertificate)?;
        let pin = sha256(&spki);
        if Some(pin) != decode_lower_hex_32(&bundle.tls_spki_sha256) {
            return Err(PeerReject::SpkiMismatch);
        }
        let binding =
            bundle_binding(bundle, &spki, &manifest, &image).ok_or(PeerReject::InvalidBinding)?;
        let hash = compute_report_data_hash(&binding, nonce);
        if verified.report_data != super::attestation::tee_report_data(&hash)
            || Some(hash) != decode_lower_hex_32(&evidence.report_data_hash)
        {
            return Err(PeerReject::InvalidBinding);
        }
        if verified.gpu_nonce != hash {
            return Err(PeerReject::NonceMismatch);
        }
        Ok(pin)
    }
}

fn certificate_spki(pem: &str) -> Option<Vec<u8>> {
    let body = pem
        .trim()
        .strip_prefix("-----BEGIN CERTIFICATE-----")?
        .strip_suffix("-----END CERTIFICATE-----")?;
    let der = CertificateDer::from(decode_base64_strict(&body.lines().collect::<String>())?);
    let cert = ParsedCertificate::try_from(&der).ok()?;
    Some(cert.subject_public_key_info().as_ref().to_vec())
}

fn bundle_binding(
    bundle: &AttestationBundle,
    spki: &[u8],
    manifest: &[u8; 32],
    image: &[u8; 32],
) -> Option<[u8; 32]> {
    let hpke = decode_base64_strict(&bundle.hpke_public_key_base64)?
        .try_into()
        .ok()?;
    let mut inputs = BindingInputs::v1(spki, &hpke, manifest, image);
    inputs.deployment_id = bundle.deployment_id.as_deref();
    inputs.cluster_id = bundle.cluster_id.as_deref();
    let (guard_image, guard_manifest);
    match (
        bundle.guardrail_image_digest.as_deref(),
        bundle.guardrail_manifest_sha256.as_deref(),
        bundle.guardrail_mode.as_deref(),
    ) {
        (None, None, None) => {}
        (Some(digest), Some(hash), Some(mode)) => {
            guard_image = image_digest(digest)?;
            guard_manifest = decode_lower_hex_32(hash)?;
            inputs.guardrail = Some(GuardrailBinding {
                image_digest: &guard_image,
                manifest_sha256: &guard_manifest,
                mode,
            });
        }
        _ => return None,
    }
    // A malformed optional key must never be treated as an absent key.
    fn key(value: Option<&str>) -> Option<Option<Vec<u8>>> {
        match value {
            None => Some(None),
            Some(raw) => decode_base64_strict(raw).map(Some),
        }
    }
    let receipt = key(bundle.receipt_signing_public_key_base64.as_deref())?;
    let pq_hpke = key(bundle.pq_hpke_public_key_base64.as_deref())?;
    let pq_receipt = key(bundle.pq_receipt_signing_public_key_base64.as_deref())?;
    inputs.receipt_public_key = receipt.as_deref();
    inputs.pq_hpke_public_key = pq_hpke.as_deref();
    inputs.pq_receipt_public_key = pq_receipt.as_deref();
    compute_enclave_binding_versioned(&inputs).ok()
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::confidential::{
        ConfidentialState, EnclaveIdentity, IdentityOptions, MockAttestationProvider,
        build_attestation_bundle,
        test_support::{IMAGE, MANIFEST, mock_policy},
    };
    use base64::engine::general_purpose::STANDARD;

    #[derive(Debug)]
    struct MockPeerEvidenceVerifier;

    impl PeerEvidenceVerifier for MockPeerEvidenceVerifier {
        fn check_policy(&self, _: &PeerEnclavePolicy) -> Result<(), PeerReject> {
            Ok(())
        }

        fn verify_evidence(
            &self,
            cpu: &[u8],
            gpu: &[u8],
        ) -> Result<VerifiedPeerEvidence, PeerReject> {
            Ok(VerifiedPeerEvidence {
                report_data: cpu.try_into().map_err(|_| PeerReject::InvalidEvidence)?,
                hardware_mode: HardwareMode::BlackwellCc,
                gpu_nonce: gpu.try_into().map_err(|_| PeerReject::InvalidEvidence)?,
            })
        }
    }

    fn state(options: IdentityOptions) -> ConfidentialState {
        let mut policy = mock_policy();
        policy.hardware_mode = HardwareMode::BlackwellCc;
        policy.disaggregation_mode = DisaggregationMode::BlackwellTeeIo;
        policy.require_peer_attestation = true;
        policy.features.cluster_id.clone_from(&options.cluster_id);
        policy
            .features
            .deployment_id
            .clone_from(&options.deployment_id);
        let identity = EnclaveIdentity::generate_with(&MANIFEST, &IMAGE, options).unwrap();
        ConfidentialState::new(policy, identity, Arc::new(MockAttestationProvider))
    }

    fn challenge(
        state: &ConfidentialState,
        registry: &PeerAttestationRegistry,
        id: &str,
        now: i64,
    ) -> AttestationBundle {
        let nonce = registry.issue_nonce(id, PeerRole::Prefill, now).unwrap();
        let bytes = decode_lower_hex_32(&nonce).unwrap();
        let mut bundle = build_attestation_bundle(state, bytes).unwrap();
        let evidence = &mut bundle.evidence;
        evidence.hardware_mode = HardwareMode::BlackwellCc;
        let hash = decode_lower_hex_32(&evidence.report_data_hash).unwrap();
        evidence.cpu_quote_base64 =
            STANDARD.encode(super::super::attestation::tee_report_data(&hash));
        evidence.gpu_evidence_base64 = STANDARD.encode(hash);
        bundle
    }

    fn fixture(options: IdentityOptions) -> (PeerAttestationRegistry, AttestationBundle) {
        let state = state(options);
        let registry = PeerAttestationRegistry::new(
            state.peer_registry().unwrap().policy.clone(),
            Arc::new(MockPeerEvidenceVerifier),
        )
        .unwrap();
        let bundle = challenge(&state, &registry, "p", 0);
        (registry, bundle)
    }

    fn admit(
        registry: &PeerAttestationRegistry,
        id: &str,
        bundle: &AttestationBundle,
        now: i64,
    ) -> Result<PeerEnclaveRecord, PeerReject> {
        registry.admit_peer(id, PeerRole::Prefill, bundle, &bundle.evidence.nonce, now)
    }

    pub(in crate::confidential) fn tls_peer(
        now: i64,
    ) -> (
        Arc<PeerAttestationRegistry>,
        Arc<rustls::sign::CertifiedKey>,
    ) {
        let source = state(IdentityOptions::default());
        let registry = PeerAttestationRegistry::new(
            source.peer_registry().unwrap().policy.clone(),
            Arc::new(MockPeerEvidenceVerifier),
        )
        .unwrap();
        let bundle = challenge(&source, &registry, "p", now);
        admit(&registry, "p", &bundle, now).unwrap();
        (Arc::new(registry), source.identity().certified_key())
    }

    pub(in crate::confidential) fn admit_source(
        source: &ConfidentialState,
        registry: &PeerAttestationRegistry,
        id: &str,
        now: i64,
    ) {
        let bundle = challenge(source, registry, id, now);
        admit(registry, id, &bundle, now).unwrap();
    }

    pub(in crate::confidential) fn peer_state() -> ConfidentialState {
        scoped_peer_state(IdentityOptions::default())
    }

    pub(in crate::confidential) fn scoped_peer_state(
        options: IdentityOptions,
    ) -> ConfidentialState {
        let mut source = state(options);
        source.peer_registry = Some(Arc::new(
            PeerAttestationRegistry::new(
                source.peer_registry().unwrap().policy.clone(),
                Arc::new(MockPeerEvidenceVerifier),
            )
            .unwrap(),
        ));
        source
    }

    #[test]
    fn registry_changes_include_failed_refresh_and_purge() {
        let (registry, bundle) = fixture(IdentityOptions::default());
        let mut changes = registry.subscribe_changes();
        assert_eq!(*changes.borrow(), 0);
        let record = admit(&registry, "p", &bundle, 0).unwrap();
        assert_eq!(*changes.borrow_and_update(), 1);
        assert_eq!(
            registry.peer_expires_at_ms("p", &record.tls_spki_sha256, PeerRole::Prefill, 0),
            Ok(record.expires_at_ms)
        );
        assert!(
            registry
                .peer_expires_at_ms("p", &record.tls_spki_sha256, PeerRole::Decode, 0)
                .is_err()
        );
        assert!(admit(&registry, "p", &bundle, 0).is_err());
        assert!(changes.has_changed().unwrap());
        admit_source(&peer_state(), &registry, "p", 0);
        changes.borrow_and_update();
        assert_eq!(registry.purge_expired(record.expires_at_ms), 1);
        assert!(changes.has_changed().unwrap());
    }

    #[test]
    fn hardware_env_requires_complete_valid_pins() {
        use aws_lc_rs::signature::{ECDSA_P384_SHA384_FIXED_SIGNING, EcdsaKeyPair, KeyPair};
        let key = EcdsaKeyPair::generate(&ECDSA_P384_SHA384_FIXED_SIGNING).unwrap();
        let hex = super::super::hex_lower(key.public_key().as_ref());
        let k = Some(hex.as_str());
        let measurement = "ab".repeat(48);
        let m = Some(measurement.as_str());
        let parse = |a: Option<&str>, b: Option<&str>, c: Option<&str>| {
            SignedHardwareQuoteVerifier::parse_config(HardwareMode::BlackwellCc, a, b, c)
        };
        assert!(parse(None, None, None).unwrap().is_none());
        for (a, b, c) in [
            (k, None, None),
            (None, k, None),
            (None, None, m),
            (k, k, None),
            (k, None, m),
            (None, k, m),
        ] {
            assert!(parse(a, b, c).is_err());
        }
        for bad in [
            "".into(),
            "04".into(),
            "zz".repeat(97),
            format!("02{}", &hex[2..]),
            format!("04{}", "00".repeat(96)),
        ] {
            assert!(parse(Some(&bad), k, m).is_err());
            assert!(parse(k, Some(&bad), m).is_err());
        }
        for bad in [
            "".into(),
            "00".into(),
            "gg".repeat(48),
            format!("{measurement},"),
            format!("{measurement}, {}", measurement.to_uppercase()),
        ] {
            assert!(parse(k, k, Some(&bad)).is_err());
        }
        let list = (0..64)
            .map(|i| format!(" {i:096x} "))
            .collect::<Vec<_>>()
            .join(",");
        assert_eq!(
            parse(k, k, Some(&list))
                .unwrap()
                .unwrap()
                .allowed_snp_measurements
                .len(),
            64
        );
        assert!(parse(k, k, Some(&format!("{list},{measurement}"))).is_err());
    }

    #[test]
    fn signed_hardware_admission() {
        use PeerReject::*;
        use aws_lc_rs::signature::{ECDSA_P384_SHA384_FIXED_SIGNING, EcdsaKeyPair, KeyPair};
        use base64::engine::general_purpose::URL_SAFE_NO_PAD as URL;
        let source = state(IdentityOptions::default());
        let key = || EcdsaKeyPair::generate(&ECDSA_P384_SHA384_FIXED_SIGNING).unwrap();
        let cpu = key();
        let gpu = key();
        let make_verifier = |mode, measurements| {
            SignedHardwareQuoteVerifier::new(
                cpu.public_key().as_ref().to_vec(),
                gpu.public_key().as_ref().to_vec(),
                mode,
                measurements,
            )
        };
        assert_eq!(
            make_verifier(HardwareMode::BlackwellCc, vec![]).unwrap_err(),
            InvalidPolicy
        );
        for (case, expected) in [
            ("valid", Ok(())),
            ("trailing", Err(InvalidEvidence)),
            ("measurement", Err(InvalidEvidence)),
            ("debug", Err(InvalidEvidence)),
            ("r padding", Err(InvalidEvidence)),
            ("s padding", Err(InvalidEvidence)),
            ("signature", Err(InvalidEvidence)),
            ("padded", Err(InvalidEvidence)),
            ("extra part", Err(InvalidEvidence)),
            ("insecure boot", Err(InvalidEvidence)),
            ("gpu debug", Err(InvalidEvidence)),
            ("wrong nonce", Err(NonceMismatch)),
            ("uppercase", Err(InvalidEvidence)),
            ("no tee", Err(InvalidEvidence)),
            ("algorithm", Err(InvalidEvidence)),
            ("version", Err(InvalidEvidence)),
            ("short", Err(InvalidEvidence)),
            ("measres", Err(InvalidEvidence)),
            ("missing tee", Err(InvalidEvidence)),
            ("missing model", Err(InvalidEvidence)),
            ("unknown model", Err(InvalidEvidence)),
            ("ambiguous", Err(InvalidEvidence)),
            ("hopper downgrade", Err(HardwareDenied)),
            ("hopper", Ok(())),
            ("hopper failure", Err(InvalidEvidence)),
            ("hopper missing", Err(InvalidEvidence)),
            ("raw nonce", Err(NonceMismatch)),
            ("vmpl", Err(InvalidEvidence)),
            ("migration", Err(InvalidEvidence)),
            ("future", Err(InvalidEvidence)),
            ("v3", Ok(())),
            ("jws alg", Err(InvalidEvidence)),
        ] {
            let mut policy = source.peer_registry().unwrap().policy.clone();
            let mode = if matches!(case, "hopper" | "hopper failure" | "hopper missing") {
                policy.required_hardware_modes = vec![HardwareMode::SevSnpH100];
                policy.require_blackwell_tee_io = false;
                HardwareMode::SevSnpH100
            } else {
                HardwareMode::BlackwellCc
            };
            let verifier = make_verifier(mode, vec![[1; 48], [2; 48]]).unwrap();
            let registry = PeerAttestationRegistry::new(policy, Arc::new(verifier)).unwrap();
            let mut bundle = challenge(&source, &registry, "p", 0);
            let evidence = &mut bundle.evidence;
            evidence.hardware_mode = mode;
            let mut report = vec![0u8; 1184];
            report[0] = match case {
                "version" => 1,
                "v3" => 3,
                "future" => 4,
                _ => 2,
            };
            report[0x90..0xc0].fill(2);
            match case {
                "measurement" => report[0xbf] ^= 1,
                "migration" => report[10] = 4,
                "vmpl" => report[0x31] = 1,
                _ => {}
            }
            report[0x34] = u8::from(case != "algorithm");
            if case == "debug" {
                report[10] = 8;
            }
            report[0x50..0x90]
                .copy_from_slice(&STANDARD.decode(&evidence.cpu_quote_base64).unwrap());
            let sig = cpu.sign(&SystemRandom::new(), &report[..0x2a0]).unwrap();
            for i in 0..48 {
                report[0x2a0 + i] = sig.as_ref()[47 - i];
                report[0x2e8 + i] = sig.as_ref()[95 - i];
            }
            match case {
                "trailing" => report.push(0),
                "r padding" => report[0x2d0] = 1,
                "s padding" => report[0x32f] = 1,
                "short" => {
                    report.pop();
                }
                _ => {}
            }
            evidence.cpu_quote_base64 = STANDARD.encode(report);
            let header = serde_json::json!({"alg": if case == "jws alg" {"ES256"} else {"ES384"}});
            let mut claims = serde_json::json!({
                "secboot": case != "insecure boot",
                "dbgstat": if case == "gpu debug" {"enabled"} else {"disabled"},
                "eat_nonce": match case {"wrong nonce" => "00".repeat(32), "uppercase" => "AA".repeat(32), "raw nonce" => evidence.nonce.clone(), _ => evidence.report_data_hash.clone()},
                "hwmodel": match case { "hopper downgrade" => "H100", _ if mode == HardwareMode::SevSnpH100 => "NVIDIA H200", "unknown model" => "B2000", "ambiguous" => "H100 B200", _ => "NVIDIA gB200-SXM" },
                "x-nvidia-gpu-tee-io": case != "no tee",
                "measres": if matches!(case, "measres" | "hopper failure") {"unknown"} else {"success"},
            });
            if case == "hopper missing" {
                claims.as_object_mut().unwrap().remove("measres");
            }
            if case == "missing tee" || mode == HardwareMode::SevSnpH100 {
                claims
                    .as_object_mut()
                    .unwrap()
                    .remove("x-nvidia-gpu-tee-io");
            }
            if case == "missing model" {
                claims.as_object_mut().unwrap().remove("hwmodel");
            }
            let input = format!(
                "{}.{}",
                URL.encode(header.to_string()),
                URL.encode(claims.to_string())
            );
            let mut sig = gpu
                .sign(&SystemRandom::new(), input.as_bytes())
                .unwrap()
                .as_ref()
                .to_vec();
            if case == "signature" {
                sig[0] ^= 1;
            }
            let suffix = match case {
                "padded" => "=",
                "extra part" => ".extra",
                _ => "",
            };
            evidence.gpu_evidence_base64 =
                STANDARD.encode(format!("{input}.{}{suffix}", URL.encode(sig)));
            assert_eq!(
                admit(&registry, "p", &bundle, 0).map(|_| ()),
                expected,
                "{case}"
            );
        }
    }

    #[test]
    fn pins_versioned_bundles_and_rejects_failed_refresh() {
        for options in [
            IdentityOptions::default(),
            IdentityOptions {
                deployment_id: Some("env_1".into()),
                ..Default::default()
            },
            IdentityOptions {
                cluster_id: Some("cls_1".into()),
                deployment_id: Some("env_1".into()),
                signed_receipts: true,
                ..Default::default()
            },
            IdentityOptions {
                cluster_id: Some("cls_1".into()),
                deployment_id: Some("env_1".into()),
                guardrail: Some(([0x33; 32], [0x44; 32], "enforce")),
                signed_receipts: true,
                pq_hpke: true,
                pq_receipts: true,
            },
        ] {
            let source = state(options);
            let registry = PeerAttestationRegistry::new(
                source.peer_registry().unwrap().policy.clone(),
                Arc::new(MockPeerEvidenceVerifier),
            )
            .unwrap();
            let bundle = challenge(&source, &registry, "p", 0);
            let pin = decode_lower_hex_32(&bundle.tls_spki_sha256).unwrap();
            let record = admit(&registry, "p", &bundle, 0).unwrap();
            assert_eq!(record.expires_at_ms, 300_000);
            assert_eq!(
                registry.verify_peer_spki("p", &pin, 1),
                Ok(PeerRole::Prefill)
            );
            assert_eq!(
                registry.verify_peer_spki("p", &[0; 32], 1),
                Err(PeerReject::SpkiMismatch)
            );
            let mut bundle = challenge(&source, &registry, "p", 1);
            bundle.deployment_id = Some("env_2".into());
            assert_eq!(
                admit(&registry, "p", &bundle, 1).unwrap_err(),
                PeerReject::InvalidBinding
            );
            assert_eq!(
                registry.verify_peer_spki("p", &pin, 2),
                Err(PeerReject::UnknownPeer)
            );

            let valid = challenge(&source, &registry, "p", 2);
            admit(&registry, "p", &valid, 2).unwrap();
            assert!(registry.revoke_peer("p"));
            assert!(!registry.revoke_peer("p"));
            assert_eq!(
                registry.verify_peer_spki("p", &pin, 3),
                Err(PeerReject::UnknownPeer)
            );
        }
    }

    #[test]
    fn rejects_invalid_claims_and_evidence() {
        use PeerReject::*;
        let (registry, bundle) = fixture(IdentityOptions::default());
        for id in ["", "bad\n", "é", &"a".repeat(129)] {
            assert_eq!(admit(&registry, id, &bundle, 0).unwrap_err(), InvalidId);
        }
        for nonce in ["00".repeat(32), "AB".repeat(32), "ab".repeat(31)] {
            assert_eq!(
                registry
                    .admit_peer("p", PeerRole::Decode, &bundle, &nonce, 0)
                    .unwrap_err(),
                InvalidNonce
            );
        }
        let reject = |expected, change: fn(&mut AttestationBundle)| {
            let mut bad = bundle.clone();
            change(&mut bad);
            assert_eq!(admit(&registry, "p", &bad, 0).unwrap_err(), expected);
        };
        reject(NotConfidential, |b| b.confidential_mode = false);
        reject(HardwareDenied, |b| {
            b.disaggregation_mode = DisaggregationMode::SingleCvm
        });
        reject(ImageDenied, |b| {
            b.image_digest = format!("sha256:{}", "ff".repeat(32))
        });
        reject(ImageDenied, |b| b.image_digest = "22".repeat(32));
        reject(ManifestDenied, |b| {
            b.model_manifest_sha256 = "ff".repeat(32)
        });
        reject(InvalidEvidence, |b| b.evidence.cpu_quote_base64.clear());
        reject(InvalidEvidence, |b| b.evidence.gpu_evidence_base64.clear());
        reject(InvalidEvidence, |b| {
            b.evidence.cpu_quote_base64 = "!!!!".into()
        });
        reject(InvalidEvidence, |b| {
            b.evidence.gpu_evidence_base64 = "AB==".into()
        });
        reject(InvalidCertificate, |b| b.tls_cert_pem.clear());
        reject(SpkiMismatch, |b| b.tls_spki_sha256 = "00".repeat(32));
        reject(SpkiMismatch, |b| {
            b.tls_cert_pem = fixture(IdentityOptions::default()).1.tls_cert_pem
        });
        reject(InvalidBinding, |b| {
            b.evidence.report_data_hash = "00".repeat(32)
        });
        reject(InvalidBinding, |b| b.guardrail_mode = Some("audit".into()));
        reject(InvalidBinding, |b| {
            b.pq_hpke_public_key_base64 = Some(String::new())
        });
        reject(InvalidBinding, |b| b.hpke_public_key_base64.clear());
        assert!(registry.state.read().unwrap().peers.is_empty());
    }

    #[test]
    fn independently_enforces_blackwell_and_fips() {
        let (registry, mut bundle) = fixture(IdentityOptions::default());
        let mut policy = registry.policy.clone();
        policy
            .required_hardware_modes
            .push(HardwareMode::SevSnpH100);
        policy.require_fips = true;
        let registry =
            PeerAttestationRegistry::new(policy, Arc::new(MockPeerEvidenceVerifier)).unwrap();
        bundle.fips_mode = false;
        assert_eq!(
            admit(&registry, "p", &bundle, 0).unwrap_err(),
            PeerReject::FipsRequired
        );
        bundle.fips_mode = true;
        bundle.evidence.hardware_mode = HardwareMode::SevSnpH100;
        assert_eq!(
            admit(&registry, "p", &bundle, 0).unwrap_err(),
            PeerReject::HardwareDenied
        );
    }

    #[test]
    fn expires_on_either_clock_even_after_rollback() {
        let (registry, bundle) = fixture(IdentityOptions::default());
        let pin = admit(&registry, "p", &bundle, 0).unwrap().tls_spki_sha256;
        assert_eq!(
            registry.verify_peer_spki("p", &pin, 300_000),
            Err(PeerReject::Expired)
        );
        assert_eq!(
            registry.verify_peer_spki("p", &pin, 0),
            Err(PeerReject::UnknownPeer)
        );
        let bundle = challenge(&state(IdentityOptions::default()), &registry, "p", 100);
        admit(&registry, "p", &bundle, 100).unwrap();
        registry
            .state
            .write()
            .unwrap()
            .peers
            .get_mut("p")
            .unwrap()
            .0
            .expires_at_instant = Instant::now();
        assert_eq!(
            registry.verify_peer_spki("p", &pin, 0),
            Err(PeerReject::Expired)
        );
    }

    #[test]
    fn capacity_allows_refresh_and_reclaims_expired_entries() {
        let (registry, bundle) = fixture(IdentityOptions::default());
        let record = admit(&registry, "p", &bundle, 0).unwrap();
        for i in 1..MAX_ATTESTED_PEERS {
            let mut other = record.clone();
            other.peer_id = i.to_string();
            other.tls_spki_sha256 = sha256(other.peer_id.as_bytes());
            registry
                .state
                .write()
                .unwrap()
                .peers
                .insert(other.peer_id.clone(), (other, Arc::default()));
        }
        let source = state(IdentityOptions::default());
        let extra = challenge(&source, &registry, "extra", 1);
        assert_eq!(
            admit(&registry, "extra", &extra, 1).unwrap_err(),
            PeerReject::RegistryFull
        );
        let refresh = challenge(&source, &registry, "p", 1);
        admit(&registry, "p", &refresh, 1).unwrap();
        let extra = challenge(&source, &registry, "extra", 300_001);
        admit(&registry, "extra", &extra, 300_001).unwrap();
        assert_eq!(registry.purge_expired(600_001), 1);
    }

    #[test]
    fn production_registry_rejects_well_formed_evidence() {
        let source = state(IdentityOptions::default());
        let registry = source.peer_registry().unwrap();
        let bundle = challenge(&source, registry, "p", 0);
        assert_eq!(
            admit(registry, "p", &bundle, 0).unwrap_err(),
            PeerReject::EvidenceVerifierUnconfigured
        );
    }

    #[test]
    fn rejects_oversized_evidence_before_calling_verifier() {
        let source = state(IdentityOptions::default());
        let registry = source.peer_registry().unwrap();
        for cpu in [true, false] {
            let mut bundle = challenge(&source, registry, "p", 0);
            let field = if cpu {
                &mut bundle.evidence.cpu_quote_base64
            } else {
                &mut bundle.evidence.gpu_evidence_base64
            };
            *field = "A".repeat(MAX_EVIDENCE_BASE64_BYTES + 4);
            assert_eq!(
                admit(registry, "p", &bundle, 0).unwrap_err(),
                PeerReject::InvalidEvidence
            );
        }
    }

    #[test]
    fn checks_verified_claims_and_limits() {
        for offset in [0, 32, 63] {
            let (registry, mut bundle) = fixture(IdentityOptions::default());
            let mut report = STANDARD.decode(&bundle.evidence.cpu_quote_base64).unwrap();
            report[offset] ^= 1;
            bundle.evidence.cpu_quote_base64 = STANDARD.encode(report);
            assert_eq!(
                admit(&registry, "p", &bundle, 0).unwrap_err(),
                PeerReject::InvalidBinding
            );
        }
        let (registry, mut bundle) = fixture(IdentityOptions::default());
        bundle.evidence.gpu_evidence_base64 = STANDARD.encode([0; 32]);
        assert_eq!(
            admit(&registry, "p", &bundle, 0).unwrap_err(),
            PeerReject::NonceMismatch
        );
        let (registry, mut bundle) = fixture(IdentityOptions::default());
        bundle
            .tls_cert_pem
            .push_str(&" ".repeat(MAX_TLS_CERT_PEM_BYTES));
        assert_eq!(
            admit(&registry, "p", &bundle, 0).unwrap_err(),
            PeerReject::InvalidCertificate
        );
    }

    #[test]
    fn challenges_are_scoped_single_use_and_pins_are_unique() {
        let (registry, _) = fixture(IdentityOptions::default());
        let source = state(IdentityOptions::default());
        let bundle = challenge(&source, &registry, "a", 0);
        assert_eq!(
            admit(&registry, "b", &bundle, 0).unwrap_err(),
            PeerReject::NonceMismatch
        );
        assert_eq!(
            registry
                .admit_peer("a", PeerRole::Decode, &bundle, &bundle.evidence.nonce, 0)
                .unwrap_err(),
            PeerReject::NonceMismatch
        );
        let pin = admit(&registry, "a", &bundle, 0).unwrap().tls_spki_sha256;
        let second = challenge(&source, &registry, "b", 1);
        assert_eq!(
            admit(&registry, "b", &second, 1).unwrap_err(),
            PeerReject::SpkiAlreadyPinned
        );
        assert_eq!(
            admit(&registry, "a", &bundle, 1).unwrap_err(),
            PeerReject::NonceMismatch
        );
        assert_eq!(
            registry.verify_peer_spki("a", &pin, 1),
            Err(PeerReject::UnknownPeer)
        );
    }

    #[test]
    fn pending_nonces_are_bounded_and_expire_on_either_clock() {
        let (registry, bundle) = fixture(IdentityOptions::default());
        for i in 1..MAX_PENDING_NONCES {
            registry
                .issue_nonce(&format!("peer{i}"), PeerRole::Decode, 0)
                .unwrap();
        }
        for _ in 0..2 {
            registry.issue_nonce("peer1", PeerRole::Decode, 0).unwrap();
        }
        assert_eq!(
            registry.issue_nonce("p", PeerRole::Decode, 0),
            Err(PeerReject::RegistryFull)
        );
        assert_eq!(
            admit(&registry, "p", &bundle, 60_000).unwrap_err(),
            PeerReject::NonceMismatch
        );
        assert!(registry.state.read().unwrap().pending.is_empty());
        let (registry, bundle) = fixture(IdentityOptions::default());
        registry
            .state
            .write()
            .unwrap()
            .pending
            .values_mut()
            .next()
            .unwrap()
            .1 = Instant::now();
        assert_eq!(
            admit(&registry, "p", &bundle, 0).unwrap_err(),
            PeerReject::NonceMismatch
        );
    }
}
