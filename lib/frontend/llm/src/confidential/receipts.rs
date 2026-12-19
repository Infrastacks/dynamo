// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Signed metadata-only attestation receipts (`ES256` and `ES256+ML-DSA-65`).
//!
//! A receipt carries hashes, IDs, a guardrail verdict, and token counts. It
//! never carries prompt or completion text. The signing input is the
//! domain-separated key-sorted compact JSON of the payload, exactly as
//! `build_receipt_signing_input` in the SDKs builds it.

use aws_lc_rs::rand::SystemRandom;
use aws_lc_rs::signature::{EcdsaKeyPair, PqdsaKeyPair};
use base64::Engine as _;

use super::hex_lower;
use super::hpke::decode_base64_strict;
use super::identity::sha256;
use super::padding::{JsonValue, MAX_SAFE_INTEGER, has_duplicate_keys, write_json_string};

pub const METERING_SIGNING_DOMAIN: &[u8] = b"infrastacks-metering-v1\n";
pub const RECEIPT_HASH_DOMAIN: &[u8] = b"infrastacks-receipt-hash-v1\n";
pub const RECEIPT_SCHEMA_VERSION: &str = "1";
pub const RECEIPT_ALGORITHM_CLASSICAL: &str = "ES256";
pub const RECEIPT_ALGORITHM_PQ_HYBRID: &str = "ES256+ML-DSA-65";
pub const RECEIPT_SIGNING_DOMAIN: &[u8] = b"infrastacks-receipt-v1\n";
pub const RECEIPT_SIGNING_DOMAIN_PQ: &[u8] = b"infrastacks-receipt-pq-v1\nES256+ML-DSA-65\n";
pub const REQUEST_ID_HASH_DOMAIN: &[u8] = b"infrastacks-request-id-v1\n";
/// Response header that carries a base64url receipt (buffered and Direct TLS responses).
pub const RECEIPT_HEADER: &str = "x-infrastacks-attestation-receipt";
pub const MAX_RECEIPT_RECORD_BYTES: usize = 2048;
pub const MAX_PQ_RECEIPT_RECORD_BYTES: usize = 6144;
pub const MAX_RECEIPT_HEADER_BYTES: usize = 4096;
pub const MAX_PQ_RECEIPT_HEADER_BYTES: usize = 8192;
pub const PQ_RECEIPT_SIGNATURE_BYTES: usize = 3309;

/// P-256 group order `n`, big-endian 64-bit limbs.
const P256_N: [u64; 4] = [
    0xFFFF_FFFF_0000_0000,
    0xFFFF_FFFF_FFFF_FFFF,
    0xBCE6_FAAD_A717_9E84,
    0xF3B9_CAC2_FC63_2551,
];
/// `n >> 1`, big-endian 64-bit limbs.
const P256_HALF_N: [u64; 4] = [
    0x7FFF_FFFF_8000_0000,
    0x7FFF_FFFF_FFFF_FFFF,
    0xDE73_7D56_D38B_CF42,
    0x79DC_E561_7E31_92A8,
];

fn limbs(bytes: &[u8]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for (limb, chunk) in out.iter_mut().zip(bytes.chunks_exact(8)) {
        *limb = u64::from_be_bytes(chunk.try_into().expect("8-byte chunk"));
    }
    out
}

fn greater(a: &[u64; 4], b: &[u64; 4]) -> bool {
    for (x, y) in a.iter().zip(b) {
        if x != y {
            return x > y;
        }
    }
    false
}

/// `a - b` for `a >= b`.
fn sub(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut borrow = 0u64;
    for i in (0..4).rev() {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = u64::from(b1 || b2);
    }
    out
}

/// Replace `s` with `n - s` when `s > n/2`, so every signature is canonical low-S.
pub fn normalize_low_s(signature: &mut [u8; 64]) {
    #[cfg(feature = "silex-confidential")]
    {
        if super::silex_ffi::normalize_low_s(signature) {
            return;
        }
    }
    let s = limbs(&signature[32..]);
    if greater(&s, &P256_HALF_N) {
        let low = sub(&P256_N, &s);
        for (i, limb) in low.iter().enumerate() {
            signature[32 + i * 8..40 + i * 8].copy_from_slice(&limb.to_be_bytes());
        }
    }
}

/// True when `0 < r < n` and `0 < s <= n/2`.
pub fn is_canonical_low_s(signature: &[u8; 64]) -> bool {
    #[cfg(feature = "silex-confidential")]
    {
        super::silex_ffi::is_canonical_low_s(signature)
    }
    #[cfg(not(feature = "silex-confidential"))]
    {
        let r = limbs(&signature[..32]);
        let s = limbs(&signature[32..]);
        let zero = [0u64; 4];
        r != zero && greater(&P256_N, &r) && s != zero && !greater(&s, &P256_HALF_N)
    }
}

/// Guardrail outcome recorded in a receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardrailVerdict {
    Allow,
    BlockInput,
    BlockOutput,
    ErrorFailClosed,
    Disabled,
}

impl GuardrailVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::BlockInput => "block_input",
            Self::BlockOutput => "block_output",
            Self::ErrorFailClosed => "error_fail_closed",
            Self::Disabled => "disabled",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        [
            Self::Allow,
            Self::BlockInput,
            Self::BlockOutput,
            Self::ErrorFailClosed,
            Self::Disabled,
        ]
        .into_iter()
        .find(|verdict| verdict.as_str() == value)
    }
}

/// Lowercase hex `SHA-256("infrastacks-request-id-v1\n" || request_id)`.
pub fn compute_request_id_hash(request_id: &str) -> String {
    #[cfg(feature = "silex-confidential")]
    {
        let mut hex_out = [0u8; 64];
        if super::silex_ffi::hash_request_id(request_id.as_bytes(), &mut hex_out) == 0 {
            return String::from_utf8(hex_out.to_vec()).expect("Silex hex output is ASCII");
        }
    }
    let mut input = REQUEST_ID_HASH_DOMAIN.to_vec();
    input.extend_from_slice(request_id.as_bytes());
    hex_lower(&sha256(&input))
}

/// The metadata-only receipt payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReceiptPayload {
    pub request_id_hash: String,
    pub cluster_id: String,
    pub deployment_id: String,
    pub enclave_binding: String,
    pub model_manifest_sha256: String,
    pub guardrail_verdict: GuardrailVerdict,
    /// Present iff `guardrail_verdict != Disabled`.
    pub guardrail_manifest_sha256: Option<String>,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub hpke_encrypted: bool,
    pub timestamp_ms: u64,
}

impl ReceiptPayload {
    fn check(&self) -> anyhow::Result<()> {
        #[cfg(feature = "silex-confidential")]
        {
            let verdict_code = match self.guardrail_verdict {
                GuardrailVerdict::Allow => 0u8,
                GuardrailVerdict::BlockInput => 1u8,
                GuardrailVerdict::BlockOutput => 2u8,
                GuardrailVerdict::ErrorFailClosed => 3u8,
                GuardrailVerdict::Disabled => 4u8,
            };
            match super::silex_ffi::check_payload_invariants(
                verdict_code,
                self.guardrail_manifest_sha256.is_some(),
                self.input_tokens,
                self.output_tokens,
                self.timestamp_ms,
                false,
                false,
            ) {
                0 => {}
                1 | 2 => {
                    anyhow::bail!(
                        "guardrailManifestSha256 is required iff guardrailVerdict is not disabled"
                    );
                }
                _ => {
                    anyhow::bail!("receipt integers must be safe integers");
                }
            }
        }
        #[cfg(not(feature = "silex-confidential"))]
        {
            anyhow::ensure!(
                (self.guardrail_verdict == GuardrailVerdict::Disabled)
                    == self.guardrail_manifest_sha256.is_none(),
                "guardrailManifestSha256 is required iff guardrailVerdict is not disabled"
            );
            const MAX_SAFE: u64 = (1 << 53) - 1;
            anyhow::ensure!(
                self.input_tokens <= MAX_SAFE
                    && self.output_tokens <= MAX_SAFE
                    && self.timestamp_ms > 0
                    && self.timestamp_ms <= MAX_SAFE,
                "receipt integers must be safe integers"
            );
        }
        Ok(())
    }

    /// `(key, value)` pairs; `sorted` gives the canonical signing order.
    fn entries(&self) -> Vec<(&'static str, JsonValue)> {
        let mut entries = vec![
            ("schemaVersion", JsonValue::str(RECEIPT_SCHEMA_VERSION)),
            ("requestIdHash", JsonValue::str(&self.request_id_hash)),
            ("clusterId", JsonValue::str(&self.cluster_id)),
            ("deploymentId", JsonValue::str(&self.deployment_id)),
            ("enclaveBinding", JsonValue::str(&self.enclave_binding)),
            (
                "modelManifestSha256",
                JsonValue::str(&self.model_manifest_sha256),
            ),
            (
                "guardrailVerdict",
                JsonValue::str(self.guardrail_verdict.as_str()),
            ),
            ("inputTokens", JsonValue::Int(self.input_tokens as i64)),
            ("outputTokens", JsonValue::Int(self.output_tokens as i64)),
            ("hpkeEncrypted", JsonValue::Bool(self.hpke_encrypted)),
            ("timestampMs", JsonValue::Int(self.timestamp_ms as i64)),
        ];
        if let Some(manifest) = &self.guardrail_manifest_sha256 {
            entries.push(("guardrailManifestSha256", JsonValue::str(manifest)));
        }
        entries
    }

    /// Key-sorted compact JSON (`canonical_json` in the SDKs).
    pub fn canonical_json(&self) -> String {
        let mut entries = self.entries();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        let mut out = String::from("{");
        for (i, (key, value)) in entries.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_string(key, &mut out);
            out.push(':');
            out.push_str(&value.to_compact());
        }
        out.push('}');
        out
    }

    /// The payload object in wire order.
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(self.entries())
    }
}

/// `"infrastacks-receipt-v1\n" || canonical_json`.
pub fn build_receipt_signing_input(payload: &ReceiptPayload) -> Vec<u8> {
    let mut input = RECEIPT_SIGNING_DOMAIN.to_vec();
    input.extend_from_slice(payload.canonical_json().as_bytes());
    input
}

/// `"infrastacks-receipt-pq-v1\nES256+ML-DSA-65\n" || canonical_json`.
pub fn build_hybrid_receipt_signing_input(payload: &ReceiptPayload) -> Vec<u8> {
    let mut input = RECEIPT_SIGNING_DOMAIN_PQ.to_vec();
    input.extend_from_slice(payload.canonical_json().as_bytes());
    input
}

/// A signed receipt, in wire field order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedReceipt {
    json: JsonValue,
    hybrid: bool,
}

impl SignedReceipt {
    pub fn json(&self) -> &JsonValue {
        &self.json
    }

    pub fn is_hybrid(&self) -> bool {
        self.hybrid
    }

    /// Unpadded base64url of the compact receipt JSON.
    pub fn to_header_value(&self) -> String {
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(self.json.to_compact())
    }
}

/// Commit to the complete signed object, including both hybrid signatures.
pub fn compute_receipt_hash(receipt: &SignedReceipt) -> String {
    fn sort(value: &mut JsonValue) {
        if let JsonValue::Object(fields) = value {
            fields.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            for (_, child) in fields {
                sort(child);
            }
        }
    }
    let mut json = receipt.json.clone();
    sort(&mut json);
    let mut input = RECEIPT_HASH_DOMAIN.to_vec();
    input.extend_from_slice(json.to_compact().as_bytes());
    hex_lower(&sha256(&input))
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ConfidentialMeteringProof {
    pub receipt_hash: String,
    pub request_id_hash: String,
    pub enclave_binding: String,
    pub key_epoch: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub timestamp_ms: u64,
    pub algorithm: String,
    pub signature_base64: String,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum MeteringVerifyError {
    #[error("invalid metering fields")]
    Fields,
    #[error("invalid metering signature")]
    Signature,
    #[error("metering proof does not match receipt")]
    Mismatch,
}

impl ConfidentialMeteringProof {
    fn signing_input(&self) -> Result<Vec<u8>, MeteringVerifyError> {
        if self.timestamp_ms == 0
            || self.algorithm != RECEIPT_ALGORITHM_CLASSICAL
            || [
                &self.receipt_hash,
                &self.request_id_hash,
                &self.enclave_binding,
            ]
            .iter()
            .any(|s| !super::hpke::is_lower_hex(s, 64))
            || [
                self.key_epoch,
                self.input_tokens,
                self.output_tokens,
                self.timestamp_ms,
            ]
            .iter()
            .any(|&n| n > MAX_SAFE_INTEGER as u64)
        {
            return Err(MeteringVerifyError::Fields);
        }
        // Lexicographic order, excluding only signatureBase64.
        let json = JsonValue::object([
            ("algorithm", JsonValue::str(&self.algorithm)),
            ("enclaveBinding", JsonValue::str(&self.enclave_binding)),
            ("inputTokens", JsonValue::Int(self.input_tokens as i64)),
            ("keyEpoch", JsonValue::Int(self.key_epoch as i64)),
            ("outputTokens", JsonValue::Int(self.output_tokens as i64)),
            ("receiptHash", JsonValue::str(&self.receipt_hash)),
            ("requestIdHash", JsonValue::str(&self.request_id_hash)),
            ("timestampMs", JsonValue::Int(self.timestamp_ms as i64)),
        ]);
        let mut input = METERING_SIGNING_DOMAIN.to_vec();
        input.extend_from_slice(json.to_compact().as_bytes());
        Ok(input)
    }
}

fn signed_payload(receipt: &SignedReceipt) -> Result<ReceiptPayload, MeteringVerifyError> {
    receipt
        .json
        .get("payload")
        .and_then(parse_receipt_payload)
        .ok_or(MeteringVerifyError::Fields)
}

pub fn sign_metering_proof(
    signing_key: &EcdsaKeyPair,
    receipt: &SignedReceipt,
    key_epoch: u64,
    timestamp_ms: u64,
) -> anyhow::Result<ConfidentialMeteringProof> {
    let payload = signed_payload(receipt)?;
    let mut proof = ConfidentialMeteringProof {
        receipt_hash: compute_receipt_hash(receipt),
        request_id_hash: payload.request_id_hash,
        enclave_binding: payload.enclave_binding,
        key_epoch,
        input_tokens: payload.input_tokens,
        output_tokens: payload.output_tokens,
        timestamp_ms,
        algorithm: RECEIPT_ALGORITHM_CLASSICAL.into(),
        signature_base64: String::new(),
    };
    let raw = signing_key
        .sign(&SystemRandom::new(), &proof.signing_input()?)
        .map_err(|_| MeteringVerifyError::Signature)?;
    let mut sig: [u8; 64] = raw.as_ref().try_into()?;
    normalize_low_s(&mut sig);
    anyhow::ensure!(is_canonical_low_s(&sig), MeteringVerifyError::Signature);
    proof.signature_base64 = base64::engine::general_purpose::STANDARD.encode(sig);
    Ok(proof)
}

/// Authenticate the proof alone. Use verify_metering_receipt for a supplied receipt.
pub fn verify_metering_proof(
    public_key_sec1: &[u8],
    proof: &ConfidentialMeteringProof,
) -> Result<(), MeteringVerifyError> {
    use aws_lc_rs::signature::{ECDSA_P256_SHA256_FIXED, UnparsedPublicKey};
    let input = proof.signing_input()?;
    if proof.signature_base64.len() != 88 {
        return Err(MeteringVerifyError::Signature);
    }
    let sig: [u8; 64] = decode_base64_strict(&proof.signature_base64)
        .and_then(|s| s.try_into().ok())
        .filter(is_canonical_low_s)
        .ok_or(MeteringVerifyError::Signature)?;
    UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, public_key_sec1)
        .verify(&input, &sig)
        .map_err(|_| MeteringVerifyError::Signature)
}

/// Reconcile an authenticated proof with the exact signed receipt.
pub fn verify_metering_receipt(
    public_key_sec1: &[u8],
    proof: &ConfidentialMeteringProof,
    receipt: &SignedReceipt,
) -> Result<(), MeteringVerifyError> {
    verify_metering_proof(public_key_sec1, proof)?;
    let payload = signed_payload(receipt)?;
    if proof.receipt_hash != compute_receipt_hash(receipt)
        || proof.request_id_hash != payload.request_id_hash
        || proof.enclave_binding != payload.enclave_binding
        || proof.input_tokens != payload.input_tokens
        || proof.output_tokens != payload.output_tokens
        || proof.timestamp_ms != payload.timestamp_ms
    {
        return Err(MeteringVerifyError::Mismatch);
    }
    Ok(())
}

/// Sign `payload`. With an ML-DSA-65 key the receipt is always hybrid
/// `ES256+ML-DSA-65` (both signatures over the hybrid input); otherwise `ES256`.
pub fn sign_receipt(
    payload: &ReceiptPayload,
    ecdsa: &EcdsaKeyPair,
    mldsa: Option<&PqdsaKeyPair>,
) -> anyhow::Result<SignedReceipt> {
    payload.check()?;
    let b64 = &base64::engine::general_purpose::STANDARD;
    let hybrid = mldsa.is_some();
    let input = if hybrid {
        build_hybrid_receipt_signing_input(payload)
    } else {
        build_receipt_signing_input(payload)
    };
    let raw = ecdsa
        .sign(&SystemRandom::new(), &input)
        .map_err(|_| anyhow::anyhow!("ECDSA receipt signing failed"))?;
    let mut signature: [u8; 64] = raw
        .as_ref()
        .try_into()
        .map_err(|_| anyhow::anyhow!("receipt key is not ECDSA_P256_SHA256_FIXED"))?;
    normalize_low_s(&mut signature);
    anyhow::ensure!(
        is_canonical_low_s(&signature),
        "receipt signature is not low-S"
    );

    let mut fields = vec![
        ("payload", payload.to_json()),
        (
            "algorithm",
            JsonValue::str(if hybrid {
                RECEIPT_ALGORITHM_PQ_HYBRID
            } else {
                RECEIPT_ALGORITHM_CLASSICAL
            }),
        ),
        ("signatureBase64", JsonValue::str(b64.encode(signature))),
    ];
    if let Some(mldsa) = mldsa {
        let mut pq_signature = vec![0u8; mldsa.algorithm().signature_len()];
        let len = mldsa
            .sign(&input, &mut pq_signature)
            .map_err(|_| anyhow::anyhow!("ML-DSA-65 receipt signing failed"))?;
        anyhow::ensure!(
            len == PQ_RECEIPT_SIGNATURE_BYTES,
            "ML-DSA-65 signature length"
        );
        pq_signature.truncate(len);
        fields.push((
            "pqSignatureBase64",
            JsonValue::str(b64.encode(pq_signature)),
        ));
    }
    let receipt = SignedReceipt {
        json: JsonValue::object(fields),
        hybrid,
    };
    let (max_record, max_header) = if hybrid {
        (MAX_PQ_RECEIPT_RECORD_BYTES, MAX_PQ_RECEIPT_HEADER_BYTES)
    } else {
        (MAX_RECEIPT_RECORD_BYTES, MAX_RECEIPT_HEADER_BYTES)
    };
    let record = JsonValue::object([
        ("type", JsonValue::str("receipt")),
        ("receipt", receipt.json.clone()),
    ])
    .to_compact();
    anyhow::ensure!(
        record.len() <= max_record,
        "receipt record exceeds {max_record} bytes"
    );
    anyhow::ensure!(
        receipt.to_header_value().len() <= max_header,
        "receipt header exceeds {max_header} bytes"
    );
    Ok(receipt)
}

/// Payload members every receipt carries.
const PAYLOAD_KEYS: [&str; 11] = [
    "schemaVersion",
    "requestIdHash",
    "clusterId",
    "deploymentId",
    "enclaveBinding",
    "modelManifestSha256",
    "guardrailVerdict",
    "inputTokens",
    "outputTokens",
    "hpkeEncrypted",
    "timestampMs",
];
/// The payload member present iff the verdict is not `disabled`.
const PAYLOAD_MANIFEST_KEY: &str = "guardrailManifestSha256";
const CLASSICAL_RECEIPT_KEYS: &[&str] = &["payload", "algorithm", "signatureBase64"];
const HYBRID_RECEIPT_KEYS: &[&str] = &[
    "payload",
    "algorithm",
    "signatureBase64",
    "pqSignatureBase64",
];

/// True when `fields` holds each of `keys` exactly once and nothing else.
fn has_exact_keys(fields: &[(String, JsonValue)], keys: &[&str]) -> bool {
    fields.len() == keys.len()
        && !has_duplicate_keys(fields)
        && fields.iter().all(|(key, _)| keys.contains(&key.as_str()))
}

/// Parse a received receipt payload into typed fields.
///
/// Member order is free. A missing, unknown, repeated, or mistyped member is
/// refused, as is a manifest digest whose presence disagrees with the verdict.
pub fn parse_receipt_payload(value: &JsonValue) -> Option<ReceiptPayload> {
    let fields = value.as_object()?;
    let verdict = GuardrailVerdict::parse(value.get("guardrailVerdict")?.as_str()?)?;
    let mut keys = PAYLOAD_KEYS.to_vec();
    if verdict != GuardrailVerdict::Disabled {
        keys.push(PAYLOAD_MANIFEST_KEY);
    }
    if !has_exact_keys(fields, &keys) {
        return None;
    }
    if value.get("schemaVersion")?.as_str()? != RECEIPT_SCHEMA_VERSION {
        return None;
    }
    let text = |key: &str| value.get(key)?.as_str().map(str::to_string);
    let count = |key: &str| {
        value
            .get(key)?
            .as_i64()
            .filter(|n| (0..=MAX_SAFE_INTEGER).contains(n))
            .map(|n| n as u64)
    };
    let payload = ReceiptPayload {
        request_id_hash: text("requestIdHash")?,
        cluster_id: text("clusterId")?,
        deployment_id: text("deploymentId")?,
        enclave_binding: text("enclaveBinding")?,
        model_manifest_sha256: text("modelManifestSha256")?,
        guardrail_verdict: verdict,
        guardrail_manifest_sha256: match verdict {
            GuardrailVerdict::Disabled => None,
            _ => Some(text(PAYLOAD_MANIFEST_KEY)?),
        },
        input_tokens: count("inputTokens")?,
        output_tokens: count("outputTokens")?,
        hpke_encrypted: value.get("hpkeEncrypted")?.as_bool()?,
        timestamp_ms: count("timestampMs")?,
    };
    payload.check().ok()?;
    Some(payload)
}

/// Verify a receipt the way the SDKs do (signature, low-S, algorithm rule).
/// Used by tests and diagnostics.
///
/// Before any signature check, the receipt must hold exactly the members of
/// its algorithm, and its payload must parse to the typed fields of `payload`.
/// The signing input is built from that validated payload.
pub fn verify_receipt(
    receipt: &JsonValue,
    payload: &ReceiptPayload,
    ec_public_key: &[u8],
    pq_public_key: Option<&[u8]>,
) -> bool {
    use aws_lc_rs::signature::{ECDSA_P256_SHA256_FIXED, ML_DSA_65, UnparsedPublicKey};
    let Some(fields) = receipt.as_object() else {
        return false;
    };
    let hybrid = match receipt.get("algorithm").and_then(JsonValue::as_str) {
        Some(RECEIPT_ALGORITHM_CLASSICAL) => false,
        Some(RECEIPT_ALGORITHM_PQ_HYBRID) => true,
        _ => return false,
    };
    let keys = if hybrid {
        HYBRID_RECEIPT_KEYS
    } else {
        CLASSICAL_RECEIPT_KEYS
    };
    if !has_exact_keys(fields, keys) || pq_public_key.is_some() != hybrid {
        return false;
    }
    let Some(received) = receipt.get("payload").and_then(parse_receipt_payload) else {
        return false;
    };
    if received != *payload {
        return false;
    }
    let input = if hybrid {
        build_hybrid_receipt_signing_input(&received)
    } else {
        build_receipt_signing_input(&received)
    };
    let Some(signature) = receipt
        .get("signatureBase64")
        .and_then(JsonValue::as_str)
        .and_then(decode_base64_strict)
        .and_then(|s| <[u8; 64]>::try_from(s).ok())
    else {
        return false;
    };
    if !is_canonical_low_s(&signature)
        || UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, ec_public_key)
            .verify(&input, &signature)
            .is_err()
    {
        return false;
    }
    match pq_public_key {
        None => true,
        Some(pq) => receipt
            .get("pqSignatureBase64")
            .and_then(JsonValue::as_str)
            .and_then(decode_base64_strict)
            .is_some_and(|sig| {
                UnparsedPublicKey::new(&ML_DSA_65, pq)
                    .verify(&input, &sig)
                    .is_ok()
            }),
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_vectors as tv;
    use super::*;
    use aws_lc_rs::signature::{
        ECDSA_P256_SHA256_FIXED, ECDSA_P256_SHA256_FIXED_SIGNING, KeyPair as _, ML_DSA_65,
        ML_DSA_65_SIGNING, UnparsedPublicKey,
    };

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn metering_proof_authenticates_every_field() {
        let key = EcdsaKeyPair::generate(&ECDSA_P256_SHA256_FIXED_SIGNING).unwrap();
        let public = key.public_key().as_ref();
        let receipt = sign_receipt(&sdk_payload(), &key, None).unwrap();
        assert!(sign_metering_proof(&key, &receipt, 7, 0).is_err());
        let different_time = sign_metering_proof(&key, &receipt, 7, 1234).unwrap();
        assert!(matches!(
            verify_metering_receipt(public, &different_time, &receipt),
            Err(MeteringVerifyError::Mismatch)
        ));
        let proof = sign_metering_proof(&key, &receipt, 7, sdk_payload().timestamp_ms).unwrap();
        let mut zero = proof.clone();
        zero.timestamp_ms = 0;
        assert!(matches!(
            verify_metering_proof(public, &zero),
            Err(MeteringVerifyError::Fields)
        ));
        verify_metering_proof(public, &proof).unwrap();
        verify_metering_receipt(public, &proof, &receipt).unwrap();
        let mut reordered = receipt.clone();
        if let JsonValue::Object(fields) = &mut reordered.json {
            fields.reverse();
            for (_, value) in fields {
                if let JsonValue::Object(payload) = value {
                    payload.reverse();
                }
            }
        }
        assert_eq!(compute_receipt_hash(&reordered), proof.receipt_hash);
        let wrong_key = EcdsaKeyPair::generate(&ECDSA_P256_SHA256_FIXED_SIGNING).unwrap();
        assert!(verify_metering_proof(wrong_key.public_key().as_ref(), &proof).is_err());
        let other = sign_receipt(
            &ReceiptPayload {
                input_tokens: 99,
                ..sdk_payload()
            },
            &key,
            None,
        )
        .unwrap();
        assert!(verify_metering_receipt(public, &proof, &other).is_err());
        let edits: &[fn(&mut ConfidentialMeteringProof)] = &[
            |p| p.input_tokens += 1,
            |p| p.output_tokens += 1,
            |p| p.key_epoch += 1,
            |p| p.timestamp_ms += 1,
            |p| p.receipt_hash = "00".repeat(32),
            |p| p.request_id_hash = "ff".repeat(32),
            |p| p.enclave_binding = "ab".repeat(32),
            |p| p.enclave_binding = "AB".repeat(32),
            |p| p.algorithm = "none".into(),
            |p| p.signature_base64.push(' '),
        ];
        for edit in edits {
            let mut changed = proof.clone();
            edit(&mut changed);
            assert!(verify_metering_proof(public, &changed).is_err());
        }
        let mut high = proof;
        let mut sig = decode_base64_strict(&high.signature_base64).unwrap();
        let reflected = sub(&P256_N, &limbs(&sig[32..]));
        for (chunk, limb) in sig[32..].chunks_exact_mut(8).zip(reflected) {
            chunk.copy_from_slice(&limb.to_be_bytes());
        }
        high.signature_base64 = base64::engine::general_purpose::STANDARD.encode(sig);
        assert!(verify_metering_proof(public, &high).is_err());
    }

    fn sdk_payload() -> ReceiptPayload {
        ReceiptPayload {
            request_id_hash: compute_request_id_hash("0123456789abcdef0123456789abcdef"),
            cluster_id: "cls_1".into(),
            deployment_id: "env_1".into(),
            enclave_binding: "cd".repeat(32),
            model_manifest_sha256: "22".repeat(32),
            guardrail_verdict: GuardrailVerdict::Allow,
            guardrail_manifest_sha256: Some("44".repeat(32)),
            input_tokens: 42,
            output_tokens: 128,
            hpke_encrypted: true,
            timestamp_ms: 1_700_000_000_123,
        }
    }

    #[test]
    fn request_id_hash_and_signing_inputs_match_the_sdk() {
        let payload = sdk_payload();
        assert_eq!(payload.request_id_hash, tv::RECEIPT_REQUEST_ID_HASH);
        assert_eq!(
            String::from_utf8(build_receipt_signing_input(&payload)).unwrap(),
            tv::RECEIPT_CLASSICAL_INPUT
        );
        assert_eq!(
            String::from_utf8(build_hybrid_receipt_signing_input(&payload)).unwrap(),
            tv::RECEIPT_HYBRID_INPUT
        );
    }

    /// Fixed signatures made by the Python SDK test helpers verify here.
    #[test]
    fn sdk_signatures_verify_with_aws_lc() {
        let ec_pub = unhex(tv::RECEIPT_EC_PUB);
        let sig: [u8; 64] = unhex(tv::RECEIPT_CLASSICAL_SIG).try_into().unwrap();
        assert!(is_canonical_low_s(&sig));
        UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, &ec_pub)
            .verify(tv::RECEIPT_CLASSICAL_INPUT.as_bytes(), &sig)
            .unwrap();
        let hybrid_sig = unhex(tv::RECEIPT_HYBRID_EC_SIG);
        UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, &ec_pub)
            .verify(tv::RECEIPT_HYBRID_INPUT.as_bytes(), &hybrid_sig)
            .unwrap();
        // ML-DSA-65 key derived from the same 32-byte seed in both implementations.
        let pq = PqdsaKeyPair::from_seed(&ML_DSA_65_SIGNING, &unhex(tv::RECEIPT_PQ_SEED)).unwrap();
        assert_eq!(
            hex_lower(&sha256(pq.public_key().as_ref())),
            tv::RECEIPT_PQ_PK_SHA256
        );
        let pq_sig = unhex(tv::RECEIPT_PQ_SIG);
        assert_eq!(pq_sig.len(), PQ_RECEIPT_SIGNATURE_BYTES);
        UnparsedPublicKey::new(&ML_DSA_65, pq.public_key().as_ref())
            .verify(tv::RECEIPT_HYBRID_INPUT.as_bytes(), &pq_sig)
            .unwrap();
        let mut tampered = pq_sig.clone();
        tampered[100] ^= 1;
        assert!(
            UnparsedPublicKey::new(&ML_DSA_65, pq.public_key().as_ref())
                .verify(tv::RECEIPT_HYBRID_INPUT.as_bytes(), &tampered)
                .is_err()
        );
    }

    #[test]
    fn classical_receipts_sign_verify_and_are_low_s() {
        let ec = EcdsaKeyPair::generate(&ECDSA_P256_SHA256_FIXED_SIGNING).unwrap();
        let payload = sdk_payload();
        for _ in 0..64 {
            let receipt = sign_receipt(&payload, &ec, None).unwrap();
            assert!(!receipt.is_hybrid());
            assert_eq!(
                receipt.json().get("algorithm").unwrap().as_str(),
                Some("ES256")
            );
            assert!(receipt.json().get("pqSignatureBase64").is_none());
            assert!(verify_receipt(
                receipt.json(),
                &payload,
                ec.public_key().as_ref(),
                None
            ));
            assert!(receipt.to_header_value().len() <= MAX_RECEIPT_HEADER_BYTES);
        }
    }

    #[test]
    fn hybrid_receipts_always_carry_both_signatures() {
        let ec = EcdsaKeyPair::generate(&ECDSA_P256_SHA256_FIXED_SIGNING).unwrap();
        let pq = PqdsaKeyPair::generate(&ML_DSA_65_SIGNING).unwrap();
        let payload = sdk_payload();
        let receipt = sign_receipt(&payload, &ec, Some(&pq)).unwrap();
        assert!(receipt.is_hybrid());
        assert_eq!(
            receipt.json().get("algorithm").unwrap().as_str(),
            Some("ES256+ML-DSA-65")
        );
        let ec_pub = ec.public_key().as_ref();
        let pq_pub = pq.public_key().as_ref();
        assert!(verify_receipt(
            receipt.json(),
            &payload,
            ec_pub,
            Some(pq_pub)
        ));
        // Stripping the PQ half is a downgrade the verifier refuses.
        assert!(!verify_receipt(receipt.json(), &payload, ec_pub, None));
        let header = receipt.to_header_value();
        assert!(header.len() <= MAX_PQ_RECEIPT_HEADER_BYTES);
        assert!(!header.contains('=') && !header.contains('+') && !header.contains('/'));
    }

    #[test]
    fn low_s_normalization_uses_exact_256_bit_arithmetic() {
        let mut n_minus_one = [0u8; 64];
        n_minus_one[..32].copy_from_slice(&[1u8; 32]);
        for (i, limb) in P256_N.iter().enumerate() {
            n_minus_one[32 + i * 8..40 + i * 8].copy_from_slice(&limb.to_be_bytes());
        }
        n_minus_one[63] -= 1;
        assert!(!is_canonical_low_s(&n_minus_one));
        normalize_low_s(&mut n_minus_one);
        let mut one = [0u8; 32];
        one[31] = 1;
        assert_eq!(&n_minus_one[32..], &one);
        assert!(is_canonical_low_s(&n_minus_one));

        // s = n/2 stays; s = n/2 + 1 flips to n/2.
        let mut half = [0u8; 64];
        half[0] = 1;
        for (i, limb) in P256_HALF_N.iter().enumerate() {
            half[32 + i * 8..40 + i * 8].copy_from_slice(&limb.to_be_bytes());
        }
        let before = half;
        normalize_low_s(&mut half);
        assert_eq!(half, before);
        let mut above = before;
        above[63] += 1;
        normalize_low_s(&mut above);
        assert_eq!(above, before);

        // A real high-S signature flipped by hand verifies once normalized.
        let ec = EcdsaKeyPair::generate(&ECDSA_P256_SHA256_FIXED_SIGNING).unwrap();
        let msg = b"low-s";
        let mut sig: [u8; 64] = ec
            .sign(&SystemRandom::new(), msg)
            .unwrap()
            .as_ref()
            .try_into()
            .unwrap();
        normalize_low_s(&mut sig);
        let s = limbs(&sig[32..]);
        let high = sub(&P256_N, &s);
        let mut high_sig = sig;
        for (i, limb) in high.iter().enumerate() {
            high_sig[32 + i * 8..40 + i * 8].copy_from_slice(&limb.to_be_bytes());
        }
        assert!(!is_canonical_low_s(&high_sig));
        let public = UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, ec.public_key().as_ref());
        public.verify(msg, &high_sig).unwrap();
        normalize_low_s(&mut high_sig);
        assert_eq!(high_sig, sig);
        public.verify(msg, &high_sig).unwrap();
    }

    #[test]
    fn guardrail_manifest_presence_follows_the_verdict() {
        let ec = EcdsaKeyPair::generate(&ECDSA_P256_SHA256_FIXED_SIGNING).unwrap();
        let mut disabled = sdk_payload();
        disabled.guardrail_verdict = GuardrailVerdict::Disabled;
        assert!(sign_receipt(&disabled, &ec, None).is_err());
        disabled.guardrail_manifest_sha256 = None;
        let receipt = sign_receipt(&disabled, &ec, None).unwrap();
        assert!(
            receipt
                .json()
                .get("payload")
                .unwrap()
                .get("guardrailManifestSha256")
                .is_none()
        );
        let mut missing = sdk_payload();
        missing.guardrail_manifest_sha256 = None;
        assert!(sign_receipt(&missing, &ec, None).is_err());
    }

    fn with_fields(
        receipt: &JsonValue,
        edit: impl FnOnce(&mut Vec<(String, JsonValue)>),
    ) -> JsonValue {
        let mut fields = receipt.as_object().unwrap().to_vec();
        edit(&mut fields);
        JsonValue::Object(fields)
    }

    fn edit_payload(
        receipt: &JsonValue,
        edit: impl FnOnce(&mut Vec<(String, JsonValue)>),
    ) -> JsonValue {
        with_fields(receipt, |fields| {
            let payload = &mut fields.iter_mut().find(|(k, _)| k == "payload").unwrap().1;
            *payload = with_fields(payload, edit);
        })
    }

    /// Audit A6: every top-level member is signed or refused.
    #[test]
    fn verifier_refuses_unsigned_top_level_members() {
        let ec = EcdsaKeyPair::generate(&ECDSA_P256_SHA256_FIXED_SIGNING).unwrap();
        let pq = PqdsaKeyPair::generate(&ML_DSA_65_SIGNING).unwrap();
        let payload = sdk_payload();
        let ec_pub = ec.public_key().as_ref();
        let classical = sign_receipt(&payload, &ec, None).unwrap();
        let hybrid = sign_receipt(&payload, &ec, Some(&pq)).unwrap();
        let pq_sig = hybrid.json().get("pqSignatureBase64").unwrap().clone();
        for tampered in [
            with_fields(classical.json(), |f| {
                f.push(("pqSignatureBase64".into(), pq_sig.clone()))
            }),
            with_fields(classical.json(), |f| {
                f.push(("note".into(), JsonValue::str("x")))
            }),
            // A built object can repeat a member; the verifier still refuses it.
            with_fields(classical.json(), |f| {
                f.push(("algorithm".into(), JsonValue::str("ES256")))
            }),
            with_fields(classical.json(), |f| f.retain(|(k, _)| k != "payload")),
            JsonValue::str("not an object"),
        ] {
            assert!(!verify_receipt(&tampered, &payload, ec_pub, None));
        }
        let pq_pub = Some(pq.public_key().as_ref());
        let extra = with_fields(hybrid.json(), |f| f.push(("extra".into(), JsonValue::Null)));
        assert!(!verify_receipt(&extra, &payload, ec_pub, pq_pub));
        // Repeated payload members are refused too.
        let repeated = edit_payload(classical.json(), |f| {
            f.push(("clusterId".into(), JsonValue::str("cls_1")))
        });
        assert!(!verify_receipt(&repeated, &payload, ec_pub, None));
        // Non-canonical base64 signatures are refused.
        let padded = with_fields(classical.json(), |f| {
            let sig = &mut f
                .iter_mut()
                .find(|(k, _)| k == "signatureBase64")
                .unwrap()
                .1;
            *sig = JsonValue::str(format!("{} ", sig.as_str().unwrap()));
        });
        assert!(!verify_receipt(&padded, &payload, ec_pub, None));
    }

    /// Audit A7: member order does not change the signed payload.
    #[test]
    fn verifier_accepts_reordered_payload_members_and_compares_typed_values() {
        let ec = EcdsaKeyPair::generate(&ECDSA_P256_SHA256_FIXED_SIGNING).unwrap();
        let pq = PqdsaKeyPair::generate(&ML_DSA_65_SIGNING).unwrap();
        let payload = sdk_payload();
        let ec_pub = ec.public_key().as_ref();
        let pq_pub = pq.public_key().as_ref();
        for (receipt, pq_key) in [
            (sign_receipt(&payload, &ec, None).unwrap(), None),
            (
                sign_receipt(&payload, &ec, Some(&pq)).unwrap(),
                Some(pq_pub),
            ),
        ] {
            let reversed = edit_payload(receipt.json(), |f| f.reverse());
            assert!(verify_receipt(&reversed, &payload, ec_pub, pq_key));
            let reordered_top = with_fields(receipt.json(), |f| f.reverse());
            assert!(verify_receipt(&reordered_top, &payload, ec_pub, pq_key));
            type Fields = Vec<(String, JsonValue)>;
            fn set(f: &mut Fields, key: &str, value: JsonValue) {
                f.iter_mut().find(|(k, _)| k == key).unwrap().1 = value;
            }
            let edits: [fn(&mut Fields); 7] = [
                |f| set(f, "inputTokens", JsonValue::Int(43)),
                |f| f.retain(|(k, _)| k != "outputTokens"),
                |f| f.push(("prompt".into(), JsonValue::str("x"))),
                |f| set(f, "inputTokens", JsonValue::str("42")),
                |f| set(f, "inputTokens", JsonValue::Int(-1)),
                |f| f.retain(|(k, _)| k != "guardrailManifestSha256"),
                |f| set(f, "schemaVersion", JsonValue::str("2")),
            ];
            for edit in edits {
                let tampered = edit_payload(receipt.json(), edit);
                assert!(!verify_receipt(&tampered, &payload, ec_pub, pq_key));
            }
        }
        let parsed = parse_receipt_payload(&payload.to_json()).unwrap();
        assert_eq!(parsed, payload);
    }

    #[test]
    fn receipt_payload_carries_no_content_fields() {
        let keys: Vec<String> = sdk_payload()
            .to_json()
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, _)| k.clone())
            .collect();
        assert_eq!(
            keys,
            [
                "schemaVersion",
                "requestIdHash",
                "clusterId",
                "deploymentId",
                "enclaveBinding",
                "modelManifestSha256",
                "guardrailVerdict",
                "inputTokens",
                "outputTokens",
                "hpkeEncrypted",
                "timestampMs",
                "guardrailManifestSha256",
            ]
        );
    }
}
