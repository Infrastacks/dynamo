// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! RFC 9180 HPKE relay encryption (enclave side).
//!
//! Two suites, both built only on `aws-lc-rs`:
//! - `DHKEM_X25519_HKDF_SHA256_AES_256_GCM` (KEM `0x0020`), `enc` = 32 bytes;
//! - `XWING_HKDF_SHA256_AES_256_GCM` (KEM `0x647a`), `enc = ct_M (1088) || ct_X (32)`,
//!   `ss = SHA3-256(ss_M || ss_X || ct_X || pk_X || "\.//^\")`.
//!
//! The request `info`, AAD, response key derivation, and record layouts match
//! `packages/private-sdk-py/src/infrastacks_private/hpke.py` byte for byte.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use aws_lc_rs::aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey};
use aws_lc_rs::agreement::{self, UnparsedPublicKey};
use aws_lc_rs::constant_time::verify_slices_are_equal;
use aws_lc_rs::digest::{SHA3_256, digest};
use aws_lc_rs::hmac;
use aws_lc_rs::kem::Ciphertext;
use axum::http::{HeaderMap, StatusCode};
use base64::Engine as _;
use zeroize::Zeroizing;

use super::identity::{XWingKey, sha256};
use super::padding::{
    HPKE_MAX_BUCKET_BYTES, HPKE_MAX_STREAM_BUCKET_BYTES, HPKE_MIN_BUCKET_BYTES,
    HPKE_PADDING_HEADER, JsonValue, MAX_SAFE_INTEGER, PaddingPolicy, WireError, is_valid_bucket,
    parse_flat_object, parse_padding_header, parse_strict_object, serialize_record,
    verify_canonical_padding,
};

pub const HPKE_CONTENT_TYPE: &str = "application/vnd.infrastacks.hpke+json";
pub const HPKE_PROTOCOL_VERSION: i64 = 1;
pub const HPKE_SUITE_CLASSICAL_ID: &str = "DHKEM_X25519_HKDF_SHA256_AES_256_GCM";
pub const HPKE_SUITE_PQ_HYBRID_ID: &str = "XWING_HKDF_SHA256_AES_256_GCM";
pub const KEM_SUITE_ID: &[u8] = b"KEM\x00\x20";
pub const HPKE_SUITE_BYTES: &[u8] = b"HPKE\x00\x20\x00\x01\x00\x02";
pub const XWING_HPKE_SUITE_BYTES: &[u8] = b"HPKE\x64\x7a\x00\x01\x00\x02";
pub const XWING_LABEL: &[u8] = b"\x5c\x2e\x2f\x2f\x5e\x5c";
pub const CLASSICAL_ENC_BYTES: usize = 32;
pub const ML_KEM_768_CT_BYTES: usize = 1088;
pub const XWING_ENC_BYTES: usize = ML_KEM_768_CT_BYTES + 32;
pub const RESPONSE_SALT_BYTES: usize = 32;
pub const AEAD_TAG_BYTES: usize = 16;
pub const HPKE_MAX_ENVELOPE_BYTES: usize = 8 * 1024 * 1024;
pub const HPKE_MAX_SSE_LINE_BYTES: usize = 2 * 1024 * 1024;
pub const HPKE_MAX_STREAM_CHUNKS: u64 = 1_000_000;
pub const HPKE_HEADER_VERSION: &str = "x-infrastacks-hpke-version";
pub const HPKE_HEADER_STREAM: &str = "x-infrastacks-hpke-stream";
pub const HPKE_HEADER_KEY_EPOCH: &str = "x-infrastacks-key-epoch";
pub const HPKE_HEADER_ENCLAVE_BINDING: &str = "x-infrastacks-enclave-binding";
pub const HPKE_HEADER_REPLICA_ID: &str = "x-infrastacks-replica-id";

pub fn replica_id(binding: &[u8; 32]) -> String {
    let mut input = b"infrastacks-replica-v1\n".to_vec();
    input.extend_from_slice(binding);
    super::hex_lower(&sha256(&input)[..16])
}

pub const HPKE_REQUEST_ID_HEADER: &str = "x-infrastacks-request-id";
pub const RECEIPT_REQUEST_HEADER: &str = "x-infrastacks-request-receipt";

/// Requests older than this are stale.
pub const REQUEST_MAX_AGE_MS: i64 = 300_000;
/// Requests issued further than this in the future are rejected.
pub const REQUEST_MAX_FUTURE_SKEW_MS: i64 = 60_000;
/// Most live request IDs one replica remembers.
pub const MAX_ENTRIES: usize = 65_536;
pub const REPLAY_CACHE_CAPACITY: usize = MAX_ENTRIES;

/// Inner request headers a client may seal. Everything else is refused.
pub const INNER_HEADER_ALLOWLIST: &[&str] = &[
    "accept",
    RECEIPT_REQUEST_HEADER,
    HPKE_PADDING_HEADER,
    "openai-beta",
    "anthropic-version",
];

/// A rejected relay request: an HTTP status and a fixed error code. Neither
/// carries request content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HpkeReject {
    pub status: StatusCode,
    pub code: &'static str,
}

impl HpkeReject {
    pub const fn new(status: StatusCode, code: &'static str) -> Self {
        Self { status, code }
    }
    const fn bad(code: &'static str) -> Self {
        Self::new(StatusCode::BAD_REQUEST, code)
    }
    const fn unprocessable(code: &'static str) -> Self {
        Self::new(StatusCode::UNPROCESSABLE_ENTITY, code)
    }
}

impl std::fmt::Display for HpkeReject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.code, self.status.as_u16())
    }
}

impl std::error::Error for HpkeReject {}

fn hmac_sha256(key: &[u8], data: &[&[u8]]) -> Zeroizing<[u8; 32]> {
    let key = hmac::Key::new(hmac::HMAC_SHA256, key);
    let mut ctx = hmac::Context::with_key(&key);
    for part in data {
        ctx.update(part);
    }
    let mut out = Zeroizing::new([0u8; 32]);
    out.copy_from_slice(ctx.sign().as_ref());
    out
}

/// RFC 9180 §4 `LabeledExtract` (HKDF-SHA256 extract; an empty salt is 32 zero bytes).
pub fn labeled_extract(
    suite_id: &[u8],
    salt: &[u8],
    label: &[u8],
    ikm: &[u8],
) -> Zeroizing<[u8; 32]> {
    let zero = [0u8; 32];
    let salt = if salt.is_empty() { &zero[..] } else { salt };
    hmac_sha256(salt, &[b"HPKE-v1", suite_id, label, ikm])
}

/// RFC 9180 §4 `LabeledExpand` (HKDF-SHA256 expand).
pub fn labeled_expand(
    suite_id: &[u8],
    prk: &[u8],
    label: &[u8],
    info: &[u8],
    length: usize,
) -> Zeroizing<Vec<u8>> {
    assert!(length <= 255 * 32, "HKDF output length is too large");
    let length_prefix = u16::try_from(length).expect("checked above").to_be_bytes();
    let mut out = Zeroizing::new(Vec::with_capacity(length + 32));
    let mut previous = Zeroizing::new([0u8; 32]);
    let mut counter = 1u8;
    while out.len() < length {
        let prev: &[u8] = if counter == 1 { &[] } else { &previous[..] };
        previous = hmac_sha256(
            prk,
            &[
                prev,
                &length_prefix,
                b"HPKE-v1",
                suite_id,
                label,
                info,
                &[counter],
            ],
        );
        out.extend_from_slice(&previous[..]);
        counter = counter.wrapping_add(1);
    }
    out.truncate(length);
    out
}

/// RFC 9180 §4.1 `ExtractAndExpand` for DHKEM(X25519, HKDF-SHA256).
fn extract_and_expand(dh: &[u8], kem_context: &[u8]) -> Zeroizing<Vec<u8>> {
    let eae_prk = labeled_extract(KEM_SUITE_ID, b"", b"eae_prk", dh);
    labeled_expand(
        KEM_SUITE_ID,
        &eae_prk[..],
        b"shared_secret",
        kem_context,
        32,
    )
}

/// The RFC 9180 base-mode key schedule of one request.
pub struct KeySchedule {
    key: Zeroizing<[u8; 32]>,
    base_nonce: [u8; 12],
    exporter_secret: Zeroizing<[u8; 32]>,
    suite_id: &'static [u8],
}

impl std::fmt::Debug for KeySchedule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeySchedule").finish_non_exhaustive()
    }
}

/// RFC 9180 §5.1 `KeySchedule(mode_base, shared_secret, info)`.
pub fn key_schedule(shared_secret: &[u8], info: &[u8], suite_id: &'static [u8]) -> KeySchedule {
    let psk_id_hash = labeled_extract(suite_id, b"", b"psk_id_hash", b"");
    let info_hash = labeled_extract(suite_id, b"", b"info_hash", info);
    let mut ks_context = Vec::with_capacity(65);
    ks_context.push(0u8);
    ks_context.extend_from_slice(&psk_id_hash[..]);
    ks_context.extend_from_slice(&info_hash[..]);
    let secret = labeled_extract(suite_id, shared_secret, b"secret", b"");
    let mut key = Zeroizing::new([0u8; 32]);
    key.copy_from_slice(&labeled_expand(
        suite_id,
        &secret[..],
        b"key",
        &ks_context,
        32,
    ));
    let mut base_nonce = [0u8; 12];
    base_nonce.copy_from_slice(&labeled_expand(
        suite_id,
        &secret[..],
        b"base_nonce",
        &ks_context,
        12,
    ));
    let mut exporter_secret = Zeroizing::new([0u8; 32]);
    exporter_secret.copy_from_slice(&labeled_expand(
        suite_id,
        &secret[..],
        b"exp",
        &ks_context,
        32,
    ));
    KeySchedule {
        key,
        base_nonce,
        exporter_secret,
        suite_id,
    }
}

/// RFC 9180 `Nonce = base_nonce XOR I2OSP(seq, 12)`.
pub fn xor_nonce(base_nonce: &[u8; 12], seq: u64) -> [u8; 12] {
    let mut out = *base_nonce;
    for (i, byte) in seq.to_be_bytes().iter().enumerate() {
        out[4 + i] ^= byte;
    }
    out
}

fn aes_gcm_seal(key: &[u8], nonce: [u8; 12], aad: &[u8], plaintext: &[u8]) -> Vec<u8> {
    let key = LessSafeKey::new(UnboundKey::new(&AES_256_GCM, key).expect("32-byte key"));
    let mut buf = plaintext.to_vec();
    key.seal_in_place_append_tag(
        Nonce::assume_unique_for_key(nonce),
        Aad::from(aad),
        &mut buf,
    )
    .expect("AES-256-GCM seal of an in-range plaintext");
    buf
}

fn aes_gcm_open(key: &[u8], nonce: [u8; 12], aad: &[u8], ciphertext: &[u8]) -> Option<Vec<u8>> {
    let key = LessSafeKey::new(UnboundKey::new(&AES_256_GCM, key).ok()?);
    let mut buf = ciphertext.to_vec();
    let len = key
        .open_in_place(
            Nonce::assume_unique_for_key(nonce),
            Aad::from(aad),
            &mut buf,
        )
        .ok()?
        .len();
    buf.truncate(len);
    Some(buf)
}

impl KeySchedule {
    /// RFC 9180 §5.3 `Context.Export`.
    pub fn export(&self, exporter_context: &[u8], length: usize) -> Zeroizing<Vec<u8>> {
        labeled_expand(
            self.suite_id,
            &self.exporter_secret[..],
            b"sec",
            exporter_context,
            length,
        )
    }

    /// Open the ciphertext at sequence number `seq`.
    pub fn open(&self, aad: &[u8], ciphertext: &[u8], seq: u64) -> Option<Vec<u8>> {
        aes_gcm_open(
            &self.key[..],
            xor_nonce(&self.base_nonce, seq),
            aad,
            ciphertext,
        )
    }

    /// Seal `plaintext` at sequence number `seq` (sender side; used by tests).
    pub fn seal(&self, aad: &[u8], plaintext: &[u8], seq: u64) -> Vec<u8> {
        aes_gcm_seal(
            &self.key[..],
            xor_nonce(&self.base_nonce, seq),
            aad,
            plaintext,
        )
    }

    pub fn key(&self) -> &[u8; 32] {
        &self.key
    }

    pub fn base_nonce(&self) -> &[u8; 12] {
        &self.base_nonce
    }

    pub fn exporter_secret(&self) -> &[u8; 32] {
        &self.exporter_secret
    }
}

/// Per-response AES-256-GCM `(key, base_nonce)` derived with HPKE `Export`.
pub fn derive_response_keys(
    schedule: &KeySchedule,
    mode: &str,
    response_salt: &[u8; 32],
    request_aad_hash: &[u8; 32],
) -> (Zeroizing<[u8; 32]>, [u8; 12]) {
    let context = |kind: &str| {
        let mut ctx = format!("infrastacks-hpke-v1|{mode}|{kind}|").into_bytes();
        ctx.extend_from_slice(response_salt);
        ctx.extend_from_slice(request_aad_hash);
        ctx
    };
    let mut key = Zeroizing::new([0u8; 32]);
    key.copy_from_slice(&schedule.export(&context("key"), 32));
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&schedule.export(&context("nonce"), 12));
    (key, nonce)
}

/// X25519 with the all-zero (low-order) output rejected.
fn x25519(
    private_key: &agreement::PrivateKey,
    peer: &[u8],
) -> Result<Zeroizing<[u8; 32]>, HpkeReject> {
    if peer.len() != 32 {
        return Err(HpkeReject::bad("hpke_bad_enc"));
    }
    let shared = agreement::agree(
        private_key,
        UnparsedPublicKey::new(&agreement::X25519, peer),
        HpkeReject::bad("hpke_low_order_point"),
        |secret| {
            let mut out = Zeroizing::new([0u8; 32]);
            out.copy_from_slice(secret);
            Ok(out)
        },
    )?;
    if shared[..] == [0u8; 32] {
        return Err(HpkeReject::bad("hpke_low_order_point"));
    }
    Ok(shared)
}

/// RFC 9180 classical `SetupBaseR`.
pub fn setup_base_r(
    enc: &[u8],
    private_key: &agreement::PrivateKey,
    public_key: &[u8; 32],
    info: &[u8],
) -> Result<KeySchedule, HpkeReject> {
    if enc.len() != CLASSICAL_ENC_BYTES {
        return Err(HpkeReject::bad("hpke_bad_enc"));
    }
    let dh = x25519(private_key, enc)?;
    let mut kem_context = Vec::with_capacity(64);
    kem_context.extend_from_slice(enc);
    kem_context.extend_from_slice(public_key);
    let shared_secret = extract_and_expand(&dh[..], &kem_context);
    Ok(key_schedule(&shared_secret, info, HPKE_SUITE_BYTES))
}

/// X-Wing decapsulation: the 32-byte shared secret for `enc`.
pub fn xwing_decapsulate(enc: &[u8], key: &XWingKey) -> Result<Zeroizing<[u8; 32]>, HpkeReject> {
    if enc.len() != XWING_ENC_BYTES {
        return Err(HpkeReject::bad("hpke_bad_enc"));
    }
    let (ct_m, ct_x) = enc.split_at(ML_KEM_768_CT_BYTES);
    // Check the classical half first: a low-order ct_X fails before ML-KEM work.
    let ss_x = x25519(key.x25519_private_key(), ct_x)?;
    let ss_m = key
        .decapsulation_key()
        .decapsulate(Ciphertext::from(ct_m))
        .map_err(|_| HpkeReject::bad("hpke_bad_enc"))?;
    let mut input = Zeroizing::new(Vec::with_capacity(32 + 32 + 32 + 32 + XWING_LABEL.len()));
    input.extend_from_slice(ss_m.as_ref());
    input.extend_from_slice(&ss_x[..]);
    input.extend_from_slice(ct_x);
    input.extend_from_slice(key.x25519_public_key());
    input.extend_from_slice(XWING_LABEL);
    let mut ss = Zeroizing::new([0u8; 32]);
    ss.copy_from_slice(digest(&SHA3_256, &input).as_ref());
    Ok(ss)
}

/// X-Wing `SetupBaseR` (`suite_id = 48504b45647a00010002`).
pub fn setup_xwing_base_r(
    enc: &[u8],
    key: &XWingKey,
    info: &[u8],
) -> Result<KeySchedule, HpkeReject> {
    let ss = xwing_decapsulate(enc, key)?;
    Ok(key_schedule(&ss[..], info, XWING_HPKE_SUITE_BYTES))
}

/// `"infrastacks-hpke-v1|" || enclave_binding_hex_lower`.
pub fn build_info(enclave_binding_hex: &str) -> Vec<u8> {
    format!("infrastacks-hpke-v1|{enclave_binding_hex}").into_bytes()
}

fn encode_length_prefixed(fields: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    for field in fields {
        out.extend_from_slice(&(field.len() as u32).to_be_bytes());
        out.extend_from_slice(field);
    }
    out
}

/// Validate a deployment-relative request path exactly like `canonicalize_path` in the SDKs.
pub fn canonicalize_path(path: &str) -> Option<&str> {
    let bytes = path.as_bytes();
    if bytes.first() != Some(&b'/')
        || !bytes.iter().all(|b| (0x21..=0x7e).contains(b))
        || path.contains(['\\', '?', '#'])
        || path.contains("//")
    {
        return None;
    }
    for segment in path.split('/') {
        let raw = segment.as_bytes();
        let mut decoded = Vec::with_capacity(raw.len());
        let mut i = 0;
        while i < raw.len() {
            if raw[i] == b'%' {
                let hex = raw.get(i + 1..i + 3)?;
                let text = std::str::from_utf8(hex).ok()?;
                if !text.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return None;
                }
                decoded.push(u8::from_str_radix(text, 16).ok()?);
                i += 3;
            } else {
                decoded.push(raw[i]);
                i += 1;
            }
        }
        let decoded = std::str::from_utf8(&decoded).ok()?;
        if decoded == "." || decoded == ".." || decoded.contains(['/', '\\']) {
            return None;
        }
    }
    Some(path)
}

/// Length-prefixed request AAD.
pub fn build_request_aad(
    deployment_id: &str,
    method: &str,
    path: &str,
    stream: bool,
    request_id: &str,
    enclave_binding_hex: &str,
) -> Vec<u8> {
    let method = method.to_ascii_uppercase();
    encode_length_prefixed(&[
        b"infrastacks-hpke-v1:req",
        deployment_id.as_bytes(),
        method.as_bytes(),
        path.as_bytes(),
        if stream { b"1" } else { b"0" },
        request_id.as_bytes(),
        enclave_binding_hex.as_bytes(),
    ])
}

/// Buffered response AAD.
pub fn build_buffered_response_aad(
    enclave_binding_hex: &str,
    request_id: &str,
    response_salt: &[u8; 32],
    request_aad_hash: &[u8; 32],
) -> Vec<u8> {
    let mut aad = encode_length_prefixed(&[
        b"infrastacks-hpke-v1:resp:buffered",
        enclave_binding_hex.as_bytes(),
        request_id.as_bytes(),
    ]);
    aad.extend_from_slice(response_salt);
    aad.extend_from_slice(request_aad_hash);
    aad
}

/// Streaming SSE chunk AAD.
pub fn build_stream_chunk_aad(
    enclave_binding_hex: &str,
    request_id: &str,
    seq: u64,
    final_record: bool,
    response_salt: &[u8; 32],
    request_aad_hash: &[u8; 32],
) -> Vec<u8> {
    let seq = seq.to_string();
    let mut aad = encode_length_prefixed(&[
        b"infrastacks-hpke-v1:resp:stream",
        enclave_binding_hex.as_bytes(),
        request_id.as_bytes(),
        seq.as_bytes(),
        if final_record { b"1" } else { b"0" },
    ]);
    aad.extend_from_slice(response_salt);
    aad.extend_from_slice(request_aad_hash);
    aad
}

fn b64() -> &'static base64::engine::GeneralPurpose {
    &base64::engine::general_purpose::STANDARD
}

/// Strict canonical standard padded base64.
pub fn decode_base64_strict(value: &str) -> Option<Vec<u8>> {
    if value.is_empty() || !value.len().is_multiple_of(4) {
        return None;
    }
    let decoded = b64().decode(value).ok()?;
    (b64().encode(&decoded) == value).then_some(decoded)
}

pub(super) fn is_lower_hex(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The media type of a `Content-Type` value: lowercase, parameters dropped.
fn media_type(value: &str) -> String {
    value
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
}

/// True when `content_type` names the HPKE envelope media type, with at most a
/// `charset=utf-8` parameter.
pub fn is_hpke_content_type(content_type: &str) -> bool {
    let mut parts = content_type.split(';');
    let media = parts.next().unwrap_or_default().trim();
    if !media.eq_ignore_ascii_case(HPKE_CONTENT_TYPE) {
        return false;
    }
    match (parts.next(), parts.next()) {
        (None, _) => true,
        (Some(param), None) => {
            let param = param.trim();
            param.eq_ignore_ascii_case("charset=utf-8")
                || param.eq_ignore_ascii_case("charset=\"utf-8\"")
        }
        _ => false,
    }
}

/// True when the request carries any HPKE marker (media type or HPKE header).
pub fn looks_like_hpke(headers: &HeaderMap) -> bool {
    headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| media_type(ct) == HPKE_CONTENT_TYPE)
        || headers.contains_key(HPKE_HEADER_VERSION)
        || headers.contains_key(HPKE_HEADER_STREAM)
}

fn single<'a>(headers: &'a HeaderMap, name: &str) -> Result<Option<&'a str>, HpkeReject> {
    let mut values = headers.get_all(name).iter();
    let Some(first) = values.next() else {
        return Ok(None);
    };
    if values.next().is_some() {
        return Err(HpkeReject::bad("hpke_repeated_header"));
    }
    first
        .to_str()
        .map(Some)
        .map_err(|_| HpkeReject::bad("hpke_bad_header"))
}

/// Outer transport facts of an HPKE request.
#[derive(Debug, Clone)]
pub struct OuterRequest<'a> {
    pub method: &'a str,
    pub path: &'a str,
    pub stream: bool,
    pub request_id_header: Option<&'a str>,
    pub padding_header: Option<&'a str>,
}

/// Check the outer HPKE headers. Returns `(stream, request_id_header, padding_header)`.
pub fn check_outer_headers(
    headers: &HeaderMap,
) -> Result<(bool, Option<&str>, Option<&str>), HpkeReject> {
    let content_type = single(headers, axum::http::header::CONTENT_TYPE.as_str())?.ok_or(
        HpkeReject::new(StatusCode::UNSUPPORTED_MEDIA_TYPE, "hpke_content_type"),
    )?;
    if !is_hpke_content_type(content_type) {
        return Err(HpkeReject::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "hpke_content_type",
        ));
    }
    if single(headers, HPKE_HEADER_VERSION)? != Some("1") {
        return Err(HpkeReject::bad("hpke_version"));
    }
    let stream = match single(headers, HPKE_HEADER_STREAM)? {
        None | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err(HpkeReject::bad("hpke_stream_header")),
    };
    Ok((
        stream,
        single(headers, HPKE_REQUEST_ID_HEADER)?,
        single(headers, HPKE_PADDING_HEADER)?,
    ))
}

/// The recipient keys and bindings a replica opens requests with.
pub struct OpenConfig<'a> {
    pub enclave_binding_hex: &'a str,
    pub deployment_id: &'a str,
    pub classical_private_key: &'a agreement::PrivateKey,
    pub classical_public_key: &'a [u8; 32],
    pub xwing_key: Option<&'a XWingKey>,
    pub require_pq: bool,
    pub now_ms: i64,
}

/// HPKE suite of an opened request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HpkeSuite {
    Classical,
    XWing,
}

/// An authenticated, fresh, decrypted relay request.
///
/// `Debug` prints only the suite and the stream flag: the body and the inner
/// header values are confidential.
pub struct OpenedRequest {
    pub suite: HpkeSuite,
    pub request_id: String,
    pub issued_at_ms: i64,
    pub method: String,
    pub path: String,
    pub stream: bool,
    pub body: String,
    /// Allowlisted inner headers, names lowercased.
    pub headers: Vec<(String, String)>,
    pub padding: Option<PaddingPolicy>,
    pub request_aad_hash: [u8; 32],
    pub schedule: KeySchedule,
}

impl std::fmt::Debug for OpenedRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenedRequest")
            .field("suite", &self.suite)
            .field("stream", &self.stream)
            .finish_non_exhaustive()
    }
}

impl OpenedRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

const OUTER_FIELDS: &[&str] = &[
    "version",
    "suite",
    "enclaveBinding",
    "requestId",
    "enc",
    "ciphertext",
];
const INNER_REQUIRED: &[&str] = &[
    "version",
    "requestId",
    "issuedAtMs",
    "deploymentId",
    "method",
    "path",
    "stream",
    "body",
];
const INNER_OPTIONAL: &[&str] = &["headers", "pad"];

fn require_exact_keys(
    value: &JsonValue,
    required: &[&str],
    optional: &[&str],
    code: &'static str,
) -> Result<(), HpkeReject> {
    let fields = value.as_object().ok_or(HpkeReject::bad(code))?;
    if fields
        .iter()
        .any(|(k, _)| !required.contains(&k.as_str()) && !optional.contains(&k.as_str()))
    {
        return Err(HpkeReject::bad(code));
    }
    if required.iter().any(|k| value.get(k).is_none()) {
        return Err(HpkeReject::bad(code));
    }
    Ok(())
}

fn str_field<'a>(
    value: &'a JsonValue,
    key: &str,
    code: &'static str,
) -> Result<&'a str, HpkeReject> {
    value
        .get(key)
        .and_then(JsonValue::as_str)
        .ok_or(HpkeReject::bad(code))
}

/// Unseal and authenticate one relay request envelope.
///
/// Checks, in order: size, outer schema, binding (constant-time), suite policy,
/// decryption under the outer method, path, stream flag, and deployment ID,
/// inner schema and its match to the outer request, the inner header
/// allowlist, the padding policy, and freshness. Replay is checked by the caller.
pub fn open_request(
    envelope: &[u8],
    outer: &OuterRequest<'_>,
    config: &OpenConfig<'_>,
) -> Result<OpenedRequest, HpkeReject> {
    open_parsed(parse_envelope(envelope)?, outer, config)
}

/// Validate the outer schema once, before selecting a recipient key.
pub(super) struct ParsedEnvelope {
    env: JsonValue,
    suite: HpkeSuite,
    pub binding: String,
}

pub(super) fn parse_envelope(envelope: &[u8]) -> Result<ParsedEnvelope, HpkeReject> {
    if envelope.len() > HPKE_MAX_ENVELOPE_BYTES {
        return Err(HpkeReject::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "hpke_envelope_too_large",
        ));
    }
    let env = parse_flat_object(envelope, OUTER_FIELDS)
        .map_err(|_| HpkeReject::bad("hpke_bad_envelope"))?;
    require_exact_keys(&env, OUTER_FIELDS, &[], "hpke_bad_envelope")?;
    if env.get("version").and_then(JsonValue::as_i64) != Some(HPKE_PROTOCOL_VERSION) {
        return Err(HpkeReject::bad("hpke_version"));
    }
    let suite = match str_field(&env, "suite", "hpke_bad_envelope")? {
        HPKE_SUITE_CLASSICAL_ID => HpkeSuite::Classical,
        HPKE_SUITE_PQ_HYBRID_ID => HpkeSuite::XWing,
        _ => return Err(HpkeReject::unprocessable("hpke_unsupported_suite")),
    };
    let binding = str_field(&env, "enclaveBinding", "hpke_bad_envelope")?;
    if binding.len() != 64 || !binding.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(HpkeReject::bad("hpke_bad_envelope"));
    }
    Ok(ParsedEnvelope {
        binding: binding.to_ascii_lowercase(),
        env,
        suite,
    })
}

pub(super) fn open_parsed(
    parsed: ParsedEnvelope,
    outer: &OuterRequest<'_>,
    config: &OpenConfig<'_>,
) -> Result<OpenedRequest, HpkeReject> {
    let ParsedEnvelope {
        env,
        suite,
        binding,
    } = parsed;
    if verify_slices_are_equal(binding.as_bytes(), config.enclave_binding_hex.as_bytes()).is_err() {
        return Err(HpkeReject::new(
            StatusCode::CONFLICT,
            "enclave_binding_mismatch",
        ));
    }
    let request_id = str_field(&env, "requestId", "hpke_bad_envelope")?;
    if !is_lower_hex(request_id, 32) {
        return Err(HpkeReject::bad("hpke_bad_request_id"));
    }
    if outer.request_id_header.is_some_and(|id| id != request_id) {
        return Err(HpkeReject::bad("hpke_request_id_mismatch"));
    }
    if config.require_pq && suite != HpkeSuite::XWing {
        return Err(HpkeReject::unprocessable("pq_hpke_required"));
    }
    let enc = decode_base64_strict(str_field(&env, "enc", "hpke_bad_envelope")?)
        .ok_or(HpkeReject::bad("hpke_bad_envelope"))?;
    let ciphertext = decode_base64_strict(str_field(&env, "ciphertext", "hpke_bad_envelope")?)
        .ok_or(HpkeReject::bad("hpke_bad_envelope"))?;
    let path = canonicalize_path(outer.path).ok_or(HpkeReject::bad("hpke_bad_path"))?;
    let method = outer.method.to_ascii_uppercase();

    let info = build_info(config.enclave_binding_hex);
    let schedule = match suite {
        HpkeSuite::Classical => setup_base_r(
            &enc,
            config.classical_private_key,
            config.classical_public_key,
            &info,
        )?,
        HpkeSuite::XWing => {
            let key = config
                .xwing_key
                .ok_or(HpkeReject::unprocessable("hpke_unsupported_suite"))?;
            setup_xwing_base_r(&enc, key, &info)?
        }
    };
    let aad = build_request_aad(
        config.deployment_id,
        &method,
        path,
        outer.stream,
        request_id,
        config.enclave_binding_hex,
    );
    let plaintext = Zeroizing::new(
        schedule
            .open(&aad, &ciphertext, 0)
            .ok_or(HpkeReject::bad("hpke_decrypt_failed"))?,
    );

    let inner = parse_strict_object(&plaintext).map_err(|_| HpkeReject::bad("hpke_bad_inner"))?;
    require_exact_keys(&inner, INNER_REQUIRED, INNER_OPTIONAL, "hpke_bad_inner")?;
    if inner.get("version").and_then(JsonValue::as_i64) != Some(HPKE_PROTOCOL_VERSION) {
        return Err(HpkeReject::bad("hpke_version"));
    }
    let checks = [
        str_field(&inner, "requestId", "hpke_bad_inner")? == request_id,
        str_field(&inner, "deploymentId", "hpke_bad_inner")? == config.deployment_id,
        str_field(&inner, "method", "hpke_bad_inner")? == method,
        str_field(&inner, "path", "hpke_bad_inner")? == path,
        inner.get("stream").and_then(JsonValue::as_bool) == Some(outer.stream),
    ];
    if checks.contains(&false) {
        return Err(HpkeReject::bad("hpke_inner_mismatch"));
    }
    let issued_at_ms = inner
        .get("issuedAtMs")
        .and_then(JsonValue::as_i64)
        .filter(|ms| (-MAX_SAFE_INTEGER..=MAX_SAFE_INTEGER).contains(ms))
        .ok_or(HpkeReject::bad("hpke_bad_inner"))?;
    let body = str_field(&inner, "body", "hpke_bad_inner")?.to_string();

    let mut headers: Vec<(String, String)> = Vec::new();
    if let Some(raw) = inner.get("headers") {
        let fields = raw.as_object().ok_or(HpkeReject::bad("hpke_bad_inner"))?;
        for (name, value) in fields {
            let value = value.as_str().ok_or(HpkeReject::bad("hpke_bad_inner"))?;
            let lower = name.to_ascii_lowercase();
            if !INNER_HEADER_ALLOWLIST.contains(&lower.as_str()) {
                return Err(HpkeReject::unprocessable("inner_header_not_allowed"));
            }
            if headers.iter().any(|(k, _)| *k == lower)
                || axum::http::HeaderValue::from_str(value).is_err()
            {
                return Err(HpkeReject::unprocessable("inner_header_not_allowed"));
            }
            headers.push((lower, value.to_string()));
        }
    }
    let inner_padding = headers
        .iter()
        .find(|(k, _)| k == HPKE_PADDING_HEADER)
        .map(|(_, v)| v.as_str());
    if let (Some(inner_value), Some(outer_value)) = (inner_padding, outer.padding_header)
        && inner_value != outer_value
    {
        return Err(HpkeReject::unprocessable("padding_policy_mismatch"));
    }
    let padding = match inner_padding.or(outer.padding_header) {
        Some(raw) => {
            Some(parse_padding_header(raw).ok_or(HpkeReject::unprocessable("bad_padding_policy"))?)
        }
        None => None,
    };
    if let Some(policy) = padding
        && outer.stream
        && policy.res_bucket_bytes > HPKE_MAX_STREAM_BUCKET_BYTES
    {
        return Err(HpkeReject::unprocessable("bad_padding_policy"));
    }
    verify_canonical_padding(&plaintext, &inner, padding.map(|p| p.req_bucket_bytes))
        .map_err(|_: WireError| HpkeReject::bad("hpke_bad_padding"))?;

    if config.now_ms > issued_at_ms.saturating_add(REQUEST_MAX_AGE_MS)
        || issued_at_ms > config.now_ms.saturating_add(REQUEST_MAX_FUTURE_SKEW_MS)
    {
        return Err(HpkeReject::bad("hpke_stale_request"));
    }

    Ok(OpenedRequest {
        suite,
        request_id: request_id.to_string(),
        issued_at_ms,
        method,
        path: path.to_string(),
        stream: outer.stream,
        body,
        headers,
        padding,
        request_aad_hash: sha256(&aad),
        schedule,
    })
}

/// Outcome of a refused replay check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayError {
    /// The request ID is live in the cache (`409`).
    Duplicate,
    /// The cache holds only live entries (`503`).
    AtCapacity,
    /// The shared store could not confirm a reservation (503).
    Unavailable,
    /// The request is stale against the replica's time high-water mark (`400`).
    Stale,
}

impl ReplayError {
    pub fn reject(self) -> HpkeReject {
        match self {
            Self::Duplicate => HpkeReject::new(StatusCode::CONFLICT, "hpke_replay"),
            Self::AtCapacity => {
                HpkeReject::new(StatusCode::SERVICE_UNAVAILABLE, "hpke_replay_cache_full")
            }
            Self::Unavailable => HpkeReject::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "hpke_replay_store_unavailable",
            ),
            Self::Stale => HpkeReject::bad("hpke_stale_request"),
        }
    }
}

/// Implementations must atomically check freshness, reject duplicates and reserve.
/// The timestamped variant preserves the authenticated issue time across rollback.
pub trait ReplayStore: Send + Sync + std::fmt::Debug {
    fn reserve_scoped(
        &self,
        scope: &[u8; 32],
        request_id: &str,
        now_ms: i64,
    ) -> Result<(), ReplayError>;
    fn reserve_scoped_at(
        &self,
        scope: &[u8; 32],
        request_id: &str,
        issued_at_ms: i64,
        now_ms: i64,
    ) -> Result<(), ReplayError>;
}

/// Asynchronous replay admission for local and shared stores.
#[async_trait::async_trait]
pub trait AsyncReplayStore: Send + Sync {
    async fn reserve_scoped(
        &self,
        scope: &[u8; 32],
        request_id: &str,
        now_ms: i64,
    ) -> Result<(), ReplayError>;
    async fn reserve_scoped_at(
        &self,
        scope: &[u8; 32],
        request_id: &str,
        issued_at_ms: i64,
        now_ms: i64,
    ) -> Result<(), ReplayError>;
}

type ReplayKey = ([u8; 32], String);

/// Replay state guarded by one lock.
#[derive(Debug, Default)]
struct ReplayEntries {
    /// Request ID to inclusive expiry.
    by_id: HashMap<ReplayKey, i64>,
    /// The same entries ordered by expiry; the first is the earliest.
    by_expiry: BTreeSet<(i64, ReplayKey)>,
    /// The largest `now_ms` seen. It never decreases, so a clock rollback
    /// cannot make an evicted request fresh again.
    high_water_ms: i64,
    anchor: Option<std::time::Instant>,
}

impl ReplayEntries {
    // Project all expiry deadlines onto one monotonic timeline. During rollback
    // advance freshness and eviction together, even if the wall clock stops.
    fn projected(&self, now: std::time::Instant) -> i64 {
        let anchor = self.anchor.unwrap_or(now);
        let elapsed = now.duration_since(anchor).as_millis().min(i64::MAX as u128) as i64;
        self.high_water_ms.saturating_add(elapsed)
    }

    fn advance(&mut self, wall_ms: i64) -> i64 {
        let now = std::time::Instant::now();
        let projected = self.projected(now);
        let anchor = self.anchor.get_or_insert(now);
        if wall_ms > projected {
            self.high_water_ms = wall_ms;
            *anchor = now;
            wall_ms
        } else {
            projected
        }
    }

    fn check(&self, key: &ReplayKey, issued_at_ms: i64, now_ms: i64) -> Result<(), ReplayError> {
        if self.by_id.get(key).is_some_and(|expiry| *expiry >= now_ms) {
            return Err(ReplayError::Duplicate);
        }
        if now_ms > issued_at_ms.saturating_add(REQUEST_MAX_AGE_MS)
            || issued_at_ms > now_ms.saturating_add(REQUEST_MAX_FUTURE_SKEW_MS)
        {
            return Err(ReplayError::Stale);
        }
        Ok(())
    }

    /// Remove every entry whose expiry is before `now_ms`. The expiry itself is still live.
    fn prune(&mut self, now_ms: i64) {
        while let Some((expiry, _)) = self.by_expiry.first()
            && *expiry < now_ms
        {
            if let Some((_, id)) = self.by_expiry.pop_first() {
                self.by_id.remove(&id);
            }
        }
    }
}

/// Per-replica replay cache of authenticated request IDs.
///
/// One guard covers all active enclave bindings. An entry lives until
/// `issuedAtMs + 300_000 + 60_000` inclusive, so a request stays unreplayable
/// for as long as it is fresh. Live entries are never evicted. Freshness and
/// eviction use a nondecreasing time high-water mark, so a backward clock step
/// cannot readmit an evicted request. A full cache refuses a new ID in
/// `O(log n)` while its earliest entry is live.
pub struct ReplayGuard {
    // Additional reservation required for async admission. The synchronous API remains local.
    pub(super) shared_store: Option<Arc<dyn AsyncReplayStore>>,
    capacity: usize,
    entries: Mutex<ReplayEntries>,
}

impl std::fmt::Debug for ReplayGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReplayGuard")
            .field("capacity", &self.capacity)
            .field("shared", &self.shared_store.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for ReplayGuard {
    fn default() -> Self {
        Self::with_capacity(REPLAY_CACHE_CAPACITY)
    }
}

fn expiry_of(issued_at_ms: i64) -> i64 {
    issued_at_ms
        .saturating_add(REQUEST_MAX_AGE_MS)
        .saturating_add(REQUEST_MAX_FUTURE_SKEW_MS)
}

impl ReplayGuard {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            shared_store: None,
            capacity: capacity.min(MAX_ENTRIES),
            entries: Mutex::new(ReplayEntries::default()),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ReplayEntries> {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Atomically check freshness and record `request_id`.
    ///
    /// Under the lock, `now_ms` is raised to the high-water mark, and the
    /// final freshness check and the eviction both use that time.
    pub fn check_and_insert(
        &self,
        request_id: &str,
        issued_at_ms: i64,
        now_ms: i64,
    ) -> Result<(), ReplayError> {
        self.reserve_scoped_at(&[0; 32], request_id, issued_at_ms, now_ms)
    }

    /// Direct TLS has no authenticated binding. Keep its scope across rotations.
    pub fn reserve(&self, request_id: &str, now_ms: i64) -> Result<(), ReplayError> {
        self.reserve_scoped(&[0; 32], request_id, now_ms)
    }

    pub fn reserve_scoped(
        &self,
        scope: &[u8; 32],
        request_id: &str,
        now_ms: i64,
    ) -> Result<(), ReplayError> {
        self.admit(scope, request_id, None, now_ms)
    }

    /// Reserve an authenticated request in the local cache.
    pub fn reserve_scoped_at(
        &self,
        scope: &[u8; 32],
        request_id: &str,
        issued_at_ms: i64,
        now_ms: i64,
    ) -> Result<(), ReplayError> {
        self.admit(scope, request_id, Some(issued_at_ms), now_ms)
    }

    // Read only. Release the lock before shared I/O and recheck at commit.
    fn check_scoped_at(
        &self,
        scope: &[u8; 32],
        request_id: &str,
        issued: Option<i64>,
        wall_ms: i64,
    ) -> Result<(), ReplayError> {
        let key = (*scope, request_id.to_owned());
        let entries = self.lock();
        let now_ms = wall_ms.max(entries.projected(std::time::Instant::now()));
        entries.check(&key, issued.unwrap_or(now_ms), now_ms)
    }

    fn admit(
        &self,
        scope: &[u8; 32],
        request_id: &str,
        issued: Option<i64>,
        wall_ms: i64,
    ) -> Result<(), ReplayError> {
        let key = (*scope, request_id.to_owned());
        let mut entries = self.lock();
        let now_ms = entries.advance(wall_ms);
        let issued_at_ms = issued.unwrap_or(now_ms);
        entries.prune(now_ms);
        entries.check(&key, issued_at_ms, now_ms)?;
        // After the prune, every entry is live: a full cache refuses at once.
        if entries.by_id.len() >= self.capacity {
            return Err(ReplayError::AtCapacity);
        }
        let expiry = expiry_of(issued_at_ms);
        entries.by_id.insert(key.clone(), expiry);
        entries.by_expiry.insert((expiry, key));
        Ok(())
    }

    /// The earliest live expiry, when the cache holds any entry.
    pub fn earliest_expiry_ms(&self) -> Option<i64> {
        self.lock().by_expiry.first().map(|(expiry, _)| *expiry)
    }

    pub fn len(&self) -> usize {
        self.lock().by_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl ReplayStore for ReplayGuard {
    fn reserve_scoped(
        &self,
        scope: &[u8; 32],
        request_id: &str,
        now_ms: i64,
    ) -> Result<(), ReplayError> {
        ReplayGuard::reserve_scoped(self, scope, request_id, now_ms)
    }
    fn reserve_scoped_at(
        &self,
        scope: &[u8; 32],
        request_id: &str,
        issued_at_ms: i64,
        now_ms: i64,
    ) -> Result<(), ReplayError> {
        ReplayGuard::reserve_scoped_at(self, scope, request_id, issued_at_ms, now_ms)
    }
}

#[async_trait::async_trait]
impl AsyncReplayStore for ReplayGuard {
    async fn reserve_scoped(
        &self,
        scope: &[u8; 32],
        request_id: &str,
        now_ms: i64,
    ) -> Result<(), ReplayError> {
        if let Some(shared) = &self.shared_store {
            self.check_scoped_at(scope, request_id, None, now_ms)?;
            shared.reserve_scoped(scope, request_id, now_ms).await?;
        }
        ReplayGuard::reserve_scoped(self, scope, request_id, now_ms)
    }
    async fn reserve_scoped_at(
        &self,
        scope: &[u8; 32],
        request_id: &str,
        issued_at_ms: i64,
        now_ms: i64,
    ) -> Result<(), ReplayError> {
        if let Some(shared) = &self.shared_store {
            self.check_scoped_at(scope, request_id, Some(issued_at_ms), now_ms)?;
            shared
                .reserve_scoped_at(scope, request_id, issued_at_ms, now_ms)
                .await?;
        }
        ReplayGuard::reserve_scoped_at(self, scope, request_id, issued_at_ms, now_ms)
    }
}

/// A fresh random 32-byte response salt.
pub fn fresh_response_salt() -> [u8; 32] {
    let mut salt = [0u8; 32];
    aws_lc_rs::rand::fill(&mut salt).expect("system RNG");
    salt
}

/// Largest buffered inner-response plaintext whose envelope fits in 8 MiB.
pub fn max_buffered_plaintext_bytes(request_id: &str) -> usize {
    let skeleton = JsonValue::object([
        ("version", JsonValue::Int(HPKE_PROTOCOL_VERSION)),
        ("requestId", JsonValue::str(request_id)),
        ("responseSalt", JsonValue::str("A".repeat(44))),
        ("ciphertext", JsonValue::str("")),
    ])
    .to_compact();
    ((HPKE_MAX_ENVELOPE_BYTES - skeleton.len()) / 4 * 3).saturating_sub(AEAD_TAG_BYTES)
}

/// Largest stream-record plaintext whose SSE line fits in 2 MiB.
pub const MAX_STREAM_RECORD_PLAINTEXT_BYTES: usize =
    (HPKE_MAX_SSE_LINE_BYTES - 256) / 4 * 3 - AEAD_TAG_BYTES;

/// The inner buffered response fields in canonical order.
pub fn inner_response_fields(
    request_id: &str,
    status: u16,
    headers: Option<Vec<(String, String)>>,
    body: String,
) -> Vec<(String, JsonValue)> {
    let mut fields = vec![
        ("version".to_string(), JsonValue::Int(HPKE_PROTOCOL_VERSION)),
        ("requestId".to_string(), JsonValue::str(request_id)),
        ("status".to_string(), JsonValue::Int(i64::from(status))),
    ];
    if let Some(headers) = headers {
        fields.push((
            "headers".to_string(),
            JsonValue::Object(
                headers
                    .into_iter()
                    .map(|(k, v)| (k, JsonValue::Str(v)))
                    .collect(),
            ),
        ));
    }
    fields.push(("body".to_string(), JsonValue::Str(body)));
    fields
}

/// Seal a buffered inner response into its `HpkeResponseEnvelope` bytes.
#[allow(clippy::too_many_arguments)]
pub fn seal_buffered_response(
    schedule: &KeySchedule,
    enclave_binding_hex: &str,
    request_id: &str,
    request_aad_hash: &[u8; 32],
    fields: Vec<(String, JsonValue)>,
    res_bucket: usize,
    response_salt: [u8; 32],
) -> Result<Vec<u8>, WireError> {
    let plaintext = Zeroizing::new(serialize_record(
        fields,
        res_bucket,
        max_buffered_plaintext_bytes(request_id),
    )?);
    let (key, nonce) = derive_response_keys(schedule, "buffered", &response_salt, request_aad_hash);
    let aad = build_buffered_response_aad(
        enclave_binding_hex,
        request_id,
        &response_salt,
        request_aad_hash,
    );
    let ciphertext = aes_gcm_seal(&key[..], nonce, &aad, &plaintext);
    let envelope = JsonValue::object([
        ("version", JsonValue::Int(HPKE_PROTOCOL_VERSION)),
        ("requestId", JsonValue::str(request_id)),
        ("responseSalt", JsonValue::str(b64().encode(response_salt))),
        ("ciphertext", JsonValue::str(b64().encode(ciphertext))),
    ])
    .to_compact()
    .into_bytes();
    if envelope.len() > HPKE_MAX_ENVELOPE_BYTES {
        return Err(WireError("response envelope exceeds 8 MiB"));
    }
    Ok(envelope)
}

/// A stream record in canonical field order.
///
/// `Debug` prints only the record type: data and error messages are confidential.
#[derive(Clone)]
pub enum StreamRecord {
    Data(String),
    Receipt(JsonValue),
    Error { code: String, message: String },
    Done,
}

impl std::fmt::Debug for StreamRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self {
            Self::Data(_) => "data",
            Self::Receipt(_) => "receipt",
            Self::Error { .. } => "error",
            Self::Done => "done",
        };
        f.debug_struct("StreamRecord")
            .field("type", &kind)
            .finish_non_exhaustive()
    }
}

impl StreamRecord {
    fn is_final(&self) -> bool {
        matches!(self, Self::Error { .. } | Self::Done)
    }

    fn fields(self) -> Result<Vec<(String, JsonValue)>, WireError> {
        Ok(match self {
            Self::Data(data) => {
                if data.contains(['\r', '\n']) || data.starts_with("[DONE]") {
                    return Err(WireError("data record is not a single non-[DONE] line"));
                }
                vec![
                    ("type".to_string(), JsonValue::str("data")),
                    ("data".to_string(), JsonValue::Str(data)),
                ]
            }
            Self::Receipt(receipt) => vec![
                ("type".to_string(), JsonValue::str("receipt")),
                ("receipt".to_string(), receipt),
            ],
            Self::Error { code, message } => vec![
                ("type".to_string(), JsonValue::str("error")),
                ("code".to_string(), JsonValue::Str(code)),
                ("message".to_string(), JsonValue::Str(message)),
            ],
            Self::Done => vec![("type".to_string(), JsonValue::str("done"))],
        })
    }
}

/// Seals one response stream. Owns the strictly monotonic `seq` shared by
/// every record type; the response salt is fresh per stream.
pub struct HpkeStreamSealer {
    key: Zeroizing<[u8; 32]>,
    base_nonce: [u8; 12],
    enclave_binding_hex: String,
    request_id: String,
    request_aad_hash: [u8; 32],
    response_salt: [u8; 32],
    res_bucket: usize,
    seq: u64,
    finished: bool,
}

impl std::fmt::Debug for HpkeStreamSealer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HpkeStreamSealer")
            .field("seq", &self.seq)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl HpkeStreamSealer {
    pub fn new(
        schedule: &KeySchedule,
        enclave_binding_hex: &str,
        request_id: &str,
        request_aad_hash: [u8; 32],
        res_bucket: usize,
        response_salt: [u8; 32],
    ) -> Result<Self, WireError> {
        if res_bucket != 0
            && !is_valid_bucket(
                res_bucket,
                HPKE_MIN_BUCKET_BYTES,
                HPKE_MAX_STREAM_BUCKET_BYTES,
            )
        {
            return Err(WireError(
                "stream bucket must be 0 or a power of two in [64, 1024]",
            ));
        }
        debug_assert!(res_bucket <= HPKE_MAX_BUCKET_BYTES);
        let (key, base_nonce) =
            derive_response_keys(schedule, "stream", &response_salt, &request_aad_hash);
        Ok(Self {
            key,
            base_nonce,
            enclave_binding_hex: enclave_binding_hex.to_string(),
            request_id: request_id.to_string(),
            request_aad_hash,
            response_salt,
            res_bucket,
            seq: 0,
            finished: false,
        })
    }

    pub fn seq(&self) -> u64 {
        self.seq
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    #[cfg(test)]
    pub(crate) fn set_seq_for_test(&mut self, seq: u64) {
        self.seq = seq;
    }

    /// Seal `record` into one `data: {...}\n\n` SSE frame.
    pub fn seal(&mut self, record: StreamRecord) -> Result<String, WireError> {
        if self.finished {
            return Err(WireError("stream already finished"));
        }
        if self.seq >= HPKE_MAX_STREAM_CHUNKS {
            return Err(WireError("stream exceeds the chunk limit"));
        }
        let final_record = record.is_final();
        if self.seq == HPKE_MAX_STREAM_CHUNKS - 1 && !final_record {
            return Err(WireError("the last permitted stream chunk must be final"));
        }
        let plaintext = Zeroizing::new(serialize_record(
            record.fields()?,
            self.res_bucket,
            MAX_STREAM_RECORD_PLAINTEXT_BYTES,
        )?);
        let aad = build_stream_chunk_aad(
            &self.enclave_binding_hex,
            &self.request_id,
            self.seq,
            final_record,
            &self.response_salt,
            &self.request_aad_hash,
        );
        let ciphertext = aes_gcm_seal(
            &self.key[..],
            xor_nonce(&self.base_nonce, self.seq),
            &aad,
            &plaintext,
        );
        let mut chunk = vec![
            ("version".to_string(), JsonValue::Int(HPKE_PROTOCOL_VERSION)),
            ("seq".to_string(), JsonValue::Int(self.seq as i64)),
            ("final".to_string(), JsonValue::Bool(final_record)),
        ];
        if self.seq == 0 {
            chunk.push((
                "responseSalt".to_string(),
                JsonValue::str(b64().encode(self.response_salt)),
            ));
        }
        chunk.push((
            "ciphertext".to_string(),
            JsonValue::str(b64().encode(ciphertext)),
        ));
        self.seq += 1;
        self.finished = final_record;
        Ok(format!(
            "data: {}\n\n",
            JsonValue::Object(chunk).to_compact()
        ))
    }
}

/// Test-only sender: seals a request the way `seal_hpke_request` does.
#[cfg(test)]
pub(crate) mod test_sender {
    use super::*;
    use aws_lc_rs::kem::{EncapsulationKey, ML_KEM_768};

    pub(crate) struct SealedRequest {
        pub envelope: Vec<u8>,
        pub schedule: KeySchedule,
        pub request_aad_hash: [u8; 32],
    }

    pub(crate) struct Recipient<'a> {
        pub classical: &'a [u8; 32],
        pub xwing: Option<&'a [u8]>,
    }

    fn classical_setup(pk_r: &[u8; 32], info: &[u8]) -> (Vec<u8>, KeySchedule) {
        let eph = agreement::PrivateKey::generate(&agreement::X25519).unwrap();
        let enc = eph.compute_public_key().unwrap().as_ref().to_vec();
        let dh = x25519(&eph, pk_r).unwrap();
        let mut ctx = enc.clone();
        ctx.extend_from_slice(pk_r);
        let ss = extract_and_expand(&dh[..], &ctx);
        (enc, key_schedule(&ss, info, HPKE_SUITE_BYTES))
    }

    fn xwing_setup(pk: &[u8], info: &[u8]) -> (Vec<u8>, KeySchedule) {
        let (ek, pk_x) = pk.split_at(1184);
        let ek = EncapsulationKey::new(&ML_KEM_768, ek).unwrap();
        let (ct_m, ss_m) = ek.encapsulate().unwrap();
        let eph = agreement::PrivateKey::generate(&agreement::X25519).unwrap();
        let ct_x = eph.compute_public_key().unwrap().as_ref().to_vec();
        let ss_x = x25519(&eph, pk_x).unwrap();
        let mut input = ss_m.as_ref().to_vec();
        input.extend_from_slice(&ss_x[..]);
        input.extend_from_slice(&ct_x);
        input.extend_from_slice(pk_x);
        input.extend_from_slice(XWING_LABEL);
        let ss = digest(&SHA3_256, &input);
        let mut enc = ct_m.as_ref().to_vec();
        enc.extend_from_slice(&ct_x);
        (enc, key_schedule(ss.as_ref(), info, XWING_HPKE_SUITE_BYTES))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn seal(
        recipient: &Recipient<'_>,
        pq: bool,
        binding_hex: &str,
        deployment_id: &str,
        path: &str,
        stream: bool,
        request_id: &str,
        issued_at_ms: i64,
        headers: Option<Vec<(&str, &str)>>,
        body: &str,
        req_bucket: Option<usize>,
    ) -> SealedRequest {
        let mut fields = vec![
            ("version".to_string(), JsonValue::Int(1)),
            ("requestId".to_string(), JsonValue::str(request_id)),
            ("issuedAtMs".to_string(), JsonValue::Int(issued_at_ms)),
            ("deploymentId".to_string(), JsonValue::str(deployment_id)),
            ("method".to_string(), JsonValue::str("POST")),
            ("path".to_string(), JsonValue::str(path)),
            ("stream".to_string(), JsonValue::Bool(stream)),
        ];
        if let Some(headers) = headers {
            fields.push((
                "headers".to_string(),
                JsonValue::object(headers.into_iter().map(|(k, v)| (k, JsonValue::str(v)))),
            ));
        }
        fields.push(("body".to_string(), JsonValue::str(body)));
        let plaintext = match req_bucket {
            Some(bucket) => {
                super::super::padding::pad_json_object_to_bucket(fields, bucket, usize::MAX, true)
                    .unwrap()
            }
            None => JsonValue::Object(fields).to_compact().into_bytes(),
        };
        let aad = build_request_aad(deployment_id, "POST", path, stream, request_id, binding_hex);
        let info = build_info(binding_hex);
        let (enc, schedule) = if pq {
            xwing_setup(recipient.xwing.unwrap(), &info)
        } else {
            classical_setup(recipient.classical, &info)
        };
        let ciphertext = schedule.seal(&aad, &plaintext, 0);
        let envelope = JsonValue::object([
            ("version", JsonValue::Int(1)),
            (
                "suite",
                JsonValue::str(if pq {
                    HPKE_SUITE_PQ_HYBRID_ID
                } else {
                    HPKE_SUITE_CLASSICAL_ID
                }),
            ),
            ("enclaveBinding", JsonValue::str(binding_hex)),
            ("requestId", JsonValue::str(request_id)),
            ("enc", JsonValue::str(b64().encode(enc))),
            ("ciphertext", JsonValue::str(b64().encode(ciphertext))),
        ])
        .to_compact()
        .into_bytes();
        SealedRequest {
            envelope,
            schedule,
            request_aad_hash: sha256(&aad),
        }
    }

    /// Open a buffered response envelope (client side).
    pub(crate) fn open_buffered(
        sealed: &SealedRequest,
        binding_hex: &str,
        request_id: &str,
        envelope: &[u8],
    ) -> Vec<u8> {
        let env = parse_strict_object(envelope).unwrap();
        let salt: [u8; 32] =
            decode_base64_strict(env.get("responseSalt").unwrap().as_str().unwrap())
                .unwrap()
                .try_into()
                .unwrap();
        let ct = decode_base64_strict(env.get("ciphertext").unwrap().as_str().unwrap()).unwrap();
        let (key, nonce) = derive_response_keys(
            &sealed.schedule,
            "buffered",
            &salt,
            &sealed.request_aad_hash,
        );
        let aad =
            build_buffered_response_aad(binding_hex, request_id, &salt, &sealed.request_aad_hash);
        aes_gcm_open(&key[..], nonce, &aad, &ct).unwrap()
    }

    /// Open every record of an SSE stream (client side). Returns `(plaintext, final)`.
    pub(crate) fn open_stream(
        sealed: &SealedRequest,
        binding_hex: &str,
        request_id: &str,
        sse: &str,
    ) -> Vec<(Vec<u8>, bool)> {
        let mut out = Vec::new();
        let mut salt = [0u8; 32];
        let mut keys = None;
        for (seq, frame) in sse.split_terminator("\n\n").enumerate() {
            let chunk =
                parse_strict_object(frame.strip_prefix("data: ").unwrap().as_bytes()).unwrap();
            assert_eq!(chunk.get("seq").unwrap().as_i64(), Some(seq as i64));
            if seq == 0 {
                salt.copy_from_slice(
                    &decode_base64_strict(chunk.get("responseSalt").unwrap().as_str().unwrap())
                        .unwrap(),
                );
                keys = Some(derive_response_keys(
                    &sealed.schedule,
                    "stream",
                    &salt,
                    &sealed.request_aad_hash,
                ));
            } else {
                assert!(chunk.get("responseSalt").is_none());
            }
            let (key, nonce) = keys.as_ref().unwrap();
            let fin = chunk.get("final").unwrap().as_bool().unwrap();
            let aad = build_stream_chunk_aad(
                binding_hex,
                request_id,
                seq as u64,
                fin,
                &salt,
                &sealed.request_aad_hash,
            );
            let ct =
                decode_base64_strict(chunk.get("ciphertext").unwrap().as_str().unwrap()).unwrap();
            out.push((
                aes_gcm_open(&key[..], xor_nonce(nonce, seq as u64), &aad, &ct).unwrap(),
                fin,
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_vectors as tv;
    use super::*;
    use std::fmt::Write as _;

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn hex(b: &[u8]) -> String {
        super::super::hex_lower(b)
    }

    fn sk_r() -> agreement::PrivateKey {
        agreement::PrivateKey::from_private_key(
            &agreement::X25519,
            &unhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"),
        )
        .unwrap()
    }

    fn pk_r() -> [u8; 32] {
        unhex("8f40c5adb68f25624ae5b214ea767a6ec94d829d3d7b5e1ad1ba6f3e2138285f")
            .try_into()
            .unwrap()
    }

    #[test]
    fn suite_constants_match_the_sdk() {
        assert_eq!(hex(XWING_HPKE_SUITE_BYTES), "48504b45647a00010002");
        assert_eq!(hex(HPKE_SUITE_BYTES), "48504b45002000010002");
    }

    /// `test_classical_rfc9180_hpke_golden_vectors` in the Python SDK.
    #[test]
    fn classical_rfc9180_golden_vector() {
        let sk = sk_r();
        assert_eq!(sk.compute_public_key().unwrap().as_ref(), pk_r());
        let info = unhex(concat!(
            "696e667261737461636b732d68706b652d76317c",
            "6162616261626162616261626162616261626162616261626162616261626162",
            "6162616261626162616261626162616261626162616261626162616261626162"
        ));
        let enc = unhex("358072d6365880d1aeea329adf9121383851ed21a28e3b75e965d0d2cd166254");
        let ctx = setup_base_r(&enc, &sk, &pk_r(), &info).unwrap();
        let vectors = [
            (
                "6161642d30",
                "706c61696e746578742d30",
                "62a3cb23be5a80a4cd2e3ac66aa04dcd36f3b5ee3c6fcfe0ea76a2",
            ),
            (
                "6161642d31",
                "706c61696e746578742d31",
                "39662899ff3eae568c87159e7f6ad87f818380dff9a8261b7d9dfc",
            ),
            (
                "6161642d32",
                "706c61696e746578742d32",
                "10499c8ba35a6135964f71118c4f1c116dfe7d88c01392ed2bc78b",
            ),
        ];
        for (seq, (aad, pt, ct)) in vectors.iter().enumerate() {
            assert_eq!(
                hex(&ctx.open(&unhex(aad), &unhex(ct), seq as u64).unwrap()),
                *pt
            );
            assert_eq!(hex(&ctx.seal(&unhex(aad), &unhex(pt), seq as u64)), *ct);
        }
        assert_eq!(
            hex(&ctx.export(&unhex("6578706f727465722d637478"), 32)),
            "dd9905ab4a252895bb5228d95105389653e565cb6281d900a148a77ddf2f48f6"
        );
        let salt: [u8; 32] =
            unhex("404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f")
                .try_into()
                .unwrap();
        let aad_hash: [u8; 32] =
            unhex("606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f")
                .try_into()
                .unwrap();
        let (key, nonce) = derive_response_keys(&ctx, "stream", &salt, &aad_hash);
        assert_eq!(
            hex(&key[..]),
            "5c4d855787ad2f699ad1d597c7d6ba7a0968917d52294a6e8b8cd36bc0bb6584"
        );
        assert_eq!(hex(&nonce), "306d0483387adc9c157aa422");
        let (key, _) = derive_response_keys(&ctx, "buffered", &salt, &aad_hash);
        assert_eq!(
            hex(&key[..]),
            "d230dc1a6b5df5ccaa54de8c33b92500ae1e6df1db1a83890d4611a5c30ddd01"
        );
    }

    const LOW_ORDER_POINTS: &[&str] = &[
        "0000000000000000000000000000000000000000000000000000000000000000",
        "0100000000000000000000000000000000000000000000000000000000000000",
        "e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800",
        "5f9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f1157",
        "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
    ];

    #[test]
    fn classical_rejects_low_order_points() {
        for point in LOW_ORDER_POINTS {
            let error = setup_base_r(&unhex(point), &sk_r(), &pk_r(), b"info").unwrap_err();
            assert_eq!(error.code, "hpke_low_order_point", "{point}");
        }
        assert_eq!(
            setup_base_r(&[1u8; 31], &sk_r(), &pk_r(), b"info")
                .unwrap_err()
                .code,
            "hpke_bad_enc"
        );
    }

    fn xwing_key() -> XWingKey {
        XWingKey::from_parts(&unhex(tv::XWING_DK_M_HEX), &unhex(tv::XWING_SK_X_HEX)).unwrap()
    }

    /// `test_xwing_hpke_golden_vectors` in the Python SDK, decapsulated with aws-lc-rs.
    #[test]
    fn xwing_golden_vector() {
        let key = xwing_key();
        assert_eq!(hex(&sha256(key.public_key())), tv::XWING_PK_SHA256);
        assert_eq!(
            hex(&sha256(key.public_key())),
            "b0326b3784b4ecf4181914f63a2659b0d30629916e53b626e0ef4a9adccea623"
        );
        assert_eq!(
            hex(&key.public_key()[..32]),
            "1af376407a22634ba81b2ac702e3c3ecaa9d73e13d921121f1982a85c317a76c"
        );
        assert_eq!(
            hex(key.x25519_public_key()),
            "5c12dffdea3449a2582c8688cf28fdce9789598fa0b29251f929a1115754b020"
        );
        let enc = unhex(tv::XWING_ENC_HEX);
        assert_eq!(
            hex(&sha256(&enc)),
            "690603770bf0d3d16587d9750713e1a691f123d99c4455b15af620f393d47327"
        );
        let ss = xwing_decapsulate(&enc, &key).unwrap();
        assert_eq!(
            hex(&ss[..]),
            "1dd2e9788eb2be5d4b2b6af503b29936594dc773f96ead78e9d8b38895b4c575"
        );
        let info = build_info(&"ab".repeat(32));
        let ctx = setup_xwing_base_r(&enc, &key, &info).unwrap();
        assert_eq!(
            hex(ctx.key()),
            "76f124c11c25846d50e6abcdcc339f374afc223c117db0ec2d2dc7ebd03cf02f"
        );
        assert_eq!(hex(ctx.base_nonce()), "47aeb85ea7d0be3844706dee");
        assert_eq!(
            hex(ctx.exporter_secret()),
            "f5a9bbe61e759994653a07ef4034de31dbc2651352b9b5bc5176ab8f9bb3e92a"
        );
        let (key_b, nonce_b) = derive_response_keys(&ctx, "buffered", &[0x5a; 32], &[0x9c; 32]);
        assert_eq!(
            hex(&key_b[..]),
            "7700e33dd9b4f277984fee5ffa65103a6721c82feecefbd0dfaa127254e0481d"
        );
        assert_eq!(hex(&nonce_b), "f824fc9b10a4efe60ed1a7f7");
        let pt = ctx
            .open(
                b"test-aad",
                &unhex("7b49c152f42244e84c69c8f549117092de36a55160136c155d2d2fb1fc"),
                0,
            )
            .unwrap();
        assert_eq!(pt, b"secret prompt");
        // The classical suite ID yields different keys from the same secret.
        let classical = key_schedule(&ss[..], &info, HPKE_SUITE_BYTES);
        assert_ne!(classical.key(), ctx.key());
    }

    #[test]
    fn xwing_rejects_low_order_x25519_ciphertext_and_bad_lengths() {
        let key = xwing_key();
        let enc = unhex(tv::XWING_ENC_HEX);
        for point in LOW_ORDER_POINTS {
            let mut bad = enc.clone();
            bad[ML_KEM_768_CT_BYTES..].copy_from_slice(&unhex(point));
            assert_eq!(
                xwing_decapsulate(&bad, &key).unwrap_err().code,
                "hpke_low_order_point"
            );
        }
        assert_eq!(
            xwing_decapsulate(&enc[1..], &key).unwrap_err().code,
            "hpke_bad_enc"
        );
        // A tampered ML-KEM ciphertext decapsulates (implicit rejection) to another secret.
        let mut tampered = enc.clone();
        tampered[0] ^= 1;
        assert_ne!(
            xwing_decapsulate(&tampered, &key).unwrap()[..],
            xwing_decapsulate(&enc, &key).unwrap()[..]
        );
    }

    #[test]
    fn x_wing_key_generation_uses_a_distinct_x25519_key() {
        let classical = [7u8; 32];
        let key = XWingKey::generate(&classical).unwrap();
        assert_eq!(key.public_key().len(), 1216);
        assert_ne!(key.x25519_public_key(), classical);
    }

    const BINDING: &str = "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd";
    const SDK_REQUEST_ID: &str = "0123456789abcdef0123456789abcdef";
    const SDK_ISSUED_AT: i64 = 1_700_000_000_000;
    const SDK_BODY: &str = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"héllo \u{1} ☃ \\\"q\\\" 😀\"}]}";

    fn outer(stream: bool) -> OuterRequest<'static> {
        OuterRequest {
            method: "POST",
            path: "/v1/chat/completions",
            stream,
            request_id_header: None,
            padding_header: None,
        }
    }

    fn config<'a>(
        sk: &'a agreement::PrivateKey,
        pk: &'a [u8; 32],
        xwing: Option<&'a XWingKey>,
        require_pq: bool,
        now_ms: i64,
    ) -> OpenConfig<'a> {
        OpenConfig {
            enclave_binding_hex: BINDING,
            deployment_id: "env_1",
            classical_private_key: sk,
            classical_public_key: pk,
            xwing_key: xwing,
            require_pq,
            now_ms,
        }
    }

    /// Requests sealed by the Python SDK open here, and the responses this side
    /// seals match the SDK's own encryption byte for byte.
    #[test]
    fn sdk_sealed_envelopes_open_and_responses_match_the_sdk() {
        let sk = sk_r();
        let pk = pk_r();
        let xwing = xwing_key();
        for (envelope, aad_hash, plaintext, ciphertext, sse) in [
            (
                tv::CLASSICAL_ENVELOPE,
                tv::CLASSICAL_REQUEST_AAD_HASH,
                tv::CLASSICAL_BUFFERED_PLAINTEXT,
                tv::CLASSICAL_BUFFERED_CIPHERTEXT_HEX,
                tv::CLASSICAL_SSE,
            ),
            (
                tv::XWING_ENVELOPE,
                tv::XWING_REQUEST_AAD_HASH,
                tv::XWING_BUFFERED_PLAINTEXT,
                tv::XWING_BUFFERED_CIPHERTEXT_HEX,
                tv::XWING_SSE,
            ),
        ] {
            let opened = open_request(
                envelope.as_bytes(),
                &outer(false),
                &config(&sk, &pk, Some(&xwing), false, SDK_ISSUED_AT + 1_000),
            )
            .unwrap();
            assert_eq!(opened.request_id, SDK_REQUEST_ID);
            assert_eq!(opened.body, SDK_BODY);
            assert_eq!(opened.header(RECEIPT_REQUEST_HEADER), Some("1"));
            assert_eq!(
                opened.padding,
                Some(PaddingPolicy {
                    req_bucket_bytes: 256,
                    res_bucket_bytes: 256,
                    max_jitter_ms: 0
                })
            );
            assert_eq!(hex(&opened.request_aad_hash), aad_hash);

            let fields = inner_response_fields(
                SDK_REQUEST_ID,
                200,
                Some(vec![("content-type".into(), "application/json".into())]),
                "{\"id\":\"cmpl_1\",\"text\":\"ü\\n\"}".into(),
            );
            let env = seal_buffered_response(
                &opened.schedule,
                BINDING,
                SDK_REQUEST_ID,
                &opened.request_aad_hash,
                fields,
                256,
                [0x5a; 32],
            )
            .unwrap();
            let env = parse_strict_object(&env).unwrap();
            let ct =
                decode_base64_strict(env.get("ciphertext").unwrap().as_str().unwrap()).unwrap();
            assert_eq!(hex(&ct), ciphertext);
            let (key, nonce) = derive_response_keys(
                &opened.schedule,
                "buffered",
                &[0x5a; 32],
                &opened.request_aad_hash,
            );
            let aad = build_buffered_response_aad(
                BINDING,
                SDK_REQUEST_ID,
                &[0x5a; 32],
                &opened.request_aad_hash,
            );
            assert_eq!(
                aes_gcm_open(&key[..], nonce, &aad, &ct).unwrap(),
                plaintext.as_bytes()
            );

            let mut sealer = HpkeStreamSealer::new(
                &opened.schedule,
                BINDING,
                SDK_REQUEST_ID,
                opened.request_aad_hash,
                64,
                [0x6b; 32],
            )
            .unwrap();
            let mut out = sealer
                .seal(StreamRecord::Data("{\"x\":\"é\"}".into()))
                .unwrap();
            out.push_str(&sealer.seal(StreamRecord::Done).unwrap());
            assert_eq!(out, sse);
            assert!(sealer.is_finished());
            assert!(sealer.seal(StreamRecord::Done).is_err());
        }
    }

    fn rust_sealed(
        pq: bool,
        xwing_pk: Option<&[u8]>,
        headers: Option<Vec<(&str, &str)>>,
        issued_at_ms: i64,
    ) -> test_sender::SealedRequest {
        test_sender::seal(
            &test_sender::Recipient {
                classical: &pk_r(),
                xwing: xwing_pk,
            },
            pq,
            BINDING,
            "env_1",
            "/v1/chat/completions",
            false,
            SDK_REQUEST_ID,
            issued_at_ms,
            headers,
            "{}",
            None,
        )
    }

    #[test]
    fn classical_suite_is_refused_when_pq_hpke_is_required() {
        let sk = sk_r();
        let pk = pk_r();
        let xwing = xwing_key();
        let error = open_request(
            tv::CLASSICAL_ENVELOPE.as_bytes(),
            &outer(false),
            &config(&sk, &pk, Some(&xwing), true, SDK_ISSUED_AT),
        )
        .unwrap_err();
        assert_eq!(error, HpkeReject::unprocessable("pq_hpke_required"));
        assert!(
            open_request(
                tv::XWING_ENVELOPE.as_bytes(),
                &outer(false),
                &config(&sk, &pk, Some(&xwing), true, SDK_ISSUED_AT),
            )
            .is_ok()
        );
        // No X-Wing key: an X-Wing envelope is refused.
        let error = open_request(
            tv::XWING_ENVELOPE.as_bytes(),
            &outer(false),
            &config(&sk, &pk, None, false, SDK_ISSUED_AT),
        )
        .unwrap_err();
        assert_eq!(error.status, StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[test]
    fn inner_header_injection_is_rejected_with_422() {
        let sk = sk_r();
        let pk = pk_r();
        for header in [
            "x-infrastacks-org-id",
            "x-infrastacks-org-sig",
            "authorization",
            "host",
            "x-forwarded-for",
            "content-length",
            "transfer-encoding",
            "Authorization",
        ] {
            let sealed = rust_sealed(
                false,
                None,
                Some(vec![("accept", "*/*"), (header, "v")]),
                SDK_ISSUED_AT,
            );
            let error = open_request(
                &sealed.envelope,
                &outer(false),
                &config(&sk, &pk, None, false, SDK_ISSUED_AT),
            )
            .unwrap_err();
            assert_eq!(
                error,
                HpkeReject::unprocessable("inner_header_not_allowed"),
                "{header}"
            );
        }
        let sealed = rust_sealed(
            false,
            None,
            Some(vec![
                ("accept", "*/*"),
                ("openai-beta", "x"),
                ("anthropic-version", "2023-06-01"),
            ]),
            SDK_ISSUED_AT,
        );
        let opened = open_request(
            &sealed.envelope,
            &outer(false),
            &config(&sk, &pk, None, false, SDK_ISSUED_AT),
        )
        .unwrap();
        assert_eq!(opened.headers.len(), 3);
    }

    #[test]
    fn outer_padding_policy_tampering_is_rejected() {
        let sk = sk_r();
        let pk = pk_r();
        let xwing = xwing_key();
        let mut tampered = outer(false);
        tampered.padding_header = Some("req=256;res=1024;jitter=0");
        let error = open_request(
            tv::CLASSICAL_ENVELOPE.as_bytes(),
            &tampered,
            &config(&sk, &pk, Some(&xwing), false, SDK_ISSUED_AT),
        )
        .unwrap_err();
        assert_eq!(error, HpkeReject::unprocessable("padding_policy_mismatch"));
        let mut equal = outer(false);
        equal.padding_header = Some("req=256;res=256;jitter=0");
        assert!(
            open_request(
                tv::CLASSICAL_ENVELOPE.as_bytes(),
                &equal,
                &config(&sk, &pk, Some(&xwing), false, SDK_ISSUED_AT),
            )
            .is_ok()
        );
    }

    #[test]
    fn authenticated_fields_must_match_the_outer_request() {
        let sk = sk_r();
        let pk = pk_r();
        let xwing = xwing_key();
        let cfg = config(&sk, &pk, Some(&xwing), false, SDK_ISSUED_AT);
        let env = tv::CLASSICAL_ENVELOPE.as_bytes();
        let mut wrong_path = outer(false);
        wrong_path.path = "/v1/completions";
        assert_eq!(
            open_request(env, &wrong_path, &cfg).unwrap_err().code,
            "hpke_decrypt_failed"
        );
        assert_eq!(
            open_request(env, &outer(true), &cfg).unwrap_err().code,
            "hpke_decrypt_failed"
        );
        let mut wrong_id = outer(false);
        wrong_id.request_id_header = Some("ffffffffffffffffffffffffffffffff");
        assert_eq!(
            open_request(env, &wrong_id, &cfg).unwrap_err().code,
            "hpke_request_id_mismatch"
        );
        let mut other_dep = config(&sk, &pk, Some(&xwing), false, SDK_ISSUED_AT);
        other_dep.deployment_id = "env_2";
        assert_eq!(
            open_request(env, &outer(false), &other_dep)
                .unwrap_err()
                .code,
            "hpke_decrypt_failed"
        );
        let mut other_binding = config(&sk, &pk, Some(&xwing), false, SDK_ISSUED_AT);
        let binding = "ab".repeat(32);
        other_binding.enclave_binding_hex = &binding;
        assert_eq!(
            open_request(env, &outer(false), &other_binding).unwrap_err(),
            HpkeReject::new(StatusCode::CONFLICT, "enclave_binding_mismatch")
        );
        let mut dotted = outer(false);
        dotted.path = "/v1/%2e%2e/x";
        assert_eq!(
            open_request(env, &dotted, &cfg).unwrap_err().code,
            "hpke_bad_path"
        );
    }

    #[test]
    fn freshness_window_is_enforced() {
        let sk = sk_r();
        let pk = pk_r();
        let xwing = xwing_key();
        let env = tv::CLASSICAL_ENVELOPE.as_bytes();
        for (now, ok) in [
            (SDK_ISSUED_AT + REQUEST_MAX_AGE_MS, true),
            (SDK_ISSUED_AT + REQUEST_MAX_AGE_MS + 1, false),
            (SDK_ISSUED_AT - REQUEST_MAX_FUTURE_SKEW_MS, true),
            (SDK_ISSUED_AT - REQUEST_MAX_FUTURE_SKEW_MS - 1, false),
        ] {
            let result = open_request(
                env,
                &outer(false),
                &config(&sk, &pk, Some(&xwing), false, now),
            );
            assert_eq!(result.is_ok(), ok, "now={now}");
            if !ok {
                assert_eq!(result.unwrap_err().code, "hpke_stale_request");
            }
        }
    }

    #[test]
    fn malformed_envelopes_are_rejected_before_decryption() {
        let sk = sk_r();
        let pk = pk_r();
        let cfg = config(&sk, &pk, None, false, SDK_ISSUED_AT);
        let big = vec![b' '; HPKE_MAX_ENVELOPE_BYTES + 1];
        assert_eq!(
            open_request(&big, &outer(false), &cfg).unwrap_err().status,
            StatusCode::PAYLOAD_TOO_LARGE
        );
        let mut env = parse_strict_object(tv::CLASSICAL_ENVELOPE.as_bytes()).unwrap();
        if let JsonValue::Object(fields) = &mut env {
            fields.push(("extra".into(), JsonValue::Int(1)));
        }
        assert_eq!(
            open_request(env.to_compact().as_bytes(), &outer(false), &cfg)
                .unwrap_err()
                .code,
            "hpke_bad_envelope"
        );
        let unknown_suite = tv::CLASSICAL_ENVELOPE.replace(HPKE_SUITE_CLASSICAL_ID, "OTHER");
        assert_eq!(
            open_request(unknown_suite.as_bytes(), &outer(false), &cfg)
                .unwrap_err()
                .code,
            "hpke_unsupported_suite"
        );
        let mut tampered = parse_strict_object(tv::CLASSICAL_ENVELOPE.as_bytes()).unwrap();
        if let JsonValue::Object(fields) = &mut tampered {
            let ct = fields.iter_mut().find(|(k, _)| k == "ciphertext").unwrap();
            let mut raw = decode_base64_strict(ct.1.as_str().unwrap()).unwrap();
            raw[0] ^= 1;
            ct.1 = JsonValue::str(b64().encode(raw));
        }
        assert_eq!(
            open_request(tampered.to_compact().as_bytes(), &outer(false), &cfg)
                .unwrap_err()
                .code,
            "hpke_decrypt_failed"
        );
    }

    #[test]
    fn rust_sender_round_trips_through_xwing() {
        let sk = sk_r();
        let pk = pk_r();
        let key = XWingKey::generate(&pk).unwrap();
        let sealed = rust_sealed(true, Some(key.public_key()), None, SDK_ISSUED_AT);
        let opened = open_request(
            &sealed.envelope,
            &outer(false),
            &config(&sk, &pk, Some(&key), true, SDK_ISSUED_AT),
        )
        .unwrap();
        assert_eq!(opened.suite, HpkeSuite::XWing);
        assert_eq!(opened.request_aad_hash, sealed.request_aad_hash);
        let env = seal_buffered_response(
            &opened.schedule,
            BINDING,
            SDK_REQUEST_ID,
            &opened.request_aad_hash,
            inner_response_fields(SDK_REQUEST_ID, 200, None, "ok".into()),
            0,
            fresh_response_salt(),
        )
        .unwrap();
        let plaintext = test_sender::open_buffered(&sealed, BINDING, SDK_REQUEST_ID, &env);
        assert_eq!(
            plaintext,
            br#"{"version":1,"requestId":"0123456789abcdef0123456789abcdef","status":200,"body":"ok"}"#
        );
    }

    #[test]
    fn replica_id_hashes_raw_binding_bytes() {
        assert_eq!(replica_id(&[0xab; 32]), "34440361f11eb29012eed00f92c878bd");
    }

    #[test]
    fn monotonic_expiry_keeps_evicted_envelopes_stale_after_rollback() {
        let guard = ReplayGuard::with_capacity(1);
        guard.reserve_scoped_at(&[1; 32], "old", 500, 500).unwrap();
        guard.lock().anchor = Some(std::time::Instant::now() - std::time::Duration::from_secs(361));
        guard.reserve_scoped(&[1; 32], "new", 100).unwrap();
        assert_eq!(
            guard.reserve_scoped_at(&[1; 32], "old", 500, 500),
            Err(ReplayError::Stale)
        );
    }

    #[test]
    fn scoped_replay_is_atomic_and_capacity_is_shared() {
        let guard = ReplayGuard::with_capacity(2);
        let store: &dyn ReplayStore = &guard;
        store.reserve_scoped(&[1; 32], "id", 100).unwrap();
        assert_eq!(
            store.reserve_scoped(&[1; 32], "id", 50),
            Err(ReplayError::Duplicate)
        );
        store.reserve_scoped(&[2; 32], "id", 100).unwrap();
        let error = store
            .reserve_scoped(&[3; 32], "id", 100)
            .unwrap_err()
            .reject();
        assert_eq!(error.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error.code, "hpke_replay_cache_full");
        store.reserve_scoped(&[3; 32], "id", 400_100).unwrap();
        assert_eq!(
            store.reserve_scoped_at(&[1; 32], "id", 100, 100),
            Err(ReplayError::Stale)
        );
    }

    #[test]
    fn replay_guard_rejects_duplicates_and_retains_through_the_window() {
        let guard = ReplayGuard::default();
        let issued = 1_000_000;
        assert!(guard.check_and_insert("a", issued, issued).is_ok());
        assert_eq!(
            guard.check_and_insert("a", issued, issued + 1),
            Err(ReplayError::Duplicate)
        );
        assert_eq!(ReplayError::Duplicate.reject().status, StatusCode::CONFLICT);
        // Still remembered at the inclusive boundary issuedAtMs + 360_000.
        assert_eq!(
            guard.check_and_insert("a", issued, issued + 360_000),
            Err(ReplayError::Duplicate)
        );
        // After the window the entry is evicted, and the old envelope is stale.
        assert_eq!(
            guard.check_and_insert("a", issued, issued + 360_001),
            Err(ReplayError::Stale)
        );
        assert!(guard.is_empty());
        assert!(
            guard
                .check_and_insert("a", issued + 360_001, issued + 360_001)
                .is_ok()
        );
    }

    /// Audit A3: a backward clock step cannot readmit an evicted request.
    #[test]
    fn replay_guard_uses_a_nondecreasing_time_high_water_mark() {
        let guard = ReplayGuard::default();
        let t0 = 1_000_000;
        guard.check_and_insert("a", t0, t0).unwrap();
        // Time moves past the window and a later request evicts "a".
        let t1 = t0 + 400_000;
        guard.check_and_insert("b", t1, t1).unwrap();
        assert_eq!(guard.len(), 1);
        // The wall clock steps back to t0: the original envelope is fresh by
        // wall time, but the high-water mark keeps it stale.
        assert_eq!(guard.check_and_insert("a", t0, t0), Err(ReplayError::Stale));
        assert_eq!(ReplayError::Stale.reject().code, "hpke_stale_request");
        // Direct TLS reservations take their issue time from the same mark.
        guard.reserve("c", t0).unwrap();
        assert_eq!(guard.reserve("c", t0), Err(ReplayError::Duplicate));
        assert_eq!(guard.earliest_expiry_ms(), Some(expiry_of(t1)));
    }

    /// Audit A4: a full cache refuses while its earliest entry is live, keeps
    /// the inclusive expiry boundary, and tracks the earliest expiry.
    #[test]
    fn full_replay_cache_tracks_the_earliest_expiry() {
        let guard = ReplayGuard::with_capacity(2);
        let t = 10_000_000;
        guard.check_and_insert("early", t, t).unwrap();
        guard
            .check_and_insert("late", t + 1_000, t + 1_000)
            .unwrap();
        assert_eq!(guard.earliest_expiry_ms(), Some(expiry_of(t)));
        // At the inclusive boundary the earliest entry is still live.
        let boundary = expiry_of(t);
        assert_eq!(
            guard.check_and_insert("new", boundary - 200_000, boundary),
            Err(ReplayError::AtCapacity)
        );
        assert_eq!(guard.len(), 2);
        // One millisecond later only the earliest entry is evicted.
        assert!(
            guard
                .check_and_insert("new", boundary - 200_000, boundary + 1)
                .is_ok()
        );
        assert_eq!(guard.len(), 2);
        assert_eq!(guard.earliest_expiry_ms(), Some(expiry_of(t + 1_000)));
        assert_eq!(
            guard.check_and_insert("late", t + 1_000, boundary + 1),
            Err(ReplayError::Duplicate)
        );
    }

    /// Audit A4: refusals at capacity do not slow down with the cache size.
    #[test]
    fn full_replay_cache_refuses_without_scanning() {
        let capacity = 65_536;
        let guard = ReplayGuard::with_capacity(capacity);
        let t = 10_000_000;
        for i in 0..capacity {
            guard.check_and_insert(&format!("{i:032x}"), t, t).unwrap();
        }
        let start = std::time::Instant::now();
        for i in 0..10_000u32 {
            assert_eq!(
                guard.check_and_insert(&format!("x{i}"), t, t),
                Err(ReplayError::AtCapacity)
            );
        }
        // A scan per refusal is 655M entry visits; the index needs microseconds.
        assert!(start.elapsed() < std::time::Duration::from_secs(5));
    }

    /// Audit A2: `i64::MIN` is rejected as a bad inner record, not a panic.
    #[test]
    fn out_of_range_issue_times_are_bad_inner_records() {
        let sk = sk_r();
        let pk = pk_r();
        for issued in [
            i64::MIN,
            i64::MIN + 1,
            -MAX_SAFE_INTEGER - 1,
            MAX_SAFE_INTEGER + 1,
            i64::MAX,
        ] {
            let sealed = rust_sealed(false, None, None, issued);
            let error = open_request(
                &sealed.envelope,
                &outer(false),
                &config(&sk, &pk, None, false, SDK_ISSUED_AT),
            )
            .unwrap_err();
            assert_eq!(error.code, "hpke_bad_inner", "issuedAtMs={issued}");
        }
    }

    /// Audit A1: the outer envelope fails at the first token outside its schema.
    #[test]
    fn outer_envelope_schema_is_checked_per_token() {
        let sk = sk_r();
        let pk = pk_r();
        let cfg = config(&sk, &pk, None, false, SDK_ISSUED_AT);
        let inner = tv::CLASSICAL_ENVELOPE.trim_end_matches('}');
        let mut flood = format!("{inner},\"k0\":0");
        for i in 1..100_000 {
            let _ = write!(flood, ",\"k{i}\":0");
        }
        flood.push('}');
        let nested = format!("{inner},\"x\":[{}]}}", vec!["0"; 100_000].join(","));
        let container = tv::CLASSICAL_ENVELOPE.replacen("\"version\":1", "\"version\":[1]", 1);
        let repeated = format!("{inner},\"version\":1}}");
        for raw in [flood, nested, container, repeated] {
            assert_eq!(
                open_request(raw.as_bytes(), &outer(false), &cfg)
                    .unwrap_err()
                    .code,
                "hpke_bad_envelope"
            );
        }
        // Member order and whitespace stay free.
        let env = parse_strict_object(tv::CLASSICAL_ENVELOPE.as_bytes()).unwrap();
        let mut fields = env.as_object().unwrap().to_vec();
        fields.reverse();
        let reordered = JsonValue::Object(fields).to_compact().replace(':', " : ");
        assert!(open_request(reordered.as_bytes(), &outer(false), &cfg).is_ok());
    }

    /// Audit A5: `Debug` never prints request or response content.
    #[test]
    fn debug_output_carries_no_confidential_content() {
        let sk = sk_r();
        let pk = pk_r();
        let sealed = test_sender::seal(
            &test_sender::Recipient {
                classical: &pk,
                xwing: None,
            },
            false,
            BINDING,
            "env_1",
            "/v1/chat/completions",
            false,
            SDK_REQUEST_ID,
            SDK_ISSUED_AT,
            Some(vec![("openai-beta", "SECRET-HEADER-VALUE")]),
            "{\"prompt\":\"SECRET-PROMPT\"}",
            None,
        );
        let opened = open_request(
            &sealed.envelope,
            &outer(false),
            &config(&sk, &pk, None, false, SDK_ISSUED_AT),
        )
        .unwrap();
        let printed = format!("{opened:?}");
        assert!(printed.contains("Classical") && printed.contains("stream"));
        assert!(!printed.contains("SECRET"), "{printed}");
        for record in [
            StreamRecord::Data("SECRET-DATA".into()),
            StreamRecord::Error {
                code: "c".into(),
                message: "SECRET-MESSAGE".into(),
            },
        ] {
            let printed = format!("{record:?}");
            assert!(!printed.contains("SECRET"), "{printed}");
        }
        assert!(format!("{:?}", StreamRecord::Done).contains("done"));
    }

    #[test]
    fn replay_guard_fails_closed_at_capacity_without_evicting_live_entries() {
        let guard = ReplayGuard::with_capacity(3);
        let now = 10_000_000;
        for id in ["a", "b", "c"] {
            guard.check_and_insert(id, now, now).unwrap();
        }
        assert_eq!(
            guard.check_and_insert("d", now, now),
            Err(ReplayError::AtCapacity)
        );
        assert_eq!(
            ReplayError::AtCapacity.reject().status,
            StatusCode::SERVICE_UNAVAILABLE
        );
        // The live entries survived.
        for id in ["a", "b", "c"] {
            assert_eq!(
                guard.check_and_insert(id, now, now + 1),
                Err(ReplayError::Duplicate)
            );
        }
        assert_eq!(guard.len(), 3);
        // Once they expire, they are purged and capacity returns.
        let later = now + 360_001;
        assert!(guard.check_and_insert("d", later, later).is_ok());
        assert_eq!(guard.len(), 1);
    }

    #[test]
    fn stream_sealer_enforces_the_sequence_limit() {
        let ctx = key_schedule(&[1u8; 32], b"info", HPKE_SUITE_BYTES);
        let mut sealer =
            HpkeStreamSealer::new(&ctx, BINDING, SDK_REQUEST_ID, [2u8; 32], 0, [3u8; 32]).unwrap();
        sealer.set_seq_for_test(HPKE_MAX_STREAM_CHUNKS - 1);
        assert!(sealer.seal(StreamRecord::Data("x".into())).is_err());
        assert!(sealer.seal(StreamRecord::Done).is_ok());
        let mut over =
            HpkeStreamSealer::new(&ctx, BINDING, SDK_REQUEST_ID, [2u8; 32], 0, [3u8; 32]).unwrap();
        over.set_seq_for_test(HPKE_MAX_STREAM_CHUNKS);
        assert!(over.seal(StreamRecord::Done).is_err());
        for bad in ["a\nb", "a\rb", "[DONE]"] {
            let mut sealer =
                HpkeStreamSealer::new(&ctx, BINDING, SDK_REQUEST_ID, [2u8; 32], 0, [3u8; 32])
                    .unwrap();
            assert!(sealer.seal(StreamRecord::Data(bad.into())).is_err());
        }
        assert!(
            HpkeStreamSealer::new(&ctx, BINDING, SDK_REQUEST_ID, [2u8; 32], 2048, [3u8; 32])
                .is_err()
        );
    }

    #[test]
    fn every_response_gets_a_fresh_salt() {
        assert_ne!(fresh_response_salt(), fresh_response_salt());
    }

    #[test]
    fn outer_header_checks() {
        let mut h = HeaderMap::new();
        assert_eq!(
            check_outer_headers(&h).unwrap_err().status,
            StatusCode::UNSUPPORTED_MEDIA_TYPE
        );
        h.insert(
            "content-type",
            "Application/Vnd.Infrastacks.Hpke+JSON; charset=utf-8"
                .parse()
                .unwrap(),
        );
        assert_eq!(check_outer_headers(&h).unwrap_err().code, "hpke_version");
        h.insert(HPKE_HEADER_VERSION, "1".parse().unwrap());
        assert!(!check_outer_headers(&h).unwrap().0);
        h.insert(HPKE_HEADER_STREAM, "1".parse().unwrap());
        assert!(check_outer_headers(&h).unwrap().0);
        h.insert(HPKE_HEADER_STREAM, "true".parse().unwrap());
        assert_eq!(
            check_outer_headers(&h).unwrap_err().code,
            "hpke_stream_header"
        );
        h.insert(HPKE_HEADER_STREAM, "0".parse().unwrap());
        h.insert(
            "content-type",
            "application/vnd.infrastacks.hpke+json; charset=latin1"
                .parse()
                .unwrap(),
        );
        assert!(check_outer_headers(&h).is_err());
        assert!(looks_like_hpke(&h));
    }

    #[test]
    fn path_canonicalization_matches_the_sdk() {
        for ok in ["/v1/chat/completions", "/v1/a%20b", "/"] {
            assert_eq!(canonicalize_path(ok), Some(ok));
        }
        for bad in [
            "v1", "/a//b", "/a/../b", "/a/%2E", "/a/%2f", "/a?b", "/a#b", "/a\\b", "/a b", "/%zz",
            "/%c3", "/a/.",
        ] {
            assert_eq!(canonicalize_path(bad), None, "{bad}");
        }
    }
}
