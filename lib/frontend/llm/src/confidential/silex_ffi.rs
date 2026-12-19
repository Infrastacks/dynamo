// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin Rust FFI bridge to `libdynamo_confidential.a` (compiled from Silex `.sx`
//! pure security cores) plus the three FIPS-compliant `aws_lc_rs` crypto callbacks
//! declared in `silex.toml`'s `[[ffi_imports]]`.

use aws_lc_rs::constant_time::verify_slices_are_equal;
use aws_lc_rs::digest::{SHA256, digest};
use aws_lc_rs::signature::{ECDSA_P384_SHA384_FIXED, UnparsedPublicKey};

// ---------------------------------------------------------------------------
// Host crypto callbacks imported by Silex (`extern "C" cap(Crypto)`)
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn silex_ct_eq_bytes(
    a_ptr: *const u8,
    a_len: usize,
    b_ptr: *const u8,
    b_len: usize,
) -> bool {
    if a_len != b_len {
        return false;
    }
    if a_len == 0 {
        return true;
    }
    if a_ptr.is_null() || b_ptr.is_null() {
        return false;
    }
    let a = unsafe { std::slice::from_raw_parts(a_ptr, a_len) };
    let b = unsafe { std::slice::from_raw_parts(b_ptr, b_len) };
    verify_slices_are_equal(a, b).is_ok()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn silex_sha256_enclave(
    input_ptr: *const u8,
    input_len: usize,
    out_ptr: *mut u8,
    out_len: usize,
) -> u32 {
    if out_len < 32 || out_ptr.is_null() {
        return 1;
    }
    let input = if input_len == 0 {
        &[][..]
    } else if input_ptr.is_null() {
        return 2;
    } else {
        unsafe { std::slice::from_raw_parts(input_ptr, input_len) }
    };
    let hash = digest(&SHA256, input);
    let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, 32) };
    out.copy_from_slice(hash.as_ref());
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn silex_verify_p384_raw(
    pubkey_ptr: *const u8,
    pubkey_len: usize,
    msg_ptr: *const u8,
    msg_len: usize,
    sig_ptr: *const u8,
    sig_len: usize,
) -> bool {
    if pubkey_len != 97 || sig_len != 96 || pubkey_ptr.is_null() || sig_ptr.is_null() {
        return false;
    }
    if msg_len > 0 && msg_ptr.is_null() {
        return false;
    }
    let pubkey = unsafe { std::slice::from_raw_parts(pubkey_ptr, pubkey_len) };
    if pubkey[0] != 0x04 {
        return false;
    }
    let msg = if msg_len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(msg_ptr, msg_len) }
    };
    let sig = unsafe { std::slice::from_raw_parts(sig_ptr, sig_len) };
    UnparsedPublicKey::new(&ECDSA_P384_SHA384_FIXED, pubkey)
        .verify(msg, sig)
        .is_ok()
}

// ---------------------------------------------------------------------------
// Silex `export "C"` declarations from `libdynamo_confidential.a`
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JitterState {
    pub max_jitter_ms: u64,
    pub remaining_ms: u64,
}

unsafe extern "C" {
    // padding.sx
    fn padding_is_valid_bucket(value: usize, min_val: usize, max_val: usize) -> bool;
    fn padding_parse_header(
        raw_ptr: *const u8,
        raw_len: usize,
        out_req: *mut usize,
        out_res: *mut usize,
        out_jitter: *mut u64,
    ) -> bool;
    fn padding_jitter_next_delay(state: *mut JitterState, raw_rand: u64) -> u64;
    fn padding_verify_frame(
        padded_ptr: *const u8,
        padded_len: usize,
        bucket: usize,
        pad_start: usize,
        pad_len: usize,
    ) -> u32;

    // enclave_guardrail.sx
    fn guardrail_route_from_path(path_ptr: *const u8, path_len: usize) -> u8;
    fn guardrail_route_evaluates_output(route: u8) -> bool;
    fn guardrail_validate_media_magic(mime_code: u8, data_ptr: *const u8, data_len: usize) -> bool;
    fn guardrail_check_media_budget(
        b64_len: usize,
        decoded_len: usize,
        total_bytes: *mut usize,
        parts_count: *mut usize,
    ) -> u32;
    fn guardrail_hash_media(
        data_ptr: *const u8,
        data_len: usize,
        digest_ptr: *mut u8,
        digest_len: usize,
    ) -> u32;
    fn guardrail_parse_verdict(verdict_ptr: *const u8, verdict_len: usize) -> u8;

    // receipts.sx
    fn receipt_is_canonical_low_s(sig_ptr: *const u8, sig_len: usize) -> bool;
    fn receipt_normalize_low_s(sig_ptr: *mut u8, sig_len: usize) -> bool;
    fn receipt_check_payload_invariants(
        verdict: u8,
        has_manifest: bool,
        input_tokens: u64,
        output_tokens: u64,
        timestamp_ms: u64,
        is_hybrid: bool,
        has_pq_key: bool,
    ) -> u32;
    fn receipt_hash_request_id(
        req_ptr: *const u8,
        req_len: usize,
        hex_ptr: *mut u8,
        hex_len: usize,
    ) -> u32;

    // peer_attestation.sx
    fn peer_validate_id(peer_ptr: *const u8, peer_len: usize) -> u8;
    fn peer_record_expired(
        now_ms: u64,
        expires_at_ms: u64,
        now_mono_ms: u64,
        expires_at_mono_ms: u64,
    ) -> bool;
    fn peer_check_policy(
        hardware_mode: bool,
        require_blackwell: bool,
        is_blackwell: bool,
        require_fips: bool,
        is_fips: bool,
    ) -> u8;
    fn peer_verify_snp_report(
        report_ptr: *const u8,
        report_len: usize,
        allowed_ptr: *const u8,
        allowed_len: usize,
        vcek_ptr: *const u8,
        vcek_len: usize,
        report_data_ptr: *mut u8,
        report_data_len: usize,
    ) -> u8;
}

// ---------------------------------------------------------------------------
// Safe Rust wrappers
// ---------------------------------------------------------------------------

#[inline]
pub fn is_valid_bucket(value: usize, min_val: usize, max_val: usize) -> bool {
    unsafe { padding_is_valid_bucket(value, min_val, max_val) }
}

#[inline]
pub fn parse_padding_header(raw: &[u8]) -> Option<(usize, usize, u64)> {
    let mut req = 0usize;
    let mut res = 0usize;
    let mut jitter = 0u64;
    let ok =
        unsafe { padding_parse_header(raw.as_ptr(), raw.len(), &mut req, &mut res, &mut jitter) };
    ok.then_some((req, res, jitter))
}

#[inline]
pub fn jitter_next_delay(state: &mut JitterState, raw_rand: u64) -> u64 {
    unsafe { padding_jitter_next_delay(state, raw_rand) }
}

#[inline]
pub fn verify_frame(padded: &[u8], bucket: usize, pad_start: usize, pad_len: usize) -> u32 {
    unsafe { padding_verify_frame(padded.as_ptr(), padded.len(), bucket, pad_start, pad_len) }
}

#[inline]
pub fn route_from_path(path: &[u8]) -> u8 {
    unsafe { guardrail_route_from_path(path.as_ptr(), path.len()) }
}

#[inline]
pub fn route_evaluates_output(route: u8) -> bool {
    unsafe { guardrail_route_evaluates_output(route) }
}

#[inline]
pub fn validate_media_magic(mime_code: u8, data: &[u8]) -> bool {
    unsafe { guardrail_validate_media_magic(mime_code, data.as_ptr(), data.len()) }
}

#[inline]
pub fn check_media_budget(
    b64_len: usize,
    decoded_len: usize,
    total_bytes: &mut usize,
    parts_count: &mut usize,
) -> u32 {
    unsafe { guardrail_check_media_budget(b64_len, decoded_len, total_bytes, parts_count) }
}

#[inline]
pub fn hash_media(data: &[u8], digest_out: &mut [u8; 32]) -> u32 {
    unsafe { guardrail_hash_media(data.as_ptr(), data.len(), digest_out.as_mut_ptr(), 32) }
}

#[inline]
pub fn parse_verdict(verdict: &[u8]) -> u8 {
    unsafe { guardrail_parse_verdict(verdict.as_ptr(), verdict.len()) }
}

#[inline]
pub fn is_canonical_low_s(sig: &[u8; 64]) -> bool {
    unsafe { receipt_is_canonical_low_s(sig.as_ptr(), 64) }
}

#[inline]
pub fn normalize_low_s(sig: &mut [u8; 64]) -> bool {
    unsafe { receipt_normalize_low_s(sig.as_mut_ptr(), 64) }
}

#[inline]
pub fn check_payload_invariants(
    verdict: u8,
    has_manifest: bool,
    input_tokens: u64,
    output_tokens: u64,
    timestamp_ms: u64,
    is_hybrid: bool,
    has_pq_key: bool,
) -> u32 {
    unsafe {
        receipt_check_payload_invariants(
            verdict,
            has_manifest,
            input_tokens,
            output_tokens,
            timestamp_ms,
            is_hybrid,
            has_pq_key,
        )
    }
}

#[inline]
pub fn hash_request_id(req: &[u8], hex_out: &mut [u8; 64]) -> u32 {
    unsafe { receipt_hash_request_id(req.as_ptr(), req.len(), hex_out.as_mut_ptr(), 64) }
}

#[inline]
pub fn validate_peer_id(peer: &[u8]) -> u8 {
    unsafe { peer_validate_id(peer.as_ptr(), peer.len()) }
}

#[inline]
pub fn record_expired(
    now_ms: u64,
    expires_at_ms: u64,
    now_mono_ms: u64,
    expires_at_mono_ms: u64,
) -> bool {
    unsafe { peer_record_expired(now_ms, expires_at_ms, now_mono_ms, expires_at_mono_ms) }
}

#[inline]
pub fn check_policy(
    hardware_mode: bool,
    require_blackwell: bool,
    is_blackwell: bool,
    require_fips: bool,
    is_fips: bool,
) -> u8 {
    unsafe {
        peer_check_policy(
            hardware_mode,
            require_blackwell,
            is_blackwell,
            require_fips,
            is_fips,
        )
    }
}

#[inline]
pub fn verify_snp_report(
    report: &[u8],
    allowed_measurements: &[u8],
    vcek_pubkey: &[u8],
    report_data_out: &mut [u8; 64],
) -> u8 {
    unsafe {
        peer_verify_snp_report(
            report.as_ptr(),
            report.len(),
            allowed_measurements.as_ptr(),
            allowed_measurements.len(),
            vcek_pubkey.as_ptr(),
            vcek_pubkey.len(),
            report_data_out.as_mut_ptr(),
            64,
        )
    }
}
