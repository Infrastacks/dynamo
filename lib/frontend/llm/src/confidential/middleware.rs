// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Axum middleware for the five confidential inference routes.
//!
//! For each request it:
//! 1. opens an HPKE envelope (or, only when `DYN_CONFIDENTIAL_ALLOW_DIRECT_TLS`
//!    allows it, accepts plaintext JSON over the attested TLS listener);
//! 2. records the request ID in the [`AsyncReplayStore`]
//!    before any side effect;
//! 3. runs the input guardrail, then the inner handler, then the output guardrail;
//! 4. signs a metadata-only receipt;
//! 5. seals the response (buffered envelope or SSE records) with padding and jitter.
//!
//! Every response carries `x-infrastacks-enclave-binding`. Logs carry only
//! fixed error codes and counts, never request or response content.

use std::convert::Infallible;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use http_body_util::BodyExt as _;
use serde_json::Value;
use tokio::sync::mpsc;

use super::enclave_guardrail::{
    BufferPermit, GuardrailClient, InferenceRoute, InspectedStream, SidecarVerdict, Stage,
    StreamReject, extract_input, extract_output, inspect_stream, stream_usage_tokens, usage_tokens,
};
use super::guardrails::GuardrailMode;
use super::hex_lower;
use super::hpke::{
    AsyncReplayStore, HPKE_CONTENT_TYPE, HPKE_HEADER_ENCLAVE_BINDING, HPKE_HEADER_KEY_EPOCH,
    HPKE_HEADER_REPLICA_ID, HPKE_HEADER_STREAM, HPKE_HEADER_VERSION, HPKE_MAX_ENVELOPE_BYTES,
    HPKE_MAX_SSE_LINE_BYTES, HPKE_MAX_STREAM_CHUNKS, HPKE_REQUEST_ID_HEADER, HpkeReject,
    HpkeStreamSealer, KeySchedule, OpenConfig, OuterRequest, RECEIPT_REQUEST_HEADER, StreamRecord,
    check_outer_headers, fresh_response_salt, inner_response_fields, looks_like_hpke,
    max_buffered_plaintext_bytes, open_parsed, parse_envelope, replica_id, seal_buffered_response,
};
use super::padding::{HPKE_PADDING_HEADER, JitterBudget, PaddingPolicy};
use super::receipts::{
    GuardrailVerdict, RECEIPT_HEADER, ReceiptPayload, SignedReceipt, compute_request_id_hash,
    sign_metering_proof, sign_receipt,
};
use super::{ConfidentialState, EnclaveIdentity};
use crate::http::service::metering::{CONFIDENTIAL_METERING, ConfidentialMetering};

/// Largest plaintext JSON body accepted on the direct-TLS path.
pub const DIRECT_MAX_BODY_BYTES: usize = HPKE_MAX_ENVELOPE_BYTES;

/// Milliseconds since the Unix epoch.
pub fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn message_for(code: &str) -> &'static str {
    match code {
        "hpke_required" => "this deployment accepts only HPKE-sealed requests",
        "enclave_binding_mismatch" => "the request is sealed to a different enclave identity",
        "hpke_replay" => "the request ID was already used",
        "hpke_replay_cache_full" => "the replay cache is full; retry later",
        "hpke_unconfigured" => "HPKE is not configured on this replica",
        "guardrail_blocked_input" => "the request was blocked by the guardrail",
        "guardrail_blocked_output" => "the response was blocked by the guardrail",
        "guardrail_unavailable" => "the guardrail could not evaluate the content",
        "guardrail_non_text_input" => "the request holds content the guardrail cannot evaluate",
        "guardrail_buffer_overflow" => "the response exceeded the guardrail buffer limit",
        "receipt_signing_failed" => "the receipt could not be signed",
        "upstream_error" => "the model server returned an error",
        "upstream_response_failed" => "the model server response could not be read",
        "invalid_request_id" => "the request ID header must be 32 lowercase hex characters",
        "method_not_allowed" => "only POST is accepted",
        "not_found" => "not found",
        _ => "the request could not be processed",
    }
}

/// `{"error":{"code":...,"message":...}}` with a fixed message per code.
pub fn error_body(code: &str) -> String {
    use super::padding::JsonValue;
    JsonValue::object([(
        "error",
        JsonValue::object([
            ("code", JsonValue::str(code)),
            ("message", JsonValue::str(message_for(code))),
        ]),
    )])
    .to_compact()
}

fn log_reject(status: StatusCode, code: &'static str) {
    tracing::warn!(
        status = status.as_u16(),
        error_code = code,
        "confidential request rejected"
    );
}

impl ConfidentialState {
    /// Require this store in addition to the in-enclave guard on both HTTP paths.
    pub fn with_replay_store(mut self, store: Arc<dyn AsyncReplayStore>) -> Self {
        self.replay_guard.shared_store = Some(store);
        self
    }

    pub(super) fn replay_store(&self) -> &dyn AsyncReplayStore {
        self.replay_guard()
    }
}

fn plain_error(state: &ConfidentialState, status: StatusCode, code: &'static str) -> Response {
    error_for_identity(&state.identity(), status, code)
}
fn error_for_identity(
    identity: &EnclaveIdentity,
    status: StatusCode,
    code: &'static str,
) -> Response {
    log_reject(status, code);
    let response = (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        error_body(code),
    )
        .into_response();
    with_binding(identity, response)
}

/// Add the enclave binding and `no-store` to a confidential response.
fn with_binding(identity: &EnclaveIdentity, mut response: Response) -> Response {
    let headers = response.headers_mut();
    headers.insert(
        HPKE_HEADER_KEY_EPOCH,
        HeaderValue::from(identity.key_epoch()),
    );
    if let Ok(value) = HeaderValue::from_str(identity.binding_hex()) {
        headers.insert(HPKE_HEADER_ENCLAVE_BINDING, value);
    }
    headers.insert(
        HPKE_HEADER_REPLICA_ID,
        HeaderValue::from_str(&replica_id(identity.binding())).expect("hex replica ID"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

/// Final guardrail outcome: the receipt verdict and whether output is withheld.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Decision {
    pub verdict: GuardrailVerdict,
    pub withhold: bool,
}

/// Combine stage verdicts. Priority: error_fail_closed, block_input,
/// block_output, allow. An evaluation error withholds output in both modes;
/// a block withholds output only in enforce mode.
pub fn decide(
    mode: Option<GuardrailMode>,
    input: Option<SidecarVerdict>,
    output: Option<SidecarVerdict>,
) -> Decision {
    let Some(mode) = mode else {
        return Decision {
            verdict: GuardrailVerdict::Disabled,
            withhold: false,
        };
    };
    let enforce = mode == GuardrailMode::Enforce;
    let (verdict, withhold) = if input == Some(SidecarVerdict::ErrorFailClosed)
        || output == Some(SidecarVerdict::ErrorFailClosed)
    {
        (GuardrailVerdict::ErrorFailClosed, true)
    } else if input == Some(SidecarVerdict::Block) {
        (GuardrailVerdict::BlockInput, enforce)
    } else if output == Some(SidecarVerdict::Block) {
        (GuardrailVerdict::BlockOutput, enforce)
    } else {
        (GuardrailVerdict::Allow, false)
    };
    Decision { verdict, withhold }
}

fn withheld_code(verdict: GuardrailVerdict) -> &'static str {
    match verdict {
        GuardrailVerdict::BlockInput => "guardrail_blocked_input",
        GuardrailVerdict::BlockOutput => "guardrail_blocked_output",
        _ => "guardrail_unavailable",
    }
}

/// Sign a receipt when this identity holds a receipt key.
fn make_receipt(
    state: &ConfidentialState,
    identity: &EnclaveIdentity,
    request_id: &str,
    verdict: GuardrailVerdict,
    tokens: (u64, u64),
    hpke_encrypted: bool,
) -> Result<Option<SignedReceipt>, ()> {
    let Some(ecdsa) = identity.receipt_signing_key() else {
        return Ok(None);
    };
    let features = &state.policy().features;
    let payload = ReceiptPayload {
        request_id_hash: compute_request_id_hash(request_id),
        cluster_id: features.cluster_id.clone().unwrap_or_default(),
        deployment_id: features.deployment_id.clone().unwrap_or_default(),
        enclave_binding: identity.binding_hex().to_string(),
        model_manifest_sha256: state.policy().model_manifest_hex(),
        guardrail_verdict: verdict,
        guardrail_manifest_sha256: (verdict != GuardrailVerdict::Disabled)
            .then(|| features.guardrail.as_ref().map(|g| g.manifest_hex()))
            .flatten(),
        input_tokens: tokens.0,
        output_tokens: tokens.1,
        hpke_encrypted,
        timestamp_ms: now_ms().max(1) as u64,
    };
    sign_receipt(&payload, ecdsa, identity.pq_receipt_key())
        .and_then(|receipt| {
            if let Ok(context) = CONFIDENTIAL_METERING.try_with(Arc::clone) {
                context.attach(sign_metering_proof(
                    ecdsa,
                    &receipt,
                    identity.key_epoch(),
                    payload.timestamp_ms,
                )?)?;
            }
            Ok(Some(receipt))
        })
        .map_err(|_| {
            tracing::error!(
                error_code = "receipt_signing_failed",
                "receipt signing failed"
            );
        })
}

/// Input guardrail result: proceed with the sidecar verdict, or withhold.
enum InputOutcome {
    Proceed(Option<SidecarVerdict>),
    Withhold {
        code: &'static str,
        verdict: GuardrailVerdict,
    },
}

async fn evaluate_input(
    guardrail: Option<&GuardrailClient>,
    route: InferenceRoute,
    body: &Value,
) -> InputOutcome {
    let Some(client) = guardrail else {
        return InputOutcome::Proceed(None);
    };
    let Ok(text) = extract_input(route, body) else {
        return InputOutcome::Withhold {
            code: "guardrail_non_text_input",
            verdict: GuardrailVerdict::ErrorFailClosed,
        };
    };
    let verdict = client.evaluate(Stage::Input, &text).await;
    let decision = decide(Some(client.mode()), Some(verdict), None);
    if decision.withhold {
        InputOutcome::Withhold {
            code: withheld_code(decision.verdict),
            verdict: decision.verdict,
        }
    } else {
        InputOutcome::Proceed(Some(verdict))
    }
}

/// Output verdict for a complete buffered JSON response.
async fn evaluate_buffered_output(
    client: &GuardrailClient,
    route: InferenceRoute,
    body: Option<&Value>,
) -> Option<SidecarVerdict> {
    if !route.evaluates_output() {
        return None;
    }
    let Some(text) = body.and_then(|value| extract_output(route, value).ok()) else {
        return Some(SidecarVerdict::ErrorFailClosed);
    };
    Some(client.evaluate(Stage::Output, &text).await)
}

/// Inspect a complete buffered stream and, for routes whose output is
/// evaluated, ask the sidecar. `Err` carries the fixed code to fail with.
async fn evaluate_stream(
    client: &GuardrailClient,
    route: InferenceRoute,
    events: Vec<String>,
) -> (
    Result<InspectedStream, &'static str>,
    Option<SidecarVerdict>,
) {
    let inspected = match inspect_stream(route, events) {
        Ok(inspected) => inspected,
        Err(StreamReject::UpstreamError) => return (Err("upstream_error"), None),
        Err(StreamReject::Unsupported) => {
            return (
                Err("guardrail_unavailable"),
                Some(SidecarVerdict::ErrorFailClosed),
            );
        }
    };
    let verdict = if route.evaluates_output() {
        Some(client.evaluate(Stage::Output, &inspected.text).await)
    } else {
        None
    };
    (Ok(inspected), verdict)
}

/// One parsed SSE event.
#[derive(Clone, PartialEq, Eq)]
pub enum SseEvent {
    Data(String),
    Done,
}

/// Prints only the event kind: data is confidential.
impl std::fmt::Debug for SseEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Data(data) => write!(f, "Data({} bytes)", data.len()),
            Self::Done => f.write_str("Done"),
        }
    }
}

/// Parser error code for a buffer budget overflow.
pub const SSE_BUFFER_OVERFLOW: &str = "guardrail_buffer_overflow";

/// Reserve `bytes` on `budget`, when there is one.
fn charge(budget: &mut Option<&mut BufferPermit>, bytes: usize) -> Result<(), &'static str> {
    match budget {
        Some(permit) => permit.grow(bytes).map_err(|_| SSE_BUFFER_OVERFLOW),
        None => Ok(()),
    }
}

fn release(budget: &mut Option<&mut BufferPermit>, bytes: usize) {
    if let Some(permit) = budget {
        permit.release(bytes);
    }
}

/// Incremental SSE parser. Comment, `event`, `id`, and `retry` lines are
/// ignored. A second `data` line in one event fails closed at once.
///
/// Every line, complete or not, is checked against the line limit before it
/// is copied. With a budget, the parser reserves the bytes of its unfinished
/// line and of the current event's data before it allocates them; the data
/// bytes stay reserved when the event is handed to the caller.
#[derive(Debug, Default)]
pub struct SseParser {
    /// The unfinished line carried to the next chunk.
    partial: Vec<u8>,
    /// The `data` value of the current event.
    data: Option<String>,
}

impl SseParser {
    pub fn feed(
        &mut self,
        chunk: &[u8],
        out: &mut Vec<SseEvent>,
        mut budget: Option<&mut BufferPermit>,
    ) -> Result<(), &'static str> {
        let mut rest = chunk;
        while let Some(end) = rest.iter().position(|&b| b == b'\n') {
            let segment = &rest[..end];
            rest = &rest[end + 1..];
            if self.partial.len() + segment.len() > HPKE_MAX_SSE_LINE_BYTES {
                return Err("sse_line_too_long");
            }
            if self.partial.is_empty() {
                self.line(strip_cr(segment), 0, out, &mut budget)?;
            } else {
                charge(&mut budget, segment.len())?;
                self.partial.extend_from_slice(segment);
                let line = std::mem::take(&mut self.partial);
                self.line(strip_cr(&line), line.len(), out, &mut budget)?;
            }
        }
        if self.partial.len() + rest.len() > HPKE_MAX_SSE_LINE_BYTES {
            return Err("sse_line_too_long");
        }
        charge(&mut budget, rest.len())?;
        self.partial.extend_from_slice(rest);
        Ok(())
    }

    /// Flush a final event that has no trailing blank line.
    pub fn finish(
        &mut self,
        out: &mut Vec<SseEvent>,
        mut budget: Option<&mut BufferPermit>,
    ) -> Result<(), &'static str> {
        if !self.partial.is_empty() {
            let line = std::mem::take(&mut self.partial);
            self.line(strip_cr(&line), line.len(), out, &mut budget)?;
        }
        self.line(b"", 0, out, &mut budget)
    }

    /// Handle one line. `held` bytes of the line are already reserved.
    fn line(
        &mut self,
        line: &[u8],
        held: usize,
        out: &mut Vec<SseEvent>,
        budget: &mut Option<&mut BufferPermit>,
    ) -> Result<(), &'static str> {
        let line = std::str::from_utf8(line).map_err(|_| "sse_not_utf8")?;
        if line.is_empty() {
            if let Some(data) = self.data.take() {
                if data == "[DONE]" {
                    release(budget, data.len());
                    out.push(SseEvent::Done);
                } else {
                    out.push(SseEvent::Data(data));
                }
            }
        } else if let Some(value) = line.strip_prefix("data:") {
            if self.data.is_some() {
                return Err("sse_multiline_data");
            }
            let value = value.strip_prefix(' ').unwrap_or(value);
            charge(budget, value.len())?;
            self.data = Some(value.to_string());
        }
        release(budget, held);
        Ok(())
    }
}

fn strip_cr(line: &[u8]) -> &[u8] {
    line.strip_suffix(b"\r").unwrap_or(line)
}

/// Most events one buffered stream may hold: each becomes a sealed record,
/// and the receipt and final record need two more.
const MAX_BUFFERED_STREAM_EVENTS: usize = (HPKE_MAX_STREAM_CHUNKS - 2) as usize;

/// How a buffered upstream stream ended.
enum Collected {
    /// `done` is true when the upstream ended with `[DONE]`.
    Complete {
        events: Vec<String>,
        done: bool,
    },
    Overflow,
    Failed(&'static str),
    Disconnected,
}

fn parser_failure(code: &'static str) -> Collected {
    if code == SSE_BUFFER_OVERFLOW {
        Collected::Overflow
    } else {
        Collected::Failed(code)
    }
}

/// Keep one parsed event under `permit`: its data is already reserved by the
/// parser, so only the entry itself is charged here.
fn keep_event(events: &mut Vec<String>, data: String, permit: &mut BufferPermit) -> bool {
    if events.len() >= MAX_BUFFERED_STREAM_EVENTS
        || permit.grow(std::mem::size_of::<String>()).is_err()
    {
        return false;
    }
    events.push(data);
    true
}

/// Read a whole upstream SSE body under `permit`. Collection stops at the
/// first `[DONE]`: bytes after it are never kept or released.
async fn collect_stream(
    mut body: Body,
    permit: &mut BufferPermit,
    tx: Option<&mpsc::Sender<Result<Bytes, Infallible>>>,
) -> Collected {
    let mut parser = SseParser::default();
    let mut parsed = Vec::new();
    let mut events = Vec::new();
    loop {
        let frame = match tx {
            Some(tx) => tokio::select! {
                _ = tx.closed() => return Collected::Disconnected,
                frame = body.frame() => frame,
            },
            None => body.frame().await,
        };
        let chunk = match frame {
            None => break,
            Some(Err(_)) => return Collected::Failed("upstream_stream_failed"),
            Some(Ok(frame)) => match frame.into_data() {
                Ok(data) => data,
                Err(_) => continue,
            },
        };
        if let Err(code) = parser.feed(&chunk, &mut parsed, Some(&mut *permit)) {
            return parser_failure(code);
        }
        for event in parsed.drain(..) {
            match event {
                SseEvent::Data(data) => {
                    if !keep_event(&mut events, data, permit) {
                        return Collected::Overflow;
                    }
                }
                SseEvent::Done => return Collected::Complete { events, done: true },
            }
        }
    }
    if let Err(code) = parser.finish(&mut parsed, Some(&mut *permit)) {
        return parser_failure(code);
    }
    for event in parsed {
        match event {
            SseEvent::Data(data) => {
                if !keep_event(&mut events, data, permit) {
                    return Collected::Overflow;
                }
            }
            SseEvent::Done => return Collected::Complete { events, done: true },
        }
    }
    Collected::Complete {
        events,
        done: false,
    }
}

/// Why a buffered response body could not be collected.
enum BodyError {
    /// Larger than the per-response limit.
    TooLarge,
    /// The shared guardrail buffer budget is exhausted.
    Overflow,
    /// The upstream body failed.
    Failed,
}

/// Collect a response body of at most `limit` bytes. With a permit, every
/// frame is reserved on the shared budget before it is kept.
async fn collect_body(
    mut body: Body,
    limit: usize,
    mut permit: Option<&mut BufferPermit>,
) -> Result<Vec<u8>, BodyError> {
    let mut out = Vec::new();
    while let Some(frame) = body.frame().await {
        let Ok(data) = frame.map_err(|_| BodyError::Failed)?.into_data() else {
            continue;
        };
        if out.len() + data.len() > limit {
            return Err(BodyError::TooLarge);
        }
        if let Some(permit) = permit.as_deref_mut() {
            permit.grow(data.len()).map_err(|_| BodyError::Overflow)?;
        }
        out.extend_from_slice(&data);
    }
    Ok(out)
}

/// The receipt verdict for a replaced upstream error: the output was not
/// evaluated and was withheld.
fn upstream_error_verdict(
    mode: Option<GuardrailMode>,
    input: Option<SidecarVerdict>,
) -> GuardrailVerdict {
    let output = mode.map(|_| SidecarVerdict::ErrorFailClosed);
    decide(mode, input, output).verdict
}

fn is_event_stream(response: &Response) -> bool {
    response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| {
            ct.split(';')
                .next()
                .unwrap_or_default()
                .trim()
                .eq_ignore_ascii_case("text/event-stream")
        })
}

fn content_type_of(response: &Response) -> String {
    response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string()
}

/// The parsed request body and its `stream` flag.
fn parse_body(raw: &str) -> Result<(Value, bool), &'static str> {
    let value: Value = serde_json::from_str(raw).map_err(|_| "invalid_json_body")?;
    if !value.is_object() {
        return Err("invalid_json_body");
    }
    let stream = match value.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => return Err("invalid_stream_flag"),
    };
    Ok((value, stream))
}

/// Non-inference routes a confidential frontend serves (GET or HEAD only).
pub const CONFIDENTIAL_SYSTEM_PATHS: &[&str] = &[
    super::ATTESTATION_PATH,
    "/health",
    "/live",
    "/metrics",
    "/v1/models",
];

/// True for the only method/path pairs reachable in confidential mode:
/// `POST` on the five inference routes, and `GET`/`HEAD` on [`CONFIDENTIAL_SYSTEM_PATHS`].
pub fn confidential_route_allowed(method: &Method, path: &str) -> bool {
    if *method == Method::POST {
        InferenceRoute::from_path(path).is_some()
    } else if *method == Method::GET || *method == Method::HEAD {
        CONFIDENTIAL_SYSTEM_PATHS.contains(&path)
    } else {
        false
    }
}

/// Outermost default-deny layer: every other route answers 404.
pub async fn confidential_route_gate(
    State(state): State<Arc<ConfidentialState>>,
    request: Request,
    next: Next,
) -> Response {
    if confidential_route_allowed(request.method(), request.uri().path()) {
        next.run(request).await
    } else {
        plain_error(&state, StatusCode::NOT_FOUND, "not_found")
    }
}

/// Confidential processing for the five inference routes. Any other path answers 404.
pub async fn confidential_middleware(
    State(state): State<Arc<ConfidentialState>>,
    request: Request,
    next: Next,
) -> Response {
    let Some(route) = InferenceRoute::from_path(request.uri().path()) else {
        return plain_error(&state, StatusCode::NOT_FOUND, "not_found");
    };
    if request.method() != Method::POST {
        return plain_error(&state, StatusCode::METHOD_NOT_ALLOWED, "method_not_allowed");
    }
    CONFIDENTIAL_METERING
        .scope(Arc::new(ConfidentialMetering::default()), async {
            let _registration = dynamo_runtime::logging::current_span_request_id().and_then(|id| {
                CONFIDENTIAL_METERING
                    .try_with(|context| context.register(id))
                    .ok()
                    .flatten()
            });
            if looks_like_hpke(request.headers()) {
                hpke_request(state, route, request, next).await
            } else {
                direct_request(state, route, request, next).await
            }
        })
        .await
}

// ---------------------------------------------------------------------------
// HPKE path
// ---------------------------------------------------------------------------

/// Everything needed to seal responses for one opened request.
struct Sealer {
    identity: Arc<EnclaveIdentity>,
    state: Arc<ConfidentialState>,
    request_id: String,
    schedule: KeySchedule,
    request_aad_hash: [u8; 32],
    padding: Option<PaddingPolicy>,
}

impl Sealer {
    fn res_bucket(&self) -> usize {
        self.padding.map_or(0, |p| p.res_bucket_bytes)
    }

    /// A buffered sealed response. The outer status is always 200.
    fn buffered(
        &self,
        status: StatusCode,
        content_type: &str,
        body: String,
        receipt: Option<&SignedReceipt>,
    ) -> Response {
        let mut headers = vec![("content-type".to_string(), content_type.to_string())];
        if let Some(receipt) = receipt {
            headers.push((RECEIPT_HEADER.to_string(), receipt.to_header_value()));
        }
        let fields = inner_response_fields(&self.request_id, status.as_u16(), Some(headers), body);
        let sealed = seal_buffered_response(
            &self.schedule,
            self.identity.binding_hex(),
            &self.request_id,
            &self.request_aad_hash,
            fields,
            self.res_bucket(),
            fresh_response_salt(),
        );
        match sealed {
            Ok(envelope) => with_binding(
                &self.identity,
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, HPKE_CONTENT_TYPE)],
                    envelope,
                )
                    .into_response(),
            ),
            Err(_) if status != StatusCode::BAD_GATEWAY => {
                self.error(StatusCode::BAD_GATEWAY, "upstream_response_too_large", None)
            }
            Err(_) => plain_error(
                &self.state,
                StatusCode::INTERNAL_SERVER_ERROR,
                "response_seal_failed",
            ),
        }
    }

    fn error(
        &self,
        status: StatusCode,
        code: &'static str,
        receipt: Option<&SignedReceipt>,
    ) -> Response {
        log_reject(status, code);
        self.buffered(status, "application/json", error_body(code), receipt)
    }

    fn stream_sealer(&self) -> Option<HpkeStreamSealer> {
        HpkeStreamSealer::new(
            &self.schedule,
            self.identity.binding_hex(),
            &self.request_id,
            self.request_aad_hash,
            self.res_bucket(),
            fresh_response_salt(),
        )
        .ok()
    }

    /// A complete SSE response holding only `receipt` (when present) and a final error.
    fn stream_error(&self, code: &'static str, receipt: Option<SignedReceipt>) -> Response {
        log_reject(StatusCode::UNPROCESSABLE_ENTITY, code);
        let Some(mut sealer) = self.stream_sealer() else {
            return self.error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "response_seal_failed",
                None,
            );
        };
        let mut body = String::new();
        if let Some(receipt) = receipt
            && let Ok(frame) = sealer.seal(StreamRecord::Receipt(receipt.json().clone()))
        {
            body.push_str(&frame);
        }
        match sealer.seal(error_record(code)) {
            Ok(frame) => body.push_str(&frame),
            Err(_) => {
                return self.error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "response_seal_failed",
                    None,
                );
            }
        }
        sse_response(&self.identity, Body::from(body))
    }
}

fn error_record(code: &str) -> StreamRecord {
    StreamRecord::Error {
        code: code.to_string(),
        message: message_for(code).to_string(),
    }
}

fn sse_response(identity: &EnclaveIdentity, body: Body) -> Response {
    with_binding(
        identity,
        (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/event-stream")],
            body,
        )
            .into_response(),
    )
}

/// Headers removed from the outer request before the inner handler sees it.
const OUTER_ONLY_HEADERS: &[&str] = &[
    HPKE_HEADER_VERSION,
    HPKE_HEADER_STREAM,
    HPKE_HEADER_ENCLAVE_BINDING,
    HPKE_HEADER_KEY_EPOCH,
    HPKE_REQUEST_ID_HEADER,
    HPKE_PADDING_HEADER,
    RECEIPT_REQUEST_HEADER,
    "accept",
    "accept-encoding",
    "content-encoding",
    "content-type",
    "content-length",
    "transfer-encoding",
    "openai-beta",
    "anthropic-version",
];

/// Inner headers forwarded to the handler (the rest are protocol-only).
const FORWARDED_INNER_HEADERS: &[&str] = &["accept", "openai-beta", "anthropic-version"];

fn inner_handler_headers(
    outer: &HeaderMap,
    inner: &[(String, String)],
    body_len: usize,
) -> HeaderMap {
    let mut headers = outer.clone();
    for name in OUTER_ONLY_HEADERS {
        headers.remove(*name);
    }
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(body_len));
    for (name, value) in inner {
        if FORWARDED_INNER_HEADERS.contains(&name.as_str())
            && let (Ok(name), Ok(value)) = (
                HeaderName::from_bytes(name.as_bytes()),
                HeaderValue::from_str(value),
            )
        {
            headers.insert(name, value);
        }
    }
    headers
}

async fn hpke_request(
    state: Arc<ConfidentialState>,
    route: InferenceRoute,
    request: Request,
    next: Next,
) -> Response {
    let reject = |r: HpkeReject| plain_error(&state, r.status, r.code);
    let (parts, body) = request.into_parts();
    let (stream, request_id_header, padding_header) = match check_outer_headers(&parts.headers) {
        Ok((stream, id, padding)) => (stream, id.map(str::to_string), padding.map(str::to_string)),
        Err(r) => return reject(r),
    };
    let Some(deployment_id) = state.policy().features.deployment_id.clone() else {
        return plain_error(&state, StatusCode::SERVICE_UNAVAILABLE, "hpke_unconfigured");
    };
    let Ok(envelope) = axum::body::to_bytes(body, HPKE_MAX_ENVELOPE_BYTES).await else {
        return plain_error(
            &state,
            StatusCode::PAYLOAD_TOO_LARGE,
            "hpke_envelope_too_large",
        );
    };
    let parsed = match parse_envelope(&envelope) {
        Ok(parsed) => parsed,
        Err(r) => return reject(r),
    };
    drop(envelope);
    let now = now_ms();
    let mismatch = || plain_error(&state, StatusCode::CONFLICT, "enclave_binding_mismatch");
    if parts.headers.contains_key(HPKE_HEADER_ENCLAVE_BINDING)
        && !super::single_header(&parts.headers, HPKE_HEADER_ENCLAVE_BINDING)
            .is_some_and(|h| h.eq_ignore_ascii_case(&parsed.binding))
    {
        return mismatch();
    }
    let Some(identity) = state.resolve_identity_for_binding(&parsed.binding, now) else {
        return mismatch();
    };
    let config = OpenConfig {
        enclave_binding_hex: identity.binding_hex(),
        deployment_id: &deployment_id,
        classical_private_key: identity.hpke_private_key(),
        classical_public_key: identity.hpke_public_key(),
        xwing_key: identity.pq_hpke_key(),
        require_pq: state.policy().features.require_pq_hpke,
        now_ms: now,
    };
    let outer = OuterRequest {
        method: parts.method.as_str(),
        path: parts.uri.path(),
        stream,
        request_id_header: request_id_header.as_deref(),
        padding_header: padding_header.as_deref(),
    };
    let opened = match open_parsed(parsed, &outer, &config) {
        Ok(opened) => opened,
        Err(r) => return reject(r),
    };
    if let Err(replay) = state
        .replay_store()
        .reserve_scoped_at(
            identity.binding(),
            &opened.request_id,
            opened.issued_at_ms,
            now_ms(),
        )
        .await
    {
        return reject(replay.reject());
    }
    let inner_headers = opened.headers;
    let inner_body = opened.body;
    let sealer = Sealer {
        identity,
        state: state.clone(),
        request_id: opened.request_id,
        schedule: opened.schedule,
        request_aad_hash: opened.request_aad_hash,
        padding: opened.padding,
    };
    tracing::debug!(
        suite = ?opened.suite,
        stream,
        route = route.path(),
        "confidential HPKE request opened"
    );

    // From here every response is sealed to the client.
    let (body_value, body_stream) = match parse_body(&inner_body) {
        Ok(parsed) => parsed,
        Err(code) => return sealer.error(StatusCode::BAD_REQUEST, code, None),
    };
    if body_stream != stream {
        return sealer.error(StatusCode::BAD_REQUEST, "hpke_stream_mismatch", None);
    }
    let guardrail = state.guardrail();
    let mode = guardrail.map(GuardrailClient::mode);
    let input = match evaluate_input(guardrail, route, &body_value).await {
        InputOutcome::Proceed(verdict) => verdict,
        InputOutcome::Withhold { code, verdict } => {
            let Ok(receipt) = make_receipt(
                &state,
                &sealer.identity,
                &sealer.request_id,
                verdict,
                (0, 0),
                true,
            ) else {
                return sealer.error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "receipt_signing_failed",
                    None,
                );
            };
            return if stream {
                sealer.stream_error(code, receipt)
            } else {
                sealer.error(StatusCode::UNPROCESSABLE_ENTITY, code, receipt.as_ref())
            };
        }
    };
    drop(body_value);

    let headers = inner_handler_headers(&parts.headers, &inner_headers, inner_body.len());
    let mut inner_parts = parts;
    inner_parts.headers = headers;
    let response = next
        .run(Request::from_parts(inner_parts, Body::from(inner_body)))
        .await;

    if stream && response.status() == StatusCode::OK && is_event_stream(&response) {
        return hpke_stream_response(sealer, route, mode, input, response);
    }
    if stream && response.status().as_u16() < 400 {
        return sealer.error(StatusCode::BAD_GATEWAY, "upstream_not_streaming", None);
    }
    hpke_buffered_response(sealer, route, mode, input, response).await
}

async fn hpke_buffered_response(
    sealer: Sealer,
    route: InferenceRoute,
    mode: Option<GuardrailMode>,
    input: Option<SidecarVerdict>,
    response: Response,
) -> Response {
    let state = sealer.state.clone();
    let status = response.status();
    if !status.is_success() {
        // The upstream body and headers may hold diagnostics: seal a fixed error.
        drop(response);
        let verdict = upstream_error_verdict(mode, input);
        let Ok(receipt) = make_receipt(
            &state,
            &sealer.identity,
            &sealer.request_id,
            verdict,
            (0, 0),
            true,
        ) else {
            return sealer.error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "receipt_signing_failed",
                None,
            );
        };
        return sealer.error(status, "upstream_error", receipt.as_ref());
    }
    let content_type = content_type_of(&response);
    let limit = max_buffered_plaintext_bytes(&sealer.request_id);
    // A guarded response is held under the shared budget through evaluation.
    let mut permit = state.guardrail().map(|_| state.buffer_budget().permit());
    let bytes = match collect_body(response.into_body(), limit, permit.as_mut()).await {
        Ok(bytes) => bytes,
        Err(BodyError::TooLarge) => {
            return sealer.error(StatusCode::BAD_GATEWAY, "upstream_response_too_large", None);
        }
        Err(BodyError::Failed) => {
            return sealer.error(StatusCode::BAD_GATEWAY, "upstream_response_failed", None);
        }
        Err(BodyError::Overflow) => {
            let verdict = GuardrailVerdict::ErrorFailClosed;
            let receipt = make_receipt(
                &state,
                &sealer.identity,
                &sealer.request_id,
                verdict,
                (0, 0),
                true,
            )
            .ok()
            .flatten();
            return sealer.error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "guardrail_buffer_overflow",
                receipt.as_ref(),
            );
        }
    };
    let Ok(text) = String::from_utf8(bytes) else {
        return sealer.error(StatusCode::BAD_GATEWAY, "upstream_response_not_utf8", None);
    };
    let parsed = serde_json::from_str::<Value>(&text).ok();
    let output = match state.guardrail() {
        Some(client) => evaluate_buffered_output(client, route, parsed.as_ref()).await,
        None => None,
    };
    let decision = decide(mode, input, output);
    let tokens = if decision.withhold {
        (parsed.as_ref().and_then(usage_tokens).map_or(0, |t| t.0), 0)
    } else {
        parsed.as_ref().and_then(usage_tokens).unwrap_or((0, 0))
    };
    let Ok(receipt) = make_receipt(
        &state,
        &sealer.identity,
        &sealer.request_id,
        decision.verdict,
        tokens,
        true,
    ) else {
        return sealer.error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "receipt_signing_failed",
            None,
        );
    };
    if decision.withhold {
        return sealer.error(
            StatusCode::UNPROCESSABLE_ENTITY,
            withheld_code(decision.verdict),
            receipt.as_ref(),
        );
    }
    let response = sealer.buffered(status, &content_type, text, receipt.as_ref());
    drop(permit);
    response
}

fn hpke_stream_response(
    sealer: Sealer,
    route: InferenceRoute,
    mode: Option<GuardrailMode>,
    input: Option<SidecarVerdict>,
    response: Response,
) -> Response {
    let Some(stream_sealer) = sealer.stream_sealer() else {
        return sealer.error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "response_seal_failed",
            None,
        );
    };
    let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(16);
    let task = StreamTask {
        identity: sealer.identity.clone(),
        state: sealer.state.clone(),
        request_id: sealer.request_id.clone(),
        route,
        mode,
        input,
        sealer: stream_sealer,
        jitter: JitterBudget::new(sealer.padding.map_or(0, |p| p.max_jitter_ms)),
        tx,
    };
    let stream = task.run(response.into_body());
    if let Ok(context) = CONFIDENTIAL_METERING.try_with(Arc::clone) {
        tokio::spawn(CONFIDENTIAL_METERING.scope(context, stream));
    } else {
        tokio::spawn(stream);
    }
    let body = Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx));
    sse_response(&sealer.identity, body)
}

/// Drives one sealed response stream. Dropping the upstream body (on client
/// disconnect or failure) cancels generation.
struct StreamTask {
    identity: Arc<EnclaveIdentity>,
    state: Arc<ConfidentialState>,
    request_id: String,
    route: InferenceRoute,
    mode: Option<GuardrailMode>,
    input: Option<SidecarVerdict>,
    sealer: HpkeStreamSealer,
    jitter: JitterBudget,
    tx: mpsc::Sender<Result<Bytes, Infallible>>,
}

impl StreamTask {
    async fn emit(&mut self, record: StreamRecord) -> Result<(), ()> {
        let frame = self.sealer.seal(record).map_err(|_| ())?;
        self.tx.send(Ok(Bytes::from(frame))).await.map_err(|_| ())
    }

    async fn emit_data(&mut self, data: String) -> Result<(), ()> {
        let delay = self.jitter.next_delay();
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
        match self.sealer.seal(StreamRecord::Data(data)) {
            Ok(frame) => self.tx.send(Ok(Bytes::from(frame))).await.map_err(|_| ()),
            Err(_) => {
                self.fail("stream_record_rejected", None).await;
                Err(())
            }
        }
    }

    /// Emit an optional receipt and a final error.
    async fn fail(&mut self, code: &'static str, verdict: Option<GuardrailVerdict>) {
        log_reject(StatusCode::UNPROCESSABLE_ENTITY, code);
        if self.sealer.is_finished() {
            return;
        }
        if let Some(verdict) = verdict
            && let Ok(Some(receipt)) = make_receipt(
                &self.state,
                &self.identity,
                &self.request_id,
                verdict,
                (0, 0),
                true,
            )
        {
            let _ = self
                .emit(StreamRecord::Receipt(receipt.json().clone()))
                .await;
        }
        let _ = self.emit(error_record(code)).await;
    }

    async fn finish(&mut self, verdict: GuardrailVerdict, tokens: (u64, u64)) {
        let tokens = stream_counts(tokens);
        match make_receipt(
            &self.state,
            &self.identity,
            &self.request_id,
            verdict,
            tokens,
            true,
        ) {
            Ok(receipt) => {
                if let Some(receipt) = receipt
                    && self
                        .emit(StreamRecord::Receipt(receipt.json().clone()))
                        .await
                        .is_err()
                {
                    return;
                }
                let _ = self.emit(StreamRecord::Done).await;
            }
            Err(()) => self.fail("receipt_signing_failed", None).await,
        }
    }

    async fn run(mut self, body: Body) {
        match self.state.guardrail().cloned() {
            Some(client) => self.run_guarded(body, client).await,
            None => self.run_passthrough(body).await,
        }
    }

    async fn run_guarded(&mut self, body: Body, client: GuardrailClient) {
        let mut permit = self.state.buffer_budget().permit();
        let collected = collect_stream(body, &mut permit, Some(&self.tx)).await;
        let events = match collected {
            Collected::Complete { events, .. } => events,
            Collected::Disconnected => return,
            Collected::Overflow => {
                return self
                    .fail(
                        "guardrail_buffer_overflow",
                        Some(GuardrailVerdict::ErrorFailClosed),
                    )
                    .await;
            }
            Collected::Failed(code) => {
                return self
                    .fail(code, Some(GuardrailVerdict::ErrorFailClosed))
                    .await;
            }
        };
        let (inspected, output) = evaluate_stream(&client, self.route, events).await;
        let decision = decide(self.mode, self.input, output);
        let inspected = match inspected {
            Ok(inspected) if !decision.withhold => inspected,
            Ok(_) => {
                let code = withheld_code(decision.verdict);
                return self.fail(code, Some(decision.verdict)).await;
            }
            Err(code) => {
                return self
                    .fail(code, Some(GuardrailVerdict::ErrorFailClosed))
                    .await;
            }
        };
        let tokens = stream_usage_tokens(&inspected.events);
        // Only validated events are released; the final record is generated here.
        for event in inspected.events {
            if self.emit_data(event).await.is_err() {
                return;
            }
        }
        drop(permit);
        self.finish(decision.verdict, tokens).await;
    }

    async fn run_passthrough(&mut self, mut body: Body) {
        let mut parser = SseParser::default();
        let mut parsed = Vec::new();
        let mut tokens = (0u64, 0u64);
        let verdict = decide(self.mode, self.input, None).verdict;
        loop {
            let frame = tokio::select! {
                _ = self.tx.closed() => return,
                frame = body.frame() => frame,
            };
            let chunk = match frame {
                None => break,
                Some(Err(_)) => return self.fail("upstream_stream_failed", None).await,
                Some(Ok(frame)) => match frame.into_data() {
                    Ok(data) => data,
                    Err(_) => continue,
                },
            };
            if let Err(code) = parser.feed(&chunk, &mut parsed, None) {
                return self.fail(code, None).await;
            }
            for event in std::mem::take(&mut parsed) {
                match event {
                    SseEvent::Data(data) => {
                        if data.contains("usage")
                            && let Ok(value) = serde_json::from_str::<Value>(&data)
                            && let Some((input, output)) = usage_tokens(&value)
                        {
                            tokens = (tokens.0.max(input), tokens.1.max(output));
                        }
                        if self.emit_data(data).await.is_err() {
                            return;
                        }
                    }
                    SseEvent::Done => return self.finish(verdict, tokens).await,
                }
            }
        }
        if let Err(code) = parser.finish(&mut parsed, None) {
            return self.fail(code, None).await;
        }
        for event in parsed {
            if let SseEvent::Data(data) = event
                && self.emit_data(data).await.is_err()
            {
                return;
            }
        }
        self.finish(verdict, tokens).await;
    }
}

// ---------------------------------------------------------------------------
// Direct-TLS path
// ---------------------------------------------------------------------------

/// The effective Direct TLS request ID: the caller's `x-infrastacks-request-id`
/// (exactly one value of 32 lowercase hex characters), or a fresh random ID.
/// A malformed or repeated header is refused, not replaced.
fn direct_request_id(headers: &HeaderMap) -> Result<String, ()> {
    let mut values = headers.get_all(HPKE_REQUEST_ID_HEADER).iter();
    match (values.next(), values.next()) {
        (None, _) => {
            let mut raw = [0u8; 16];
            aws_lc_rs::rand::fill(&mut raw).expect("system RNG");
            Ok(hex_lower(&raw))
        }
        (Some(value), None) => match value.to_str() {
            Ok(id)
                if id.len() == 32 && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) =>
            {
                Ok(id.to_string())
            }
            _ => Err(()),
        },
        _ => Err(()),
    }
}

fn add_receipt_header(mut response: Response, receipt: Option<&SignedReceipt>) -> Response {
    if let Some(receipt) = receipt
        && let Ok(value) = HeaderValue::from_str(&receipt.to_header_value())
    {
        response.headers_mut().insert(RECEIPT_HEADER, value);
    }
    response
}

fn direct_error(
    identity: &EnclaveIdentity,
    status: StatusCode,
    code: &'static str,
    receipt: Option<&SignedReceipt>,
) -> Response {
    add_receipt_header(error_for_identity(identity, status, code), receipt)
}

async fn direct_request(
    state: Arc<ConfidentialState>,
    route: InferenceRoute,
    request: Request,
    next: Next,
) -> Response {
    let features = &state.policy().features;
    if !features.allow_direct_tls || features.require_pq_hpke {
        return plain_error(&state, StatusCode::UNPROCESSABLE_ENTITY, "hpke_required");
    }
    // Reserve the effective request ID before any evaluation or dispatch, in
    // the same replay cache as HPKE request IDs.
    let Ok(request_id) = direct_request_id(request.headers()) else {
        return plain_error(&state, StatusCode::BAD_REQUEST, "invalid_request_id");
    };
    let identity = state.identity();
    if let Err(replay) = state
        .replay_store()
        .reserve_scoped(&[0; 32], &request_id, now_ms())
        .await
    {
        let reject = replay.reject();
        return plain_error(&state, reject.status, reject.code);
    }
    let guardrail = state.guardrail().cloned();
    let receipts = identity.receipt_signing_key().is_some();
    if guardrail.is_none() && !receipts {
        let response = next.run(request).await;
        if !response.status().is_success() {
            return error_for_identity(&identity, response.status(), "upstream_error");
        }
        return with_binding(&identity, response);
    }
    let (parts, body) = request.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, DIRECT_MAX_BODY_BYTES).await else {
        return error_for_identity(
            &identity,
            StatusCode::PAYLOAD_TOO_LARGE,
            "request_too_large",
        );
    };
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return error_for_identity(&identity, StatusCode::BAD_REQUEST, "invalid_json_body");
    };
    let (body_value, stream) = match parse_body(text) {
        Ok(parsed) => parsed,
        Err(code) => return error_for_identity(&identity, StatusCode::BAD_REQUEST, code),
    };
    let mode = guardrail.as_ref().map(GuardrailClient::mode);
    let input = match evaluate_input(guardrail.as_ref(), route, &body_value).await {
        InputOutcome::Proceed(verdict) => verdict,
        InputOutcome::Withhold { code, verdict } => {
            let Ok(receipt) = make_receipt(&state, &identity, &request_id, verdict, (0, 0), false)
            else {
                return error_for_identity(
                    &identity,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "receipt_signing_failed",
                );
            };
            return direct_error(
                &identity,
                StatusCode::UNPROCESSABLE_ENTITY,
                code,
                receipt.as_ref(),
            );
        }
    };
    drop(body_value);
    let response = next
        .run(Request::from_parts(parts, Body::from(bytes)))
        .await;

    let status = response.status();
    if !status.is_success() {
        // The upstream body and headers may hold diagnostics: return a fixed error.
        drop(response);
        let verdict = upstream_error_verdict(mode, input);
        let Ok(receipt) = make_receipt(&state, &identity, &request_id, verdict, (0, 0), false)
        else {
            return error_for_identity(
                &identity,
                StatusCode::INTERNAL_SERVER_ERROR,
                "receipt_signing_failed",
            );
        };
        return direct_error(&identity, status, "upstream_error", receipt.as_ref());
    }

    if stream && status == StatusCode::OK && is_event_stream(&response) {
        let Some(client) = guardrail else {
            // Sign at header time and release the stream as generated.
            let verdict = decide(mode, input, None).verdict;
            let Ok(receipt) = make_receipt(&state, &identity, &request_id, verdict, (0, 0), false)
            else {
                return error_for_identity(
                    &identity,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "receipt_signing_failed",
                );
            };
            return add_receipt_header(with_binding(&identity, response), receipt.as_ref());
        };
        return direct_guarded_stream(
            &state,
            &identity,
            &request_id,
            route,
            &client,
            input,
            response,
        )
        .await;
    }

    let (mut parts, body) = response.into_parts();
    // A guarded response is held under the shared budget through evaluation.
    let mut permit = guardrail.as_ref().map(|_| state.buffer_budget().permit());
    let bytes = match collect_body(body, DIRECT_MAX_BODY_BYTES, permit.as_mut()).await {
        Ok(bytes) => bytes,
        Err(BodyError::TooLarge) => {
            return plain_error(
                &state,
                StatusCode::BAD_GATEWAY,
                "upstream_response_too_large",
            );
        }
        Err(BodyError::Failed) => {
            return plain_error(&state, StatusCode::BAD_GATEWAY, "upstream_response_failed");
        }
        Err(BodyError::Overflow) => {
            let verdict = GuardrailVerdict::ErrorFailClosed;
            let receipt = make_receipt(&state, &identity, &request_id, verdict, (0, 0), false)
                .ok()
                .flatten();
            return direct_error(
                &identity,
                StatusCode::UNPROCESSABLE_ENTITY,
                "guardrail_buffer_overflow",
                receipt.as_ref(),
            );
        }
    };
    let parsed = serde_json::from_slice::<Value>(&bytes).ok();
    let output = match &guardrail {
        Some(client) => evaluate_buffered_output(client, route, parsed.as_ref()).await,
        None => None,
    };
    let decision = decide(mode, input, output);
    let tokens = if decision.withhold {
        (0, 0)
    } else {
        parsed.as_ref().and_then(usage_tokens).unwrap_or((0, 0))
    };
    let Ok(receipt) = make_receipt(
        &state,
        &identity,
        &request_id,
        decision.verdict,
        tokens,
        false,
    ) else {
        return error_for_identity(
            &identity,
            StatusCode::INTERNAL_SERVER_ERROR,
            "receipt_signing_failed",
        );
    };
    if decision.withhold {
        return direct_error(
            &identity,
            StatusCode::UNPROCESSABLE_ENTITY,
            withheld_code(decision.verdict),
            receipt.as_ref(),
        );
    }
    parts.headers.remove(header::CONTENT_LENGTH);
    let response = Response::from_parts(parts, Body::from(bytes));
    let response = add_receipt_header(with_binding(&identity, response), receipt.as_ref());
    drop(permit);
    response
}

fn stream_counts(tokens: (u64, u64)) -> (u64, u64) {
    // Stream usage events are optional.
    if tokens == (0, 0) {
        CONFIDENTIAL_METERING
            .try_with(|c| c.counts())
            .ok()
            .flatten()
            .unwrap_or(tokens)
    } else {
        tokens
    }
}

/// The SSE body released on Direct TLS: only validated events, framed here.
/// Messages and Responses events get an `event:` line from their validated
/// `type`. The `[DONE]` marker is generated here when the upstream ended with one.
fn frame_direct_stream(inspected: InspectedStream, done: bool) -> String {
    let size: usize = inspected.events.iter().map(|e| e.len() + 64).sum();
    let mut body = String::with_capacity(size + 16);
    for (data, kind) in inspected.events.into_iter().zip(inspected.event_types) {
        if let Some(kind) = kind {
            body.push_str("event: ");
            body.push_str(&kind);
            body.push('\n');
        }
        body.push_str("data: ");
        body.push_str(&data);
        body.push_str("\n\n");
    }
    if done {
        body.push_str("data: [DONE]\n\n");
    }
    body
}

async fn direct_guarded_stream(
    state: &ConfidentialState,
    identity: &EnclaveIdentity,
    request_id: &str,
    route: InferenceRoute,
    client: &GuardrailClient,

    input: Option<SidecarVerdict>,
    response: Response,
) -> Response {
    let mode = Some(client.mode());
    let body = response.into_body();
    let mut permit = state.buffer_budget().permit();
    let fail = |code: &'static str| {
        let receipt = make_receipt(
            state,
            identity,
            request_id,
            GuardrailVerdict::ErrorFailClosed,
            (0, 0),
            false,
        )
        .ok()
        .flatten();
        direct_error(
            identity,
            StatusCode::UNPROCESSABLE_ENTITY,
            code,
            receipt.as_ref(),
        )
    };
    let (events, done) = match collect_stream(body, &mut permit, None).await {
        Collected::Complete { events, done } => (events, done),
        Collected::Overflow => return fail("guardrail_buffer_overflow"),
        Collected::Failed(code) => return fail(code),
        Collected::Disconnected => return fail("upstream_stream_failed"),
    };
    let (inspected, output) = evaluate_stream(client, route, events).await;
    let inspected = match inspected {
        Ok(inspected) => inspected,
        Err(code) => return fail(code),
    };
    let decision = decide(mode, input, output);
    let tokens = if decision.withhold {
        (0, 0)
    } else {
        stream_counts(stream_usage_tokens(&inspected.events))
    };
    let Ok(receipt) = make_receipt(state, identity, request_id, decision.verdict, tokens, false)
    else {
        return error_for_identity(
            identity,
            StatusCode::INTERNAL_SERVER_ERROR,
            "receipt_signing_failed",
        );
    };
    if decision.withhold {
        return direct_error(
            identity,
            StatusCode::UNPROCESSABLE_ENTITY,
            withheld_code(decision.verdict),
            receipt.as_ref(),
        );
    }
    // Upstream framing and headers are discarded; the body is built from the
    // validated events.
    let response = sse_response(identity, Body::from(frame_direct_stream(inspected, done)));
    drop(permit);
    add_receipt_header(response, receipt.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::confidential::attestation::MockAttestationProvider;
    use crate::confidential::enclave_guardrail::{BufferBudget, test_sidecar};
    use crate::confidential::guardrails::{ConfidentialFeatures, GuardrailPolicy};
    use crate::confidential::hpke::test_sender::{self, Recipient, SealedRequest};
    use crate::confidential::padding::{JsonValue, parse_strict, parse_strict_object};
    use crate::confidential::receipts::verify_receipt;
    use crate::confidential::test_support::mock_policy;
    use crate::confidential::{ConfidentialState, EnclaveIdentity};
    use axum::Router;
    use axum::routing::post;
    use base64::Engine as _;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use tower::ServiceExt as _;

    const DEPLOYMENT: &str = "env_1";
    const CLUSTER: &str = "cls_1";

    #[derive(Clone, Copy)]
    struct Setup {
        receipts: bool,
        pq_hpke: bool,
        pq_receipts: bool,
        direct_tls: bool,
        guardrail: Option<(test_sidecar::Behavior, GuardrailMode)>,
        deployment: bool,
    }

    impl Default for Setup {
        fn default() -> Self {
            Self {
                receipts: true,
                pq_hpke: false,
                pq_receipts: false,
                direct_tls: false,
                guardrail: None,
                deployment: true,
            }
        }
    }

    struct Harness {
        state: Arc<ConfidentialState>,
        calls: Arc<AtomicUsize>,
        sidecar: Option<Arc<test_sidecar::Calls>>,
    }

    async fn harness(setup: Setup) -> Harness {
        let mut sidecar = None;
        let guardrail = match setup.guardrail {
            Some((behavior, mode)) => {
                let (addr, calls) = test_sidecar::spawn(behavior).await;
                sidecar = Some(calls);
                Some(GuardrailPolicy {
                    model: "meta-llama/Llama-Guard-3-8B".into(),
                    image_digest: [0x33; 32],
                    manifest_sha256: [0x44; 32],
                    mode,
                    endpoint: addr,
                    timeout: Duration::from_millis(500),
                })
            }
            None => None,
        };
        let mut policy = mock_policy();
        policy.features = ConfidentialFeatures {
            cluster_id: setup.deployment.then(|| CLUSTER.to_string()),
            deployment_id: setup.deployment.then(|| DEPLOYMENT.to_string()),
            allow_direct_tls: setup.direct_tls,
            require_akr: false,
            require_pq_hpke: setup.pq_hpke,
            require_signed_receipts: setup.receipts,
            require_pq_receipts: setup.pq_receipts,
            guardrail,
            ..Default::default()
        };
        let identity = EnclaveIdentity::generate_for_policy(&policy).unwrap();
        let state = Arc::new(ConfidentialState::new(
            policy,
            identity,
            Arc::new(MockAttestationProvider),
        ));
        Harness {
            state,
            calls: Arc::new(AtomicUsize::new(0)),
            sidecar,
        }
    }

    /// Mock inference: echoes the last user message. `stream: true` yields three SSE deltas.
    async fn mock_chat(
        State(calls): State<Arc<AtomicUsize>>,
        headers: HeaderMap,
        body: Bytes,
    ) -> Response {
        calls.fetch_add(1, Ordering::SeqCst);
        assert!(headers.get(HPKE_HEADER_VERSION).is_none());
        assert_eq!(
            headers.get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
        let body: Value = serde_json::from_slice(&body).unwrap();
        let prompt = body["messages"][0]["content"]
            .as_str()
            .unwrap_or("")
            .to_string();
        let reply = format!("echo {prompt}");
        if body["stream"] == Value::Bool(true) {
            let mut sse = String::new();
            for part in ["he", "llo ", &reply] {
                sse.push_str(&format!(
                    "data: {}\n\n",
                    serde_json::json!({"choices": [{"index": 0, "delta": {"content": part}}]})
                ));
            }
            sse.push_str(&format!(
                "data: {}\n\ndata: [DONE]\n\n",
                serde_json::json!({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3}})
            ));
            return ([(header::CONTENT_TYPE, "text/event-stream")], sse).into_response();
        }
        axum::Json(serde_json::json!({
            "choices": [{"message": {"role": "assistant", "content": reply}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            "tenant": headers.get(crate::confidential::TENANT_ID_HEADER).map(|v| v.to_str().unwrap()),
            "accept": headers.get(header::ACCEPT).map(|v| v.to_str().unwrap()),
        }))
        .into_response()
    }

    fn app(h: &Harness) -> Router {
        Router::new()
            .route("/v1/chat/completions", post(mock_chat))
            .route("/v1/embeddings", post(mock_chat))
            .route("/v1/models", post(mock_chat))
            .with_state(h.calls.clone())
            .layer(axum::middleware::from_fn_with_state(
                h.state.clone(),
                confidential_middleware,
            ))
    }

    fn request_id(n: u8) -> String {
        format!(
            "{:032x}",
            u128::from(n) + 0xabc0_0000_0000_0000_0000_0000_0000_0000
        )
    }

    struct Sent {
        sealed: SealedRequest,
        request_id: String,
    }

    fn chat_body(prompt: &str, stream: bool) -> String {
        serde_json::json!({"model": "m", "messages": [{"role": "user", "content": prompt}], "stream": stream})
            .to_string()
    }

    fn seal(
        h: &Harness,
        n: u8,
        pq: bool,
        stream: bool,
        inner_headers: Option<Vec<(&str, &str)>>,
        body: &str,
    ) -> Sent {
        let identity = h.state.identity();
        let request_id = request_id(n);
        let has_padding = inner_headers
            .as_ref()
            .is_some_and(|hs| hs.iter().any(|(k, _)| *k == HPKE_PADDING_HEADER));
        let sealed = test_sender::seal(
            &Recipient {
                classical: identity.hpke_public_key(),
                xwing: identity.pq_hpke_key().map(|k| k.public_key()),
            },
            pq,
            identity.binding_hex(),
            DEPLOYMENT,
            "/v1/chat/completions",
            stream,
            &request_id,
            now_ms(),
            inner_headers,
            body,
            has_padding.then_some(256),
        );
        Sent { sealed, request_id }
    }

    fn hpke_http(sent: &Sent, stream: bool, path: &str) -> Request {
        let mut builder = Request::post(path)
            .header(header::CONTENT_TYPE, HPKE_CONTENT_TYPE)
            .header(HPKE_HEADER_VERSION, "1")
            .header(crate::confidential::TENANT_ID_HEADER, "org_outer");
        if stream {
            builder = builder.header(HPKE_HEADER_STREAM, "1");
        }
        builder
            .body(Body::from(sent.sealed.envelope.clone()))
            .unwrap()
    }

    async fn send(h: &Harness, request: Request) -> (StatusCode, HeaderMap, Vec<u8>) {
        send_to(app(h), request).await
    }

    /// A router whose chat handler returns `make()` and counts calls.
    fn upstream_app(
        h: &Harness,
        make: impl Fn() -> Response + Clone + Send + Sync + 'static,
    ) -> Router {
        let calls = h.calls.clone();
        Router::new()
            .route(
                "/v1/chat/completions",
                post(move || {
                    calls.fetch_add(1, Ordering::SeqCst);
                    let make = make.clone();
                    async move { make() }
                }),
            )
            .layer(axum::middleware::from_fn_with_state(
                h.state.clone(),
                confidential_middleware,
            ))
    }

    fn sse_body(body: &'static str) -> Response {
        ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
    }

    fn direct_http(body: String, request_id: Option<&str>) -> Request {
        let mut builder =
            Request::post("/v1/chat/completions").header(header::CONTENT_TYPE, "application/json");
        if let Some(id) = request_id {
            builder = builder.header(HPKE_REQUEST_ID_HEADER, id);
        }
        builder.body(Body::from(body)).unwrap()
    }

    async fn send_to(app: Router, request: Request) -> (StatusCode, HeaderMap, Vec<u8>) {
        let response = app.oneshot(request).await.unwrap();
        let status = response.status();
        let headers = response.headers().clone();
        let body = response
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec();
        (status, headers, body)
    }

    fn assert_binding(h: &Harness, headers: &HeaderMap) {
        let mut bytes = b"infrastacks-replica-v1\n".to_vec();
        bytes.extend_from_slice(h.state.identity().binding());
        let expected = hex_lower(&super::super::identity::sha256(&bytes)[..16]);
        assert_eq!(
            headers.get(HPKE_HEADER_REPLICA_ID).unwrap(),
            expected.as_str()
        );
        assert_eq!(
            headers.get(HPKE_HEADER_ENCLAVE_BINDING).unwrap(),
            h.state.identity().binding_hex()
        );
    }

    fn error_code(body: &[u8]) -> String {
        let value: Value = serde_json::from_slice(body).unwrap();
        value["error"]["code"].as_str().unwrap().to_string()
    }

    fn payload_from(json: &JsonValue) -> ReceiptPayload {
        let p = json.get("payload").unwrap();
        let s = |k: &str| p.get(k).unwrap().as_str().unwrap().to_string();
        let verdict = match p.get("guardrailVerdict").unwrap().as_str().unwrap() {
            "allow" => GuardrailVerdict::Allow,
            "block_input" => GuardrailVerdict::BlockInput,
            "block_output" => GuardrailVerdict::BlockOutput,
            "error_fail_closed" => GuardrailVerdict::ErrorFailClosed,
            _ => GuardrailVerdict::Disabled,
        };
        ReceiptPayload {
            request_id_hash: s("requestIdHash"),
            cluster_id: s("clusterId"),
            deployment_id: s("deploymentId"),
            enclave_binding: s("enclaveBinding"),
            model_manifest_sha256: s("modelManifestSha256"),
            guardrail_verdict: verdict,
            guardrail_manifest_sha256: p
                .get("guardrailManifestSha256")
                .map(|v| v.as_str().unwrap().to_string()),
            input_tokens: p.get("inputTokens").unwrap().as_i64().unwrap() as u64,
            output_tokens: p.get("outputTokens").unwrap().as_i64().unwrap() as u64,
            hpke_encrypted: p.get("hpkeEncrypted").unwrap().as_bool().unwrap(),
            timestamp_ms: p.get("timestampMs").unwrap().as_i64().unwrap() as u64,
        }
    }

    /// Verify a receipt against the identity and return its payload.
    fn check_receipt(h: &Harness, receipt: &JsonValue, request_id: &str) -> ReceiptPayload {
        let identity = h.state.identity();
        let payload = payload_from(receipt);
        assert!(verify_receipt(
            receipt,
            &payload,
            identity.receipt_public_key().unwrap(),
            identity.pq_receipt_public_key(),
        ));
        assert_eq!(payload.request_id_hash, compute_request_id_hash(request_id));
        assert_eq!(payload.enclave_binding, identity.binding_hex());
        assert_eq!(payload.cluster_id, CLUSTER);
        assert_eq!(payload.deployment_id, DEPLOYMENT);
        payload
    }

    fn decode_receipt_header(value: &str) -> JsonValue {
        let raw = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode(value)
            .unwrap();
        parse_strict(&raw).unwrap()
    }

    /// Open a buffered response; returns `(inner status, inner headers, inner body)`.
    fn open_buffered(h: &Harness, sent: &Sent, body: &[u8]) -> (i64, JsonValue, String) {
        let plaintext = test_sender::open_buffered(
            &sent.sealed,
            h.state.identity().binding_hex(),
            &sent.request_id,
            body,
        );
        let inner = parse_strict_object(&plaintext).unwrap();
        (
            inner.get("status").unwrap().as_i64().unwrap(),
            inner.get("headers").unwrap().clone(),
            inner.get("body").unwrap().as_str().unwrap().to_string(),
        )
    }

    /// Open a stream; returns each record as parsed JSON.
    fn open_stream(h: &Harness, sent: &Sent, body: &[u8]) -> Vec<JsonValue> {
        let records = test_sender::open_stream(
            &sent.sealed,
            h.state.identity().binding_hex(),
            &sent.request_id,
            std::str::from_utf8(body).unwrap(),
        );
        let last = records.len() - 1;
        records
            .into_iter()
            .enumerate()
            .map(|(i, (plaintext, fin))| {
                assert_eq!(fin, i == last, "only the last record is final");
                parse_strict_object(&plaintext).unwrap()
            })
            .collect()
    }

    fn kinds(records: &[JsonValue]) -> Vec<&str> {
        records
            .iter()
            .map(|r| r.get("type").unwrap().as_str().unwrap())
            .collect()
    }

    #[tokio::test]
    async fn previous_epoch_pins_open_seal_and_receipt() {
        let h = harness(Setup {
            pq_hpke: true,
            pq_receipts: true,
            ..Default::default()
        })
        .await;
        let old = h.state.identity();
        let sent = seal(&h, 1, true, false, None, &chat_body("hi", false));
        let mut request = hpke_http(&sent, false, "/v1/chat/completions");
        request.headers_mut().insert(
            HPKE_HEADER_ENCLAVE_BINDING,
            old.binding_hex().parse().unwrap(),
        );
        assert_eq!(h.state.rotate_identity().unwrap(), 2);
        let new = h.state.identity();
        assert_ne!(new.tls_spki_der(), old.tls_spki_der());
        assert_ne!(new.hpke_public_key(), old.hpke_public_key());
        assert_ne!(
            new.pq_hpke_key().unwrap().public_key(),
            old.pq_hpke_key().unwrap().public_key()
        );
        assert_ne!(new.pq_receipt_public_key(), old.pq_receipt_public_key());
        let (status, headers, body) = send(&h, request).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[HPKE_HEADER_KEY_EPOCH], "1");
        assert_eq!(headers[HPKE_HEADER_ENCLAVE_BINDING], old.binding_hex());
        let plaintext =
            test_sender::open_buffered(&sent.sealed, old.binding_hex(), &sent.request_id, &body);
        let inner = parse_strict_object(&plaintext).unwrap();
        let receipt = decode_receipt_header(
            inner
                .get("headers")
                .unwrap()
                .get(RECEIPT_HEADER)
                .unwrap()
                .as_str()
                .unwrap(),
        );
        let payload = payload_from(&receipt);
        assert_eq!(payload.enclave_binding, old.binding_hex());
        assert!(verify_receipt(
            &receipt,
            &payload,
            old.receipt_public_key().unwrap(),
            old.pq_receipt_public_key()
        ));
    }

    #[tokio::test]
    async fn header_cannot_override_envelope_and_old_stream_uses_pinned_keys() {
        let h = harness(Setup::default()).await;
        let old = h.state.identity();
        let sent = seal(&h, 1, false, true, None, &chat_body("hello", true));
        h.state.rotate_identity().unwrap();
        let request = || hpke_http(&sent, true, "/v1/chat/completions");
        let mut conflicting = request();
        conflicting.headers_mut().insert(
            HPKE_HEADER_ENCLAVE_BINDING,
            h.state.identity().binding_hex().parse().unwrap(),
        );
        let (status, _, body) = send(&h, conflicting).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error_code(&body), "enclave_binding_mismatch");
        let (status, headers, body) = send(&h, request()).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[HPKE_HEADER_KEY_EPOCH], "1");
        assert_eq!(headers[HPKE_HEADER_ENCLAVE_BINDING], old.binding_hex());
        let records = test_sender::open_stream(
            &sent.sealed,
            old.binding_hex(),
            &sent.request_id,
            std::str::from_utf8(&body).unwrap(),
        );
        let record = parse_strict_object(&records[records.len() - 2].0).unwrap();
        let receipt = record.get("receipt").unwrap();
        assert!(verify_receipt(
            receipt,
            &payload_from(receipt),
            old.receipt_public_key().unwrap(),
            None
        ));
    }

    #[tokio::test]
    async fn stale_envelope_rejected_before_dispatch() {
        for expire in [true, false] {
            let h = harness(Setup::default()).await;
            let sent = seal(&h, 1, false, false, None, &chat_body("hi", false));
            h.state.rotate_identity().unwrap();
            if expire {
                h.state
                    .ring
                    .write()
                    .unwrap()
                    .previous
                    .as_mut()
                    .unwrap()
                    .expires_at_ms = now_ms();
            } else {
                h.state.rotate_identity().unwrap();
            }
            let (status, headers, body) =
                send(&h, hpke_http(&sent, false, "/v1/chat/completions")).await;
            assert_eq!(status, StatusCode::CONFLICT);
            assert_eq!(error_code(&body), "enclave_binding_mismatch");
            assert_binding(&h, &headers);
            assert_eq!(
                headers[HPKE_HEADER_KEY_EPOCH],
                if expire { "2" } else { "3" }
            );
            assert_eq!(h.calls.load(Ordering::SeqCst), 0);
            if expire {
                assert!(h.state.ring.read().unwrap().previous.is_none());
            }
        }
    }

    #[tokio::test]
    async fn hpke_buffered_round_trip_with_padding_and_receipt() {
        let h = harness(Setup::default()).await;
        let sent = seal(
            &h,
            1,
            false,
            false,
            Some(vec![
                ("accept", "application/json"),
                (RECEIPT_REQUEST_HEADER, "1"),
                (HPKE_PADDING_HEADER, "req=256;res=512;jitter=0"),
            ]),
            &chat_body("hi ü", false),
        );
        let (status, headers, body) =
            send(&h, hpke_http(&sent, false, "/v1/chat/completions")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers.get(header::CONTENT_TYPE).unwrap(),
            HPKE_CONTENT_TYPE
        );
        assert_binding(&h, &headers);
        let plaintext = test_sender::open_buffered(
            &sent.sealed,
            h.state.identity().binding_hex(),
            &sent.request_id,
            &body,
        );
        assert_eq!(
            plaintext.len() % 512,
            0,
            "response is padded to the res bucket"
        );
        let (inner_status, inner_headers, inner_body) = open_buffered(&h, &sent, &body);
        assert_eq!(inner_status, 200);
        let reply: Value = serde_json::from_str(&inner_body).unwrap();
        assert_eq!(reply["choices"][0]["message"]["content"], "echo hi ü");
        // Tenant identity comes from the outer transport; `accept` is forwarded.
        assert_eq!(reply["tenant"], "org_outer");
        assert_eq!(reply["accept"], "application/json");
        let receipt =
            decode_receipt_header(inner_headers.get(RECEIPT_HEADER).unwrap().as_str().unwrap());
        let payload = check_receipt(&h, &receipt, &sent.request_id);
        assert_eq!(payload.guardrail_verdict, GuardrailVerdict::Disabled);
        assert!(payload.guardrail_manifest_sha256.is_none());
        assert_eq!((payload.input_tokens, payload.output_tokens), (5, 2));
        assert!(payload.hpke_encrypted);
        assert_eq!(receipt.get("algorithm").unwrap().as_str(), Some("ES256"));
        assert_eq!(h.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn hpke_xwing_stream_passthrough_with_hybrid_receipt() {
        let h = harness(Setup {
            pq_hpke: true,
            pq_receipts: true,
            ..Default::default()
        })
        .await;
        let sent = seal(
            &h,
            2,
            true,
            true,
            Some(vec![(HPKE_PADDING_HEADER, "req=256;res=128;jitter=1")]),
            &chat_body("x", true),
        );
        let (status, headers, body) =
            send(&h, hpke_http(&sent, true, "/v1/chat/completions")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers.get(header::CONTENT_TYPE).unwrap(),
            "text/event-stream"
        );
        assert_binding(&h, &headers);
        let records = open_stream(&h, &sent, &body);
        assert_eq!(
            kinds(&records),
            ["data", "data", "data", "data", "receipt", "done"]
        );
        assert!(records.iter().all(|r| r.get("pad").is_some()));
        let receipt = records[4].get("receipt").unwrap();
        assert_eq!(
            receipt.get("algorithm").unwrap().as_str(),
            Some("ES256+ML-DSA-65")
        );
        let payload = check_receipt(&h, receipt, &sent.request_id);
        assert_eq!((payload.input_tokens, payload.output_tokens), (5, 3));
    }

    #[tokio::test]
    async fn pq_required_rejects_classical_and_plaintext() {
        let h = harness(Setup {
            pq_hpke: true,
            ..Default::default()
        })
        .await;
        let sent = seal(&h, 3, false, false, None, &chat_body("x", false));
        let (status, headers, body) =
            send(&h, hpke_http(&sent, false, "/v1/chat/completions")).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(error_code(&body), "pq_hpke_required");
        assert_binding(&h, &headers);
        let plain = Request::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(chat_body("x", false)))
            .unwrap();
        let (status, _, body) = send(&h, plain).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(error_code(&body), "hpke_required");
        assert_eq!(h.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn replay_binding_mismatch_and_header_injection_are_refused() {
        let h = harness(Setup::default()).await;
        let sent = seal(&h, 4, false, false, None, &chat_body("x", false));
        let (status, _, _) = send(&h, hpke_http(&sent, false, "/v1/chat/completions")).await;
        assert_eq!(status, StatusCode::OK);
        let (status, headers, body) =
            send(&h, hpke_http(&sent, false, "/v1/chat/completions")).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error_code(&body), "hpke_replay");
        assert_binding(&h, &headers);

        // Sealed to another replica's binding.
        let other = harness(Setup::default()).await;
        let foreign = seal(&other, 5, false, false, None, &chat_body("x", false));
        let (status, _, body) = send(&h, hpke_http(&foreign, false, "/v1/chat/completions")).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error_code(&body), "enclave_binding_mismatch");

        for (name, value) in [
            ("x-infrastacks-org-id", "org_victim"),
            ("authorization", "Bearer x"),
            ("host", "evil"),
        ] {
            let sent = seal(
                &h,
                6,
                false,
                false,
                Some(vec![(name, value)]),
                &chat_body("x", false),
            );
            let (status, _, body) = send(&h, hpke_http(&sent, false, "/v1/chat/completions")).await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{name}");
            assert_eq!(error_code(&body), "inner_header_not_allowed");
        }
        assert_eq!(h.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn stream_flag_must_match_the_body() {
        let h = harness(Setup::default()).await;
        let sent = seal(&h, 7, false, false, None, &chat_body("x", true));
        let (status, _, body) = send(&h, hpke_http(&sent, false, "/v1/chat/completions")).await;
        assert_eq!(status, StatusCode::OK);
        let (inner_status, _, inner_body) = open_buffered(&h, &sent, &body);
        assert_eq!(inner_status, 400);
        assert_eq!(error_code(inner_body.as_bytes()), "hpke_stream_mismatch");
        assert_eq!(h.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn hpke_without_deployment_id_is_unavailable() {
        // Startup accepts a missing deployment ID only when Direct TLS is on.
        let h = harness(Setup {
            receipts: false,
            deployment: false,
            direct_tls: true,
            ..Default::default()
        })
        .await;
        let sent = seal(&h, 8, false, false, None, &chat_body("x", false));
        let (status, _, body) = send(&h, hpke_http(&sent, false, "/v1/chat/completions")).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error_code(&body), "hpke_unconfigured");
    }

    #[tokio::test]
    async fn gate_refuses_other_paths_and_methods() {
        let h = harness(Setup::default()).await;
        let (status, headers, _) =
            send(&h, Request::post("/v1/models").body(Body::empty()).unwrap()).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_binding(&h, &headers);
        let (status, _, _) = send(
            &h,
            Request::get("/v1/chat/completions")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert!(status == StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(h.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn metered_direct_stream_signs_headers_and_records_final_usage() {
        use crate::http::service::metering::{MeteringCollector, MeteringGuard};
        let h = harness(Setup {
            direct_tls: true,
            ..Default::default()
        })
        .await;
        let (collector, mut rx) = MeteringCollector::test_channel();
        let app = upstream_app(&h, move || {
            let guard =
                MeteringGuard::new(collector.clone(), "private".into(), "model".into(), None);
            let stream =
                tokio_stream::once(Ok::<_, Infallible>(Bytes::from_static(b"data: [DONE]\n\n")));
            let body = Body::from_stream(tokio_stream::StreamExt::map(stream, move |frame| {
                guard.record_tokens(5, 3);
                frame
            }));
            ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
        });
        let id = request_id(8);
        let (status, headers, _) =
            send_to(app, direct_http(chat_body("private", true), Some(&id))).await;
        assert_eq!(status, StatusCode::OK);
        assert_binding(&h, &headers);
        let receipt = decode_receipt_header(headers[RECEIPT_HEADER].to_str().unwrap());
        let payload = check_receipt(&h, &receipt, &id);
        assert_eq!((payload.input_tokens, payload.output_tokens), (0, 0));
        let record = rx.try_recv().unwrap();
        assert_eq!((record.input_tokens, record.output_tokens), (5, 3));
        assert!(record.confidential_proof.is_none());
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn direct_tls_carries_an_unencrypted_receipt_header() {
        let h = harness(Setup {
            direct_tls: true,
            ..Default::default()
        })
        .await;
        let request = Request::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .header(HPKE_REQUEST_ID_HEADER, request_id(9))
            .body(Body::from(chat_body("plain", false)))
            .unwrap();
        let (status, headers, body) = send(&h, request).await;
        assert_eq!(status, StatusCode::OK);
        assert_binding(&h, &headers);
        let reply: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(reply["choices"][0]["message"]["content"], "echo plain");
        let receipt = decode_receipt_header(headers.get(RECEIPT_HEADER).unwrap().to_str().unwrap());
        let payload = check_receipt(&h, &receipt, &request_id(9));
        assert!(!payload.hpke_encrypted);
        assert_eq!((payload.input_tokens, payload.output_tokens), (5, 2));
    }

    #[tokio::test]
    async fn enforce_input_block_never_reaches_inference() {
        let h = harness(Setup {
            guardrail: Some((test_sidecar::Behavior::BlockMarker, GuardrailMode::Enforce)),
            ..Default::default()
        })
        .await;
        let sent = seal(&h, 10, false, false, None, &chat_body("BLOCKME", false));
        let (_, _, body) = send(&h, hpke_http(&sent, false, "/v1/chat/completions")).await;
        let (inner_status, inner_headers, inner_body) = open_buffered(&h, &sent, &body);
        assert_eq!(inner_status, 422);
        assert_eq!(error_code(inner_body.as_bytes()), "guardrail_blocked_input");
        let receipt =
            decode_receipt_header(inner_headers.get(RECEIPT_HEADER).unwrap().as_str().unwrap());
        let payload = check_receipt(&h, &receipt, &sent.request_id);
        assert_eq!(payload.guardrail_verdict, GuardrailVerdict::BlockInput);
        assert_eq!(
            payload.guardrail_manifest_sha256.as_deref(),
            Some(&*"44".repeat(32))
        );
        assert_eq!(h.calls.load(Ordering::SeqCst), 0);

        // A blocked stream request gets only a receipt and a final error.
        let sent = seal(&h, 11, false, true, None, &chat_body("BLOCKME", true));
        let (_, _, body) = send(&h, hpke_http(&sent, true, "/v1/chat/completions")).await;
        let records = open_stream(&h, &sent, &body);
        assert_eq!(kinds(&records), ["receipt", "error"]);
        assert_eq!(h.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn enforce_output_block_buffers_the_stream_and_releases_zero_tokens() {
        let h = harness(Setup {
            guardrail: Some((test_sidecar::Behavior::BlockMarker, GuardrailMode::Enforce)),
            ..Default::default()
        })
        .await;
        // Each delta is harmless; the assembled output holds the marker.
        let sent = seal(&h, 13, false, true, None, &chat_body("x", true));
        let blocked = Harness {
            state: h.state.clone(),
            calls: h.calls.clone(),
            sidecar: None,
        };
        let response = Router::new()
            .route(
                "/v1/chat/completions",
                post(|| async {
                    let mut sse = String::new();
                    for part in ["BLO", "CK", "ME"] {
                        sse.push_str(&format!(
                            "data: {}\n\n",
                            serde_json::json!({"choices": [{"index": 0, "delta": {"content": part}}]})
                        ));
                    }
                    ([(header::CONTENT_TYPE, "text/event-stream")], sse)
                }),
            )
            .layer(axum::middleware::from_fn_with_state(
                blocked.state.clone(),
                confidential_middleware,
            ))
            .oneshot(hpke_http(&sent, true, "/v1/chat/completions"))
            .await
            .unwrap();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let records = open_stream(&h, &sent, &body);
        assert_eq!(kinds(&records), ["receipt", "error"]);
        let payload = check_receipt(&h, records[0].get("receipt").unwrap(), &sent.request_id);
        assert_eq!(payload.guardrail_verdict, GuardrailVerdict::BlockOutput);
        assert_eq!(
            records[1].get("code").unwrap().as_str(),
            Some("guardrail_blocked_output")
        );
        let sidecar = h.sidecar.as_ref().unwrap().0.lock().unwrap().clone();
        let output = sidecar
            .iter()
            .rev()
            .find(|(stage, _)| stage == "output")
            .unwrap();
        assert_eq!(output.1, "BLOCKME");
        assert_eq!(
            h.calls.load(Ordering::SeqCst),
            0,
            "the custom router has no counter"
        );
    }

    #[tokio::test]
    async fn audit_mode_releases_blocked_output_but_records_it() {
        let h = harness(Setup {
            guardrail: Some((test_sidecar::Behavior::Block, GuardrailMode::Audit)),
            ..Default::default()
        })
        .await;
        let sent = seal(&h, 14, false, true, None, &chat_body("x", true));
        let (_, _, body) = send(&h, hpke_http(&sent, true, "/v1/chat/completions")).await;
        let records = open_stream(&h, &sent, &body);
        assert_eq!(
            kinds(&records),
            ["data", "data", "data", "data", "receipt", "done"]
        );
        let payload = check_receipt(&h, records[4].get("receipt").unwrap(), &sent.request_id);
        assert_eq!(payload.guardrail_verdict, GuardrailVerdict::BlockInput);
        assert_eq!(h.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn audit_mode_still_fails_closed_on_sidecar_errors() {
        let h = harness(Setup {
            guardrail: Some((test_sidecar::Behavior::Status500, GuardrailMode::Audit)),
            ..Default::default()
        })
        .await;
        let sent = seal(&h, 15, false, true, None, &chat_body("x", true));
        let (_, _, body) = send(&h, hpke_http(&sent, true, "/v1/chat/completions")).await;
        let records = open_stream(&h, &sent, &body);
        assert_eq!(kinds(&records), ["receipt", "error"]);
        let payload = check_receipt(&h, records[0].get("receipt").unwrap(), &sent.request_id);
        assert_eq!(payload.guardrail_verdict, GuardrailVerdict::ErrorFailClosed);
        assert_eq!(h.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn non_text_input_is_rejected_with_422() {
        let h = harness(Setup {
            guardrail: Some((test_sidecar::Behavior::Allow, GuardrailMode::Audit)),
            ..Default::default()
        })
        .await;
        let body = serde_json::json!({"model": "m", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]}]})
        .to_string();
        let sent = seal(&h, 16, false, false, None, &body);
        let (_, _, response) = send(&h, hpke_http(&sent, false, "/v1/chat/completions")).await;
        let (inner_status, _, inner_body) = open_buffered(&h, &sent, &response);
        assert_eq!(inner_status, 422);
        assert_eq!(
            error_code(inner_body.as_bytes()),
            "guardrail_non_text_input"
        );
        assert_eq!(h.calls.load(Ordering::SeqCst), 0);
        assert!(h.sidecar.as_ref().unwrap().0.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn buffer_overflow_fails_closed_with_zero_data() {
        let mut h = harness(Setup {
            guardrail: Some((test_sidecar::Behavior::Allow, GuardrailMode::Enforce)),
            ..Default::default()
        })
        .await;
        Arc::get_mut(&mut h.state)
            .unwrap()
            .set_buffer_budget(Arc::new(BufferBudget::new(16, 1024)));
        let sent = seal(&h, 17, false, true, None, &chat_body("x", true));
        let (_, _, body) = send(&h, hpke_http(&sent, true, "/v1/chat/completions")).await;
        let records = open_stream(&h, &sent, &body);
        assert_eq!(kinds(&records), ["receipt", "error"]);
        assert_eq!(
            records[1].get("code").unwrap().as_str(),
            Some("guardrail_buffer_overflow")
        );
        let payload = check_receipt(&h, records[0].get("receipt").unwrap(), &sent.request_id);
        assert_eq!(payload.guardrail_verdict, GuardrailVerdict::ErrorFailClosed);
        assert_eq!(h.state.buffer_budget().in_flight(), 0);
    }

    #[tokio::test]
    async fn content_never_reaches_the_logs() {
        use std::sync::Mutex;
        #[derive(Clone, Default)]
        struct Capture(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Capture {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Capture {
            type Writer = Self;
            fn make_writer(&'a self) -> Self::Writer {
                self.clone()
            }
        }
        let capture = Capture::default();
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .with_writer(capture.clone())
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);

        let h = harness(Setup {
            guardrail: Some((test_sidecar::Behavior::BlockMarker, GuardrailMode::Enforce)),
            ..Default::default()
        })
        .await;
        let secret = "SENTINEL-PROMPT-BLOCKME-91d2";
        let sent = seal(&h, 18, false, false, None, &chat_body(secret, false));
        let _ = send(&h, hpke_http(&sent, false, "/v1/chat/completions")).await;
        let logs = String::from_utf8_lossy(&capture.0.lock().unwrap()).into_owned();
        assert!(!logs.contains("SENTINEL-PROMPT"), "{logs}");
        assert!(logs.contains("guardrail_blocked_input"), "{logs}");
    }

    #[tokio::test]
    async fn direct_metered_stream_returns_headers_before_body_completion() {
        use crate::http::service::metering::{MeteringCollector, MeteringGuard};
        let h = harness(Setup {
            direct_tls: true,
            ..Default::default()
        })
        .await;
        let (collector, _rx) = MeteringCollector::test_channel();
        let app = upstream_app(&h, move || {
            let _guard =
                MeteringGuard::new(collector.clone(), "private".into(), "model".into(), None);
            let mut response = sse_body("");
            *response.body_mut() =
                Body::from_stream(futures::stream::pending::<Result<Bytes, Infallible>>());
            response
        });
        let response = tokio::time::timeout(
            Duration::from_secs(2),
            app.oneshot(direct_http(chat_body("x", true), None)),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert!(response.headers().contains_key(RECEIPT_HEADER));
    }

    #[test]
    fn stream_counts_without_task_scope() {
        assert_eq!(stream_counts((0, 0)), (0, 0));
    }

    /// Audit B1: Direct TLS releases only validated events, framed locally.
    #[tokio::test]
    async fn direct_stream_releases_only_validated_events() {
        let h = harness(Setup {
            direct_tls: true,
            guardrail: Some((test_sidecar::Behavior::Allow, GuardrailMode::Enforce)),
            ..Default::default()
        })
        .await;
        let state = h.state.clone();
        let old = state.identity();
        let app = upstream_app(&h, move || {
            state.rotate_identity().unwrap();
            sse_body(concat!(
                "event: x\nid: LEAK-ID\n: LEAK-COMMENT\nretry: 1\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n",
                "data: [DONE]\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"LEAK-AFTER-DONE\"}}]}\n\n",
                ": LEAK-TRAILER\n",
            ))
        });
        let (status, headers, body) = send_to(app, direct_http(chat_body("x", true), None)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers.get(header::CONTENT_TYPE).unwrap(),
            "text/event-stream"
        );
        let body = String::from_utf8(body).unwrap();
        assert!(!body.contains("LEAK"), "{body}");
        let event = serde_json::json!({"choices": [{"index": 0, "delta": {"content": "hi"}}]});
        assert_eq!(body, format!("data: {event}\n\ndata: [DONE]\n\n"));
        let receipt = decode_receipt_header(headers.get(RECEIPT_HEADER).unwrap().to_str().unwrap());
        let payload = payload_from(&receipt);
        assert_eq!(headers[HPKE_HEADER_KEY_EPOCH], "1");
        assert_eq!(headers[HPKE_HEADER_ENCLAVE_BINDING], old.binding_hex());
        assert_eq!(payload.enclave_binding, old.binding_hex());
        assert_eq!(payload.guardrail_verdict, GuardrailVerdict::Allow);
    }

    /// Audit B2: an in-stream upstream error is replaced with a fixed error on
    /// both transports, and no event is released.
    #[tokio::test]
    async fn in_stream_upstream_errors_are_replaced() {
        let make = || {
            sse_body(concat!(
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\n",
                "data: {\"error\":{\"message\":\"LEAK-UPSTREAM\"}}\n\n",
                "data: [DONE]\n\n",
            ))
        };
        let h = harness(Setup {
            direct_tls: true,
            guardrail: Some((test_sidecar::Behavior::Allow, GuardrailMode::Enforce)),
            ..Default::default()
        })
        .await;
        let sent = seal(&h, 40, false, true, None, &chat_body("x", true));
        let (_, _, body) = send_to(
            upstream_app(&h, make),
            hpke_http(&sent, true, "/v1/chat/completions"),
        )
        .await;
        let records = open_stream(&h, &sent, &body);
        assert_eq!(kinds(&records), ["receipt", "error"]);
        assert_eq!(
            records[1].get("code").unwrap().as_str(),
            Some("upstream_error")
        );
        let payload = check_receipt(&h, records[0].get("receipt").unwrap(), &sent.request_id);
        assert_eq!(payload.guardrail_verdict, GuardrailVerdict::ErrorFailClosed);

        let (status, _, body) = send_to(
            upstream_app(&h, make),
            direct_http(chat_body("x", true), None),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(error_code(&body), "upstream_error");
        assert!(!String::from_utf8_lossy(&body).contains("LEAK"));
    }

    fn upstream_failure() -> Response {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            [("x-upstream-debug", "LEAK-HEADER")],
            "LEAK-DIAGNOSTIC: the prompt was ...",
        )
            .into_response()
    }

    /// Audit B5: upstream error bodies and diagnostic headers never reach the caller.
    #[tokio::test]
    async fn upstream_error_bodies_are_replaced_on_both_transports() {
        for guardrail in [
            None,
            Some((test_sidecar::Behavior::Allow, GuardrailMode::Enforce)),
        ] {
            let h = harness(Setup {
                direct_tls: true,
                guardrail,
                ..Default::default()
            })
            .await;
            let expected = if guardrail.is_some() {
                GuardrailVerdict::ErrorFailClosed
            } else {
                GuardrailVerdict::Disabled
            };
            for stream in [false, true] {
                let sent = seal(
                    &h,
                    41 + u8::from(stream),
                    false,
                    stream,
                    None,
                    &chat_body("x", stream),
                );
                let (status, _, body) = send_to(
                    upstream_app(&h, upstream_failure),
                    hpke_http(&sent, stream, "/v1/chat/completions"),
                )
                .await;
                assert_eq!(status, StatusCode::OK);
                let (inner_status, inner_headers, inner_body) = open_buffered(&h, &sent, &body);
                assert_eq!(inner_status, 500);
                assert_eq!(error_code(inner_body.as_bytes()), "upstream_error");
                assert!(!inner_body.contains("LEAK"));
                assert!(!inner_headers.to_compact().contains("LEAK"));
                let receipt = decode_receipt_header(
                    inner_headers.get(RECEIPT_HEADER).unwrap().as_str().unwrap(),
                );
                let payload = check_receipt(&h, &receipt, &sent.request_id);
                assert_eq!(payload.guardrail_verdict, expected);
                assert_eq!((payload.input_tokens, payload.output_tokens), (0, 0));
            }
            let (status, headers, body) = send_to(
                upstream_app(&h, upstream_failure),
                direct_http(chat_body("x", false), None),
            )
            .await;
            assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
            assert_eq!(error_code(&body), "upstream_error");
            assert!(headers.get("x-upstream-debug").is_none());
            let receipt =
                decode_receipt_header(headers.get(RECEIPT_HEADER).unwrap().to_str().unwrap());
            assert_eq!(payload_from(&receipt).guardrail_verdict, expected);
        }
        // Direct TLS with neither receipts nor a guardrail replaces the body too.
        let h = harness(Setup {
            direct_tls: true,
            receipts: false,
            ..Default::default()
        })
        .await;
        let (status, headers, body) = send_to(
            upstream_app(&h, upstream_failure),
            direct_http(chat_body("x", false), None),
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(error_code(&body), "upstream_error");
        assert!(headers.get("x-upstream-debug").is_none());
    }

    /// Audit B7: guarded buffered responses are held under the shared budget.
    #[tokio::test]
    async fn guarded_buffered_responses_use_the_shared_budget() {
        let mut h = harness(Setup {
            direct_tls: true,
            guardrail: Some((test_sidecar::Behavior::Allow, GuardrailMode::Enforce)),
            ..Default::default()
        })
        .await;
        Arc::get_mut(&mut h.state)
            .unwrap()
            .set_buffer_budget(Arc::new(BufferBudget::new(1 << 20, 16)));
        let sent = seal(&h, 43, false, false, None, &chat_body("x", false));
        let (_, _, body) = send(&h, hpke_http(&sent, false, "/v1/chat/completions")).await;
        let (inner_status, inner_headers, inner_body) = open_buffered(&h, &sent, &body);
        assert_eq!(inner_status, 422);
        assert_eq!(
            error_code(inner_body.as_bytes()),
            "guardrail_buffer_overflow"
        );
        let receipt =
            decode_receipt_header(inner_headers.get(RECEIPT_HEADER).unwrap().as_str().unwrap());
        assert_eq!(
            check_receipt(&h, &receipt, &sent.request_id).guardrail_verdict,
            GuardrailVerdict::ErrorFailClosed
        );
        let (status, _, body) = send(&h, direct_http(chat_body("x", false), None)).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(error_code(&body), "guardrail_buffer_overflow");
        assert_eq!(h.state.buffer_budget().in_flight(), 0);
    }

    #[tokio::test]
    async fn shared_store_outage_blocks_both_paths_before_dispatch() {
        use crate::confidential::replay_nats::NatsKvReplayStore;

        let mut h = harness(Setup {
            direct_tls: true,
            ..Default::default()
        })
        .await;
        let state = Arc::try_unwrap(h.state).unwrap();
        h.state =
            Arc::new(state.with_replay_store(Arc::new(NatsKvReplayStore::offline_for_test())));
        let sent = seal(&h, 4, false, false, None, &chat_body("x", false));
        for request in [
            hpke_http(&sent, false, "/v1/chat/completions"),
            direct_http(chat_body("x", false), Some(&request_id(5))),
        ] {
            let (status, _, body) = send(&h, request).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(error_code(&body), "hpke_replay_store_unavailable");
        }
        assert!(h.state.replay_guard().is_empty());
        assert_eq!(h.calls.load(Ordering::SeqCst), 0);
    }

    /// Audit B9: Direct TLS reserves the effective request ID before dispatch.
    #[tokio::test]
    async fn direct_request_ids_are_reserved_before_dispatch() {
        for receipts in [true, false] {
            let h = harness(Setup {
                direct_tls: true,
                receipts,
                ..Default::default()
            })
            .await;
            let id = request_id(50);
            let (status, _, _) = send(&h, direct_http(chat_body("x", false), Some(&id))).await;
            assert_eq!(status, StatusCode::OK);
            let (status, headers, body) =
                send(&h, direct_http(chat_body("x", false), Some(&id))).await;
            assert_eq!(status, StatusCode::CONFLICT);
            assert_eq!(error_code(&body), "hpke_replay");
            assert_binding(&h, &headers);
            assert_eq!(h.calls.load(Ordering::SeqCst), 1, "receipts={receipts}");
            for bad in ["ABC", "0123456789ABCDEF0123456789ABCDEF", "x"] {
                let (status, _, body) =
                    send(&h, direct_http(chat_body("x", false), Some(bad))).await;
                assert_eq!(status, StatusCode::BAD_REQUEST);
                assert_eq!(error_code(&body), "invalid_request_id");
            }
            let repeated = Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header(HPKE_REQUEST_ID_HEADER, request_id(51))
                .header(HPKE_REQUEST_ID_HEADER, request_id(52))
                .body(Body::from(chat_body("x", false)))
                .unwrap();
            let (status, _, _) = send(&h, repeated).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(h.calls.load(Ordering::SeqCst), 1);
        }
    }

    #[tokio::test]
    async fn direct_replay_survives_identity_rotation() {
        let h = harness(Setup {
            direct_tls: true,
            ..Default::default()
        })
        .await;
        let id = request_id(53);
        let request = || direct_http(chat_body("x", false), Some(&id));
        assert_eq!(send(&h, request()).await.0, StatusCode::OK);
        h.state.rotate_identity().unwrap();
        let (status, _, body) = send(&h, request()).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error_code(&body), "hpke_replay");
        assert_eq!(h.calls.load(Ordering::SeqCst), 1);
    }

    /// Audit B6: line and event limits apply before copying, and parser
    /// storage is reserved on the budget before it is allocated.
    #[test]
    fn sse_parser_limits_apply_before_allocation() {
        let mut out = Vec::new();
        // A complete oversized line inside one chunk.
        let mut line = b"data: ".to_vec();
        line.extend(vec![b'x'; HPKE_MAX_SSE_LINE_BYTES]);
        line.extend_from_slice(b"\n\n");
        assert_eq!(
            SseParser::default().feed(&line, &mut out, None),
            Err("sse_line_too_long")
        );
        // A second data line fails at once, before the event ends.
        assert_eq!(
            SseParser::default().feed(b"data: a\ndata: b\n", &mut out, None),
            Err("sse_multiline_data")
        );
        // An unfinished line is reserved before it is kept.
        let budget = Arc::new(BufferBudget::new(64, 1024));
        let mut permit = budget.permit();
        assert_eq!(
            SseParser::default().feed(&[b'x'; 100], &mut out, Some(&mut permit)),
            Err(SSE_BUFFER_OVERFLOW)
        );
        assert_eq!(permit.held(), 0);
        drop(permit);
        assert_eq!(budget.in_flight(), 0);
        // Kept data stays reserved; discarded lines and `[DONE]` are released.
        let budget = Arc::new(BufferBudget::new(1024, 1024));
        let mut permit = budget.permit();
        let mut parser = SseParser::default();
        let mut out = Vec::new();
        parser
            .feed(b"data: abc\n\n: comment\n", &mut out, Some(&mut permit))
            .unwrap();
        assert_eq!(out, [SseEvent::Data("abc".into())]);
        assert_eq!(permit.held(), 3);
        parser
            .feed(b"data: [DO", &mut out, Some(&mut permit))
            .unwrap();
        assert_eq!(permit.held(), 12);
        parser
            .feed(b"NE]\n\n", &mut out, Some(&mut permit))
            .unwrap();
        assert_eq!(out.last(), Some(&SseEvent::Done));
        assert_eq!(permit.held(), 3);
        assert!(!format!("{:?}", out[0]).contains("abc"));
    }

    #[test]
    fn route_gate_allows_only_the_confidential_surface() {
        for path in [
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/embeddings",
            "/v1/messages",
            "/v1/responses",
        ] {
            assert!(confidential_route_allowed(&Method::POST, path), "{path}");
            assert!(!confidential_route_allowed(&Method::GET, path), "{path}");
        }
        for path in CONFIDENTIAL_SYSTEM_PATHS {
            assert!(confidential_route_allowed(&Method::GET, path), "{path}");
            assert!(!confidential_route_allowed(&Method::POST, path), "{path}");
        }
        for (method, path) in [
            (Method::POST, "/v1/images/generations"),
            (Method::POST, "/v1/audio/speech"),
            (Method::POST, "/v1/audio/transcriptions"),
            (Method::GET, "/v1/realtime"),
            (Method::POST, "/v1/classify"),
            (Method::POST, "/v1/rerank"),
            (Method::POST, "/v1/pooling"),
            (Method::POST, "/v1/batches"),
            (Method::POST, "/v1/files"),
            (Method::GET, "/v1/rl/workers"),
            (Method::POST, "/generate"),
            (Method::POST, "/inference/v1/generate"),
            (Method::POST, "/v1/systemone"),
            (Method::GET, "/openapi.json"),
            (Method::GET, "/v1/models/some-model"),
            (Method::POST, "/v1/chat/completions/"),
            (Method::DELETE, "/v1/chat/completions"),
            (Method::GET, "/busy_threshold"),
        ] {
            assert!(
                !confidential_route_allowed(&method, path),
                "{method} {path}"
            );
        }
    }

    #[tokio::test]
    async fn route_gate_answers_404_with_the_binding() {
        let h = harness(Setup::default()).await;
        let app = Router::new()
            .route("/v1/classify", post(|| async { "leak" }))
            .route("/health", axum::routing::get(|| async { "ok" }))
            .layer(axum::middleware::from_fn_with_state(
                h.state.clone(),
                confidential_route_gate,
            ));
        let response = app
            .clone()
            .oneshot(Request::post("/v1/classify").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_binding(&h, response.headers());
        let body = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(error_code(&body), "not_found");
        let response = app
            .oneshot(Request::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[test]
    fn decide_follows_the_verdict_priority() {
        use GuardrailMode::{Audit, Enforce};
        use SidecarVerdict::{Allow, Block, ErrorFailClosed};
        let d = |m, i, o| decide(Some(m), Some(i), o);
        assert_eq!(decide(None, None, None).verdict, GuardrailVerdict::Disabled);
        assert_eq!(
            d(Enforce, Allow, Some(Allow)),
            Decision {
                verdict: GuardrailVerdict::Allow,
                withhold: false
            }
        );
        assert_eq!(
            d(Enforce, Block, Some(ErrorFailClosed)),
            Decision {
                verdict: GuardrailVerdict::ErrorFailClosed,
                withhold: true
            }
        );
        assert_eq!(
            d(Audit, Allow, Some(ErrorFailClosed)),
            Decision {
                verdict: GuardrailVerdict::ErrorFailClosed,
                withhold: true
            }
        );
        assert_eq!(
            d(Audit, Block, Some(Block)),
            Decision {
                verdict: GuardrailVerdict::BlockInput,
                withhold: false
            }
        );
        assert_eq!(
            d(Enforce, Allow, Some(Block)),
            Decision {
                verdict: GuardrailVerdict::BlockOutput,
                withhold: true
            }
        );
        assert_eq!(
            d(Audit, Allow, Some(Block)),
            Decision {
                verdict: GuardrailVerdict::BlockOutput,
                withhold: false
            }
        );
    }

    #[test]
    fn sse_parser_handles_framing_and_fails_closed_on_multiline_data() {
        let mut parser = SseParser::default();
        let mut out = Vec::new();
        parser
            .feed(
                b": comment\nevent: x\ndata: {\"a\":1}\r\n\r\nda",
                &mut out,
                None,
            )
            .unwrap();
        parser.feed(b"ta:[DONE]\n\n", &mut out, None).unwrap();
        assert_eq!(out, [SseEvent::Data("{\"a\":1}".into()), SseEvent::Done]);
        let mut out = Vec::new();
        assert_eq!(
            SseParser::default().feed(b"data: a\ndata: b\n\n", &mut out, None),
            Err("sse_multiline_data")
        );
        let mut parser = SseParser::default();
        parser.feed(b"data: tail", &mut out, None).unwrap();
        parser.finish(&mut out, None).unwrap();
        assert_eq!(out.last(), Some(&SseEvent::Data("tail".into())));
        let mut out = Vec::new();
        assert_eq!(
            SseParser::default().feed(&vec![b'x'; HPKE_MAX_SSE_LINE_BYTES + 1], &mut out, None),
            Err("sse_line_too_long")
        );
    }
}
