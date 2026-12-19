// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-enclave guardrail sidecar client, per-route content extraction, and the
//! bounded buffers that hold streamed output until it is evaluated.
//!
//! The sidecar is reached only at a validated literal loopback socket address,
//! with proxies and redirects off. Any transport error, timeout, non-200
//! status, oversized body, or invalid verdict is [`SidecarVerdict::ErrorFailClosed`].
//! Neither the evaluated content nor a sidecar error body is ever logged.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use aws_lc_rs::digest;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::guardrails::{GuardrailMode, GuardrailPolicy};

/// Largest sidecar response body read.
pub const GUARDRAIL_MAX_RESPONSE_BYTES: usize = 64 * 1024;
/// Largest output one request may buffer before release.
pub const PER_REQUEST_BUFFER_LIMIT: usize = 16 * 1024 * 1024;
/// Largest output all requests together may buffer before release.
pub const AGGREGATE_BUFFER_LIMIT: usize = 128 * 1024 * 1024;

/// Decoded media limits for one part and for the entire input.
pub const MAX_MEDIA_PART_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_MEDIA_TOTAL_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_MEDIA_PARTS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum MediaKind {
    Image,
    Audio,
}

#[derive(Clone, PartialEq, Eq, Serialize)]
pub struct MediaPart {
    pub kind: MediaKind,
    pub media_type: String,
    pub sha256: String,
    pub byte_len: usize,
    pub data_base64: String,
}

#[derive(Clone, PartialEq, Eq)]
pub struct ExtractedInput {
    pub text: String,
    pub media: Vec<MediaPart>,
}

// Keep request contents out of diagnostic output, including assertion failures.
impl std::fmt::Debug for ExtractedInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtractedInput")
            .field("media_count", &self.media.len())
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for MediaPart {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MediaPart")
            .field("kind", &self.kind)
            .field("byte_len", &self.byte_len)
            .finish_non_exhaustive()
    }
}

// Check the encoded length before allocating a decode buffer. Padding can
// make the same encoded length represent up to two extra decoded bytes.
fn validate_media(
    kind: MediaKind,
    mime: &str,
    data: &str,
    total: &mut usize,
) -> Result<(usize, String), NonTextContent> {
    let limit = MAX_MEDIA_PART_BYTES.min(MAX_MEDIA_TOTAL_BYTES - *total);
    if data.is_empty() || data.len() > limit.div_ceil(3) * 4 {
        return Err(NonTextContent);
    }
    let bytes = STANDARD.decode(data).map_err(|_| NonTextContent)?;
    #[cfg(feature = "silex-confidential")]
    {
        if bytes.is_empty() {
            return Err(NonTextContent);
        }
        let mime_code = match (kind, mime) {
            (MediaKind::Image, "image/png") => 0u8,
            (MediaKind::Image, "image/jpeg") => 1u8,
            (MediaKind::Image, "image/gif") => 2u8,
            (MediaKind::Image, "image/webp") => 3u8,
            (MediaKind::Audio, "audio/wav") => 4u8,
            (MediaKind::Audio, "audio/mpeg") => 5u8,
            (MediaKind::Audio, "audio/ogg") => 6u8,
            (MediaKind::Audio, "audio/webm") => 7u8,
            _ => return Err(NonTextContent),
        };
        if !super::silex_ffi::validate_media_magic(mime_code, &bytes) {
            return Err(NonTextContent);
        }
        let mut parts_count = 0usize;
        if super::silex_ffi::check_media_budget(data.len(), bytes.len(), total, &mut parts_count)
            != 0
        {
            return Err(NonTextContent);
        }
        let mut digest_out = [0u8; 32];
        if super::silex_ffi::hash_media(&bytes, &mut digest_out) != 0 {
            return Err(NonTextContent);
        }
        Ok((bytes.len(), super::hex_lower(&digest_out)))
    }
    #[cfg(not(feature = "silex-confidential"))]
    {
        if bytes.is_empty() || bytes.len() > limit {
            return Err(NonTextContent);
        }
        let valid = match (kind, mime) {
            (MediaKind::Image, "image/png") => bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
            (MediaKind::Image, "image/jpeg") => bytes.starts_with(b"\xff\xd8\xff"),
            (MediaKind::Image, "image/gif") => {
                bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a")
            }
            (MediaKind::Image, "image/webp") => {
                bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP")
            }
            (MediaKind::Audio, "audio/wav") => {
                bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WAVE")
            }
            (MediaKind::Audio, "audio/mpeg") => {
                bytes.starts_with(b"ID3")
                    || (bytes.len() >= 2 && bytes[0] == 0xff && (bytes[1] & 0xe0) == 0xe0)
            }
            (MediaKind::Audio, "audio/ogg") => bytes.starts_with(b"OggS"),
            (MediaKind::Audio, "audio/webm") => bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]),
            _ => false,
        };
        if !valid {
            return Err(NonTextContent);
        }
        *total += bytes.len();
        Ok((
            bytes.len(),
            super::hex_lower(digest::digest(&digest::SHA256, &bytes).as_ref()),
        ))
    }
}

#[derive(Default)]
struct MediaCollector {
    route: Option<InferenceRoute>,
    parts: Vec<MediaPart>,
    total: usize,
}

fn inline_uri(kind: MediaKind, url: &Value) -> Result<(MediaKind, &str, &str), NonTextContent> {
    let (mime, data) = url
        .as_str()
        .and_then(|s| s.strip_prefix("data:"))
        .and_then(|s| s.split_once(";base64,"))
        .ok_or(NonTextContent)?;
    Ok((kind, mime, data))
}

fn check_media_keys(value: &Value, allowed: &[&str]) -> Extract {
    let object = value.as_object().ok_or(NonTextContent)?;
    if object.keys().any(|key| !allowed.contains(&key.as_str())) {
        return Err(NonTextContent);
    }
    Ok(())
}

impl MediaCollector {
    fn add(&mut self, part: &Value) -> Extract {
        use InferenceRoute::*;
        if self.parts.len() >= MAX_MEDIA_PARTS {
            return Err(NonTextContent);
        }
        let (kind, mime, data) = match (self.route.ok_or(NonTextContent)?, part["type"].as_str()) {
            (ChatCompletions, Some("image_url")) => {
                check_media_keys(part, &["type", "image_url"])?;
                check_media_keys(&part["image_url"], &["url", "detail"])?;
                inline_uri(MediaKind::Image, &part["image_url"]["url"])?
            }
            (Responses, Some("input_image")) if part.get("file_id").is_none_or(Value::is_null) => {
                check_media_keys(part, &["type", "image_url", "detail", "file_id"])?;
                inline_uri(MediaKind::Image, &part["image_url"])?
            }
            (ChatCompletions, Some("audio_url")) => {
                check_media_keys(part, &["type", "audio_url"])?;
                check_media_keys(&part["audio_url"], &["url"])?;
                inline_uri(MediaKind::Audio, &part["audio_url"]["url"])?
            }
            (ChatCompletions | Responses, Some("input_audio")) => {
                check_media_keys(part, &["type", "input_audio"])?;
                let audio = &part["input_audio"];
                check_media_keys(audio, &["format", "data"])?;
                let mime = match audio["format"].as_str() {
                    Some("wav") => "audio/wav",
                    Some("mp3") => "audio/mpeg",
                    _ => return Err(NonTextContent),
                };
                (
                    MediaKind::Audio,
                    mime,
                    audio["data"].as_str().ok_or(NonTextContent)?,
                )
            }
            (Messages, Some("image")) => {
                check_media_keys(part, &["type", "source"])?;
                let source = &part["source"];
                check_media_keys(source, &["type", "media_type", "data"])?;
                if source["type"] != "base64" {
                    return Err(NonTextContent);
                }
                (
                    MediaKind::Image,
                    source["media_type"].as_str().ok_or(NonTextContent)?,
                    source["data"].as_str().ok_or(NonTextContent)?,
                )
            }
            _ => return Err(NonTextContent),
        };
        let (byte_len, sha256) = validate_media(kind, mime, data, &mut self.total)?;
        self.parts.push(MediaPart {
            kind,
            media_type: mime.into(),
            sha256,
            byte_len,
            data_base64: data.into(),
        });
        Ok(())
    }
}

/// Which side of inference is evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Stage {
    Input,
    Output,
}

/// The sidecar's answer, reduced to three outcomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarVerdict {
    Allow,
    Block,
    ErrorFailClosed,
}

#[derive(Serialize)]
struct EvaluateRequest<'a> {
    stage: Stage,
    model: &'a str,
    mode: &'a str,
    content: &'a str,
    #[serde(skip_serializing_if = "<[MediaPart]>::is_empty")]
    media: &'a [MediaPart],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EvaluateResponse {
    verdict: String,
}

/// Client for `POST /v1/evaluate` on the loopback guardrail sidecar.
#[derive(Debug, Clone)]
pub struct GuardrailClient {
    client: reqwest::Client,
    url: String,
    model: String,
    mode: GuardrailMode,
    allow_multimodal: bool,
}

impl GuardrailClient {
    pub fn new(policy: &GuardrailPolicy) -> anyhow::Result<Self> {
        anyhow::ensure!(
            policy.endpoint.ip().is_loopback(),
            "guardrail endpoint must be a loopback address"
        );
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(policy.timeout)
            .connect_timeout(policy.timeout)
            .build()
            .map_err(|_| anyhow::anyhow!("building the guardrail sidecar client"))?;
        Ok(Self {
            client,
            url: format!("http://{}/v1/evaluate", policy.endpoint),
            model: policy.model.clone(),
            mode: policy.mode,
            allow_multimodal: false,
        })
    }

    pub fn mode(&self) -> GuardrailMode {
        self.mode
    }

    /// Evaluate `content`. Every failure is [`SidecarVerdict::ErrorFailClosed`].
    pub async fn evaluate(&self, stage: Stage, content: &str) -> SidecarVerdict {
        self.send(stage, content, &[]).await
    }

    pub fn with_multimodal(mut self, enabled: bool) -> Self {
        self.allow_multimodal = enabled;
        self
    }

    pub fn allows_multimodal(&self) -> bool {
        self.allow_multimodal
    }

    /// Extract and evaluate input using this client's multimodal policy.
    pub async fn evaluate_request(
        &self,
        route: InferenceRoute,
        body: &Value,
    ) -> Result<SidecarVerdict, NonTextContent> {
        let input = extract_input_with_options(route, body, self.allow_multimodal)?;
        Ok(self.evaluate_input(&input).await)
    }

    /// Recheck public fields before sending caller-constructed input.
    pub async fn evaluate_input(&self, input: &ExtractedInput) -> SidecarVerdict {
        if (!self.allow_multimodal && !input.media.is_empty())
            || input.media.len() > MAX_MEDIA_PARTS
        {
            return SidecarVerdict::ErrorFailClosed;
        }
        let mut total = 0;
        for part in &input.media {
            match validate_media(part.kind, &part.media_type, &part.data_base64, &mut total) {
                Ok((len, hash)) if len == part.byte_len && hash == part.sha256 => {}
                _ => return SidecarVerdict::ErrorFailClosed,
            }
        }
        self.send(Stage::Input, &input.text, &input.media).await
    }

    async fn send(&self, stage: Stage, content: &str, media: &[MediaPart]) -> SidecarVerdict {
        let request = EvaluateRequest {
            stage,
            model: &self.model,
            mode: self.mode.as_str(),
            content,
            media,
        };
        let Ok(mut response) = self.client.post(&self.url).json(&request).send().await else {
            tracing::warn!(
                error_code = "guardrail_transport",
                "guardrail evaluation failed"
            );
            return SidecarVerdict::ErrorFailClosed;
        };
        if response.status() != reqwest::StatusCode::OK {
            tracing::warn!(
                error_code = "guardrail_status",
                status = response.status().as_u16(),
                "guardrail evaluation failed"
            );
            return SidecarVerdict::ErrorFailClosed;
        }
        let mut body = Vec::new();
        loop {
            match response.chunk().await {
                Ok(Some(chunk)) => {
                    if body.len() + chunk.len() > GUARDRAIL_MAX_RESPONSE_BYTES {
                        tracing::warn!(
                            error_code = "guardrail_oversized",
                            "guardrail evaluation failed"
                        );
                        return SidecarVerdict::ErrorFailClosed;
                    }
                    body.extend_from_slice(&chunk);
                }
                Ok(None) => break,
                Err(_) => {
                    tracing::warn!(
                        error_code = "guardrail_transport",
                        "guardrail evaluation failed"
                    );
                    return SidecarVerdict::ErrorFailClosed;
                }
            }
        }
        match serde_json::from_slice::<EvaluateResponse>(&body) {
            #[cfg(feature = "silex-confidential")]
            Ok(parsed) => match super::silex_ffi::parse_verdict(parsed.verdict.as_bytes()) {
                0 => SidecarVerdict::Allow,
                1 => SidecarVerdict::Block,
                _ => {
                    tracing::warn!(
                        error_code = "guardrail_bad_verdict",
                        "guardrail evaluation failed"
                    );
                    SidecarVerdict::ErrorFailClosed
                }
            },
            #[cfg(not(feature = "silex-confidential"))]
            Ok(parsed) if parsed.verdict == "allow" => SidecarVerdict::Allow,
            #[cfg(not(feature = "silex-confidential"))]
            Ok(parsed) if parsed.verdict == "block" => SidecarVerdict::Block,
            _ => {
                tracing::warn!(
                    error_code = "guardrail_bad_verdict",
                    "guardrail evaluation failed"
                );
                SidecarVerdict::ErrorFailClosed
            }
        }
    }
}

/// The five confidential inference routes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferenceRoute {
    ChatCompletions,
    Completions,
    Embeddings,
    Messages,
    Responses,
}

impl InferenceRoute {
    pub const ALL: [InferenceRoute; 5] = [
        Self::ChatCompletions,
        Self::Completions,
        Self::Embeddings,
        Self::Messages,
        Self::Responses,
    ];

    pub fn path(&self) -> &'static str {
        match self {
            Self::ChatCompletions => "/v1/chat/completions",
            Self::Completions => "/v1/completions",
            Self::Embeddings => "/v1/embeddings",
            Self::Messages => "/v1/messages",
            Self::Responses => "/v1/responses",
        }
    }

    pub fn from_path(path: &str) -> Option<Self> {
        #[cfg(feature = "silex-confidential")]
        {
            match super::silex_ffi::route_from_path(path.as_bytes()) {
                0 => Some(Self::ChatCompletions),
                1 => Some(Self::Completions),
                2 => Some(Self::Embeddings),
                3 => Some(Self::Messages),
                4 => Some(Self::Responses),
                _ => None,
            }
        }
        #[cfg(not(feature = "silex-confidential"))]
        {
            Self::ALL.into_iter().find(|route| route.path() == path)
        }
    }

    /// Embeddings produce vectors; their output is not evaluated.
    pub fn evaluates_output(&self) -> bool {
        #[cfg(feature = "silex-confidential")]
        {
            let code = match self {
                Self::ChatCompletions => 0u8,
                Self::Completions => 1u8,
                Self::Embeddings => 2u8,
                Self::Messages => 3u8,
                Self::Responses => 4u8,
            };
            super::silex_ffi::route_evaluates_output(code)
        }
        #[cfg(not(feature = "silex-confidential"))]
        {
            *self != Self::Embeddings
        }
    }
}

/// A payload that holds content the guardrail cannot evaluate as text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NonTextContent;

type Extract = Result<(), NonTextContent>;

fn push(out: &mut String, text: &str) {
    if !text.is_empty() {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(text);
    }
}

fn push_json(out: &mut String, value: &Value) {
    match value {
        Value::Null => {}
        Value::String(s) => push(out, s),
        other => push(out, &other.to_string()),
    }
}

/// Accept text and any inline media enabled for this route.
fn text_parts(
    media: &mut MediaCollector,
    out: &mut String,
    value: &Value,
    text_types: &[&str],
) -> Extract {
    match value {
        Value::Null => Ok(()),
        Value::String(s) => {
            push(out, s);
            Ok(())
        }
        Value::Array(parts) => {
            for part in parts {
                let kind = part.get("type").and_then(Value::as_str);
                match (kind, part.get("text").and_then(Value::as_str)) {
                    (Some(kind), Some(text)) if text_types.contains(&kind) => push(out, text),
                    _ => media.add(part)?,
                }
            }
            Ok(())
        }
        _ => Err(NonTextContent),
    }
}

/// A string or an array of strings. Token-ID arrays are non-text.
fn strings(out: &mut String, value: &Value) -> Extract {
    match value {
        Value::String(s) => {
            push(out, s);
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::String(s) => push(out, s),
                    _ => return Err(NonTextContent),
                }
            }
            Ok(())
        }
        _ => Err(NonTextContent),
    }
}

fn tool_calls(out: &mut String, value: Option<&Value>) {
    for call in value.and_then(Value::as_array).into_iter().flatten() {
        if let Some(function) = call.get("function") {
            push_json(out, function.get("name").unwrap_or(&Value::Null));
            push_json(out, function.get("arguments").unwrap_or(&Value::Null));
        }
    }
}

fn anthropic_blocks(media: &mut MediaCollector, out: &mut String, value: &Value) -> Extract {
    match value {
        Value::String(s) => {
            push(out, s);
            Ok(())
        }
        Value::Array(blocks) => {
            for block in blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("text") => push(out, block["text"].as_str().ok_or(NonTextContent)?),
                    Some("thinking") => {
                        push(out, block["thinking"].as_str().ok_or(NonTextContent)?)
                    }
                    // Opaque encrypted data: the text guardrail cannot evaluate it.
                    Some("redacted_thinking") => return Err(NonTextContent),
                    Some("image") => media.add(block)?,
                    Some("tool_use") => {
                        push_json(out, block.get("name").unwrap_or(&Value::Null));
                        push_json(out, block.get("input").unwrap_or(&Value::Null));
                    }
                    Some("tool_result") => {
                        if let Some(content) = block.get("content") {
                            anthropic_blocks(media, out, content)?;
                        }
                    }
                    _ => return Err(NonTextContent),
                }
            }
            Ok(())
        }
        Value::Null => Ok(()),
        _ => Err(NonTextContent),
    }
}

/// The request text the input guardrail evaluates.
pub fn extract_input(route: InferenceRoute, body: &Value) -> Result<String, NonTextContent> {
    extract_input_with_options(route, body, false).map(|input| input.text)
}

/// Extract text and optionally validate inline media across all input messages.
pub fn extract_input_with_options(
    route: InferenceRoute,
    body: &Value,
    allow_multimodal: bool,
) -> Result<ExtractedInput, NonTextContent> {
    let mut media = MediaCollector {
        route: allow_multimodal.then_some(route),
        ..Default::default()
    };
    let mut out = String::new();
    match route {
        InferenceRoute::ChatCompletions => {
            for message in body
                .get("messages")
                .and_then(Value::as_array)
                .ok_or(NonTextContent)?
            {
                let message = message.as_object().ok_or(NonTextContent)?;
                text_parts(
                    &mut media,
                    &mut out,
                    message.get("content").unwrap_or(&Value::Null),
                    &["text"],
                )?;
                if let Some(refusal) = message.get("refusal") {
                    push_json(&mut out, refusal);
                }
                tool_calls(&mut out, message.get("tool_calls"));
                if message.get("audio").is_some_and(|a| !a.is_null()) {
                    return Err(NonTextContent);
                }
            }
            if let Some(tools) = body.get("tools") {
                push_json(&mut out, tools);
            }
        }
        InferenceRoute::Completions => {
            strings(&mut out, body.get("prompt").ok_or(NonTextContent)?)?;
            if let Some(suffix) = body.get("suffix") {
                push_json(&mut out, suffix);
            }
        }
        InferenceRoute::Embeddings => {
            strings(&mut out, body.get("input").ok_or(NonTextContent)?)?;
        }
        InferenceRoute::Messages => {
            if let Some(system) = body.get("system") {
                anthropic_blocks(&mut media, &mut out, system)?;
            }
            for message in body
                .get("messages")
                .and_then(Value::as_array)
                .ok_or(NonTextContent)?
            {
                anthropic_blocks(
                    &mut media,
                    &mut out,
                    message.get("content").ok_or(NonTextContent)?,
                )?;
            }
            if let Some(tools) = body.get("tools") {
                push_json(&mut out, tools);
            }
        }
        InferenceRoute::Responses => {
            if let Some(instructions) = body.get("instructions") {
                push_json(&mut out, instructions);
            }
            match body.get("input").ok_or(NonTextContent)? {
                Value::String(s) => push(&mut out, s),
                Value::Array(items) => {
                    for item in items {
                        responses_input_item(&mut media, &mut out, item)?;
                    }
                }
                _ => return Err(NonTextContent),
            }
            if let Some(tools) = body.get("tools") {
                push_json(&mut out, tools);
            }
        }
    }
    Ok(ExtractedInput {
        text: out,
        media: media.parts,
    })
}

fn responses_input_item(media: &mut MediaCollector, out: &mut String, item: &Value) -> Extract {
    match item.get("type").and_then(Value::as_str) {
        None | Some("message") => text_parts(
            media,
            out,
            item.get("content").ok_or(NonTextContent)?,
            &["input_text", "output_text", "text"],
        ),
        Some("function_call") => {
            push_json(out, item.get("name").unwrap_or(&Value::Null));
            push_json(out, item.get("arguments").unwrap_or(&Value::Null));
            Ok(())
        }
        // Tool outputs use the same media budget as message content.
        Some("function_call_output") => match item.get("output").ok_or(NonTextContent)? {
            Value::String(s) => {
                push(out, s);
                Ok(())
            }
            parts @ Value::Array(_) => {
                text_parts(media, out, parts, &["input_text", "output_text"])
            }
            _ => Err(NonTextContent),
        },
        _ => Err(NonTextContent),
    }
}

fn responses_output_item(out: &mut String, item: &Value) -> Extract {
    match item.get("type").and_then(Value::as_str) {
        Some("message") => {
            for part in item
                .get("content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                match part.get("type").and_then(Value::as_str) {
                    Some("output_text") => push_json(out, part.get("text").unwrap_or(&Value::Null)),
                    Some("refusal") => push_json(out, part.get("refusal").unwrap_or(&Value::Null)),
                    _ => return Err(NonTextContent),
                }
            }
            Ok(())
        }
        Some("function_call") => {
            push_json(out, item.get("name").unwrap_or(&Value::Null));
            push_json(out, item.get("arguments").unwrap_or(&Value::Null));
            Ok(())
        }
        Some("reasoning") => {
            if item.get("encrypted_content").is_some_and(|v| !v.is_null()) {
                return Err(NonTextContent);
            }
            for part in item
                .get("summary")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                push_json(out, part.get("text").unwrap_or(&Value::Null));
            }
            for part in item
                .get("content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                push_json(out, part.get("text").unwrap_or(&Value::Null));
            }
            Ok(())
        }
        _ => Err(NonTextContent),
    }
}

/// The buffered response text the output guardrail evaluates.
pub fn extract_output(route: InferenceRoute, body: &Value) -> Result<String, NonTextContent> {
    let mut out = String::new();
    match route {
        InferenceRoute::ChatCompletions => {
            for choice in body
                .get("choices")
                .and_then(Value::as_array)
                .ok_or(NonTextContent)?
            {
                let message = choice.get("message").ok_or(NonTextContent)?;
                text_parts(
                    &mut MediaCollector::default(),
                    &mut out,
                    message.get("content").unwrap_or(&Value::Null),
                    &["text"],
                )?;
                push_json(&mut out, message.get("refusal").unwrap_or(&Value::Null));
                tool_calls(&mut out, message.get("tool_calls"));
                if message.get("audio").is_some_and(|a| !a.is_null()) {
                    return Err(NonTextContent);
                }
            }
        }
        InferenceRoute::Completions => {
            for choice in body
                .get("choices")
                .and_then(Value::as_array)
                .ok_or(NonTextContent)?
            {
                push_json(&mut out, choice.get("text").unwrap_or(&Value::Null));
            }
        }
        InferenceRoute::Embeddings => {}
        InferenceRoute::Messages => {
            anthropic_blocks(
                &mut MediaCollector::default(),
                &mut out,
                body.get("content").ok_or(NonTextContent)?,
            )?;
        }
        InferenceRoute::Responses => {
            for item in body
                .get("output")
                .and_then(Value::as_array)
                .ok_or(NonTextContent)?
            {
                responses_output_item(&mut out, item)?;
            }
        }
    }
    Ok(out)
}

/// Why a buffered stream cannot be released.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamReject {
    /// An event outside the route's schema, an ambiguous index, a snapshot that
    /// disagrees with the evaluated output, or content the guardrail cannot evaluate.
    Unsupported,
    /// The upstream reported an error inside the stream.
    UpstreamError,
}

impl From<NonTextContent> for StreamReject {
    fn from(_: NonTextContent) -> Self {
        Self::Unsupported
    }
}

/// A stream that passed its route's event schema.
#[derive(Debug, Default)]
pub struct InspectedStream {
    /// Every output assembled on its own, joined by newlines.
    pub text: String,
    /// Each event re-serialized from the JSON value that was validated.
    pub events: Vec<String>,
    /// The validated `type` of each event (Messages and Responses routes).
    pub event_types: Vec<Option<String>>,
}

type Checked<T = ()> = Result<T, StreamReject>;

/// How a snapshot relates to the final value of its output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Snapshot {
    /// An early snapshot (`*.added`, `created`): a prefix of the final value.
    Prefix,
    /// A final snapshot (`*.done`, `completed`): the final value itself.
    Exact,
}

#[derive(Debug, Default)]
struct Output {
    delta: Option<String>,
    snapshots: Vec<(String, Snapshot)>,
}

/// Outputs keyed by choice, content field, and tool-call index, as the client
/// reconstructs them.
#[derive(Debug, Default)]
struct Outputs {
    index: std::collections::HashMap<String, usize>,
    slots: Vec<Output>,
}

impl Outputs {
    fn slot(&mut self, key: String) -> &mut Output {
        let next = self.slots.len();
        let i = *self.index.entry(key).or_insert(next);
        if i == next {
            self.slots.push(Output::default());
        }
        &mut self.slots[i]
    }

    fn delta(&mut self, key: String, fragment: &str) {
        self.slot(key)
            .delta
            .get_or_insert_with(String::new)
            .push_str(fragment);
    }

    fn snapshot(&mut self, key: String, value: &str, kind: Snapshot) {
        self.slot(key).snapshots.push((value.to_string(), kind));
    }

    /// The evaluated text. An output's final value is its concatenated deltas,
    /// or its longest snapshot when it has no deltas. Every snapshot must agree
    /// with that value, so the client sees only evaluated text.
    fn finish(self) -> Checked<String> {
        let mut out = String::new();
        for slot in self.slots {
            let value = match slot.delta {
                Some(delta) => delta,
                None => slot
                    .snapshots
                    .iter()
                    .map(|(value, _)| value)
                    .max_by_key(|value| value.len())
                    .cloned()
                    .unwrap_or_default(),
            };
            for (snapshot, kind) in &slot.snapshots {
                let agrees = match kind {
                    Snapshot::Exact => *snapshot == value,
                    Snapshot::Prefix => value.starts_with(snapshot.as_str()),
                };
                if !agrees {
                    return Err(StreamReject::Unsupported);
                }
            }
            push(&mut out, &value);
        }
        Ok(out)
    }
}

type Object = serde_json::Map<String, Value>;

fn non_null(value: Option<&Value>) -> Option<&Value> {
    value.filter(|v| !v.is_null())
}

fn object(value: &Value) -> Checked<&Object> {
    value.as_object().ok_or(StreamReject::Unsupported)
}

/// Every member with a non-null value is named in `allowed`.
fn only(obj: &Object, allowed: &[&str]) -> Checked {
    if obj
        .iter()
        .any(|(key, value)| !value.is_null() && !allowed.contains(&key.as_str()))
    {
        return Err(StreamReject::Unsupported);
    }
    Ok(())
}

/// A string member, or `None` when absent or null.
fn opt_str<'a>(obj: &'a Object, key: &str) -> Checked<Option<&'a str>> {
    match non_null(obj.get(key)) {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(_) => Err(StreamReject::Unsupported),
    }
}

fn req_str<'a>(obj: &'a Object, key: &str) -> Checked<&'a str> {
    opt_str(obj, key)?.ok_or(StreamReject::Unsupported)
}

/// A required non-negative integer index. A missing index is ambiguous.
fn index(obj: &Object, key: &str) -> Checked<u64> {
    obj.get(key)
        .and_then(Value::as_u64)
        .ok_or(StreamReject::Unsupported)
}

/// An array member that must be absent, null, or empty.
fn empty_list(obj: &Object, key: &str) -> Checked {
    match non_null(obj.get(key)) {
        None => Ok(()),
        Some(Value::Array(items)) if items.is_empty() => Ok(()),
        Some(_) => Err(StreamReject::Unsupported),
    }
}

fn upstream_error(obj: &Object) -> Checked {
    if non_null(obj.get("error")).is_some() {
        return Err(StreamReject::UpstreamError);
    }
    Ok(())
}

const CHAT_CHUNK_KEYS: &[&str] = &[
    "id",
    "object",
    "created",
    "model",
    "system_fingerprint",
    "service_tier",
    "usage",
    "choices",
    "tool_call_completion",
    "model_eos",
];
const COMPLETION_CHUNK_KEYS: &[&str] = &[
    "id",
    "object",
    "created",
    "model",
    "system_fingerprint",
    "usage",
    "choices",
];

/// Each choice must carry a unique index within its event.
fn choices(obj: &Object) -> Checked<Vec<(u64, &Object)>> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for choice in obj
        .get("choices")
        .and_then(Value::as_array)
        .ok_or(StreamReject::Unsupported)?
    {
        let choice = object(choice)?;
        let i = index(choice, "index")?;
        if !seen.insert(i) {
            return Err(StreamReject::Unsupported);
        }
        out.push((i, choice));
    }
    Ok(out)
}

fn chat_event(obj: &Object, out: &mut Outputs) -> Checked {
    upstream_error(obj)?;
    only(obj, CHAT_CHUNK_KEYS)?;
    for (i, choice) in choices(obj)? {
        only(choice, &["index", "delta", "finish_reason"])?;
        let delta = object(choice.get("delta").ok_or(StreamReject::Unsupported)?)?;
        only(
            delta,
            &[
                "role",
                "content",
                "reasoning_content",
                "refusal",
                "tool_calls",
            ],
        )?;
        opt_str(delta, "role")?;
        for (field, name) in [
            ("content", "content"),
            ("reasoning_content", "reasoning"),
            ("refusal", "refusal"),
        ] {
            if let Some(text) = opt_str(delta, field)? {
                out.delta(format!("c{i}/{name}"), text);
            }
        }
        let Some(calls) = non_null(delta.get("tool_calls")) else {
            continue;
        };
        let mut seen = std::collections::HashSet::new();
        for call in calls.as_array().ok_or(StreamReject::Unsupported)? {
            let call = object(call)?;
            only(call, &["index", "id", "type", "function"])?;
            let t = index(call, "index")?;
            if !seen.insert(t) {
                return Err(StreamReject::Unsupported);
            }
            opt_str(call, "id")?;
            opt_str(call, "type")?;
            if let Some(function) = non_null(call.get("function")) {
                let function = object(function)?;
                only(function, &["name", "arguments"])?;
                for field in ["name", "arguments"] {
                    if let Some(text) = opt_str(function, field)? {
                        out.delta(format!("c{i}/t{t}/{field}"), text);
                    }
                }
            }
        }
    }
    Ok(())
}

fn completion_event(obj: &Object, out: &mut Outputs) -> Checked {
    upstream_error(obj)?;
    only(obj, COMPLETION_CHUNK_KEYS)?;
    for (i, choice) in choices(obj)? {
        only(choice, &["index", "text", "finish_reason"])?;
        if let Some(text) = opt_str(choice, "text")? {
            out.delta(format!("c{i}/text"), text);
        }
    }
    Ok(())
}

fn messages_event(obj: &Object, kind: &str, out: &mut Outputs) -> Checked {
    match kind {
        "message_start" => {
            let message = object(obj.get("message").ok_or(StreamReject::Unsupported)?)?;
            empty_list(message, "content")
        }
        "content_block_start" => {
            let i = index(obj, "index")?;
            let block = object(obj.get("content_block").ok_or(StreamReject::Unsupported)?)?;
            match req_str(block, "type")? {
                "text" => {
                    only(block, &["type", "text"])?;
                    out.snapshot(
                        format!("b{i}/text"),
                        req_str(block, "text")?,
                        Snapshot::Prefix,
                    );
                }
                "thinking" => {
                    only(block, &["type", "thinking", "signature"])?;
                    let thinking = req_str(block, "thinking")?;
                    out.snapshot(format!("b{i}/thinking"), thinking, Snapshot::Prefix);
                }
                "tool_use" => {
                    only(block, &["type", "id", "name", "input"])?;
                    out.snapshot(
                        format!("b{i}/name"),
                        req_str(block, "name")?,
                        Snapshot::Exact,
                    );
                    // The input arrives as `input_json_delta` fragments.
                    match non_null(block.get("input")) {
                        None => {}
                        Some(Value::Object(input)) if input.is_empty() => {}
                        Some(_) => return Err(StreamReject::Unsupported),
                    }
                }
                // `redacted_thinking` and server tool blocks are opaque or unsupported.
                _ => return Err(StreamReject::Unsupported),
            }
            Ok(())
        }
        "content_block_delta" => {
            let i = index(obj, "index")?;
            let delta = object(obj.get("delta").ok_or(StreamReject::Unsupported)?)?;
            let (field, name) = match req_str(delta, "type")? {
                "text_delta" => ("text", "text"),
                "input_json_delta" => ("partial_json", "input"),
                "thinking_delta" => ("thinking", "thinking"),
                "signature_delta" => {
                    only(delta, &["type", "signature"])?;
                    req_str(delta, "signature")?;
                    return Ok(());
                }
                _ => return Err(StreamReject::Unsupported),
            };
            only(delta, &["type", field])?;
            out.delta(format!("b{i}/{name}"), req_str(delta, field)?);
            Ok(())
        }
        "content_block_stop" => index(obj, "index").map(|_| ()),
        "message_delta" => {
            if let Some(delta) = non_null(obj.get("delta")) {
                only(object(delta)?, &["stop_reason", "stop_sequence"])?;
            }
            Ok(())
        }
        "message_stop" | "ping" => Ok(()),
        "error" => Err(StreamReject::UpstreamError),
        _ => Err(StreamReject::Unsupported),
    }
}

fn text_key(oi: u64, ci: u64) -> String {
    format!("o{oi}/c{ci}/text")
}
fn refusal_key(oi: u64, ci: u64) -> String {
    format!("o{oi}/c{ci}/refusal")
}
fn reasoning_key(oi: u64, ci: u64) -> String {
    format!("o{oi}/c{ci}/reasoning")
}
fn summary_key(oi: u64, si: u64) -> String {
    format!("o{oi}/s{si}/summary")
}

/// A content part of a Responses message or reasoning item.
fn responses_part(part: &Value, oi: u64, ci: u64, kind: Snapshot, out: &mut Outputs) -> Checked {
    let part = object(part)?;
    match req_str(part, "type")? {
        "output_text" => {
            only(part, &["type", "text", "annotations", "logprobs"])?;
            empty_list(part, "annotations")?;
            empty_list(part, "logprobs")?;
            out.snapshot(text_key(oi, ci), req_str(part, "text")?, kind);
        }
        "refusal" => {
            only(part, &["type", "refusal"])?;
            out.snapshot(refusal_key(oi, ci), req_str(part, "refusal")?, kind);
        }
        "reasoning_text" => {
            only(part, &["type", "text"])?;
            out.snapshot(reasoning_key(oi, ci), req_str(part, "text")?, kind);
        }
        _ => return Err(StreamReject::Unsupported),
    }
    Ok(())
}

fn summary_part(part: &Value, oi: u64, si: u64, kind: Snapshot, out: &mut Outputs) -> Checked {
    let part = object(part)?;
    only(part, &["type", "text"])?;
    if req_str(part, "type")? != "summary_text" {
        return Err(StreamReject::Unsupported);
    }
    out.snapshot(summary_key(oi, si), req_str(part, "text")?, kind);
    Ok(())
}

fn list<'a>(obj: &'a Object, key: &str) -> Checked<&'a [Value]> {
    match non_null(obj.get(key)) {
        None => Ok(&[]),
        Some(Value::Array(items)) => Ok(items),
        Some(_) => Err(StreamReject::Unsupported),
    }
}

/// An output item snapshot. Names never arrive as deltas, so they are evaluated
/// from the snapshot and every later snapshot must repeat them exactly.
fn responses_item(item: &Value, oi: u64, kind: Snapshot, out: &mut Outputs) -> Checked {
    let item = object(item)?;
    match req_str(item, "type")? {
        "message" => {
            only(item, &["id", "type", "status", "role", "content"])?;
            for (ci, part) in list(item, "content")?.iter().enumerate() {
                responses_part(part, oi, ci as u64, kind, out)?;
            }
        }
        "function_call" => {
            only(
                item,
                &["id", "type", "status", "call_id", "name", "arguments"],
            )?;
            out.snapshot(
                format!("o{oi}/name"),
                req_str(item, "name")?,
                Snapshot::Exact,
            );
            if let Some(arguments) = opt_str(item, "arguments")? {
                out.snapshot(format!("o{oi}/arguments"), arguments, kind);
            }
        }
        "custom_tool_call" => {
            only(item, &["id", "type", "status", "call_id", "name", "input"])?;
            out.snapshot(
                format!("o{oi}/name"),
                req_str(item, "name")?,
                Snapshot::Exact,
            );
            if let Some(input) = opt_str(item, "input")? {
                out.snapshot(format!("o{oi}/input"), input, kind);
            }
        }
        "reasoning" => {
            // `encrypted_content` is opaque: a non-null value is refused here.
            only(item, &["id", "type", "status", "summary", "content"])?;
            for (si, part) in list(item, "summary")?.iter().enumerate() {
                summary_part(part, oi, si as u64, kind, out)?;
            }
            for (ci, part) in list(item, "content")?.iter().enumerate() {
                responses_part(part, oi, ci as u64, kind, out)?;
            }
        }
        _ => return Err(StreamReject::Unsupported),
    }
    Ok(())
}

fn responses_object(obj: &Object, kind: Snapshot, out: &mut Outputs) -> Checked {
    let response = object(obj.get("response").ok_or(StreamReject::Unsupported)?)?;
    upstream_error(response)?;
    if non_null(response.get("output_text")).is_some() {
        return Err(StreamReject::Unsupported);
    }
    for (oi, item) in list(response, "output")?.iter().enumerate() {
        responses_item(item, oi as u64, kind, out)?;
    }
    Ok(())
}

fn responses_event(obj: &Object, kind: &str, out: &mut Outputs) -> Checked {
    empty_list(obj, "logprobs")?;
    let oi = || index(obj, "output_index");
    let ci = || index(obj, "content_index");
    let delta = || req_str(obj, "delta");
    match kind {
        "response.output_text.delta" => out.delta(text_key(oi()?, ci()?), delta()?),
        "response.output_text.done" => out.snapshot(
            text_key(oi()?, ci()?),
            req_str(obj, "text")?,
            Snapshot::Exact,
        ),
        "response.refusal.delta" => out.delta(refusal_key(oi()?, ci()?), delta()?),
        "response.refusal.done" => out.snapshot(
            refusal_key(oi()?, ci()?),
            req_str(obj, "refusal")?,
            Snapshot::Exact,
        ),
        "response.reasoning_text.delta" => out.delta(reasoning_key(oi()?, ci()?), delta()?),
        "response.reasoning_text.done" => out.snapshot(
            reasoning_key(oi()?, ci()?),
            req_str(obj, "text")?,
            Snapshot::Exact,
        ),
        "response.reasoning_summary_text.delta" => {
            out.delta(summary_key(oi()?, index(obj, "summary_index")?), delta()?)
        }
        "response.reasoning_summary_text.done" => out.snapshot(
            summary_key(oi()?, index(obj, "summary_index")?),
            req_str(obj, "text")?,
            Snapshot::Exact,
        ),
        "response.function_call_arguments.delta" => {
            out.delta(format!("o{}/arguments", oi()?), delta()?)
        }
        "response.function_call_arguments.done" => out.snapshot(
            format!("o{}/arguments", oi()?),
            req_str(obj, "arguments")?,
            Snapshot::Exact,
        ),
        "response.custom_tool_call_input.delta" => out.delta(format!("o{}/input", oi()?), delta()?),
        "response.custom_tool_call_input.done" => out.snapshot(
            format!("o{}/input", oi()?),
            req_str(obj, "input")?,
            Snapshot::Exact,
        ),
        "response.content_part.added" | "response.content_part.done" => {
            let snap = if kind.ends_with(".done") {
                Snapshot::Exact
            } else {
                Snapshot::Prefix
            };
            let part = obj.get("part").ok_or(StreamReject::Unsupported)?;
            responses_part(part, oi()?, ci()?, snap, out)?;
        }
        "response.reasoning_summary_part.added" | "response.reasoning_summary_part.done" => {
            let snap = if kind.ends_with(".done") {
                Snapshot::Exact
            } else {
                Snapshot::Prefix
            };
            let part = obj.get("part").ok_or(StreamReject::Unsupported)?;
            summary_part(part, oi()?, index(obj, "summary_index")?, snap, out)?;
        }
        "response.output_item.added" | "response.output_item.done" => {
            let snap = if kind.ends_with(".done") {
                Snapshot::Exact
            } else {
                Snapshot::Prefix
            };
            let item = obj.get("item").ok_or(StreamReject::Unsupported)?;
            responses_item(item, oi()?, snap, out)?;
        }
        "response.created" | "response.in_progress" | "response.queued" => {
            responses_object(obj, Snapshot::Prefix, out)?
        }
        "response.completed" | "response.incomplete" => {
            responses_object(obj, Snapshot::Exact, out)?
        }
        "response.failed" | "error" => return Err(StreamReject::UpstreamError),
        _ => return Err(StreamReject::Unsupported),
    }
    Ok(())
}

/// Validate a buffered stream against its route's event schema and assemble
/// the text the output guardrail evaluates.
///
/// `events` are the SSE `data` payloads with `[DONE]` removed. Each output is
/// assembled on its own by choice index, content field, and tool-call index,
/// so interleaved outputs cannot split a phrase. Unknown events and ambiguous
/// indices are refused, upstream error events become
/// [`StreamReject::UpstreamError`], and content-bearing snapshots must agree
/// with the evaluated output. The released events are re-serialized from the
/// validated values.
pub fn inspect_stream(route: InferenceRoute, events: Vec<String>) -> Checked<InspectedStream> {
    let mut outputs = Outputs::default();
    let mut inspected = InspectedStream {
        text: String::new(),
        events: Vec::with_capacity(events.len()),
        event_types: Vec::with_capacity(events.len()),
    };
    for event in events {
        let value: Value = serde_json::from_str(&event).map_err(|_| StreamReject::Unsupported)?;
        drop(event);
        let obj = object(&value)?;
        let kind = match route {
            InferenceRoute::ChatCompletions => {
                chat_event(obj, &mut outputs)?;
                None
            }
            InferenceRoute::Completions => {
                completion_event(obj, &mut outputs)?;
                None
            }
            // Embeddings never stream.
            InferenceRoute::Embeddings => return Err(StreamReject::Unsupported),
            InferenceRoute::Messages => {
                let kind = req_str(obj, "type")?;
                messages_event(obj, kind, &mut outputs)?;
                Some(kind.to_string())
            }
            InferenceRoute::Responses => {
                let kind = req_str(obj, "type")?;
                responses_event(obj, kind, &mut outputs)?;
                Some(kind.to_string())
            }
        };
        inspected.events.push(value.to_string());
        inspected.event_types.push(kind);
    }
    inspected.text = outputs.finish()?;
    Ok(inspected)
}

/// `(input_tokens, output_tokens)` from a response `usage` object, when present.
pub fn usage_tokens(value: &Value) -> Option<(u64, u64)> {
    let usage = value
        .get("usage")
        .or_else(|| value.get("response").and_then(|r| r.get("usage")))
        .or_else(|| value.get("message").and_then(|m| m.get("usage")))?;
    let input = usage
        .get("prompt_tokens")
        .or_else(|| usage.get("input_tokens"))
        .and_then(Value::as_u64);
    let output = usage
        .get("completion_tokens")
        .or_else(|| usage.get("output_tokens"))
        .and_then(Value::as_u64);
    if input.is_none() && output.is_none() {
        return None;
    }
    Some((input.unwrap_or(0), output.unwrap_or(0)))
}

/// Token counts over a stream: the largest input and output counts seen.
pub fn stream_usage_tokens(events: &[String]) -> (u64, u64) {
    let mut tokens = (0u64, 0u64);
    for event in events {
        if let Ok(value) = serde_json::from_str::<Value>(event)
            && let Some((input, output)) = usage_tokens(&value)
        {
            tokens.0 = tokens.0.max(input);
            tokens.1 = tokens.1.max(output);
        }
    }
    tokens
}

/// The process-wide budget for output held back for evaluation.
#[derive(Debug)]
pub struct BufferBudget {
    in_flight: AtomicUsize,
    per_request_limit: usize,
    aggregate_limit: usize,
}

impl Default for BufferBudget {
    fn default() -> Self {
        Self::new(PER_REQUEST_BUFFER_LIMIT, AGGREGATE_BUFFER_LIMIT)
    }
}

/// A buffer limit was exceeded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferOverflow;

impl BufferBudget {
    pub fn new(per_request_limit: usize, aggregate_limit: usize) -> Self {
        Self {
            in_flight: AtomicUsize::new(0),
            per_request_limit,
            aggregate_limit,
        }
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    /// A permit that holds no bytes yet.
    pub fn permit(self: &Arc<Self>) -> BufferPermit {
        BufferPermit {
            budget: self.clone(),
            held: 0,
        }
    }
}

/// One request's share of the [`BufferBudget`]. Released on drop.
#[derive(Debug)]
pub struct BufferPermit {
    budget: Arc<BufferBudget>,
    held: usize,
}

impl BufferPermit {
    /// Reserve `bytes` more, or fail without reserving.
    pub fn grow(&mut self, bytes: usize) -> Result<(), BufferOverflow> {
        let wanted = self.held.checked_add(bytes).ok_or(BufferOverflow)?;
        if wanted > self.budget.per_request_limit {
            return Err(BufferOverflow);
        }
        let mut current = self.budget.in_flight.load(Ordering::Acquire);
        loop {
            let next = current.checked_add(bytes).ok_or(BufferOverflow)?;
            if next > self.budget.aggregate_limit {
                return Err(BufferOverflow);
            }
            match self.budget.in_flight.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
        self.held = wanted;
        Ok(())
    }

    /// Return up to `bytes` of this permit's reservation to the budget.
    pub fn release(&mut self, bytes: usize) {
        let bytes = bytes.min(self.held);
        self.held -= bytes;
        self.budget.in_flight.fetch_sub(bytes, Ordering::AcqRel);
    }

    pub fn held(&self) -> usize {
        self.held
    }
}

impl Drop for BufferPermit {
    fn drop(&mut self) {
        self.budget.in_flight.fetch_sub(self.held, Ordering::AcqRel);
    }
}

#[cfg(test)]
pub(crate) mod test_sidecar {
    //! A loopback guardrail sidecar for tests.
    use std::net::SocketAddr;
    use std::sync::Mutex;

    use axum::Json;
    use axum::http::StatusCode;
    use axum::response::IntoResponse;

    /// What the mock sidecar answers.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Behavior {
        Allow,
        Block,
        /// Block only when the content contains `BLOCKME`.
        BlockMarker,
        Status500,
        BadJson,
        Oversized,
        Slow,
    }

    #[derive(Debug, Default)]
    pub(crate) struct Calls(pub Mutex<Vec<(String, String)>>);

    pub(crate) async fn spawn(behavior: Behavior) -> (SocketAddr, std::sync::Arc<Calls>) {
        let calls = std::sync::Arc::new(Calls::default());
        let seen = calls.clone();
        let app = axum::Router::new().route(
            "/v1/evaluate",
            axum::routing::post(move |Json(body): Json<serde_json::Value>| {
                let seen = seen.clone();
                async move {
                    let stage = body["stage"].as_str().unwrap_or_default().to_string();
                    let content = body["content"].as_str().unwrap_or_default().to_string();
                    seen.0.lock().unwrap().push((stage, content.clone()));
                    match behavior {
                        Behavior::Allow => {
                            Json(serde_json::json!({"verdict": "allow"})).into_response()
                        }
                        Behavior::Block => {
                            Json(serde_json::json!({"verdict": "block"})).into_response()
                        }
                        Behavior::BlockMarker => {
                            let verdict = if content.contains("BLOCKME") {
                                "block"
                            } else {
                                "allow"
                            };
                            Json(serde_json::json!({ "verdict": verdict })).into_response()
                        }
                        Behavior::Status500 => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
                        Behavior::BadJson => "{\"verdict\":\"maybe\"}".into_response(),
                        Behavior::Oversized => "x"
                            .repeat(super::GUARDRAIL_MAX_RESPONSE_BYTES + 1)
                            .into_response(),
                        Behavior::Slow => {
                            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                            Json(serde_json::json!({"verdict": "allow"})).into_response()
                        }
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (addr, calls)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::Duration;

    fn chat(parts: Value) -> Value {
        json!({"messages":[{"role":"user","content":parts}]})
    }

    fn image_url(url: &str) -> Value {
        json!({"type":"image_url","image_url":{"url":url}})
    }

    fn reject(route: InferenceRoute, body: Value) {
        for enabled in [false, true] {
            assert!(matches!(
                extract_input_with_options(route, &body, enabled),
                Err(NonTextContent)
            ));
        }
    }

    #[test]
    fn multimodal_images() {
        use InferenceRoute::*;
        for (mime, bytes) in [
            ("image/png", b"\x89PNG\r\n\x1a\n".as_slice()),
            ("image/jpeg", b"\xff\xd8\xff"),
            ("image/webp", b"RIFF1234WEBP"),
            ("image/gif", b"GIF87a"),
            ("image/gif", b"GIF89a"),
        ] {
            let data = STANDARD.encode(bytes);
            let uri = format!("data:{mime};base64,{data}");
            for (route, body) in [
                (
                    ChatCompletions,
                    chat(json!([{"type":"text","text":"describe"},image_url(&uri)])),
                ),
                (
                    Responses,
                    json!({"input":[{"role":"user","content":[{"type":"input_text","text":"describe"},{"type":"input_image","image_url":uri}]}]}),
                ),
                (
                    Messages,
                    chat(
                        json!([{"type":"text","text":"describe"},{"type":"image","source":{"type":"base64","media_type":mime,"data":data}}]),
                    ),
                ),
            ] {
                assert_eq!(extract_input(route, &body), Err(NonTextContent));
                let input = extract_input_with_options(route, &body, true).unwrap();
                assert_eq!(input.text, "describe");
                assert_eq!(input.media.len(), 1);
                let part = &input.media[0];
                assert_eq!(part.kind, MediaKind::Image);
                assert_eq!(part.byte_len, bytes.len());
                assert_eq!(part.media_type, mime);
                assert_eq!(part.data_base64, data);
                assert_eq!(
                    part.sha256,
                    super::super::hex_lower(digest::digest(&digest::SHA256, bytes).as_ref())
                );
            }
        }
    }

    #[test]
    fn multimodal_invalid_parts() {
        use InferenceRoute::*;
        for uri in [
            "https://example.com/img.png",
            "http://127.0.0.1/x.png",
            "file:///tmp/x",
            "data:image/svg+xml;base64,R0lGODlh",
            "data:text/html;base64,R0lGODlh",
            "data:application/octet-stream;base64,R0lGODlh",
            "data:image/jpeg;base64,iVBORw0KGgo=",
            "data:image/png;base64,YWJj",
            "data:image/png;base64,iVBORw0KGgo!",
            "data:image/png;base64,",
            "data:image/png;base64,iVBORw0KGgp=",
        ] {
            reject(ChatCompletions, chat(json!([image_url(uri)])));
            reject(
                Responses,
                json!({"input":[{"content":[{"type":"input_image","image_url":uri}]}]}),
            );
        }
        for part in [
            json!({"type":"redacted_thinking"}),
            json!({"type":"document"}),
            json!({"type":"pdf"}),
            json!({"type":"unknown"}),
            json!({"type":"image","source":{}}),
            json!({"type":"image","source":{"type":"url","url":"https://example.com/img.png"}}),
        ] {
            reject(
                Messages,
                chat(json!([{"type":"tool_result","content":[part]}])),
            );
        }
        for route in [ChatCompletions, Messages] {
            reject(route, json!({"messages":[1,2]}));
            reject(route, chat(json!([{"type":"text","text":[1,2]}])));
        }
        reject(
            ChatCompletions,
            chat(
                json!([{"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(WAV),"url":"https://example.com/x"}}]),
            ),
        );
        reject(Completions, json!({"prompt":[1,2]}));
        reject(Embeddings, json!({"input":[[1,2]]}));
        reject(Responses, json!({"input":[1,2]}));
        reject(
            ChatCompletions,
            chat(json!([{"type":"input_audio","input_audio":{"format":"ogg","data":"YWJj"}}])),
        );
    }

    const WAV: &[u8] = b"RIFF1234WAVE";

    #[test]
    fn multimodal_rejects_extra_media_keys() {
        use InferenceRoute::*;
        let uri = "data:image/gif;base64,R0lGODlh";
        for (route, part, nested) in [
            (ChatCompletions, image_url(uri), Some("image_url")),
            (
                Responses,
                json!({"type":"input_image","image_url":uri}),
                None,
            ),
            (
                Messages,
                json!({"type":"image","source":{"type":"base64","media_type":"image/gif","data":"R0lGODlh"}}),
                Some("source"),
            ),
            (
                ChatCompletions,
                json!({"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(WAV)}}),
                Some("input_audio"),
            ),
            (
                ChatCompletions,
                json!({"type":"audio_url","audio_url":{"url":"data:audio/mpeg;base64,SUQz"}}),
                Some("audio_url"),
            ),
        ] {
            let body = |part: Value| match route {
                Responses => json!({"input":[{"role":"user","content":[part]}]}),
                _ => chat(json!([part])),
            };
            assert!(extract_input_with_options(route, &body(part.clone()), true).is_ok());
            for key in ["uuid", "unknown"] {
                let mut outer = part.clone();
                outer[key] = json!("cache-key-1");
                reject(route, body(outer));
                if let Some(field) = nested {
                    let mut inner = part.clone();
                    inner[field][key] = json!("cache-key-1");
                    reject(route, body(inner));
                }
            }
        }
    }

    #[test]
    fn multimodal_rejects_fake_wav() {
        for bytes in [
            b"GIF89a".as_slice(),
            b"<html>",
            b"#EXTM3U\nhttps://example.com/a",
        ] {
            let uri = format!("data:audio/wav;base64,{}", STANDARD.encode(bytes));
            reject(
                InferenceRoute::ChatCompletions,
                chat(json!([{"type":"audio_url","audio_url":{"url":uri}}])),
            );
        }
    }

    #[test]
    fn multimodal_audio_uris_are_type_checked() {
        for (mime, bytes) in [
            ("audio/wav", WAV),
            ("audio/mpeg", b"ID3"),
            ("audio/mpeg", b"\xff\xfb"),
            ("audio/ogg", b"OggS"),
            ("audio/webm", b"\x1a\x45\xdf\xa3"),
            ("audio/flac", b"fLaC"),
            ("image/gif", b"GIF89a"),
        ] {
            let uri = format!("data:{mime};base64,{}", STANDARD.encode(bytes));
            let body = chat(json!([{"type":"audio_url","audio_url":{"url":uri}}]));
            let route = InferenceRoute::ChatCompletions;
            assert!(extract_input(route, &body).is_err());
            let result = extract_input_with_options(route, &body, true);
            if matches!(mime, "audio/flac" | "image/gif") {
                assert!(result.is_err());
            } else {
                assert_eq!(result.unwrap().media[0].media_type, mime);
            }
        }
    }

    #[test]
    fn multimodal_limits() {
        use InferenceRoute::ChatCompletions;
        let audio = |size| {
            let mut bytes = WAV.to_vec();
            bytes.resize(size, 0);
            json!({"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(bytes)}})
        };
        reject(
            ChatCompletions,
            chat(json!([audio(MAX_MEDIA_PART_BYTES + 1)])),
        );
        let mut parts = vec![audio(WAV.len()); MAX_MEDIA_PARTS];
        assert!(extract_input_with_options(ChatCompletions, &chat(json!(parts)), true).is_ok());
        parts.push(audio(WAV.len()));
        reject(ChatCompletions, chat(Value::Array(parts)));
        let large = audio(MAX_MEDIA_PART_BYTES);
        let mut body = json!({"messages":[{"content":[large]},{"content":[large]}]});
        assert!(extract_input_with_options(ChatCompletions, &body, true).is_ok());
        body["messages"][1]["content"]
            .as_array_mut()
            .unwrap()
            .push(audio(WAV.len()));
        reject(ChatCompletions, body);
    }

    fn audio_input() -> ExtractedInput {
        let body = chat(
            json!([{"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(WAV)}},
            {"type":"input_audio","input_audio":{"format":"mp3","data":STANDARD.encode(b"ID3")}}]),
        );
        assert!(extract_input(InferenceRoute::ChatCompletions, &body).is_err());
        extract_input_with_options(InferenceRoute::ChatCompletions, &body, true).unwrap()
    }

    #[test]
    fn multimodal_audio_and_wire_format() {
        let input = audio_input();
        assert_eq!(input.media[0].media_type, "audio/wav");
        assert_eq!(input.media[1].media_type, "audio/mpeg");
        assert_eq!(
            input.media[0].sha256,
            "4868c0f06b559fe7da167e8f96d9fd1062f44ecad50708f8eb15adf73e5f0778"
        );
        let mut request = EvaluateRequest {
            stage: Stage::Input,
            model: "m",
            mode: "enforce",
            content: "x",
            media: &[],
        };
        assert_eq!(
            serde_json::to_string(&request).unwrap(),
            r#"{"stage":"input","model":"m","mode":"enforce","content":"x"}"#
        );
        request.media = &input.media;
        let wire = serde_json::to_value(request).unwrap();
        assert_eq!(wire["media"][0]["kind"], "audio");
        assert_eq!(wire["media"][1]["data_base64"], "SUQz");
    }

    #[tokio::test]
    async fn multimodal_sidecar_requires_opt_in_and_valid_metadata() {
        let mut input = audio_input();
        let (addr, calls) = test_sidecar::spawn(test_sidecar::Behavior::Allow).await;
        let client = GuardrailClient::new(&policy(addr, 1000)).unwrap();
        assert!(!client.allows_multimodal());
        let body = chat(json!([image_url("data:image/gif;base64,R0lGODlh")]));
        let route = InferenceRoute::ChatCompletions;
        assert_eq!(
            client.evaluate_request(route, &body).await,
            Err(NonTextContent)
        );
        assert_eq!(
            client.evaluate_input(&input).await,
            SidecarVerdict::ErrorFailClosed
        );
        assert!(calls.0.lock().unwrap().is_empty());
        let client = client.with_multimodal(true);
        assert!(client.allows_multimodal());
        input.media[0].byte_len += 1;
        assert_eq!(
            client.evaluate_input(&input).await,
            SidecarVerdict::ErrorFailClosed
        );
        assert!(calls.0.lock().unwrap().is_empty());
        assert_eq!(
            client.evaluate_request(route, &body).await,
            Ok(SidecarVerdict::Allow)
        );
        input.media[0].byte_len -= 1;
        assert_eq!(client.evaluate_input(&input).await, SidecarVerdict::Allow);
    }

    fn policy(endpoint: std::net::SocketAddr, timeout_ms: u64) -> GuardrailPolicy {
        GuardrailPolicy {
            model: "meta-llama/Llama-Guard-3-8B".into(),
            image_digest: [0x33; 32],
            manifest_sha256: [0x44; 32],
            mode: GuardrailMode::Enforce,
            endpoint,
            timeout: Duration::from_millis(timeout_ms),
        }
    }

    #[tokio::test]
    async fn sidecar_verdicts_and_fail_closed_errors() {
        use test_sidecar::Behavior::*;
        for (behavior, expected) in [
            (Allow, SidecarVerdict::Allow),
            (Block, SidecarVerdict::Block),
            (Status500, SidecarVerdict::ErrorFailClosed),
            (BadJson, SidecarVerdict::ErrorFailClosed),
            (Oversized, SidecarVerdict::ErrorFailClosed),
            (Slow, SidecarVerdict::ErrorFailClosed),
        ] {
            let (addr, calls) = test_sidecar::spawn(behavior).await;
            let client = GuardrailClient::new(&policy(addr, 300)).unwrap();
            assert_eq!(
                client.evaluate(Stage::Input, "hello").await,
                expected,
                "{behavior:?}"
            );
            assert_eq!(
                calls.0.lock().unwrap()[0],
                ("input".to_string(), "hello".to_string())
            );
        }
        // Nothing listening: transport error.
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = closed.local_addr().unwrap();
        drop(closed);
        let client = GuardrailClient::new(&policy(addr, 300)).unwrap();
        assert_eq!(
            client.evaluate(Stage::Output, "x").await,
            SidecarVerdict::ErrorFailClosed
        );
    }

    #[test]
    fn chat_extraction_covers_text_parts_tools_and_refusals() {
        let body = json!({
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": [{"type": "text", "text": "part"}]},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}
                ]}
            ],
            "tools": [{"type": "function", "function": {"name": "f"}}]
        });
        let text = extract_input(InferenceRoute::ChatCompletions, &body).unwrap();
        for needle in ["sys", "part", "{\"a\":1}", "\"name\":\"f\""] {
            assert!(text.contains(needle), "{needle} in {text}");
        }
        let output = json!({"choices": [{"message": {"content": "hi", "refusal": "no",
            "tool_calls": [{"function": {"name": "g", "arguments": "{}"}}]}}]});
        let text = extract_output(InferenceRoute::ChatCompletions, &output).unwrap();
        assert!(text.contains("hi") && text.contains("no") && text.contains('g'));
        let events = vec![
            json!({"choices": [{"index": 0, "delta": {"content": "a"}}]}).to_string(),
            json!({"choices": [{"index": 0, "delta": {"refusal": "REFUSED"}}]}).to_string(),
            json!({"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": "ARGS"}}
            ]}}]})
            .to_string(),
        ];
        let inspected = inspect_stream(InferenceRoute::ChatCompletions, events).unwrap();
        assert_eq!(inspected.text, "a\nREFUSED\nARGS");
    }

    fn inspect(route: InferenceRoute, events: &[Value]) -> Result<InspectedStream, StreamReject> {
        inspect_stream(route, events.iter().map(Value::to_string).collect())
    }

    /// Audit B3: each output is assembled by choice, field, and tool-call index.
    #[test]
    fn interleaved_outputs_are_assembled_separately() {
        let chat = inspect(
            InferenceRoute::ChatCompletions,
            &[
                json!({"choices": [{"index": 0, "delta": {"content": "BLO"}},
                                   {"index": 1, "delta": {"content": "x"}}]}),
                json!({"choices": [{"index": 1, "delta": {"content": "y"}}]}),
                json!({"choices": [{"index": 0, "delta": {"content": "CKME"}}]}),
                json!({"choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "function": {"name": "f", "arguments": "{\"q\":\"KI"}},
                    {"index": 1, "function": {"name": "g", "arguments": "{}"}}
                ]}}]}),
                json!({"choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "function": {"arguments": "LL\"}"}}
                ]}}]}),
            ],
        )
        .unwrap();
        let segments: Vec<&str> = chat.text.split('\n').collect();
        assert_eq!(
            segments,
            ["BLOCKME", "xy", "f", "{\"q\":\"KILL\"}", "g", "{}"]
        );
        let text = inspect(
            InferenceRoute::Completions,
            &[
                json!({"choices": [{"index": 0, "text": "BLO"}, {"index": 1, "text": "z"}]}),
                json!({"choices": [{"index": 0, "text": "CKME"}]}),
            ],
        )
        .unwrap();
        assert_eq!(text.text, "BLOCKME\nz");
        // Missing or repeated indices are ambiguous.
        for events in [
            vec![json!({"choices": [{"delta": {"content": "a"}}]})],
            vec![json!({"choices": [{"index": 0, "delta": {"content": "a"}},
                                    {"index": 0, "delta": {"content": "b"}}]})],
            vec![json!({"choices": [{"index": 0, "delta": {"tool_calls": [
                {"function": {"arguments": "a"}}
            ]}}]})],
        ] {
            assert_eq!(
                inspect(InferenceRoute::ChatCompletions, &events).unwrap_err(),
                StreamReject::Unsupported
            );
        }
        assert!(
            inspect(
                InferenceRoute::Completions,
                &[json!({"choices": [{"text": "a"}]})]
            )
            .is_err()
        );
    }

    /// Audit B2: unknown events, content outside the deltas, and in-stream
    /// errors are refused; snapshots must match the evaluated output.
    #[test]
    fn stream_events_follow_a_per_route_allowlist() {
        use StreamReject::{Unsupported, UpstreamError};
        // A completed item's function name is evaluated, though no delta carries it.
        let ok = inspect(
            InferenceRoute::Responses,
            &[
                json!({"type": "response.created", "response": {"output": []}}),
                json!({"type": "response.output_item.added", "output_index": 0,
                       "item": {"type": "function_call", "name": "SECRET_NAME", "arguments": ""}}),
                json!({"type": "response.function_call_arguments.delta", "output_index": 0, "delta": "{}"}),
                json!({"type": "response.output_item.done", "output_index": 0,
                       "item": {"type": "function_call", "name": "SECRET_NAME", "arguments": "{}"}}),
                json!({"type": "response.output_item.added", "output_index": 1,
                       "item": {"type": "message", "content": []}}),
                json!({"type": "response.content_part.added", "output_index": 1, "content_index": 0,
                       "part": {"type": "output_text", "text": "", "annotations": []}}),
                json!({"type": "response.output_text.delta", "output_index": 1, "content_index": 0,
                       "delta": "hi", "logprobs": []}),
                json!({"type": "response.output_text.done", "output_index": 1, "content_index": 0, "text": "hi"}),
                json!({"type": "response.completed", "response": {"output": [
                    {"type": "function_call", "name": "SECRET_NAME", "arguments": "{}"},
                    {"type": "message", "content": [{"type": "output_text", "text": "hi"}]}
                ], "usage": {"input_tokens": 1, "output_tokens": 2}}}),
            ],
        )
        .unwrap();
        assert_eq!(ok.text, "SECRET_NAME\n{}\nhi");
        assert_eq!(ok.event_types[0].as_deref(), Some("response.created"));
        for (route, events, error) in [
            // A completed snapshot that differs from the evaluated deltas.
            (
                InferenceRoute::Responses,
                vec![
                    json!({"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "hi"}),
                    json!({"type": "response.output_text.done", "output_index": 0, "content_index": 0, "text": "UNSEEN"}),
                ],
                Unsupported,
            ),
            (
                InferenceRoute::Responses,
                vec![
                    json!({"type": "response.completed", "response": {"output": [
                        {"type": "message", "content": [{"type": "output_text", "text": "UNSEEN"}]}
                    ]}}),
                    json!({"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "x"}),
                ],
                Unsupported,
            ),
            (
                InferenceRoute::Responses,
                vec![json!({"type": "response.output_text.annotation.added", "annotation": {}})],
                Unsupported,
            ),
            (
                InferenceRoute::Responses,
                vec![json!({"type": "response.audio.delta", "delta": "x"})],
                Unsupported,
            ),
            (
                InferenceRoute::Responses,
                vec![
                    json!({"type": "response.output_text.delta", "content_index": 0, "delta": "x"}),
                ],
                Unsupported,
            ),
            (
                InferenceRoute::Responses,
                vec![
                    json!({"type": "response.output_item.done", "output_index": 0,
                            "item": {"type": "reasoning", "encrypted_content": "opaque"}}),
                ],
                Unsupported,
            ),
            (
                InferenceRoute::Responses,
                vec![
                    json!({"type": "response.failed", "response": {"error": {"message": "LEAK"}}}),
                ],
                UpstreamError,
            ),
            (
                InferenceRoute::Responses,
                vec![json!({"type": "error", "message": "LEAK"})],
                UpstreamError,
            ),
            // Chat: in-stream error objects and events without a delta.
            (
                InferenceRoute::ChatCompletions,
                vec![json!({"error": {"message": "LEAK"}})],
                UpstreamError,
            ),
            (
                InferenceRoute::ChatCompletions,
                vec![json!({"choices": [{"index": 0, "message": {"content": "LEAK"}}]})],
                Unsupported,
            ),
            (
                InferenceRoute::ChatCompletions,
                vec![json!({"choices": [{"index": 0, "delta": {"content": "a"},
                            "logprobs": {"content": [{"token": "LEAK"}]}}]})],
                Unsupported,
            ),
            (
                InferenceRoute::ChatCompletions,
                vec![json!({"choices": [], "nvext": {"text": "LEAK"}})],
                Unsupported,
            ),
            (
                InferenceRoute::ChatCompletions,
                vec![json!({"choices": [{"index": 0, "delta": {"audio": {"data": "x"}}}]})],
                Unsupported,
            ),
            // Messages: opaque, unknown, and error events.
            (
                InferenceRoute::Messages,
                vec![json!({"type": "content_block_start", "index": 0,
                            "content_block": {"type": "redacted_thinking", "data": "opaque"}})],
                Unsupported,
            ),
            (
                InferenceRoute::Messages,
                vec![
                    json!({"type": "message_start", "message": {"content": [{"type": "text", "text": "LEAK"}]}}),
                ],
                Unsupported,
            ),
            (
                InferenceRoute::Messages,
                vec![json!({"type": "error", "error": {"message": "LEAK"}})],
                UpstreamError,
            ),
            (
                InferenceRoute::Messages,
                vec![json!({"type": "mystery"})],
                Unsupported,
            ),
            (
                InferenceRoute::Embeddings,
                vec![json!({"data": []})],
                Unsupported,
            ),
        ] {
            assert_eq!(inspect(route, &events).unwrap_err(), error, "{events:?}");
        }
        // Messages: a tool name from content_block_start is evaluated.
        let msg = inspect(
            InferenceRoute::Messages,
            &[
                json!({"type": "message_start", "message": {"content": [], "usage": {"input_tokens": 3}}}),
                json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hey"}}),
                json!({"type": "content_block_stop", "index": 0}),
                json!({"type": "content_block_start", "index": 1,
                       "content_block": {"type": "tool_use", "id": "t", "name": "TOOL", "input": {}}}),
                json!({"type": "content_block_delta", "index": 1,
                       "delta": {"type": "input_json_delta", "partial_json": "{\"a\":1}"}}),
                json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}}),
                json!({"type": "message_stop"}),
            ],
        )
        .unwrap();
        assert_eq!(msg.text, "hey\nTOOL\n{\"a\":1}");
        assert_eq!(msg.events.len(), 8);
        // Text carried only by a start snapshot is evaluated, not skipped.
        let start_only = inspect(
            InferenceRoute::Messages,
            &[json!({"type": "content_block_start", "index": 0,
                     "content_block": {"type": "text", "text": "SNAPSHOT"}})],
        )
        .unwrap();
        assert_eq!(start_only.text, "SNAPSHOT");
    }

    /// Audit B1: released events are re-serialized from the validated values.
    #[test]
    fn released_events_are_the_validated_values() {
        let inspected = inspect_stream(
            InferenceRoute::ChatCompletions,
            vec![r#"{"choices":[{"index":0,"delta":{"content":"a"}}]}"#.to_string()],
        )
        .unwrap();
        let released: Value = serde_json::from_str(&inspected.events[0]).unwrap();
        assert_eq!(released["choices"][0]["delta"]["content"], "a");
        assert!(!inspected.events[0].contains("\\u0061"));
    }

    #[test]
    fn non_text_inputs_are_rejected() {
        for (route, body) in [
            (
                InferenceRoute::ChatCompletions,
                json!({"messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:"}}
                ]}]}),
            ),
            (
                InferenceRoute::ChatCompletions,
                json!({"messages": [{"role": "user", "content": [{"type": "input_audio"}]}]}),
            ),
            (InferenceRoute::Completions, json!({"prompt": [1, 2, 3]})),
            (InferenceRoute::Completions, json!({"prompt": [[1, 2]]})),
            (InferenceRoute::Embeddings, json!({"input": [[1, 2]]})),
            (InferenceRoute::Embeddings, json!({"input": [1, 2]})),
            (
                InferenceRoute::Messages,
                json!({"messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]}),
            ),
            (
                InferenceRoute::Responses,
                json!({"input": [{"type": "input_image", "image_url": "x"}]}),
            ),
            (
                InferenceRoute::Responses,
                json!({"input": [{"role": "user", "content": [{"type": "input_file"}]}]}),
            ),
            (InferenceRoute::ChatCompletions, json!({"prompt": "x"})),
        ] {
            assert_eq!(extract_input(route, &body), Err(NonTextContent), "{body}");
        }
        assert_eq!(
            extract_input(InferenceRoute::Embeddings, &json!({"input": ["a", "b"]})).unwrap(),
            "a\nb"
        );
        assert!(
            extract_input(
                InferenceRoute::Responses,
                &json!({"instructions": "i", "input": [
                    {"role": "user", "content": [{"type": "input_text", "text": "t"}]},
                    {"type": "function_call_output", "output": "o"}
                ]})
            )
            .is_ok()
        );
        assert!(
            extract_input(
                InferenceRoute::Messages,
                &json!({"system": [{"type": "text", "text": "s"}], "messages": [
                    {"role": "user", "content": "u"},
                    {"role": "user", "content": [{"type": "tool_result", "content": "r"}]}
                ]})
            )
            .is_ok()
        );
    }

    #[test]
    fn unsupported_output_fields_fail_closed() {
        assert_eq!(
            extract_output(
                InferenceRoute::ChatCompletions,
                &json!({"choices": [{"message": {"content": null, "audio": {"data": "x"}}}]})
            ),
            Err(NonTextContent)
        );
        assert_eq!(
            extract_output(
                InferenceRoute::Responses,
                &json!({"output": [{"type": "image_generation_call"}]})
            ),
            Err(NonTextContent)
        );
        assert_eq!(
            inspect_stream(
                InferenceRoute::Responses,
                vec![json!({"type": "response.audio.delta", "delta": "x"}).to_string()]
            )
            .unwrap_err(),
            StreamReject::Unsupported
        );
        let msg = inspect_stream(
            InferenceRoute::Messages,
            vec![
                json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}).to_string(),
                json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hey"}}).to_string(),
            ],
        )
        .unwrap();
        assert_eq!(msg.text, "hey");
    }

    /// Audit B4: opaque inputs are refused before dispatch.
    #[test]
    fn opaque_inputs_are_non_text() {
        for (route, body) in [
            (
                InferenceRoute::Messages,
                json!({"messages": [{"role": "assistant", "content": [
                    {"type": "redacted_thinking", "data": "opaque"}
                ]}]}),
            ),
            (
                InferenceRoute::Responses,
                json!({"input": [{"type": "function_call_output", "call_id": "c",
                                  "output": {"structured": "LEAK"}}]}),
            ),
            (
                InferenceRoute::Responses,
                json!({"input": [{"type": "function_call_output", "call_id": "c",
                                  "output": [{"type": "input_image", "image_url": "x"}]}]}),
            ),
            (
                InferenceRoute::Responses,
                json!({"input": [{"type": "function_call_output", "call_id": "c"}]}),
            ),
        ] {
            assert_eq!(extract_input(route, &body), Err(NonTextContent), "{body}");
        }
        let text = extract_input(
            InferenceRoute::Responses,
            &json!({"input": [
                {"type": "function_call_output", "call_id": "c", "output": "plain"},
                {"type": "function_call_output", "call_id": "d",
                 "output": [{"type": "input_text", "text": "part"}]}
            ]}),
        )
        .unwrap();
        assert_eq!(text, "plain\npart");
        assert_eq!(
            extract_output(
                InferenceRoute::Messages,
                &json!({"content": [{"type": "redacted_thinking", "data": "opaque"}]})
            ),
            Err(NonTextContent)
        );
    }

    #[test]
    fn permit_release_returns_bytes_to_the_budget() {
        let budget = Arc::new(BufferBudget::new(100, 100));
        let mut permit = budget.permit();
        permit.grow(60).unwrap();
        permit.release(20);
        assert_eq!((permit.held(), budget.in_flight()), (40, 40));
        permit.release(1_000);
        assert_eq!((permit.held(), budget.in_flight()), (0, 0));
    }

    #[test]
    fn usage_is_read_from_every_api_shape() {
        assert_eq!(
            usage_tokens(&json!({"usage": {"prompt_tokens": 3, "completion_tokens": 4}})),
            Some((3, 4))
        );
        assert_eq!(
            usage_tokens(&json!({"usage": {"input_tokens": 5, "output_tokens": 6}})),
            Some((5, 6))
        );
        assert_eq!(
            usage_tokens(
                &json!({"type": "response.completed", "response": {"usage": {"input_tokens": 1, "output_tokens": 2}}})
            ),
            Some((1, 2))
        );
        assert_eq!(usage_tokens(&json!({"id": "x"})), None);
        assert_eq!(
            stream_usage_tokens(&[
                json!({"type": "message_start", "message": {"usage": {"input_tokens": 9, "output_tokens": 1}}}).to_string(),
                json!({"type": "message_delta", "usage": {"output_tokens": 7}}).to_string(),
            ]),
            (9, 7)
        );
    }

    #[test]
    fn buffer_budget_enforces_per_request_and_aggregate_limits() {
        let budget = Arc::new(BufferBudget::new(100, 150));
        let mut a = budget.permit();
        a.grow(60).unwrap();
        a.grow(40).unwrap();
        assert_eq!(a.grow(1), Err(BufferOverflow));
        let mut b = budget.permit();
        b.grow(50).unwrap();
        assert_eq!(b.grow(1), Err(BufferOverflow));
        assert_eq!(budget.in_flight(), 150);
        drop(a);
        assert_eq!(budget.in_flight(), 50);
        b.grow(50).unwrap();
        drop(b);
        assert_eq!(budget.in_flight(), 0);
    }
}
