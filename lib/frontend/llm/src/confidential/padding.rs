// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Spec 011 traffic-analysis padding and the insertion-order JSON wire codec.
//!
//! The HPKE relay protocol compares JSON byte-for-byte: a plaintext record is
//! valid only when it equals the compact, insertion-order serialization that
//! JavaScript `JSON.stringify` and Python `json.dumps(separators=(",", ":"),
//! ensure_ascii=False)` produce. This module carries its own order-preserving
//! parser and serializer so that the result never depends on whether a
//! workspace crate turns on `serde_json/preserve_order`.

use std::collections::HashSet;
use std::fmt::Write as _;

/// Smallest padding bucket.
pub const HPKE_MIN_BUCKET_BYTES: usize = 64;
/// Largest request and buffered-response padding bucket.
pub const HPKE_MAX_BUCKET_BYTES: usize = 65_536;
/// Largest streaming-response padding bucket.
pub const HPKE_MAX_STREAM_BUCKET_BYTES: usize = 1024;
/// Largest per-response jitter.
pub const HPKE_MAX_JITTER_MS: u64 = 250;
/// Largest total jitter over one stream.
pub const HPKE_MAX_CUMULATIVE_JITTER_MS: u64 = 30_000;
/// The padding policy header (carried inside the sealed request headers).
pub const HPKE_PADDING_HEADER: &str = "x-infrastacks-padding-policy";
/// JavaScript `Number.MAX_SAFE_INTEGER`.
pub const MAX_SAFE_INTEGER: i64 = (1 << 53) - 1;

const MAX_DEPTH: usize = 64;
/// Most values (scalars and containers) one protocol record may hold.
pub const MAX_JSON_NODES: usize = 4096;

/// A padding or wire-encoding defect. The message is fixed text with no payload content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireError(pub &'static str);

impl std::fmt::Display for WireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for WireError {}

/// A JSON value whose objects keep their keys in wire order.
///
/// Numbers are integers only: protocol records never carry floats.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// An object from `(key, value)` pairs in wire order.
    pub fn object<K: Into<String>>(fields: impl IntoIterator<Item = (K, JsonValue)>) -> Self {
        Self::Object(fields.into_iter().map(|(k, v)| (k.into(), v)).collect())
    }

    pub fn str(value: impl Into<String>) -> Self {
        Self::Str(value.into())
    }

    /// The value of `key` in an object.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(value) => Some(value),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            Self::Object(fields) => Some(fields),
            _ => None,
        }
    }

    /// Compact insertion-order serialization.
    pub fn to_compact(&self) -> String {
        let mut out = String::new();
        write_compact(self, &mut out);
        out
    }

    /// Convert to a `serde_json::Value`. Key order is not preserved.
    pub fn to_serde(&self) -> serde_json::Value {
        match self {
            Self::Null => serde_json::Value::Null,
            Self::Bool(b) => serde_json::Value::Bool(*b),
            Self::Int(i) => serde_json::Value::from(*i),
            Self::Str(s) => serde_json::Value::String(s.clone()),
            Self::Array(items) => {
                serde_json::Value::Array(items.iter().map(JsonValue::to_serde).collect())
            }
            Self::Object(fields) => serde_json::Value::Object(
                fields
                    .iter()
                    .map(|(k, v)| (k.clone(), v.to_serde()))
                    .collect(),
            ),
        }
    }
}

/// Escape `value` exactly like `JSON.stringify` and Python `json.dumps(ensure_ascii=False)`.
pub fn write_json_string(value: &str, out: &mut String) {
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_compact(value: &JsonValue, out: &mut String) {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Int(i) => {
            let _ = write!(out, "{i}");
        }
        JsonValue::Str(s) => write_json_string(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_compact(item, out);
            }
            out.push(']');
        }
        JsonValue::Object(fields) => {
            out.push('{');
            for (i, (key, item)) in fields.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json_string(key, out);
                out.push(':');
                write_compact(item, out);
            }
            out.push('}');
        }
    }
}

fn utf8_without_bom(raw: &[u8]) -> Result<&str, WireError> {
    let text = std::str::from_utf8(raw).map_err(|_| WireError("payload is not valid UTF-8"))?;
    if text.starts_with('\u{feff}') {
        return Err(WireError("payload must not contain a UTF-8 BOM"));
    }
    Ok(text)
}

/// Strictly parse UTF-8 JSON: no BOM, no duplicate object keys, no lone
/// surrogates, integers only (no fraction or exponent), nesting depth at most
/// 64, and at most [`MAX_JSON_NODES`] values.
pub fn parse_strict(raw: &[u8]) -> Result<JsonValue, WireError> {
    let mut parser = Parser::new(utf8_without_bom(raw)?.as_bytes());
    parser.skip_ws();
    let value = parser.value(0)?;
    parser.finish()?;
    Ok(value)
}

/// Parse a flat JSON object against its member schema as the tokens arrive.
///
/// Every member must be named in `allowed` and appear at most once, and every
/// value must be a scalar. An unknown or repeated member, or a nested object or
/// array, fails at the token where it appears, before the rest is read.
/// Members keep their wire order. Missing members are the caller's check.
pub fn parse_flat_object(raw: &[u8], allowed: &[&str]) -> Result<JsonValue, WireError> {
    assert!(
        allowed.len() <= 64,
        "flat object schemas hold at most 64 members"
    );
    let mut parser = Parser::new(utf8_without_bom(raw)?.as_bytes());
    parser.skip_ws();
    if !parser.eat(b"{") {
        return Err(WireError("payload must be a JSON object"));
    }
    let mut seen = 0u64;
    let mut fields = Vec::with_capacity(allowed.len());
    parser.skip_ws();
    if !parser.eat(b"}") {
        loop {
            parser.skip_ws();
            if parser.bytes.get(parser.pos) != Some(&b'"') {
                return Err(WireError("JSON object key must be a string"));
            }
            let key = parser.string()?;
            let slot = allowed
                .iter()
                .position(|name| *name == key)
                .ok_or(WireError("JSON object has an unexpected member"))?;
            if seen & (1 << slot) != 0 {
                return Err(WireError("JSON contains a duplicate object key"));
            }
            seen |= 1 << slot;
            parser.skip_ws();
            if !parser.eat(b":") {
                return Err(WireError("JSON object is missing ':'"));
            }
            parser.skip_ws();
            if let Some(b'{' | b'[') = parser.bytes.get(parser.pos) {
                return Err(WireError("JSON member must be a scalar"));
            }
            let value = parser.value(0)?;
            fields.push((key, value));
            parser.skip_ws();
            if parser.eat(b",") {
                continue;
            }
            if parser.eat(b"}") {
                break;
            }
            return Err(WireError("JSON object is not terminated"));
        }
    }
    parser.finish()?;
    Ok(JsonValue::Object(fields))
}

/// True when an object holds the same key twice. Programmatically built
/// [`JsonValue`] objects are not checked when they are made.
pub fn has_duplicate_keys(fields: &[(String, JsonValue)]) -> bool {
    let mut keys = HashSet::with_capacity(fields.len());
    fields.iter().any(|(key, _)| !keys.insert(key.as_str()))
}

/// [`parse_strict`] that requires an object.
pub fn parse_strict_object(raw: &[u8]) -> Result<JsonValue, WireError> {
    let value = parse_strict(raw)?;
    match value {
        JsonValue::Object(_) => Ok(value),
        _ => Err(WireError("payload must be a JSON object")),
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    /// Values this parse may still create.
    nodes_left: usize,
}

impl<'a> Parser<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            nodes_left: MAX_JSON_NODES,
        }
    }

    fn finish(&mut self) -> Result<(), WireError> {
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(WireError("trailing bytes after JSON value"));
        }
        Ok(())
    }

    fn skip_ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.bytes.get(self.pos) {
            self.pos += 1;
        }
    }

    fn eat(&mut self, literal: &[u8]) -> bool {
        if self.bytes[self.pos..].starts_with(literal) {
            self.pos += literal.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Result<JsonValue, WireError> {
        if depth > MAX_DEPTH {
            return Err(WireError("JSON nesting is too deep"));
        }
        self.nodes_left = self
            .nodes_left
            .checked_sub(1)
            .ok_or(WireError("JSON holds too many values"))?;
        match self.bytes.get(self.pos) {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => self.string().map(JsonValue::Str),
            Some(b't') if self.eat(b"true") => Ok(JsonValue::Bool(true)),
            Some(b'f') if self.eat(b"false") => Ok(JsonValue::Bool(false)),
            Some(b'n') if self.eat(b"null") => Ok(JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(WireError("invalid JSON value")),
        }
    }

    fn object(&mut self, depth: usize) -> Result<JsonValue, WireError> {
        self.pos += 1;
        let mut fields: Vec<(String, JsonValue)> = Vec::new();
        let mut keys: HashSet<String> = HashSet::new();
        self.skip_ws();
        if self.eat(b"}") {
            return Ok(JsonValue::Object(fields));
        }
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b'"') {
                return Err(WireError("JSON object key must be a string"));
            }
            let key = self.string()?;
            if !keys.insert(key.clone()) {
                return Err(WireError("JSON contains a duplicate object key"));
            }
            self.skip_ws();
            if !self.eat(b":") {
                return Err(WireError("JSON object is missing ':'"));
            }
            self.skip_ws();
            let value = self.value(depth + 1)?;
            fields.push((key, value));
            self.skip_ws();
            if self.eat(b",") {
                continue;
            }
            if self.eat(b"}") {
                return Ok(JsonValue::Object(fields));
            }
            return Err(WireError("JSON object is not terminated"));
        }
    }

    fn array(&mut self, depth: usize) -> Result<JsonValue, WireError> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.eat(b"]") {
            return Ok(JsonValue::Array(items));
        }
        loop {
            self.skip_ws();
            items.push(self.value(depth + 1)?);
            self.skip_ws();
            if self.eat(b",") {
                continue;
            }
            if self.eat(b"]") {
                return Ok(JsonValue::Array(items));
            }
            return Err(WireError("JSON array is not terminated"));
        }
    }

    fn number(&mut self) -> Result<JsonValue, WireError> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos) {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while let Some(b'0'..=b'9') = self.bytes.get(self.pos) {
                    self.pos += 1;
                }
            }
            _ => return Err(WireError("invalid JSON number")),
        }
        if let Some(b'.' | b'e' | b'E') = self.bytes.get(self.pos) {
            return Err(WireError("floats are forbidden in protocol records"));
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| WireError("invalid JSON number"))?;
        text.parse::<i64>()
            .map(JsonValue::Int)
            .map_err(|_| WireError("JSON integer is out of range"))
    }

    fn hex4(&mut self) -> Result<u32, WireError> {
        let digits = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or(WireError("truncated \\u escape"))?;
        let text = std::str::from_utf8(digits).map_err(|_| WireError("invalid \\u escape"))?;
        if !text.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(WireError("invalid \\u escape"));
        }
        self.pos += 4;
        u32::from_str_radix(text, 16).map_err(|_| WireError("invalid \\u escape"))
    }

    fn string(&mut self) -> Result<String, WireError> {
        self.pos += 1;
        let mut out = String::new();
        loop {
            let start = self.pos;
            while let Some(&b) = self.bytes.get(self.pos) {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.pos += 1;
            }
            // The input is valid UTF-8 and the scan stopped on an ASCII byte.
            out.push_str(
                std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| WireError("payload is not valid UTF-8"))?,
            );
            match self.bytes.get(self.pos) {
                Some(b'"') => {
                    self.pos += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.pos += 1;
                    let escape = *self
                        .bytes
                        .get(self.pos)
                        .ok_or(WireError("truncated escape"))?;
                    self.pos += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let unit = self.hex4()?;
                            let code = if (0xD800..0xDC00).contains(&unit) {
                                if !self.eat(b"\\u") {
                                    return Err(WireError("JSON contains a lone surrogate"));
                                }
                                let low = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&low) {
                                    return Err(WireError("JSON contains a lone surrogate"));
                                }
                                0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00)
                            } else if (0xDC00..0xE000).contains(&unit) {
                                return Err(WireError("JSON contains a lone surrogate"));
                            } else {
                                unit
                            };
                            out.push(char::from_u32(code).ok_or(WireError("invalid \\u escape"))?);
                        }
                        _ => return Err(WireError("invalid escape")),
                    }
                }
                _ => return Err(WireError("unterminated or unescaped JSON string")),
            }
        }
    }
}

/// True iff `value` is a power of two in `[min, max]`.
pub fn is_valid_bucket(value: usize, min: usize, max: usize) -> bool {
    #[cfg(feature = "silex-confidential")]
    {
        super::silex_ffi::is_valid_bucket(value, min, max)
    }
    #[cfg(not(feature = "silex-confidential"))]
    {
        (min..=max).contains(&value) && value.is_power_of_two()
    }
}

/// A parsed `x-infrastacks-padding-policy` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PaddingPolicy {
    pub req_bucket_bytes: usize,
    /// `0` means responses are not padded.
    pub res_bucket_bytes: usize,
    pub max_jitter_ms: u64,
}

#[cfg(not(feature = "silex-confidential"))]
fn canonical_decimal(raw: &str, allow_zero: bool) -> Option<u64> {
    let canonical = (raw == "0" && allow_zero)
        || (!raw.is_empty()
            && raw.as_bytes()[0] != b'0'
            && raw.bytes().all(|b| b.is_ascii_digit()));
    if !canonical || raw.len() > 15 {
        return None;
    }
    raw.parse().ok()
}

/// Parse `req=<n>;res=<n>;jitter=<n>` with the SDK's bucket and jitter rules.
pub fn parse_padding_header(raw: &str) -> Option<PaddingPolicy> {
    #[cfg(feature = "silex-confidential")]
    {
        let (req_bucket_bytes, res_bucket_bytes, max_jitter_ms) =
            super::silex_ffi::parse_padding_header(raw.as_bytes())?;
        Some(PaddingPolicy {
            req_bucket_bytes,
            res_bucket_bytes,
            max_jitter_ms,
        })
    }
    #[cfg(not(feature = "silex-confidential"))]
    {
        let mut parts = raw.split(';');
        let req = canonical_decimal(parts.next()?.strip_prefix("req=")?, false)?;
        let res = canonical_decimal(parts.next()?.strip_prefix("res=")?, true)?;
        let jitter = canonical_decimal(parts.next()?.strip_prefix("jitter=")?, true)?;
        if parts.next().is_some() {
            return None;
        }
        let req = usize::try_from(req).ok()?;
        let res = usize::try_from(res).ok()?;
        if !is_valid_bucket(req, HPKE_MIN_BUCKET_BYTES, HPKE_MAX_BUCKET_BYTES) {
            return None;
        }
        if res != 0 && !is_valid_bucket(res, HPKE_MIN_BUCKET_BYTES, HPKE_MAX_BUCKET_BYTES) {
            return None;
        }
        if jitter > HPKE_MAX_JITTER_MS || (res == 0 && jitter > 0) {
            return None;
        }
        Some(PaddingPolicy {
            req_bucket_bytes: req,
            res_bucket_bytes: res,
            max_jitter_ms: jitter,
        })
    }
}

/// Serialize `fields` and align the UTF-8 length to `bucket` with a `"pad"`
/// field of zeroes, exactly like `pad_json_object_to_bucket` in the SDKs.
pub fn pad_json_object_to_bucket(
    fields: Vec<(String, JsonValue)>,
    bucket: usize,
    max_plaintext_bytes: usize,
    force_pad_field: bool,
) -> Result<Vec<u8>, WireError> {
    if !is_valid_bucket(bucket, HPKE_MIN_BUCKET_BYTES, HPKE_MAX_BUCKET_BYTES) {
        return Err(WireError("bucket must be a power of two in [64, 65536]"));
    }
    if fields.iter().any(|(k, _)| k == "pad") {
        return Err(WireError("object already contains a pad field"));
    }
    let mut object = JsonValue::Object(fields);
    if !force_pad_field {
        let base = object.to_compact().into_bytes();
        if base.len().is_multiple_of(bucket) {
            if base.len() > max_plaintext_bytes {
                return Err(WireError("padded payload exceeds max size"));
            }
            return Ok(base);
        }
    }
    let JsonValue::Object(fields) = &mut object else {
        unreachable!("constructed as an object");
    };
    fields.push(("pad".to_string(), JsonValue::Str(String::new())));
    let empty_len = object.to_compact().len();
    let target = empty_len.div_ceil(bucket) * bucket;
    if target > max_plaintext_bytes {
        return Err(WireError("padded payload exceeds max size"));
    }
    let JsonValue::Object(fields) = &mut object else {
        unreachable!("constructed as an object");
    };
    if let Some((_, JsonValue::Str(pad))) = fields.last_mut() {
        *pad = "0".repeat(target - empty_len);
    }
    let padded = object.to_compact().into_bytes();
    if padded.len() != target {
        return Err(WireError("padded payload byte length mismatch"));
    }
    Ok(padded)
}

/// Serialize a record in fixed field order, padded when `bucket` is non-zero.
pub fn serialize_record(
    fields: Vec<(String, JsonValue)>,
    bucket: usize,
    max_plaintext_bytes: usize,
) -> Result<Vec<u8>, WireError> {
    if bucket == 0 {
        let bytes = JsonValue::Object(fields).to_compact().into_bytes();
        if bytes.len() > max_plaintext_bytes {
            return Err(WireError("payload exceeds max size"));
        }
        Ok(bytes)
    } else {
        pad_json_object_to_bucket(fields, bucket, max_plaintext_bytes, true)
    }
}

/// Verify `raw` is the compact insertion-order serialization of `parsed`,
/// `pad` (when present) is all zeroes, and the length aligns to `bucket`.
pub fn verify_canonical_padding(
    raw: &[u8],
    parsed: &JsonValue,
    expected_bucket: Option<usize>,
) -> Result<(), WireError> {
    let pad = match parsed.get("pad") {
        None => None,
        Some(JsonValue::Str(pad)) if pad.bytes().all(|b| b == b'0') => Some(pad.len()),
        Some(_) => return Err(WireError("pad must be a string of zeroes")),
    };
    if let Some(bucket) = expected_bucket {
        #[cfg(feature = "silex-confidential")]
        {
            match super::silex_ffi::verify_frame(raw, bucket, 0, 0) {
                0 => {
                    if pad.is_some_and(|len| len >= bucket) {
                        return Err(WireError("non-canonical padding length"));
                    }
                }
                1 => return Err(WireError("bucket must be a power of two in [64, 65536]")),
                2 => {
                    return Err(WireError(
                        "plaintext length is not aligned to padding bucket",
                    ));
                }
                3 => return Err(WireError("non-canonical padding length")),
                _ => return Err(WireError("pad must be a string of zeroes")),
            }
        }
        #[cfg(not(feature = "silex-confidential"))]
        {
            if !is_valid_bucket(bucket, HPKE_MIN_BUCKET_BYTES, HPKE_MAX_BUCKET_BYTES) {
                return Err(WireError("bucket must be a power of two in [64, 65536]"));
            }
            if !raw.len().is_multiple_of(bucket) {
                return Err(WireError(
                    "plaintext length is not aligned to padding bucket",
                ));
            }
            if pad.is_some_and(|len| len >= bucket) {
                return Err(WireError("non-canonical padding length"));
            }
        }
    }
    if parsed.to_compact().as_bytes() != raw {
        return Err(WireError("non-canonical JSON wire encoding"));
    }
    Ok(())
}

/// Spreads response jitter over a stream without exceeding the cumulative cap.
#[derive(Debug)]
pub struct JitterBudget {
    max_jitter_ms: u64,
    remaining_ms: u64,
}

impl JitterBudget {
    pub fn new(max_jitter_ms: u64) -> Self {
        Self {
            max_jitter_ms: max_jitter_ms.min(HPKE_MAX_JITTER_MS),
            remaining_ms: HPKE_MAX_CUMULATIVE_JITTER_MS,
        }
    }

    /// A uniformly random delay in `0..=max_jitter_ms`, capped by the remaining budget.
    pub fn next_delay(&mut self) -> std::time::Duration {
        if self.max_jitter_ms == 0 || self.remaining_ms == 0 {
            return std::time::Duration::ZERO;
        }
        let mut raw = [0u8; 8];
        if aws_lc_rs::rand::fill(&mut raw).is_err() {
            return std::time::Duration::ZERO;
        }
        #[cfg(feature = "silex-confidential")]
        {
            let mut state = super::silex_ffi::JitterState {
                max_jitter_ms: self.max_jitter_ms,
                remaining_ms: self.remaining_ms,
            };
            let delay = super::silex_ffi::jitter_next_delay(&mut state, u64::from_le_bytes(raw));
            self.remaining_ms = state.remaining_ms;
            std::time::Duration::from_millis(delay)
        }
        #[cfg(not(feature = "silex-confidential"))]
        {
            let delay = (u64::from_le_bytes(raw) % (self.max_jitter_ms + 1)).min(self.remaining_ms);
            self.remaining_ms -= delay;
            std::time::Duration::from_millis(delay)
        }
    }

    pub fn remaining_ms(&self) -> u64 {
        self.remaining_ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields(pairs: &[(&str, JsonValue)]) -> Vec<(String, JsonValue)> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    }

    #[test]
    fn escapes_match_json_stringify_and_python_json_dumps() {
        let value = JsonValue::str("q\"b\\s/\n\r\t\u{08}\u{0c}\u{01}\u{1f}\u{7f}é☃😀\u{2028}");
        assert_eq!(
            value.to_compact(),
            "\"q\\\"b\\\\s/\\n\\r\\t\\b\\f\\u0001\\u001f\u{7f}é☃😀\u{2028}\""
        );
    }

    #[test]
    fn parse_preserves_order_and_round_trips() {
        let raw = br#"{"z":1,"a":[true,false,null,-5,"x"],"m":{"b":"\u00e9\ud83d\ude00","a":0}}"#;
        let value = parse_strict(raw).unwrap();
        let keys: Vec<&str> = value
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, _)| k.as_str())
            .collect();
        assert_eq!(keys, ["z", "a", "m"]);
        assert_eq!(
            value.get("m").unwrap().get("b").unwrap().as_str(),
            Some("é😀")
        );
        // Escaped non-ASCII is valid JSON but not the canonical wire form.
        assert!(verify_canonical_padding(raw, &value, None).is_err());
        let canonical = value.to_compact();
        let reparsed = parse_strict(canonical.as_bytes()).unwrap();
        assert!(verify_canonical_padding(canonical.as_bytes(), &reparsed, None).is_ok());
    }

    #[test]
    fn parse_rejects_non_protocol_json() {
        for bad in [
            &br#"{"a":1,"a":2}"#[..],
            br#"{"a":1.5}"#,
            br#"{"a":1e3}"#,
            br#"{"a":"\ud800"}"#,
            br#"{"a":"\udc00x"}"#,
            br#"{"a":01}"#,
            b"{\"a\":\"\x01\"}",
            "\u{feff}{}".as_bytes(),
            br#"{"a":1}x"#,
            b"\xff",
            br#"{"a":99999999999999999999}"#,
            br#"{a:1}"#,
        ] {
            assert!(
                parse_strict(bad).is_err(),
                "{:?}",
                String::from_utf8_lossy(bad)
            );
        }
        let deep = format!("{}{}", "[".repeat(70), "]".repeat(70));
        assert!(parse_strict(deep.as_bytes()).is_err());
    }

    #[test]
    fn canonical_check_rejects_whitespace_and_reordering_tricks() {
        let raw = br#"{"a": 1}"#;
        let value = parse_strict(raw).unwrap();
        assert_eq!(
            verify_canonical_padding(raw, &value, None).unwrap_err().0,
            "non-canonical JSON wire encoding"
        );
        let raw = br#"{"a":"\/"}"#;
        let value = parse_strict(raw).unwrap();
        assert!(verify_canonical_padding(raw, &value, None).is_err());
    }

    #[test]
    fn padding_header_follows_sdk_rules() {
        assert_eq!(
            parse_padding_header("req=256;res=1024;jitter=250"),
            Some(PaddingPolicy {
                req_bucket_bytes: 256,
                res_bucket_bytes: 1024,
                max_jitter_ms: 250
            })
        );
        assert!(parse_padding_header("req=64;res=0;jitter=0").is_some());
        for bad in [
            "req=100;res=0;jitter=0",
            "req=32;res=0;jitter=0",
            "req=131072;res=0;jitter=0",
            "req=256;res=0;jitter=5",
            "req=256;res=256;jitter=251",
            "req=0256;res=256;jitter=0",
            "req=256;res=256;jitter=00",
            "req=256;res=256",
            "req=256;res=256;jitter=0;x=1",
            " req=256;res=256;jitter=0",
            "req=+256;res=256;jitter=0",
        ] {
            assert_eq!(parse_padding_header(bad), None, "{bad}");
        }
    }

    /// Byte parity with `pad_json_object_to_bucket` in the SDKs, non-ASCII included.
    #[test]
    fn padding_matches_sdk_golden_vector() {
        let padded = pad_json_object_to_bucket(
            fields(&[
                ("version", JsonValue::Int(1)),
                (
                    "requestId",
                    JsonValue::str("0123456789abcdef0123456789abcdef"),
                ),
                ("status", JsonValue::Int(200)),
                (
                    "headers",
                    JsonValue::object([("content-type", JsonValue::str("application/json"))]),
                ),
                (
                    "body",
                    JsonValue::str("{\"id\":\"cmpl_1\",\"text\":\"ü\\n\"}"),
                ),
            ]),
            256,
            8 * 1024 * 1024,
            true,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(padded.clone()).unwrap(),
            super::super::test_vectors::CLASSICAL_BUFFERED_PLAINTEXT
        );
        assert_eq!(padded.len(), 256);
        let parsed = parse_strict(&padded).unwrap();
        verify_canonical_padding(&padded, &parsed, Some(256)).unwrap();
    }

    #[test]
    fn padding_aligns_and_verifier_rejects_defects() {
        for force in [false, true] {
            for body_len in 0..200 {
                let body = "é".repeat(body_len);
                let out = pad_json_object_to_bucket(
                    fields(&[
                        ("type", JsonValue::str("data")),
                        ("data", JsonValue::str(body)),
                    ]),
                    64,
                    1 << 20,
                    force,
                )
                .unwrap();
                assert_eq!(out.len() % 64, 0);
                let parsed = parse_strict(&out).unwrap();
                verify_canonical_padding(&out, &parsed, Some(64)).unwrap();
            }
        }
        // Misaligned length.
        let raw = br#"{"type":"done"}"#;
        let parsed = parse_strict(raw).unwrap();
        assert!(verify_canonical_padding(raw, &parsed, Some(64)).is_err());
        // Non-zero pad.
        let raw = br#"{"type":"done","pad":"01"}"#;
        let parsed = parse_strict(raw).unwrap();
        assert!(verify_canonical_padding(raw, &parsed, None).is_err());
        // A pad of a full bucket or more is not minimal.
        let mut long = String::from(r#"{"type":"done","pad":""#);
        long.push_str(&"0".repeat(64 + 64 - long.len() - 2));
        long.push_str("\"}");
        assert_eq!(long.len(), 128);
        let parsed = parse_strict(long.as_bytes()).unwrap();
        assert_eq!(
            verify_canonical_padding(long.as_bytes(), &parsed, Some(64))
                .unwrap_err()
                .0,
            "non-canonical padding length"
        );
        assert!(
            pad_json_object_to_bucket(fields(&[("pad", JsonValue::str(""))]), 64, 1 << 20, true)
                .is_err()
        );
        assert!(
            pad_json_object_to_bucket(fields(&[("a", JsonValue::Int(1))]), 100, 1 << 20, true)
                .is_err()
        );
        assert!(
            pad_json_object_to_bucket(fields(&[("a", JsonValue::Int(1))]), 64, 32, true).is_err()
        );
    }

    /// Audit A1: the general parser has a total value budget and finds
    /// duplicates with a hash set, so neither cost grows with the wire limit.
    #[test]
    fn parser_enforces_a_total_value_budget() {
        let at_limit = format!("[{}]", vec!["0"; MAX_JSON_NODES - 1].join(","));
        assert!(parse_strict(at_limit.as_bytes()).is_ok());
        let over = format!("[{}]", vec!["0"; MAX_JSON_NODES].join(","));
        assert_eq!(
            parse_strict(over.as_bytes()).unwrap_err().0,
            "JSON holds too many values"
        );
        // Many distinct keys parse in wire order; a late duplicate is still found.
        let keys: Vec<String> = (0..MAX_JSON_NODES / 2)
            .map(|i| format!("\"k{i}\":0"))
            .collect();
        let object = format!("{{{}}}", keys.join(","));
        let parsed = parse_strict(object.as_bytes()).unwrap();
        assert_eq!(parsed.as_object().unwrap()[0].0, "k0");
        let duplicate = format!("{{{},\"k0\":1}}", keys.join(","));
        assert_eq!(
            parse_strict(duplicate.as_bytes()).unwrap_err().0,
            "JSON contains a duplicate object key"
        );
    }

    /// Audit A1: the outer envelope schema is checked as tokens arrive.
    #[test]
    fn flat_object_parser_checks_the_schema_per_token() {
        const ALLOWED: &[&str] = &["a", "b"];
        let parsed = parse_flat_object(br#" { "b" : "x" , "a" : 1 } "#, ALLOWED).unwrap();
        assert_eq!(
            parsed,
            JsonValue::object([("b", JsonValue::str("x")), ("a", JsonValue::Int(1))])
        );
        assert!(parse_flat_object(b"{}", ALLOWED).is_ok());
        // The unknown member fails before the (unterminated) rest is read.
        let mut flood = String::from(r#"{"a":1,"zz":0"#);
        for i in 0..50_000 {
            let _ = write!(flood, ",\"k{i}\":0");
        }
        assert_eq!(
            parse_flat_object(flood.as_bytes(), ALLOWED).unwrap_err().0,
            "JSON object has an unexpected member"
        );
        for (raw, error) in [
            (
                &br#"{"a":1,"a":2}"#[..],
                "JSON contains a duplicate object key",
            ),
            (br#"{"a":[0,0,0"#, "JSON member must be a scalar"),
            (br#"{"b":{"x":1}}"#, "JSON member must be a scalar"),
            (br#"[]"#, "payload must be a JSON object"),
            (br#"{"a":1}x"#, "trailing bytes after JSON value"),
            (br#"{"a":1.5}"#, "floats are forbidden in protocol records"),
        ] {
            assert_eq!(parse_flat_object(raw, ALLOWED).unwrap_err().0, error);
        }
    }

    #[test]
    fn duplicate_keys_are_found_in_built_objects() {
        let fields = vec![
            ("a".to_string(), JsonValue::Int(1)),
            ("b".to_string(), JsonValue::Int(2)),
        ];
        assert!(!has_duplicate_keys(&fields));
        let mut repeated = fields.clone();
        repeated.push(("a".to_string(), JsonValue::Int(3)));
        assert!(has_duplicate_keys(&repeated));
    }

    #[test]
    fn jitter_budget_is_bounded() {
        let mut none = JitterBudget::new(0);
        assert_eq!(none.next_delay(), std::time::Duration::ZERO);
        let mut budget = JitterBudget::new(10_000);
        let mut total = 0u128;
        for _ in 0..1000 {
            let delay = budget.next_delay();
            assert!(delay.as_millis() <= HPKE_MAX_JITTER_MS as u128);
            total += delay.as_millis();
        }
        assert!(total <= HPKE_MAX_CUMULATIVE_JITTER_MS as u128);
        assert_eq!(
            total + budget.remaining_ms() as u128,
            HPKE_MAX_CUMULATIVE_JITTER_MS as u128
        );
    }
}
