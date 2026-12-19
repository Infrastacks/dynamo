// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-request inference metering for InfraStacks billing.
//!
//! Three components:
//! - [`MeteringRecord`] — serializable payload sent to the control plane webhook.
//! - [`MeteringCollector`] — background batch sender (tokio task + mpsc channel).
//! - [`MeteringGuard`] — RAII per-request guard that assembles and submits a record on drop.

use crate::confidential::receipts::{ConfidentialMeteringProof, compute_request_id_hash};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

// ---------------------------------------------------------------------------
// MeteringRecord
// ---------------------------------------------------------------------------

/// A single metering event sent to the InfraStacks control plane.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MeteringRecord {
    pub request_id: String,
    pub model: String,
    pub org_id: Option<String>,
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub ttft_ms: Option<u64>,
    pub itl_ms: Option<u64>,
    pub duration_ms: u64,
    pub status: String,
    /// Unix epoch milliseconds.
    pub timestamp: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidential_proof: Option<ConfidentialMeteringProof>,
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct MeteringBatchRequest {
    environment_id: String,
    records: Vec<MeteringRecord>,
}

// ---------------------------------------------------------------------------
// MeteringCollector
// ---------------------------------------------------------------------------

/// Background batch sender that flushes metering records via HTTP POST.
pub struct MeteringCollector {
    tx: mpsc::Sender<MeteringRecord>,
    confidential_mode: bool,
}

impl MeteringCollector {
    #[cfg(test)]
    pub(crate) fn test_channel() -> (Arc<Self>, mpsc::Receiver<MeteringRecord>) {
        let (tx, rx) = mpsc::channel(1);
        (
            Arc::new(Self {
                tx,
                confidential_mode: true,
            }),
            rx,
        )
    }

    /// Create a new collector.
    ///
    /// Spawns a tokio task that batches records and POSTs them as JSON to
    /// `webhook_url` when `batch_size` is reached **or** `flush_interval`
    /// elapses — whichever comes first.
    ///
    /// On HTTP failure the batch is logged and dropped (no retry) to avoid
    /// back-pressure on the inference hot path.
    pub fn new(
        webhook_url: String,
        environment_id: String,
        auth_token: String,
        batch_size: usize,
        flush_interval: Duration,
        cancel: CancellationToken,
    ) -> Arc<Self> {
        let (tx, rx) = mpsc::channel::<MeteringRecord>(4096);

        tokio::spawn(Self::run_loop(
            rx,
            webhook_url,
            environment_id,
            auth_token,
            batch_size,
            flush_interval,
            cancel,
        ));

        Arc::new(Self {
            tx,
            confidential_mode: dynamo_runtime::config::env_is_truthy(
                dynamo_runtime::config::environment_names::confidential::DYN_CONFIDENTIAL_MODE,
            ),
        })
    }

    /// Non-blocking send — drops the record if the channel is full.
    pub fn record(&self, record: MeteringRecord) {
        if let Err(e) = self.tx.try_send(record) {
            tracing::warn!("metering channel full, dropping record: {}", e);
        }
    }

    // -- background task ----------------------------------------------------

    async fn run_loop(
        mut rx: mpsc::Receiver<MeteringRecord>,
        webhook_url: String,
        environment_id: String,
        auth_token: String,
        batch_size: usize,
        flush_interval: Duration,
        cancel: CancellationToken,
    ) {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(10))
            .build()
            .expect("failed to build reqwest client for metering");

        let mut batch: Vec<MeteringRecord> = Vec::with_capacity(batch_size);
        let mut interval = tokio::time::interval(flush_interval);
        // The first tick completes immediately — consume it so we don't
        // flush an empty batch right away.
        interval.tick().await;

        loop {
            tokio::select! {
                biased;

                _ = cancel.cancelled() => {
                    // Drain remaining records before exiting.
                    rx.close();
                    while let Some(rec) = rx.recv().await {
                        batch.push(rec);
                    }
                    if !batch.is_empty() {
                        Self::flush(
                            &client,
                            &webhook_url,
                            &environment_id,
                            &auth_token,
                            &mut batch,
                        ).await;
                    }
                    tracing::info!("metering collector shut down");
                    return;
                }

                maybe = rx.recv() => {
                    match maybe {
                        Some(rec) => {
                            batch.push(rec);
                            if batch.len() >= batch_size {
                                Self::flush(
                            &client,
                            &webhook_url,
                            &environment_id,
                            &auth_token,
                            &mut batch,
                        ).await;
                            }
                        }
                        None => {
                            // Channel closed — flush remainder and exit.
                            if !batch.is_empty() {
                                Self::flush(
                            &client,
                            &webhook_url,
                            &environment_id,
                            &auth_token,
                            &mut batch,
                        ).await;
                            }
                            return;
                        }
                    }
                }

                _ = interval.tick() => {
                    if !batch.is_empty() {
                        Self::flush(
                            &client,
                            &webhook_url,
                            &environment_id,
                            &auth_token,
                            &mut batch,
                        ).await;
                    }
                }
            }
        }
    }

    async fn flush(
        client: &reqwest::Client,
        url: &str,
        environment_id: &str,
        auth_token: &str,
        batch: &mut Vec<MeteringRecord>,
    ) {
        let count = batch.len();
        let payload = MeteringBatchRequest {
            environment_id: environment_id.to_string(),
            records: batch.clone(),
        };

        match client
            .post(url)
            .bearer_auth(auth_token)
            .json(&payload)
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                tracing::debug!("metering: flushed {} records", count);
            }
            Ok(resp) => {
                tracing::warn!(
                    "metering: webhook returned {} — dropping {} records",
                    resp.status(),
                    count
                );
            }
            Err(e) => {
                tracing::warn!("metering: POST failed ({}) — dropping {} records", e, count);
            }
        }
        batch.clear();
    }
}

// ---------------------------------------------------------------------------
// MeteringGuard
// ---------------------------------------------------------------------------

// The response observer can drop before the middleware signs a buffered
// receipt, or after it signs a streaming receipt. Join both at last release.
#[derive(Default)]
pub(crate) struct ConfidentialMetering {
    proof: OnceLock<ConfidentialMeteringProof>,
    observed: OnceLock<Arc<TokenCounts>>,
    pending: OnceLock<(Arc<MeteringCollector>, MeteringRecord)>,
}

tokio::task_local! {
    pub(crate) static CONFIDENTIAL_METERING: Arc<ConfidentialMetering>;
}

#[derive(Default)]
struct TokenCounts {
    input: AtomicUsize,
    output: AtomicUsize,
}

// The chat handler spawns a detached task. Bridge only the server-minted
// inference span ID, never a correlation header or a client request ID.
static IN_FLIGHT: LazyLock<Mutex<HashMap<String, Arc<ConfidentialMetering>>>> =
    LazyLock::new(Default::default);

pub(crate) struct Registration(String);

impl Drop for Registration {
    fn drop(&mut self) {
        let context = IN_FLIGHT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.0);
        drop(context);
    }
}

impl ConfidentialMetering {
    pub(crate) fn register(self: &Arc<Self>, id: String) -> Option<Registration> {
        let mut active = IN_FLIGHT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if active.contains_key(&id) {
            return None;
        }
        active.insert(id.clone(), self.clone());
        Some(Registration(id))
    }

    pub(crate) fn counts(&self) -> Option<(u64, u64)> {
        self.observed.get().map(|c| {
            (
                c.input.load(Ordering::Relaxed) as u64,
                c.output.load(Ordering::Relaxed) as u64,
            )
        })
    }

    pub(crate) fn attach(&self, proof: ConfidentialMeteringProof) -> anyhow::Result<()> {
        self.proof
            .set(proof)
            .map_err(|_| anyhow::anyhow!("duplicate metering proof"))
    }
}

impl Drop for ConfidentialMetering {
    fn drop(&mut self) {
        let Some((collector, mut record)) = self.pending.take() else {
            return;
        };
        match self.proof.take() {
            Some(proof)
                if proof.input_tokens == record.input_tokens as u64
                    && proof.output_tokens == record.output_tokens as u64 =>
            {
                record.request_id = proof.request_id_hash.clone();
                record.confidential_proof = Some(proof);
            }
            Some(_) => tracing::warn!("Recording unverified usage because receipt counts differ"),
            None => tracing::warn!("Recording unverified usage without a metering proof"),
        }
        collector.record(record);
    }
}

/// RAII guard that assembles a [`MeteringRecord`] on drop and forwards it to
/// the [`MeteringCollector`].
pub struct MeteringGuard {
    collector: Arc<MeteringCollector>,
    request_id: String,
    model: String,
    org_id: Option<String>,
    start_time: Instant,
    counts: Arc<TokenCounts>,
    ttft_ms: Mutex<Option<f64>>,
    status: Mutex<String>,
    confidential: OnceLock<Arc<ConfidentialMetering>>,
}

impl MeteringGuard {
    pub fn new(
        collector: Arc<MeteringCollector>,
        request_id: String,
        model: String,
        org_id: Option<String>,
    ) -> Self {
        let confidential = OnceLock::new();
        let counts = Arc::new(TokenCounts::default());
        let context = CONFIDENTIAL_METERING.try_with(Arc::clone).ok().or_else(|| {
            IN_FLIGHT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&request_id)
                .cloned()
        });
        // A detached handler can start after cancellation removed its registration.
        let context = context.or_else(|| collector.confidential_mode.then(Default::default));
        let request_id = if let Some(context) = context {
            let _ = context.observed.set(counts.clone());
            let _ = confidential.set(context);
            compute_request_id_hash(&request_id)
        } else {
            request_id
        };
        Self {
            confidential,
            collector,
            request_id,
            model,
            org_id,
            start_time: Instant::now(),
            counts,
            ttft_ms: Mutex::new(None),
            status: Mutex::new("error".to_string()),
        }
    }

    pub fn set_confidential_proof(&self, proof: ConfidentialMeteringProof) {
        let context = self.confidential.get_or_init(Default::default);
        let _ = context.attach(proof);
    }

    /// Accumulate token counts (called per chunk).
    pub fn record_tokens(&self, input: usize, output: usize) {
        self.counts.input.fetch_add(input, Ordering::Relaxed);
        self.counts.output.fetch_add(output, Ordering::Relaxed);
    }

    /// Record time-to-first-token (milliseconds).
    pub fn record_ttft(&self, ms: f64) {
        if let Ok(mut guard) = self.ttft_ms.lock() {
            *guard = Some(ms);
        }
    }

    /// Mark the request as successful.
    pub fn mark_ok(&self) {
        if let Ok(mut guard) = self.status.lock() {
            *guard = "ok".to_string();
        }
    }

    /// Mark the request as failed with a custom status string.
    pub fn mark_error(&self, status: &str) {
        if let Ok(mut guard) = self.status.lock() {
            *guard = status.to_string();
        }
    }
}

impl dynamo_metrics::request::ResponseObserver for MeteringGuard {
    fn record_tokens(&self, input: usize, output: usize) {
        MeteringGuard::record_tokens(self, input, output);
    }

    fn record_ttft(&self, ttft_ms: f64) {
        MeteringGuard::record_ttft(self, ttft_ms);
    }

    fn mark_ok(&self) {
        MeteringGuard::mark_ok(self);
    }
}

fn round_ms(ms: f64) -> u64 {
    if !ms.is_finite() || ms <= 0.0 {
        0
    } else {
        ms.round().min(i32::MAX as f64) as u64
    }
}

impl Drop for MeteringGuard {
    fn drop(&mut self) {
        let duration_ms = self
            .start_time
            .elapsed()
            .as_millis()
            .min(i32::MAX as u128) as u64;
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        let ttft_ms = self.ttft_ms.lock().ok().and_then(|g| *g).map(round_ms);
        let status = self
            .status
            .lock()
            .ok()
            .map(|g| g.clone())
            .unwrap_or_else(|| "unknown".to_string());

        let record = MeteringRecord {
            request_id: self.request_id.clone(),
            model: self.model.clone(),
            org_id: self.org_id.clone(),
            input_tokens: self.counts.input.load(Ordering::Relaxed),
            output_tokens: self.counts.output.load(Ordering::Relaxed),
            ttft_ms,
            itl_ms: None, // populated by metrics integration if available
            duration_ms,
            status,
            timestamp,
            confidential_proof: None,
        };

        if let Some(context) = self.confidential.get() {
            if let Err((collector, record)) = context.pending.set((self.collector.clone(), record))
            {
                tracing::warn!("Recording additional usage without a metering proof");
                collector.record(record);
            }
        } else {
            self.collector.record(record);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn proof_and_record_join_in_either_order() {
        for proof_first in [true, false] {
            let (collector, mut rx) = MeteringCollector::test_channel();
            let proof = ConfidentialMeteringProof {
                receipt_hash: "ab".repeat(32),
                request_id_hash: "cd".repeat(32),
                enclave_binding: "ef".repeat(32),
                key_epoch: 1,
                input_tokens: 3,
                output_tokens: 4,
                timestamp_ms: 123,
                algorithm: "ES256".into(),
                signature_base64: "test".into(),
            };
            CONFIDENTIAL_METERING
                .scope(Default::default(), async {
                    let _registration =
                        CONFIDENTIAL_METERING.with(|c| c.register("private-id".into()).unwrap());
                    let guard = tokio::spawn(async move {
                        MeteringGuard::new(collector, "private-id".into(), "model".into(), None)
                    })
                    .await
                    .unwrap();
                    guard.record_tokens(3, 4);
                    if proof_first {
                        guard.set_confidential_proof(proof);
                    } else {
                        drop(guard);
                        CONFIDENTIAL_METERING
                            .with(|context| context.attach(proof))
                            .unwrap();
                    }
                })
                .await;
            let value = serde_json::to_value(rx.try_recv().unwrap()).unwrap();
            assert_eq!(value["confidentialProof"]["inputTokens"], 3);
            assert_eq!(value["requestId"], "cd".repeat(32));
            assert!(!value.to_string().contains("private-id"));
        }
    }

    #[tokio::test]
    async fn cancelled_request_emits_hashed_unverified_usage() {
        let (collector, mut rx) = MeteringCollector::test_channel();
        let (started, ready) = tokio::sync::oneshot::channel();
        let request = tokio::spawn(async move {
            let context = Arc::new(ConfidentialMetering::default());
            let _registration = context.register("cancelled-id".into()).unwrap();
            started.send(()).unwrap();
            std::future::pending::<()>().await;
        });
        ready.await.unwrap();
        request.abort();
        assert!(request.await.unwrap_err().is_cancelled());
        tokio::spawn(async move {
            let guard = MeteringGuard::new(collector, "cancelled-id".into(), "model".into(), None);
            guard.record_tokens(5, 3);
        })
        .await
        .unwrap();
        let record = rx.try_recv().unwrap();
        assert_eq!(record.request_id, compute_request_id_hash("cancelled-id"));
        assert_eq!((record.input_tokens, record.output_tokens), (5, 3));
        assert!(record.confidential_proof.is_none());
        assert!(matches!(
            rx.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        ));
    }

    #[tokio::test]
    async fn missing_or_inconsistent_proof_emits_unverified_usage() {
        for attach in [true, false] {
            let (collector, mut rx) = MeteringCollector::test_channel();
            CONFIDENTIAL_METERING
                .scope(Arc::new(ConfidentialMetering::default()), async {
                    let guard =
                        MeteringGuard::new(collector, "private".into(), "model".into(), None);
                    guard.record_tokens(7, 8);
                    if attach {
                        guard.set_confidential_proof(ConfidentialMeteringProof {
                            receipt_hash: "ab".repeat(32),
                            request_id_hash: "cd".repeat(32),
                            enclave_binding: "ef".repeat(32),
                            key_epoch: 1,
                            input_tokens: 7,
                            output_tokens: 9,
                            timestamp_ms: 123,
                            algorithm: "ES256".into(),
                            signature_base64: "test".into(),
                        });
                    }
                })
                .await;
            let record = rx.try_recv().unwrap();
            assert_eq!(record.request_id, compute_request_id_hash("private"));
            assert_eq!((record.input_tokens, record.output_tokens), (7, 8));
            assert!(record.confidential_proof.is_none());
            assert!(matches!(
                rx.try_recv(),
                Err(mpsc::error::TryRecvError::Disconnected)
            ));
        }
    }

    #[test]
    fn serializes_metering_batch_in_control_plane_shape() {
        let payload = MeteringBatchRequest {
            environment_id: "env_test".to_string(),
            records: vec![MeteringRecord {
                request_id: "req_123".to_string(),
                model: "meta-llama/Llama-3.1-8B-Instruct".to_string(),
                org_id: Some("org_123".to_string()),
                input_tokens: 128,
                output_tokens: 64,
                ttft_ms: Some(42),
                itl_ms: Some(8),
                duration_ms: 512,
                status: "ok".to_string(),
                confidential_proof: None,
                timestamp: 1_750_000_000_000,
            }],
        };

        let value = serde_json::to_value(payload).expect("payload should serialize");

        assert!(value["records"][0].get("confidentialProof").is_none());
        assert_eq!(value["environmentId"], "env_test");
        assert_eq!(value["records"][0]["requestId"], "req_123");
        assert_eq!(
            value["records"][0]["orgId"],
            serde_json::Value::String("org_123".to_string())
        );
        assert_eq!(value["records"][0]["inputTokens"], 128);
        assert_eq!(value["records"][0]["outputTokens"], 64);
        assert_eq!(value["records"][0]["ttftMs"], 42);
        assert_eq!(value["records"][0]["itlMs"], 8);
        assert_eq!(value["records"][0]["durationMs"], 512);
        assert_eq!(value["records"][0]["status"], "ok");
    }

    #[test]
    fn round_ms_produces_control_plane_safe_integers() {
        assert_eq!(round_ms(42.7), 43);
        assert_eq!(round_ms(0.4), 0);
        assert_eq!(round_ms(-5.0), 0);
        assert_eq!(round_ms(f64::NAN), 0);
        assert_eq!(round_ms(f64::INFINITY), 0);
        assert_eq!(round_ms((i32::MAX as f64) * 2.0), i32::MAX as u64);
    }
}
