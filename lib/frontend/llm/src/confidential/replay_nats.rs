// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared replay reservations for replicas that use the same bucket and scope.
//!
//! NATS runs outside the TEE. Cross-replica replay protection assumes JetStream
//! KV integrity. Even after a bucket purge, the in-enclave ReplayGuard still
//! rejects replays on the same replica.

use std::{sync::Arc, time::Duration};

use async_nats::jetstream::{self, kv};
use async_trait::async_trait;

use super::hpke::{AsyncReplayStore, REQUEST_MAX_AGE_MS, REQUEST_MAX_FUTURE_SKEW_MS, ReplayError};
use super::{hex_lower, identity::sha256};

// 300 s request lifetime + 60 s future skew + 60 s for cross-replica clock drift.
const REPLAY_BUCKET_MAX_AGE: Duration = Duration::from_secs(420);

fn validate_bucket(bucket: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        super::guardrails::is_authoritative_id(bucket),
        "invalid DYN_CONFIDENTIAL_REPLAY_NATS_BUCKET: expected 1-64 ASCII letters, digits, underscores or hyphens"
    );
    Ok(())
}

pub(super) async fn connect(bucket: &str) -> anyhow::Result<NatsKvReplayStore> {
    use anyhow::Context;
    use dynamo_runtime::config::environment_names::{confidential as env, nats};
    use dynamo_runtime::transports::nats::ClientOptions;
    use tokio::time::timeout;
    const LIMIT: Duration = Duration::from_secs(5);

    validate_bucket(bucket)?;
    let url = match super::optional_env(env::DYN_CONFIDENTIAL_REPLAY_NATS_URL)? {
        Some(url) => url,
        None => super::optional_env(nats::NATS_SERVER)?
            .context("NATS replay requires a tls:// server")?,
    };
    anyhow::ensure!(
        url.starts_with("tls://"),
        "NATS replay requires a tls:// URL"
    );
    let ca = super::optional_env(nats::tls::NATS_TLS_CA_CERT_PATH)?
        .filter(|path| !path.trim().is_empty())
        .context("NATS replay requires NATS_TLS_CA_CERT_PATH")?;
    let options = ClientOptions::builder()
        .server(url)
        .tls_ca_cert_path(Some(ca.into()))
        .tls_insecure(false)
        .startup_connect_timeout(LIMIT)
        .build()
        .map_err(|_| anyhow::anyhow!("invalid NATS replay client options"))?;
    let client = timeout(LIMIT, options.connect())
        .await
        .context("NATS replay connection timed out")?
        .map_err(redacted_connect_error)?;
    let store = timeout(LIMIT, ensure_replay_bucket(client.jetstream(), bucket))
        .await
        .context("NATS replay bucket setup timed out")?
        .map_err(|err| anyhow::anyhow!("NATS replay bucket setup failed: {:?}", err.kind()))?;
    Ok(NatsKvReplayStore::new(store))
}

// Never forward the source chain, which can include server userinfo or credentials.
fn redacted_connect_error(error: anyhow::Error) -> anyhow::Error {
    if let Some(err) = error.downcast_ref::<async_nats::ConnectError>() {
        anyhow::anyhow!("NATS replay connection failed: {:?}", err.kind())
    } else if let Some(err) = error.downcast_ref::<std::io::Error>() {
        anyhow::anyhow!("NATS replay connection failed: {:?}", err.kind())
    } else {
        anyhow::anyhow!("NATS replay connection failed: client configuration")
    }
}

/// Create the bucket or open it with matching settings. JetStream KV uses
/// DiscardNew, so a full bucket rejects writes instead of evicting live IDs.
pub async fn ensure_replay_bucket(
    jetstream: &jetstream::Context,
    bucket: &str,
) -> Result<kv::Store, jetstream::context::CreateKeyValueError> {
    jetstream
        .create_key_value(kv::Config {
            bucket: bucket.to_owned(),
            max_age: REPLAY_BUCKET_MAX_AGE,
            max_bytes: 64 * 1024 * 1024,
            ..Default::default()
        })
        .await
}

fn replay_key(scope: &[u8; 32], request_id: &str) -> String {
    let input = [
        b"infrastacks-replay-key-v1\n".as_slice(),
        scope,
        b"\n",
        request_id.as_bytes(),
    ]
    .concat();
    hex_lower(&sha256(&input))
}

#[async_trait]
trait KvCreateBackend: Send + Sync {
    async fn create(&self, key: &str) -> Result<(), kv::CreateErrorKind>;
}

#[async_trait]
impl KvCreateBackend for kv::Store {
    async fn create(&self, key: &str) -> Result<(), kv::CreateErrorKind> {
        kv::Store::create(self, key, bytes::Bytes::from_static(b"1"))
            .await
            .map(|_| ())
            .map_err(|error| error.kind())
    }
}

/// A reservation succeeds only after JetStream confirms the atomic create.
pub struct NatsKvReplayStore {
    backend: Arc<dyn KvCreateBackend>,
}

impl NatsKvReplayStore {
    /// Use a dedicated bucket provisioned by [`ensure_replay_bucket`].
    pub fn new(store: kv::Store) -> Self {
        Self {
            backend: Arc::new(store),
        }
    }
}

#[async_trait]
impl AsyncReplayStore for NatsKvReplayStore {
    async fn reserve_scoped(
        &self,
        scope: &[u8; 32],
        request_id: &str,
        now_ms: i64,
    ) -> Result<(), ReplayError> {
        self.reserve_scoped_at(scope, request_id, now_ms, now_ms)
            .await
    }

    async fn reserve_scoped_at(
        &self,
        scope: &[u8; 32],
        request_id: &str,
        issued_at_ms: i64,
        now_ms: i64,
    ) -> Result<(), ReplayError> {
        // HTTP callers already reject malformed IDs. Reject invalid store
        // inputs as bad requests before allocating a key or contacting NATS.
        if !(1..=256).contains(&request_id.len())
            || issued_at_ms < now_ms.saturating_sub(REQUEST_MAX_AGE_MS)
            || issued_at_ms > now_ms.saturating_add(REQUEST_MAX_FUTURE_SKEW_MS)
        {
            return Err(ReplayError::Stale);
        }
        let key = replay_key(scope, request_id);
        match tokio::time::timeout(Duration::from_secs(2), self.backend.create(&key)).await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(kv::CreateErrorKind::AlreadyExists)) => Err(ReplayError::Duplicate),
            Ok(Err(_)) | Err(_) => Err(ReplayError::Unavailable),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::HashSet, sync::Mutex};

    #[test]
    fn connection_errors_keep_only_the_kind() {
        let error = async_nats::ConnectError::with_source(
            async_nats::ConnectErrorKind::Authentication,
            "tls://user:secret@localhost",
        );
        let redacted = redacted_connect_error(anyhow::Error::new(error).context("secret"));
        assert_eq!(
            format!("{redacted:#}"),
            "NATS replay connection failed: Authentication"
        );
    }

    #[test]
    fn replay_bucket_names_are_bounded_ascii_ids() {
        for name in [
            "",
            "..",
            "*",
            ">",
            "a b",
            "a.b",
            "a/b",
            "a\n",
            "é",
            &"x".repeat(65),
        ] {
            assert!(validate_bucket(name).is_err());
        }
        for name in ["dynamo_replay_v1", "confidential-replay", &"x".repeat(64)] {
            validate_bucket(name).unwrap();
        }
    }

    #[derive(Default)]
    struct FakeKv(Mutex<HashSet<String>>);

    #[async_trait]
    impl KvCreateBackend for FakeKv {
        async fn create(&self, key: &str) -> Result<(), kv::CreateErrorKind> {
            if self.0.lock().unwrap().insert(key.to_owned()) {
                Ok(())
            } else {
                Err(kv::CreateErrorKind::AlreadyExists)
            }
        }
    }

    #[tokio::test]
    async fn local_guard_survives_shared_bucket_purge() {
        let backend = Arc::new(FakeKv::default());
        let state = Arc::try_unwrap(crate::confidential::test_support::mock_state())
            .unwrap()
            .with_replay_store(Arc::new(NatsKvReplayStore {
                backend: backend.clone(),
            }));
        let store = state.replay_store();
        store
            .reserve_scoped_at(&[1; 32], "id", 500_000, 500_000)
            .await
            .unwrap();
        assert_eq!(backend.0.lock().unwrap().len(), 1);
        backend.0.lock().unwrap().clear();
        assert_eq!(
            store
                .reserve_scoped_at(&[1; 32], "id", 500_000, 500_001)
                .await,
            Err(ReplayError::Duplicate)
        );
        assert_eq!(
            store.reserve_scoped_at(&[1; 32], "old", 1, 1).await,
            Err(ReplayError::Stale)
        );
        assert!(backend.0.lock().unwrap().is_empty());

        store
            .reserve_scoped(&[0; 32], "direct", 500_002)
            .await
            .unwrap();
        assert_eq!(backend.0.lock().unwrap().len(), 1);
        backend.0.lock().unwrap().clear();
        assert_eq!(
            store.reserve_scoped(&[0; 32], "direct", 500_003).await,
            Err(ReplayError::Duplicate)
        );
        assert!(backend.0.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn replicas_share_reservations_only_within_scope() {
        let backend = Arc::new(FakeKv::default());
        let first = NatsKvReplayStore {
            backend: backend.clone(),
        };
        let second = NatsKvReplayStore { backend };
        first.reserve_scoped(&[1; 32], "id", 10).await.unwrap();
        assert_eq!(
            second.reserve_scoped(&[1; 32], "id", 11).await,
            Err(ReplayError::Duplicate)
        );
        second.reserve_scoped(&[2; 32], "id", 11).await.unwrap();
    }

    #[tokio::test]
    async fn validation_precedes_create_and_accepts_inclusive_limits() {
        let backend = Arc::new(FakeKv::default());
        let store = NatsKvReplayStore {
            backend: backend.clone(),
        };
        let oldest = -REQUEST_MAX_AGE_MS;
        let newest = REQUEST_MAX_FUTURE_SKEW_MS;
        for (id, issued) in [
            ("old", oldest - 1),
            ("future", newest + 1),
            ("", 0),
            (&"é".repeat(129), 0),
        ] {
            assert_eq!(
                store.reserve_scoped_at(&[0; 32], id, issued, 0).await,
                Err(ReplayError::Stale)
            );
        }
        assert!(backend.0.lock().unwrap().is_empty());
        store
            .reserve_scoped_at(&[0; 32], &"é".repeat(128), oldest, 0)
            .await
            .unwrap();
        store
            .reserve_scoped_at(&[0; 32], "future", newest, 0)
            .await
            .unwrap();
    }

    #[test]
    fn key_is_domain_separated_lower_hex() {
        assert_eq!(
            replay_key(&[0; 32], "a.b *>"),
            "f11e0f6b0d618ce54f283d1f5603bc5d293193aba7891916f76a2786fc20f63a"
        );
    }

    impl NatsKvReplayStore {
        pub(in crate::confidential) fn offline_for_test() -> Self {
            Self {
                backend: Arc::new(Failure(Some(kv::CreateErrorKind::Publish))),
            }
        }
    }

    struct Failure(Option<kv::CreateErrorKind>);

    #[async_trait]
    impl KvCreateBackend for Failure {
        async fn create(&self, _: &str) -> Result<(), kv::CreateErrorKind> {
            match self.0 {
                Some(kind) => Err(kind),
                None => std::future::pending().await,
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn errors_and_timeout_fail_closed() {
        use kv::CreateErrorKind::*;
        for failure in [
            Some(Publish),
            Some(Ack),
            Some(InvalidKey),
            Some(Other),
            None,
        ] {
            let store = NatsKvReplayStore {
                backend: Arc::new(Failure(failure)),
            };
            let error = store.reserve_scoped(&[0; 32], "id", 0).await.unwrap_err();
            assert_eq!(error, ReplayError::Unavailable);
            assert_eq!(error.reject().status, 503);
            assert_eq!(error.reject().code, "hpke_replay_store_unavailable");
        }
    }
}

#[cfg(test)]
mod live_tests {
    use super::*;

    #[tokio::test]
    #[ignore = "requires live NATS JetStream server (set DYN_TEST_NATS_SERVER=tls://... or nats://...)"]
    async fn replicas_reject_shared_nonce() -> anyhow::Result<()> {
        let server = std::env::var("DYN_TEST_NATS_SERVER")?;
        let client_a = async_nats::connect(&server)
            .await
            .map_err(|error| redacted_connect_error(error.into()))?;
        let client_b = async_nats::connect(&server)
            .await
            .map_err(|error| redacted_connect_error(error.into()))?;
        let js_a = jetstream::new(client_a);
        let js_b = jetstream::new(client_b);
        let bucket_name = format!("replay_{}", uuid::Uuid::new_v4().simple());
        let bucket_a = ensure_replay_bucket(&js_a, &bucket_name).await?;
        let bucket_b = ensure_replay_bucket(&js_b, &bucket_name).await?;
        let first = NatsKvReplayStore::new(bucket_a);
        let second = NatsKvReplayStore::new(bucket_b);
        let scope = [1; 32];
        let now = super::super::middleware::now_ms();
        let initial = first.reserve_scoped(&scope, "nonce", now).await;
        let duplicate = second.reserve_scoped(&scope, "nonce", now).await;
        let distinct = second.reserve_scoped(&scope, "nonce2", now).await;
        let _ = js_a.delete_key_value(&bucket_name).await;
        assert_eq!(initial, Ok(()));
        assert_eq!(duplicate, Err(ReplayError::Duplicate));
        assert_eq!(distinct, Ok(()));
        Ok(())
    }
}
