// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authenticated peer management. Sign the exact body bytes before JSON decoding.
//! The CPU envelope is standard base64 of the JSON AttestationBundle from
//! /.well-known/attestation. Keep the certificate and binding inputs intact.
//! The GPU evidence may be cleared in the envelope and sent separately.

use super::{
    AttestationBundle, ConfidentialState, PeerReject, PeerRole, decode_lower_hex_32, hex_lower,
    hpke::{ReplayError, decode_base64_strict},
    identity::sha256,
    middleware::now_ms,
    peer_attestation::{MAX_PENDING_NONCES, NONCE_TTL, validate_id},
};
use crate::http::service::frontend_extension::FrontendRouteSet;
use aws_lc_rs::hmac;
use axum::{
    Json,
    body::to_bytes,
    extract::Request,
    http::{HeaderMap, Method, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
};

pub const PEER_CHALLENGE_PATH: &str = "/v1/confidential/peers/challenge";
pub const PEER_ADMIT_PATH: &str = "/v1/confidential/peers/admit";
pub const PEER_REVOKE_PATH: &str = "/v1/confidential/peers/revoke";
const PATHS: [&str; 3] = [PEER_CHALLENGE_PATH, PEER_ADMIT_PATH, PEER_REVOKE_PATH];
const TIMESTAMP: &str = "x-confidential-peer-timestamp";
const NONCE: &str = "x-confidential-peer-nonce";
const SIGNATURE: &str = "x-confidential-peer-signature";
const WINDOW: i64 = 60_000;
const BAD: StatusCode = StatusCode::BAD_REQUEST;
const DENIED: StatusCode = StatusCode::UNAUTHORIZED;
const BUSY: StatusCode = StatusCode::SERVICE_UNAVAILABLE;
const LIMITED: StatusCode = StatusCode::TOO_MANY_REQUESTS;

const DOMAIN: &str = "dynamo-peer-admission-v1";
const GLOBAL_LIMIT: usize = 1024;

#[derive(Default)]
struct ReplayCache(HashMap<String, i64>);

impl ReplayCache {
    fn check(&mut self, nonce: &str, now: i64) -> Result<(), StatusCode> {
        self.0.retain(|_, at| now.saturating_sub(*at) <= 2 * WINDOW);
        if self.0.contains_key(nonce) {
            return Err(DENIED);
        }
        if self.0.len() >= 4096 {
            return Err(BUSY);
        }
        Ok(())
    }
}

#[derive(Default)]
struct Admissions {
    replay: ReplayCache,
    rates: HashMap<String, VecDeque<i64>>,
    global: VecDeque<i64>,
}

#[derive(Default)]
pub(super) struct AdmissionLimits {
    admission: Mutex<Admissions>,
    revoke: Mutex<ReplayCache>,
}

impl AdmissionLimits {
    fn record(&self, id: &str, nonce: &str, now: i64, revoke: bool) -> Result<(), StatusCode> {
        validate_id(id).map_err(|_| BAD)?;
        if revoke {
            let mut seen = self.revoke.lock().map_err(|_| BUSY)?;
            seen.check(nonce, now)?;
            seen.0.insert(nonce.into(), now);
            return Ok(());
        }
        let mut limits = self.admission.lock().map_err(|_| BUSY)?;
        limits.replay.check(nonce, now)?;
        limits.global.retain(|at| now.saturating_sub(*at) < WINDOW);
        if limits.global.len() >= GLOBAL_LIMIT {
            return Err(LIMITED);
        }
        limits.rates.retain(|_, times| {
            times.retain(|at| now.saturating_sub(*at) < WINDOW);
            !times.is_empty()
        });
        if limits.rates.len() >= MAX_PENDING_NONCES && !limits.rates.contains_key(id) {
            return Err(LIMITED);
        }
        let times = limits.rates.entry(id.to_owned()).or_default();
        if times.len() >= 10 {
            return Err(LIMITED);
        }
        times.push_back(now);
        limits.global.push_back(now);
        limits.replay.0.insert(nonce.into(), now);
        Ok(())
    }
}

struct Credentials<'a> {
    timestamp: i64,
    nonce: &'a str,
    signature: [u8; 32],
}

fn credentials(headers: &HeaderMap) -> Result<Credentials<'_>, StatusCode> {
    let field = |name: &str| {
        let mut values = headers.get_all(name).iter();
        let value = values.next().ok_or(DENIED)?.to_str().map_err(|_| DENIED)?;
        if values.next().is_some() {
            return Err(DENIED);
        }
        Ok(value)
    };
    let raw = field(TIMESTAMP)?;
    if !(1..=15).contains(&raw.len())
        || !raw.bytes().all(|b| b.is_ascii_digit())
        || (raw.len() > 1 && raw.starts_with('0'))
    {
        return Err(DENIED);
    }
    let timestamp = raw.parse::<i64>().map_err(|_| DENIED)?;
    let now = now_ms();
    let nonce = field(NONCE)?;
    if timestamp.abs_diff(now) > WINDOW as u64
        || !(16..=64).contains(&nonce.len())
        || !nonce
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        return Err(DENIED);
    }
    let signature = decode_lower_hex_32(field(SIGNATURE)?).ok_or(DENIED)?;
    Ok(Credentials {
        timestamp,
        nonce,
        signature,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Challenge {
    peer_id: String,
    role: PeerRole,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Admit {
    peer_id: String,
    role: PeerRole,
    nonce_hex: String,
    spki_sha256_hex: String,
    cpu_quote_b64: String,
    gpu_evidence_b64: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Revoke {
    peer_id: String,
}

impl Admit {
    fn bundle(&self) -> Result<AttestationBundle, StatusCode> {
        decode_lower_hex_32(&self.nonce_hex).ok_or(BAD)?;
        decode_lower_hex_32(&self.spki_sha256_hex).ok_or(BAD)?;
        let cpu = decode_base64_strict(&self.cpu_quote_b64).ok_or(BAD)?;
        decode_base64_strict(&self.gpu_evidence_b64).ok_or(BAD)?;
        let mut bundle: AttestationBundle = serde_json::from_slice(&cpu).map_err(|_| BAD)?;
        decode_base64_strict(&bundle.evidence.cpu_quote_base64).ok_or(BAD)?;
        if !bundle.evidence.gpu_evidence_base64.is_empty()
            && bundle.evidence.gpu_evidence_base64 != self.gpu_evidence_b64
        {
            return Err(StatusCode::FORBIDDEN);
        }
        bundle
            .evidence
            .gpu_evidence_base64
            .clone_from(&self.gpu_evidence_b64);
        // The registry checks the requested pin against the certificate and signed binding.
        bundle.tls_spki_sha256.clone_from(&self.spki_sha256_hex);
        Ok(bundle)
    }
}

async fn process(
    state: &ConfidentialState,
    path: &str,
    request: Request,
) -> Result<Value, StatusCode> {
    let (parts, body) = request.into_parts();
    let Credentials {
        timestamp,
        nonce,
        signature,
    } = credentials(&parts.headers)?;
    let body = to_bytes(body, 64 * 1024)
        .await
        .map_err(|_| StatusCode::PAYLOAD_TOO_LARGE)?;
    let features = &state.policy().features;
    let deployment = features.deployment_id.as_deref().ok_or(BUSY)?;
    let cluster = features.cluster_id.as_deref().ok_or(BUSY)?;
    let scope = format!("{DOMAIN}\n{deployment}\n{cluster}");
    let input = format!(
        "{scope}\n{}\n{path}\n{timestamp}\n{nonce}\n{}",
        parts.method,
        hex_lower(&sha256(&body))
    );
    let key = hmac::Key::new(
        hmac::HMAC_SHA256,
        state.peer_admission_hmac_key().ok_or(BUSY)?,
    );
    hmac::verify(&key, input.as_bytes(), &signature).map_err(|_| DENIED)?;
    let registry = state.peer_registry().ok_or(BUSY)?;
    let reserve = async |id: &str| {
        let now = now_ms();
        if timestamp.abs_diff(now) > WINDOW as u64 {
            return Err(DENIED);
        }
        let revoke = path == PEER_REVOKE_PATH;
        state.admission_limits.record(id, nonce, now, revoke)?;
        if let Some(shared) = &state.replay_guard().shared_store {
            let domain = if revoke { "revoke" } else { "admit" };
            let hash = sha256(format!("{scope}\n{domain}").as_bytes());
            shared
                .reserve_scoped(&hash, nonce, now)
                .await
                .map_err(|err| match err {
                    ReplayError::Duplicate | ReplayError::Stale => DENIED,
                    _ => BUSY,
                })?;
        }
        let now = now_ms();
        if timestamp.abs_diff(now) > WINDOW as u64 {
            return Err(DENIED);
        }
        Ok(now)
    };
    match path {
        PEER_CHALLENGE_PATH => {
            let Challenge { peer_id, role } = serde_json::from_slice(&body).map_err(|_| BAD)?;
            let now = reserve(&peer_id).await?;
            let nonce = registry
                .issue_nonce(&peer_id, role, now)
                .map_err(|_| BUSY)?;
            Ok(
                json!({"peer_id":peer_id,"role":role,"nonce_hex":nonce,"expires_at_ms":now+NONCE_TTL.as_millis() as i64}),
            )
        }
        PEER_ADMIT_PATH => {
            let req: Admit = serde_json::from_slice(&body).map_err(|_| BAD)?;
            let now = reserve(&req.peer_id).await?;
            let bundle = req.bundle()?;
            if bundle.deployment_id != features.deployment_id
                || bundle.cluster_id != features.cluster_id
            {
                return Err(StatusCode::FORBIDDEN);
            }
            let record = registry
                .admit_peer(&req.peer_id, req.role, &bundle, &req.nonce_hex, now)
                .map_err(|e| {
                    if e == PeerReject::RegistryFull {
                        BUSY
                    } else {
                        StatusCode::FORBIDDEN
                    }
                })?;
            Ok(
                json!({"admitted":true,"peer_id":req.peer_id,"role":req.role,"expires_at_ms":record.expires_at_ms}),
            )
        }
        PEER_REVOKE_PATH => {
            let Revoke { peer_id } = serde_json::from_slice(&body).map_err(|_| BAD)?;
            // Exhausting admission capacity must not prevent pin removal.
            reserve(&peer_id).await?;
            Ok(json!({"peer_id":peer_id,"revoked":registry.revoke_peer(&peer_id)}))
        }
        _ => Err(BAD),
    }
}

fn response(result: Result<Value, StatusCode>) -> Response {
    let (status, value) = match result {
        Ok(value) => (StatusCode::OK, value),
        Err(status) => (
            status,
            json!({"error":{"code":status.as_str(),"message":"Peer request rejected"}}),
        ),
    };
    (status, [(header::CACHE_CONTROL, "no-store")], Json(value)).into_response()
}

fn enabled(state: &ConfidentialState) -> bool {
    state.policy().require_peer_attestation
        && state.peer_registry().is_some()
        && state.peer_admission_hmac_key().is_some()
}

pub fn peer_admission_route_set(state: Arc<ConfidentialState>) -> Option<FrontendRouteSet> {
    if !enabled(&state) {
        return None;
    }
    let mut builder = FrontendRouteSet::builder();
    for path in PATHS {
        let state = state.clone();
        let handler =
            move |request: Request| async move { response(process(&state, path, request).await) };
        builder = builder
            .route(Method::POST, path, handler)
            .expect("unique static peer route");
    }
    Some(builder.build())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::confidential::{
        HardwareMode, IdentityOptions, PeerTcpDialer, PeerTcpListener, PeerTlsAcceptor,
        PeerTlsConnector,
        attestation::tee_report_data,
        build_attestation_bundle,
        peer_attestation::tests::{peer_state, scoped_peer_state},
    };
    use axum::{
        Router,
        body::{Body, to_bytes},
        http::Request,
    };
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        time::{Duration, timeout},
    };
    use tower::ServiceExt;
    const KEY: [u8; 32] = [42; 32];

    fn setup() -> (Arc<ConfidentialState>, Router) {
        routes(admission_state())
    }

    fn admission_state() -> ConfidentialState {
        let mut state = scoped_peer_state(IdentityOptions {
            deployment_id: Some("dep".into()),
            cluster_id: Some("cls".into()),
            ..Default::default()
        });
        state.peer_admission_hmac_key = Some(zeroize::Zeroizing::new(KEY));
        state
    }

    fn routes(state: ConfidentialState) -> (Arc<ConfidentialState>, Router) {
        let state = Arc::new(state);
        let (_, router) = peer_admission_route_set(state.clone())
            .unwrap()
            .into_parts();
        (state, router)
    }

    fn signed(path: &str, body: Value, n: u64, ts: i64) -> Request<Body> {
        let bytes = serde_json::to_vec(&body).unwrap();
        let nonce = format!("{n:016x}");
        let msg = format!(
            "dynamo-peer-admission-v1\ndep\ncls\nPOST\n{path}\n{ts}\n{nonce}\n{}",
            hex_lower(&sha256(&bytes))
        );
        let tag = hmac::sign(&hmac::Key::new(hmac::HMAC_SHA256, &KEY), msg.as_bytes());
        Request::post(path)
            .header(TIMESTAMP, ts)
            .header(NONCE, nonce)
            .header(SIGNATURE, hex_lower(tag.as_ref()))
            .body(Body::from(bytes))
            .unwrap()
    }

    async fn send(router: &Router, req: Request<Body>, expected: StatusCode) -> Value {
        let res = router.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), expected);
        assert_eq!(res.headers()[header::CACHE_CONTROL], "no-store");
        let value: Value =
            serde_json::from_slice(&to_bytes(res.into_body(), 4096).await.unwrap()).unwrap();
        if !expected.is_success() {
            assert_eq!(
                value,
                json!({"error":{"code":expected.as_str(),"message":"Peer request rejected"}})
            );
        }
        value
    }

    fn challenge(id: &str, n: u64) -> Request<Body> {
        signed(
            PEER_CHALLENGE_PATH,
            json!({"peer_id":id,"role":"prefill"}),
            n,
            now_ms(),
        )
    }

    #[tokio::test]
    async fn scoped_signatures_and_shared_replay() {
        let shared = Arc::new(crate::confidential::hpke::ReplayGuard::default());
        let replica = || routes(admission_state().with_replay_store(shared.clone())).1;
        let ts = now_ms();
        let request = || {
            signed(
                PEER_CHALLENGE_PATH,
                json!({"peer_id":"p","role":"decode"}),
                1,
                ts,
            )
        };
        send(&replica(), request(), StatusCode::OK).await;
        send(&replica(), request(), DENIED).await;
        for deployment in [true, false] {
            let mut other = admission_state();
            let features = &mut other.policy.features;
            if deployment {
                features.deployment_id = Some("other".into());
            } else {
                features.cluster_id = Some("other".into());
            }
            send(&routes(other).1, request(), DENIED).await;
        }
        let offline = crate::confidential::NatsKvReplayStore::offline_for_test();
        send(
            &routes(admission_state().with_replay_store(Arc::new(offline))).1,
            request(),
            BUSY,
        )
        .await;
    }

    #[tokio::test]
    async fn public_gate_blocks_peer_management_even_when_configured() {
        let (state, router) = setup();
        let public = router.layer(axum::middleware::from_fn_with_state(
            state,
            crate::confidential::middleware::confidential_route_gate,
        ));
        for path in PATHS {
            let res = public
                .clone()
                .oneshot(signed(path, json!({}), 1, now_ms()))
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::NOT_FOUND);
        }
    }

    #[test]
    fn no_key_no_routes() {
        assert!(peer_admission_route_set(Arc::new(peer_state())).is_none());
    }

    #[tokio::test]
    async fn auth_precedes_replay_and_parsing() {
        let (state, router) = setup();
        for name in [TIMESTAMP, NONCE, SIGNATURE] {
            let mut req = challenge("p", 1);
            req.headers_mut().remove(name);
            send(&router, req, DENIED).await;
            let mut req = challenge("p", 1);
            let duplicate = req.headers()[name].clone();
            req.headers_mut().append(name, duplicate);
            send(&router, req, DENIED).await;
            let mut req = challenge("p", 1);
            req.headers_mut().insert(name, "!".parse().unwrap());
            send(&router, req, DENIED).await;
        }
        send(
            &router,
            signed(PEER_CHALLENGE_PATH, json!({}), 1, now_ms() - 60_001),
            DENIED,
        )
        .await;
        let mut req = challenge("p", 1);
        *req.body_mut() = Body::from("{}");
        send(&router, req, DENIED).await;
        assert!(
            state
                .admission_limits
                .admission
                .lock()
                .unwrap()
                .replay
                .0
                .is_empty()
        );
        let ts = now_ms();
        let request = || {
            signed(
                PEER_CHALLENGE_PATH,
                json!({"peer_id":"p","role":"decode"}),
                1,
                ts,
            )
        };
        send(&router, request(), StatusCode::OK).await;
        send(&router, request(), DENIED).await;
    }

    #[tokio::test]
    async fn headers_before_body_and_canonical_encoding() {
        let (_, router) = setup();
        for name in [TIMESTAMP, SIGNATURE] {
            let mut req = challenge("p", 1);
            let raw = req.headers()[name].to_str().unwrap();
            let bad = if name == TIMESTAMP {
                format!("0{raw}")
            } else {
                raw.to_ascii_uppercase()
            };
            req.headers_mut().insert(name, bad.parse().unwrap());
            send(&router, req, DENIED).await;
        }
        send(
            &router,
            Request::post(PEER_CHALLENGE_PATH)
                .body(Body::from(vec![0; 65537]))
                .unwrap(),
            DENIED,
        )
        .await;
    }

    #[tokio::test]
    async fn body_limit_on_all_routes() {
        let (_, router) = setup();
        for path in PATHS {
            let mut req = signed(path, json!({}), 1, now_ms());
            *req.body_mut() = Body::from(vec![0; 65537]);
            send(&router, req, StatusCode::PAYLOAD_TOO_LARGE).await;
        }
    }

    #[tokio::test]
    async fn independent_peer_windows() {
        let (_, router) = setup();
        for n in 0..10 {
            send(&router, challenge("p", n), StatusCode::OK).await;
        }
        send(&router, challenge("p", 10), LIMITED).await;
        send(&router, challenge("d", 11), StatusCode::OK).await;
    }

    #[test]
    fn bounded_caches_recover_after_expiry() {
        let limits = AdmissionLimits::default();
        for i in 0..MAX_PENDING_NONCES {
            limits
                .record(&i.to_string(), &i.to_string(), 0, false)
                .unwrap();
        }
        assert_eq!(limits.record("extra", "extra", 1, false), Err(LIMITED));
        limits.record("extra", "extra", WINDOW, false).unwrap();
        for i in 1..GLOBAL_LIMIT {
            limits
                .record(&(i / 10).to_string(), &format!("n{i}"), WINDOW, false)
                .unwrap();
        }
        assert_eq!(limits.record("new", "retry", WINDOW, false), Err(LIMITED));
        limits.record("new", "retry", 2 * WINDOW, false).unwrap();
        let mut admission = limits.admission.lock().unwrap();
        admission.replay.0 = (0..4096).map(|i| (i.to_string(), 0)).collect();
        drop(admission);
        assert_eq!(limits.record("p", "fresh", 2 * WINDOW, false), Err(BUSY));
        limits.record("p", "fresh", 2 * WINDOW, true).unwrap();
        assert_eq!(limits.record("p", "fresh", 2 * WINDOW, true), Err(DENIED));
        limits.record("p", "fresh", 2 * WINDOW + 1, false).unwrap();
    }

    async fn admission_body(
        router: &Router,
        source: &ConfidentialState,
        id: &str,
        role: &str,
    ) -> Value {
        let challenge = send(
            router,
            signed(
                PEER_CHALLENGE_PATH,
                json!({"peer_id":id,"role":role}),
                1,
                now_ms(),
            ),
            StatusCode::OK,
        )
        .await;
        let nonce = challenge["nonce_hex"].as_str().unwrap();
        let mut bundle =
            build_attestation_bundle(source, decode_lower_hex_32(nonce).unwrap()).unwrap();
        let hash = decode_lower_hex_32(&bundle.evidence.report_data_hash).unwrap();
        bundle.evidence.hardware_mode = HardwareMode::BlackwellCc;
        bundle.evidence.cpu_quote_base64 = STANDARD.encode(tee_report_data(&hash));
        bundle.evidence.gpu_evidence_base64.clear();
        json!({"peer_id":id,"role":role,"nonce_hex":nonce,"spki_sha256_hex":bundle.tls_spki_sha256,
            "cpu_quote_b64":STANDARD.encode(serde_json::to_vec(&bundle).unwrap()),"gpu_evidence_b64":STANDARD.encode(hash)})
    }

    #[tokio::test]
    async fn valid_evidence_from_another_deployment_or_cluster_is_forbidden() {
        for (deployment, cluster) in [("other", "cls"), ("dep", "other")] {
            let (_, router) = setup();
            let foreign = scoped_peer_state(IdentityOptions {
                deployment_id: Some(deployment.into()),
                cluster_id: Some(cluster.into()),
                ..Default::default()
            });
            let body = admission_body(&router, &foreign, "p", "prefill").await;
            send(
                &router,
                signed(PEER_ADMIT_PATH, body, 2, now_ms()),
                StatusCode::FORBIDDEN,
            )
            .await;
        }
    }

    async fn admit(router: &Router, source: &ConfidentialState, id: &str, role: &str) {
        let body = admission_body(router, source, id, role).await;
        let result = send(
            router,
            signed(PEER_ADMIT_PATH, body, 2, now_ms()),
            StatusCode::OK,
        )
        .await;
        assert_eq!(result["admitted"], true);
        assert_eq!(result["role"], role);
    }

    #[tokio::test]
    async fn malformed_or_unverified_evidence_returns_opaque_errors() {
        let (state, router) = setup();
        let challenge = send(&router, challenge("p", 1), StatusCode::OK).await;
        let nonce = challenge["nonce_hex"].as_str().unwrap();
        let bundle = build_attestation_bundle(&state, decode_lower_hex_32(nonce).unwrap()).unwrap();
        let mut body = json!({
            "peer_id":"p", "role":"prefill", "nonce_hex":nonce,
            "spki_sha256_hex":bundle.tls_spki_sha256,
            "cpu_quote_b64":"!", "gpu_evidence_b64":STANDARD.encode([0;32])
        });
        send(
            &router,
            signed(PEER_ADMIT_PATH, body.clone(), 2, now_ms()),
            BAD,
        )
        .await;
        body["cpu_quote_b64"] = json!(STANDARD.encode(serde_json::to_vec(&bundle).unwrap()));
        send(
            &router,
            signed(PEER_ADMIT_PATH, body, 3, now_ms()),
            StatusCode::FORBIDDEN,
        )
        .await;
    }

    async fn admitted_pair() -> (PeerTlsConnector, PeerTlsAcceptor, Router) {
        let (prefill, p_routes) = setup();
        let (decode, d_routes) = setup();
        admit(&p_routes, &decode, "d", "decode").await;
        admit(&d_routes, &prefill, "p", "prefill").await;
        let connector = prefill
            .peer_tls_connector("d".into(), PeerRole::Decode, Default::default())
            .unwrap();
        let acceptor = decode
            .peer_tls_acceptor("p".into(), PeerRole::Prefill, Default::default())
            .unwrap();
        (connector, acceptor, d_routes)
    }

    #[tokio::test]
    async fn live_prefill_decode_revocation_wakes_idle_reader() {
        let (connector, acceptor, routes) = admitted_pair().await;
        let listener = PeerTcpListener::bind("127.0.0.1:0".parse().unwrap(), acceptor)
            .await
            .unwrap();
        let dialer = PeerTcpDialer::new(connector);
        let (client, server) =
            tokio::try_join!(dialer.connect(listener.local_addr().unwrap()), async {
                listener.handshake(listener.accept_raw().await?.0).await
            })
            .unwrap();
        verify_revocation(client, server, routes).await;
    }

    #[tokio::test]
    async fn http_revocation_wakes_in_memory_tls_reader() {
        let (connector, acceptor, routes) = admitted_pair().await;
        let (a, b) = tokio::io::duplex(16384);
        let (client, server) = tokio::try_join!(connector.connect(a), acceptor.accept(b)).unwrap();
        verify_revocation(client, server, routes).await;
    }

    async fn verify_revocation(
        mut client: impl tokio::io::AsyncWrite + Unpin,
        mut server: impl tokio::io::AsyncRead + Unpin + Send + 'static,
        d_routes: Router,
    ) {
        client.write_all(b"kv").await.unwrap();
        client.flush().await.unwrap();
        let mut buf = [0; 2];
        server.read_exact(&mut buf).await.unwrap();
        assert_eq!(&buf, b"kv");
        // Challenge and admit already used two slots. Saturate this peer's window.
        for n in 4..12 {
            send(&d_routes, challenge("p", n), StatusCode::OK).await;
        }
        send(&d_routes, challenge("p", 12), LIMITED).await;
        let (ready, pending) = tokio::sync::oneshot::channel();
        let reader = tokio::spawn(async move {
            let read = server.read(&mut buf);
            tokio::pin!(read);
            assert!(futures::poll!(&mut read).is_pending());
            ready.send(()).unwrap();
            read.await
        });
        pending.await.unwrap();
        let req = signed(PEER_REVOKE_PATH, json!({"peer_id":"p"}), 3, now_ms());
        assert_eq!(send(&d_routes, req, StatusCode::OK).await["revoked"], true);
        assert_eq!(
            timeout(Duration::from_secs(1), reader)
                .await
                .unwrap()
                .unwrap()
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::PermissionDenied
        );
    }
}
