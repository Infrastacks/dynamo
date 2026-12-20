// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Mutual TLS with continuous enforcement of attested peer pins.

use super::{
    ConfidentialState, PeerAttestationRegistry, PeerReject, PeerRole, identity::sha256,
    middleware::now_ms,
};
use anyhow::{Result, anyhow, ensure};
use rustls::{pki_types::ServerName, server::ParsedCertificate};
use std::{
    future::Future,
    io,
    net::SocketAddr,
    pin::Pin,
    sync::{Arc, Weak},
    task::{Context, Poll},
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::{Semaphore, watch},
    time::{self, Sleep},
};
use tokio_rustls::{TlsAcceptor, TlsConnector, TlsStream};
use tokio_util::sync::ReusableBoxFuture;

pub const DEFAULT_MAX_CONCURRENT_PEER_HANDSHAKES: usize = 64;
pub const DEFAULT_PEER_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
pub const MIN_PEER_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(1);
pub const MAX_PEER_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(60);
pub const MAX_PEER_CONNECTION_LIFETIME_SECS: u64 = 3600;
pub const MAX_PEER_ID_LEN: usize = 256;

#[derive(Clone, Copy, Debug)]
pub struct PeerTransportConfig {
    pub max_concurrent_handshakes: usize,
    pub handshake_timeout: Duration,
    pub max_connection_lifetime: Duration,
}

impl Default for PeerTransportConfig {
    fn default() -> Self {
        Self {
            max_concurrent_handshakes: DEFAULT_MAX_CONCURRENT_PEER_HANDSHAKES,
            handshake_timeout: DEFAULT_PEER_HANDSHAKE_TIMEOUT,
            max_connection_lifetime: Duration::from_secs(300),
        }
    }
}

impl PeerTransportConfig {
    fn validate(&self, id: &str) -> Result<()> {
        ensure!(
            (1..=MAX_PEER_ID_LEN).contains(&id.len())
                && !id
                    .chars()
                    .any(|c| c.is_whitespace() || c.is_ascii_control()),
            "invalid peer ID"
        );
        ensure!(
            (1..=1024).contains(&self.max_concurrent_handshakes),
            "invalid peer handshake capacity"
        );
        ensure!(
            (MIN_PEER_HANDSHAKE_TIMEOUT..=MAX_PEER_HANDSHAKE_TIMEOUT)
                .contains(&self.handshake_timeout),
            "invalid peer handshake timeout"
        );
        ensure!(
            (Duration::from_secs(1)..=Duration::from_secs(MAX_PEER_CONNECTION_LIFETIME_SECS))
                .contains(&self.max_connection_lifetime),
            "invalid peer connection lifetime"
        );
        Ok(())
    }
}

#[derive(Clone)]
pub struct PeerTlsConnector {
    connector: TlsConnector,
    registry: Arc<PeerAttestationRegistry>,
    peer_id: String,
    expected_role: PeerRole,
    config: PeerTransportConfig,
}

#[derive(Clone)]
pub struct PeerTlsAcceptor {
    permits: Arc<Semaphore>,
    acceptor: TlsAcceptor,
    registry: Arc<PeerAttestationRegistry>,
    peer_id: String,
    expected_role: PeerRole,
    config: PeerTransportConfig,
}

impl ConfidentialState {
    pub fn peer_tls_connector(
        &self,
        peer_id: String,
        expected_role: PeerRole,
        config: PeerTransportConfig,
    ) -> Result<PeerTlsConnector> {
        config.validate(&peer_id)?;
        let tls = self.peer_client_tls_config(peer_id.clone(), expected_role)?;
        Ok(PeerTlsConnector {
            connector: Arc::new(tls).into(),
            registry: self.tls_registry(&peer_id)?,
            peer_id,
            expected_role,
            config,
        })
    }

    pub fn peer_tls_acceptor(
        &self,
        peer_id: String,
        expected_role: PeerRole,
        config: PeerTransportConfig,
    ) -> Result<PeerTlsAcceptor> {
        config.validate(&peer_id)?;
        let tls = self.peer_server_tls_config(peer_id.clone(), expected_role)?;
        Ok(PeerTlsAcceptor {
            permits: Arc::new(Semaphore::new(config.max_concurrent_handshakes)),
            acceptor: Arc::new(tls).into(),
            registry: self.tls_registry(&peer_id)?,
            peer_id,
            expected_role,
            config,
        })
    }
}

/// Accept TCP independently of per-connection TLS and attestation failures.
pub struct PeerTcpListener {
    listener: TcpListener,
    acceptor: PeerTlsAcceptor,
}

impl PeerTcpListener {
    pub async fn bind(addr: SocketAddr, acceptor: PeerTlsAcceptor) -> Result<Self> {
        Ok(Self::from_listener(
            TcpListener::bind(addr).await?,
            acceptor,
        ))
    }

    pub fn from_listener(listener: TcpListener, acceptor: PeerTlsAcceptor) -> Self {
        Self { listener, acceptor }
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Never use the raw socket for application data. Spawn a separate handshake
    /// task for each connection and handle rejection inside that task.
    pub async fn accept_raw(&self) -> io::Result<(TcpStream, SocketAddr)> {
        loop {
            let (stream, addr) = self.listener.accept().await?;
            if stream.set_nodelay(true).is_ok() {
                return Ok((stream, addr));
            }
        }
    }

    pub async fn handshake(&self, stream: TcpStream) -> Result<AttestedPeerStream<TcpStream>> {
        self.acceptor.accept(stream).await
    }
}

#[derive(Clone)]
pub struct PeerTcpDialer {
    connector: PeerTlsConnector,
}

impl PeerTcpDialer {
    pub fn new(connector: PeerTlsConnector) -> Self {
        Self { connector }
    }

    pub async fn connect(&self, addr: SocketAddr) -> Result<AttestedPeerStream<TcpStream>> {
        // One deadline covers both the TCP SYN and the TLS handshake.
        time::timeout(self.connector.handshake_timeout(), async {
            let stream = TcpStream::connect(addr).await?;
            stream.set_nodelay(true)?;
            self.connector.connect(stream).await
        })
        .await
        .map_err(|_| anyhow!("peer TCP connection or TLS handshake timed out"))?
    }
}

impl PeerTlsConnector {
    pub fn handshake_timeout(&self) -> Duration {
        self.config.handshake_timeout
    }

    pub async fn connect<S: AsyncRead + AsyncWrite + Unpin>(
        &self,
        stream: S,
    ) -> Result<AttestedPeerStream<S>> {
        self.config.validate(&self.peer_id)?;
        // The verifier authenticates the configured peer ID, independent of SNI.
        let name = ServerName::try_from("peer.confidential.internal")?;
        let tls = time::timeout(
            self.config.handshake_timeout,
            self.connector.connect(name, stream),
        )
        .await
        .map_err(|_| anyhow!("peer TLS handshake timed out"))?
        .map_err(|_| anyhow!("peer TLS handshake failed"))?;
        AttestedPeerStream::new(
            tls.into(),
            self.registry.clone(),
            self.peer_id.clone(),
            self.expected_role,
            self.config,
        )
    }
}

impl PeerTlsAcceptor {
    pub async fn accept<S: AsyncRead + AsyncWrite + Unpin>(
        &self,
        stream: S,
    ) -> Result<AttestedPeerStream<S>> {
        self.config.validate(&self.peer_id)?;
        let _permit = self
            .permits
            .clone()
            .try_acquire_owned()
            .map_err(|_| anyhow!("peer handshake capacity exhausted"))?;
        let tls = time::timeout(self.config.handshake_timeout, self.acceptor.accept(stream))
            .await
            .map_err(|_| anyhow!("peer TLS handshake timed out"))?
            .map_err(|_| anyhow!("peer TLS handshake failed"))?;
        AttestedPeerStream::new(
            tls.into(),
            self.registry.clone(),
            self.peer_id.clone(),
            self.expected_role,
            self.config,
        )
    }
}

// Keep the receiver inside its pending future. Dropping changed() after
// a Pending poll would unregister the waiter.
async fn changed(mut rx: watch::Receiver<u64>) -> Option<watch::Receiver<u64>> {
    rx.changed().await.ok().map(|_| rx)
}

// Split streams may have different reader and writer tasks. Each needs its
// own timer and watch registration so one poll cannot replace the other waker.
struct Wakeups {
    deadline_sleep: Pin<Box<Sleep>>,
    changes: ReusableBoxFuture<'static, Option<watch::Receiver<u64>>>,
}

impl Wakeups {
    fn new(deadline: time::Instant, rx: watch::Receiver<u64>) -> Self {
        Self {
            deadline_sleep: Box::pin(time::sleep_until(deadline)),
            changes: ReusableBoxFuture::new(changed(rx)),
        }
    }
}

pub struct AttestedPeerStream<S> {
    tls: TlsStream<S>,
    terminated: bool,
    peer_id: String,
    pinned_spki: [u8; 32],
    expected_role: PeerRole,
    hard_deadline_ms: i64,
    registry: Arc<PeerAttestationRegistry>,
    continuity: Weak<()>,
    reader: Wakeups,
    writer: Wakeups,
}

impl<S> AttestedPeerStream<S> {
    fn new(
        tls: TlsStream<S>,
        registry: Arc<PeerAttestationRegistry>,
        peer_id: String,
        expected_role: PeerRole,
        config: PeerTransportConfig,
    ) -> Result<Self> {
        let leaf = tls
            .get_ref()
            .1
            .peer_certificates()
            .and_then(|chain| chain.first())
            .ok_or_else(|| anyhow!("missing peer certificate"))?;
        let cert =
            ParsedCertificate::try_from(leaf).map_err(|_| anyhow!("invalid peer certificate"))?;
        let pinned_spki = sha256(cert.subject_public_key_info().as_ref());
        let changes = registry.subscribe_changes();
        let start = time::Instant::now();
        let now = now_ms();
        let expires = registry.peer_expires_at_ms(&peer_id, &pinned_spki, expected_role, now)?;
        let (monotonic, continuity) =
            registry.session_pin(&peer_id, &pinned_spki, expected_role, now)?;
        let hard_deadline_ms =
            expires.min(now.saturating_add(config.max_connection_lifetime.as_millis() as i64));
        let remaining_ms = u64::try_from(hard_deadline_ms.saturating_sub(now))
            .ok()
            .filter(|&ms| ms > 0)
            .ok_or(PeerReject::Expired)?;
        let deadline = start
            .checked_add(Duration::from_millis(remaining_ms))
            .ok_or(PeerReject::Expired)?
            .min(monotonic.into());
        Ok(Self {
            tls,
            terminated: false,
            peer_id,
            pinned_spki,
            expected_role,
            hard_deadline_ms,
            registry,
            continuity,
            reader: Wakeups::new(deadline, changes.clone()),
            writer: Wakeups::new(deadline, changes),
        })
    }

    pub fn peer_id(&self) -> &str {
        &self.peer_id
    }
    pub fn expected_role(&self) -> PeerRole {
        self.expected_role
    }
    pub fn hard_deadline_ms(&self) -> i64 {
        self.hard_deadline_ms
    }
    pub fn is_terminated(&self) -> bool {
        self.terminated || !self.check_active(now_ms())
    }

    fn check_active(&self, now: i64) -> bool {
        now < self.hard_deadline_ms
            && self
                .registry
                .verify_peer_spki(&self.peer_id, &self.pinned_spki, now)
                == Ok(self.expected_role)
            && self.continuity.strong_count() != 0
    }

    fn poll_active(&mut self, cx: &mut Context<'_>, reading: bool) -> Poll<io::Result<()>> {
        while !self.terminated && self.check_active(now_ms()) {
            let wakeups = if reading {
                &mut self.reader
            } else {
                &mut self.writer
            };
            if wakeups.deadline_sleep.as_mut().poll(cx).is_ready() {
                break;
            }
            match wakeups.changes.poll(cx) {
                Poll::Pending => return Poll::Ready(Ok(())),
                Poll::Ready(None) => break,
                Poll::Ready(Some(rx)) => wakeups.changes.set(changed(rx)),
            }
        }
        self.terminated = true;
        Poll::Ready(Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "peer attestation expired or revoked",
        )))
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin> AsyncRead for AttestedPeerStream<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        std::task::ready!(self.poll_active(cx, true))?;
        Pin::new(&mut self.tls).poll_read(cx, buf)
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin> AsyncWrite for AttestedPeerStream<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        std::task::ready!(self.poll_active(cx, false))?;
        Pin::new(&mut self.tls).poll_write(cx, buf)
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        std::task::ready!(self.poll_active(cx, false))?;
        Pin::new(&mut self.tls).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        std::task::ready!(self.poll_active(cx, false))?;
        Pin::new(&mut self.tls).poll_shutdown(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::confidential::peer_attestation::tests::{admit_source, peer_state};
    use tokio::io::{AsyncReadExt, AsyncWriteExt, DuplexStream, duplex};

    type Stream = AttestedPeerStream<DuplexStream>;
    const ROLE: PeerRole = PeerRole::Prefill;

    async fn pair(config: PeerTransportConfig) -> (Stream, Stream, ConfidentialState) {
        let client = peer_state();
        let server = peer_state();
        admit_source(&server, client.peer_registry().unwrap(), "server", now_ms());
        admit_source(&client, server.peer_registry().unwrap(), "client", now_ms());
        let connector = client
            .peer_tls_connector("server".into(), ROLE, config)
            .unwrap();
        let acceptor = server
            .peer_tls_acceptor("client".into(), ROLE, config)
            .unwrap();
        let (a, b) = duplex(16384);
        let (c, s) = tokio::try_join!(connector.connect(a), acceptor.accept(b)).unwrap();
        (c, s, server)
    }

    #[tokio::test]
    async fn mutual_tls_exchanges_bytes() {
        let (mut c, mut s, _) = pair(Default::default()).await;
        assert_eq!(
            c.tls.get_ref().1.protocol_version(),
            Some(rustls::ProtocolVersion::TLSv1_3)
        );
        assert_eq!(c.peer_id(), "server");
        assert_eq!(s.expected_role(), ROLE);
        assert!(c.hard_deadline_ms() > now_ms());
        c.write_all(b"abc").await.unwrap();
        c.flush().await.unwrap();
        let mut buf = [0; 3];
        s.read_exact(&mut buf).await.unwrap();
        assert_eq!(&buf, b"abc");
        s.write_all(b"xyz").await.unwrap();
        s.flush().await.unwrap();
        c.read_exact(&mut buf).await.unwrap();
        assert_eq!(&buf, b"xyz");
    }

    fn denied<T: std::fmt::Debug>(result: io::Result<T>) {
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
    }

    #[tokio::test]
    async fn idle_read_wakes_and_revocation_stays_latched() {
        let (mut c, _s, server) = pair(Default::default()).await;
        let registry = c.registry.clone();
        let mut task = tokio::spawn(async move {
            denied(c.read_u8().await);
            c
        });
        tokio::task::yield_now().await;
        admit_source(&peer_state(), &registry, "other", now_ms());
        tokio::task::yield_now().await;
        assert!(!task.is_finished());
        assert!(registry.revoke_peer("server"));
        let mut c = time::timeout(Duration::from_millis(200), &mut task)
            .await
            .unwrap()
            .unwrap();
        assert!(c.is_terminated());
        admit_source(&server, &registry, "server", now_ms());
        denied(c.write_u8(1).await);
        denied(c.read_u8().await);
        denied(c.flush().await);
        denied(c.shutdown().await);
    }

    #[tokio::test]
    async fn revoke_and_readmit_before_next_poll() {
        let (mut c, _s, server) = pair(Default::default()).await;
        assert!(c.registry.revoke_peer("server"));
        admit_source(&server, &c.registry, "server", now_ms());
        denied(c.write_u8(1).await);
    }

    #[tokio::test]
    async fn rotation_invalidates_old_stream() {
        let (_c, mut s, _) = pair(Default::default()).await;
        admit_source(&peer_state(), &s.registry, "client", now_ms());
        denied(s.flush().await);
    }

    #[tokio::test]
    async fn lifetime_wakes_idle_reader() {
        let (mut c, _s, _) = pair(PeerTransportConfig {
            max_connection_lifetime: Duration::from_secs(1),
            ..Default::default()
        })
        .await;
        let start = time::Instant::now();
        denied(
            time::timeout(Duration::from_secs(2), c.read_u8())
                .await
                .unwrap(),
        );
        assert!(start.elapsed() >= Duration::from_millis(900));
        denied(c.write_u8(1).await);
    }

    fn limited_pair() -> (PeerTlsConnector, PeerTlsAcceptor) {
        for limit in [0, 1025] {
            assert!(
                PeerTransportConfig {
                    max_concurrent_handshakes: limit,
                    ..Default::default()
                }
                .validate("peer")
                .is_err()
            );
        }
        let client = peer_state();
        let server = peer_state();
        admit_source(&server, client.peer_registry().unwrap(), "server", now_ms());
        admit_source(&client, server.peer_registry().unwrap(), "client", now_ms());
        let connector = client
            .peer_tls_connector("server".into(), ROLE, Default::default())
            .unwrap();
        let acceptor = server
            .peer_tls_acceptor(
                "client".into(),
                ROLE,
                PeerTransportConfig {
                    max_concurrent_handshakes: 2,
                    ..Default::default()
                },
            )
            .unwrap();
        (connector, acceptor)
    }

    #[tokio::test]
    async fn stalled_handshake_and_overload_are_isolated_across_acceptor_clones() {
        let (connector, acceptor) = limited_pair();
        let (_idle, first) = duplex(16384);
        let first = acceptor.accept(first);
        tokio::pin!(first);
        assert!(futures::poll!(&mut first).is_pending());
        let other = acceptor.clone();
        let (client, second) = duplex(16384);
        let second = other.accept(second);
        tokio::pin!(second);
        assert!(futures::poll!(&mut second).is_pending());
        let (_extra, third) = duplex(16384);
        assert!(matches!(
            futures::poll!(Box::pin(acceptor.accept(third))),
            Poll::Ready(Err(_))
        ));
        time::timeout(Duration::from_secs(2), async {
            tokio::try_join!(connector.connect(client), &mut second)
        })
        .await
        .unwrap()
        .unwrap();
        assert!(futures::poll!(&mut first).is_pending());
        assert_eq!(acceptor.permits.available_permits(), 1);
    }

    #[tokio::test]
    async fn stalled_tcp_handshake_does_not_block_other_clients() {
        let (connector, acceptor) = limited_pair();
        let listener = PeerTcpListener::bind("127.0.0.1:0".parse().unwrap(), acceptor)
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let connect = || async {
            let client = TcpStream::connect(addr).await.unwrap();
            (client, listener.accept_raw().await.unwrap().0)
        };
        let (_idle, first) = connect().await;
        let first = listener.handshake(first);
        tokio::pin!(first);
        assert!(futures::poll!(&mut first).is_pending());
        let (client, second) = connect().await;
        let second = listener.handshake(second);
        tokio::pin!(second);
        assert!(futures::poll!(&mut second).is_pending());
        let (_extra, third) = connect().await;
        assert!(matches!(
            futures::poll!(Box::pin(listener.handshake(third))),
            Poll::Ready(Err(_))
        ));
        time::timeout(Duration::from_secs(2), async {
            tokio::try_join!(connector.connect(client), &mut second)
        })
        .await
        .unwrap()
        .unwrap();
        assert!(futures::poll!(&mut first).is_pending());
    }

    #[tokio::test]
    async fn stalled_handshakes_time_out() {
        let state = peer_state();
        let config = PeerTransportConfig {
            handshake_timeout: MIN_PEER_HANDSHAKE_TIMEOUT,
            ..Default::default()
        };
        let client = state
            .peer_tls_connector("server".into(), ROLE, config)
            .unwrap();
        let server = state
            .peer_tls_acceptor("client".into(), ROLE, config)
            .unwrap();
        let (a, _a) = duplex(16384);
        let (b, _b) = duplex(16384);
        let (c, s) = tokio::join!(client.connect(a), server.accept(b));
        for result in [c, s] {
            assert_eq!(
                result.err().unwrap().to_string(),
                "peer TLS handshake timed out"
            );
        }
    }

    #[tokio::test]
    async fn wrong_role_and_unknown_peer_fail_closed() {
        let client = peer_state();
        let server = peer_state();
        admit_source(&client, server.peer_registry().unwrap(), "client", now_ms());
        let acceptor = server
            .peer_tls_acceptor("client".into(), ROLE, Default::default())
            .unwrap();
        for role in [ROLE, PeerRole::Decode] {
            let connector = client
                .peer_tls_connector("server".into(), role, Default::default())
                .unwrap();
            let (a, b) = duplex(16384);
            let (c, _) = tokio::join!(connector.connect(a), acceptor.accept(b));
            assert!(c.is_err());
            admit_source(&server, client.peer_registry().unwrap(), "server", now_ms());
        }
    }

    #[test]
    fn invalid_settings_are_rejected_by_both_builders() {
        let state = peer_state();
        let reject = |id: &str, config| {
            assert!(state.peer_tls_connector(id.into(), ROLE, config).is_err());
            assert!(state.peer_tls_acceptor(id.into(), ROLE, config).is_err());
        };
        for id in [
            "",
            "a b",
            "x\t",
            "x\x7f",
            "x\u{2003}y",
            &"x".repeat(MAX_PEER_ID_LEN + 1),
        ] {
            reject(id, Default::default());
        }
        for ms in [999, 60001] {
            reject(
                "p",
                PeerTransportConfig {
                    handshake_timeout: Duration::from_millis(ms),
                    ..Default::default()
                },
            );
        }
        for ms in [999, 3600001] {
            reject(
                "p",
                PeerTransportConfig {
                    max_connection_lifetime: Duration::from_millis(ms),
                    ..Default::default()
                },
            );
        }
    }
}
