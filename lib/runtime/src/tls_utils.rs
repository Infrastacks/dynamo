// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared TLS utilities for the Dynamo runtime.
//!
//! Provides helpers for loading PEM certificates and building rustls
//! `ServerConfig` / `ClientConfig` objects for transport-layer security.

use std::{
    fmt,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use rustls::crypto::CryptoProvider;
use rustls::pki_types::PrivateKeyDer;
use rustls::server::{ClientHello, ResolvesServerCert};
use rustls::sign::{CertifiedKey, SigningKey};
use rustls::{
    ClientConfig, RootCertStore, ServerConfig, SignatureScheme, SupportedProtocolVersion,
};
use rustls_pemfile::{certs, private_key};

/// The crypto provider for every TLS config this module builds.
///
/// This is always the AWS-LC provider, so a development build and a `fips`
/// build run the same code path. Only a `fips` build links the validated
/// module; [`TlsPolicy::check_provider`] refuses the unvalidated one where it matters.
pub fn crypto_provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::aws_lc_rs::default_provider())
}

/// Load a DER private key into a signing key from the same module as [`crypto_provider`].
/// The DER may be borrowed, so a caller can keep key bytes in a zeroizing buffer.
pub fn load_signing_key(key: &PrivateKeyDer<'_>) -> Result<Arc<dyn SigningKey>> {
    rustls::crypto::aws_lc_rs::sign::any_supported_type(key).context("loading TLS private key")
}

static TLS13_ONLY: &[&SupportedProtocolVersion] = &[&rustls::version::TLS13];
static TLS12_AND_TLS13: &[&SupportedProtocolVersion] =
    &[&rustls::version::TLS13, &rustls::version::TLS12];

/// Process-level TLS policy from `DYN_FIPS_MODE` and `DYN_CONFIDENTIAL_MODE`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TlsPolicy {
    /// FIPS 140-3: TLS 1.3 only, and the provider must be a validated module.
    pub fips_mode: bool,
    /// Confidential (TEE) mode: TLS 1.3 only.
    pub confidential_mode: bool,
    /// Let `fips_mode` run on an unvalidated provider (`DYN_FIPS_ALLOW_UNVALIDATED_DEV`).
    pub allow_unvalidated_dev: bool,
}

impl TlsPolicy {
    pub fn from_env() -> Self {
        use crate::config::env_is_truthy;
        use crate::config::environment_names::{confidential, fips};
        Self {
            fips_mode: env_is_truthy(fips::DYN_FIPS_MODE),
            confidential_mode: env_is_truthy(confidential::DYN_CONFIDENTIAL_MODE),
            allow_unvalidated_dev: cfg!(test)
                || env_is_truthy(fips::DYN_FIPS_ALLOW_UNVALIDATED_DEV),
        }
    }

    /// True when the protected transport policy applies: only TLS 1.3, no
    /// plaintext acceptor, and no insecure certificate verification. A `fips`
    /// build always applies it, whatever the runtime flags say.
    pub fn tls13_only(&self) -> bool {
        cfg!(feature = "fips") || self.fips_mode || self.confidential_mode
    }

    /// True when a completed rustls config must report `fips()`.
    fn requires_fips_config(&self) -> bool {
        cfg!(feature = "fips") || (self.fips_mode && !self.allow_unvalidated_dev)
    }

    /// Fail closed when a completed `kind` config does not report FIPS but must.
    fn check_config(&self, config_is_fips: bool, kind: &str) -> Result<()> {
        Self::check_config_fips(self.requires_fips_config(), config_is_fips, kind)
    }

    fn check_config_fips(required: bool, config_is_fips: bool, kind: &str) -> Result<()> {
        if required && !config_is_fips {
            anyhow::bail!(
                "the completed TLS {kind} config does not report FIPS 140-3 mode; refusing to use it"
            );
        }
        Ok(())
    }

    /// The protocol versions a config built under this policy offers.
    pub fn protocol_versions(&self) -> &'static [&'static SupportedProtocolVersion] {
        if self.tls13_only() {
            TLS13_ONLY
        } else {
            TLS12_AND_TLS13
        }
    }

    /// Fail closed when FIPS is required but `provider` is not a validated module.
    ///
    /// A `fips` build always requires a validated provider. Otherwise
    /// `DYN_FIPS_MODE` requires one unless `DYN_FIPS_ALLOW_UNVALIDATED_DEV` is set.
    pub fn check_provider(&self, provider: &CryptoProvider) -> Result<()> {
        self.check_dev_override(cfg!(test))?;
        Self::check_provider_fips(
            provider.fips(),
            cfg!(feature = "fips"),
            self.fips_mode,
            self.allow_unvalidated_dev,
        )
    }

    /// Refuse the unvalidated-provider development override in confidential mode.
    /// Only a test build (`test_build`) may combine the two.
    fn check_dev_override(&self, test_build: bool) -> Result<()> {
        use crate::config::environment_names::{confidential, fips};
        if self.confidential_mode && self.allow_unvalidated_dev && !test_build {
            anyhow::bail!(
                "{} is refused when {} is set; confidential mode needs a validated crypto module",
                fips::DYN_FIPS_ALLOW_UNVALIDATED_DEV,
                confidential::DYN_CONFIDENTIAL_MODE,
            );
        }
        Ok(())
    }

    fn check_provider_fips(
        provider_is_fips: bool,
        fips_build: bool,
        fips_mode: bool,
        allow_unvalidated_dev: bool,
    ) -> Result<()> {
        use crate::config::environment_names::fips;
        if provider_is_fips {
            return Ok(());
        }
        if fips_build {
            anyhow::bail!(
                "this binary was built with the `fips` feature but its TLS crypto provider is \
                 not a FIPS 140-3 validated module; refusing to build a TLS config"
            );
        }
        if !fips_mode {
            return Ok(());
        }
        if allow_unvalidated_dev {
            tracing::warn!(
                fips_var = fips::DYN_FIPS_MODE,
                dev_var = fips::DYN_FIPS_ALLOW_UNVALIDATED_DEV,
                "FIPS mode is on but the TLS crypto provider is not a validated module; \
                 development override is active"
            );
            return Ok(());
        }
        anyhow::bail!(
            "{} is set but this binary has no FIPS 140-3 validated crypto module; rebuild with \
             the `fips` feature (set {} only for development)",
            fips::DYN_FIPS_MODE,
            fips::DYN_FIPS_ALLOW_UNVALIDATED_DEV,
        )
    }
}

/// Where a server config gets its certificate.
pub enum ServerCertSource<'a> {
    /// PEM files on disk, reloaded when their contents change.
    Files {
        cert_path: &'a Path,
        key_path: &'a Path,
    },
    /// An in-memory resolver, for example an ephemeral TEE identity that never touches disk.
    Resolver(Arc<dyn ResolvesServerCert>),
}

/// Inputs for [`server_tls_config_with_options`].
pub struct ServerTlsOptions<'a> {
    pub cert_source: ServerCertSource<'a>,
    /// When `Some`, clients must present a certificate signed by this CA (mTLS).
    pub client_ca_cert_path: Option<&'a Path>,
    pub policy: TlsPolicy,
}

/// Build a rustls `ServerConfig` from a certificate source, an optional client
/// CA, and an explicit [`TlsPolicy`]. The policy sets the protocol floor (TLS 1.3
/// only in FIPS or confidential mode) and fails closed on an unvalidated provider.
pub fn server_tls_config_with_options(options: ServerTlsOptions<'_>) -> Result<ServerConfig> {
    let provider = crypto_provider();
    options.policy.check_provider(&provider)?;

    let resolver: Arc<dyn ResolvesServerCert> = match options.cert_source {
        ServerCertSource::Files {
            cert_path,
            key_path,
        } => Arc::new(ReloadingCertifiedKey::new(cert_path, key_path)?),
        ServerCertSource::Resolver(resolver) => resolver,
    };

    let builder = ServerConfig::builder_with_provider(provider.clone())
        .with_protocol_versions(options.policy.protocol_versions())
        .context("configuring TLS protocol versions")?;

    let config = if let Some(ca_path) = options.client_ca_cert_path {
        let ca_pem = std::fs::read(ca_path)
            .with_context(|| format!("reading client CA cert: {}", ca_path.display()))?;
        let ca_certs = certs(&mut ca_pem.as_slice())
            .collect::<Result<Vec<_>, _>>()
            .context("parsing client CA certificate PEM")?;
        let mut client_roots = RootCertStore::empty();
        for cert in ca_certs {
            client_roots
                .add(cert)
                .context("adding client CA certificate to root store")?;
        }
        if client_roots.is_empty() {
            anyhow::bail!(
                "client CA certificate store is empty after parsing {}; \
                 ensure the file contains at least one valid PEM certificate",
                ca_path.display()
            );
        }
        let verifier = rustls::server::WebPkiClientVerifier::builder_with_provider(
            Arc::new(client_roots),
            provider,
        )
        .build()
        .context("building client certificate verifier")?;
        builder
            .with_client_cert_verifier(verifier)
            .with_cert_resolver(resolver)
    } else {
        builder.with_no_client_auth().with_cert_resolver(resolver)
    };
    options.policy.check_config(config.fips(), "server")?;

    Ok(config)
}

/// TLS handshake timeout, configurable via `DYN_TCP_TLS_HANDSHAKE_TIMEOUT_SECS` (default: 3s).
pub fn handshake_timeout() -> std::time::Duration {
    use crate::config::environment_names::tcp_response_stream::tls as env;
    let secs = std::env::var(env::DYN_TCP_TLS_HANDSHAKE_TIMEOUT_SECS)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(3);
    std::time::Duration::from_secs(secs)
}

/// Build a rustls `ServerConfig` from PEM certificate and key files.
///
/// The certificate is served through a `ReloadingCertifiedKey`, so a rotated
/// cert/key on disk (in-place rewrite or an atomic symlink swap) is picked up
/// automatically on the next handshake without restarting the process. The
/// initial load is validated eagerly: an invalid cert/key path
/// fails here rather than starting a server that cannot serve TLS.
///
/// When `client_ca_cert_path` is `Some`, the server requires clients to present
/// a certificate signed by that CA (mutual TLS); an unauthenticated client is
/// rejected at the handshake. When `None`, client certificates are not
/// requested.
///
/// The [`TlsPolicy`] comes from the environment (see [`TlsPolicy::from_env`]).
pub fn server_tls_config(
    cert_path: &Path,
    key_path: &Path,
    client_ca_cert_path: Option<&Path>,
) -> Result<ServerConfig> {
    server_tls_config_with_options(ServerTlsOptions {
        cert_source: ServerCertSource::Files {
            cert_path,
            key_path,
        },
        client_ca_cert_path,
        policy: TlsPolicy::from_env(),
    })
}

/// Build a server `ServerConfig` for a TCP plane from optional cert/key/client-CA
/// paths, with the validation and misconfiguration diagnostics shared by the
/// request-plane and response-stream servers. `plane` labels the log lines
/// (e.g. `"TCP request plane"` / `"TCP server"`).
///
/// Returns `Ok(None)` for the plaintext case and fails closed on partial or
/// invalid configuration (cert without key, a client CA without a server
/// cert/key). When a client CA is supplied, the resulting config enforces mTLS.
///
/// The [`TlsPolicy`] comes from the environment (see [`TlsPolicy::from_env`]).
pub fn server_tls_acceptor_config(
    plane: &str,
    cert: Option<&Path>,
    key: Option<&Path>,
    client_ca: Option<&Path>,
) -> Result<Option<ServerConfig>> {
    server_tls_acceptor_config_with_policy(plane, cert, key, client_ca, TlsPolicy::from_env())
}

/// [`server_tls_acceptor_config`] with an explicit [`TlsPolicy`]. In a `fips`
/// build, FIPS mode, or confidential mode there is no plaintext case: a missing
/// cert/key is an error.
pub fn server_tls_acceptor_config_with_policy(
    plane: &str,
    cert: Option<&Path>,
    key: Option<&Path>,
    client_ca: Option<&Path>,
    policy: TlsPolicy,
) -> Result<Option<ServerConfig>> {
    use crate::config::environment_names::tcp_response_stream::tls as env;
    match (cert, key) {
        (Some(cert_path), Some(key_path)) => {
            let config = server_tls_config_with_options(ServerTlsOptions {
                cert_source: ServerCertSource::Files {
                    cert_path,
                    key_path,
                },
                client_ca_cert_path: client_ca,
                policy,
            })
            .with_context(|| format!("building {plane} TLS config from cert/key/client CA"))?;
            if client_ca.is_some() {
                tracing::info!(
                    plane,
                    "TLS enabled with mutual authentication (client certificates required)"
                );
                // Every component also dials peers as a client. Enforcing client
                // certs here while presenting no identity of our own means our
                // outbound handshakes to other mTLS peers would fail.
                let has_client_identity = std::env::var(env::DYN_TCP_TLS_CLIENT_CERT_PATH).is_ok()
                    && std::env::var(env::DYN_TCP_TLS_CLIENT_KEY_PATH).is_ok();
                if !has_client_identity {
                    tracing::warn!(
                        plane,
                        client_ca_var = env::DYN_TCP_TLS_CLIENT_CA_CERT_PATH,
                        client_cert_var = env::DYN_TCP_TLS_CLIENT_CERT_PATH,
                        client_key_var = env::DYN_TCP_TLS_CLIENT_KEY_PATH,
                        "server enforces client certificates but no client identity is configured; outbound connections to peers that also enforce mTLS will fail the handshake",
                    );
                }
            } else {
                tracing::info!(plane, "TLS enabled");
            }
            // Applies to both TLS and mTLS: if the client side has no way to
            // verify this server, peers dialing it fail the handshake with an
            // opaque error.
            let client_trust_set = std::env::var(env::DYN_TCP_TLS_CA_CERT_PATH).is_ok()
                || crate::config::env_is_truthy(env::DYN_TCP_TLS_INSECURE);
            if !client_trust_set {
                tracing::warn!(
                    plane,
                    ca_var = env::DYN_TCP_TLS_CA_CERT_PATH,
                    insecure_var = env::DYN_TCP_TLS_INSECURE,
                    "server has TLS enabled but no client trust is configured; peers cannot verify this server",
                );
            }
            Ok(Some(config))
        }
        (Some(_), None) | (None, Some(_)) => anyhow::bail!(
            "both {} and {} must be set to enable {plane} TLS",
            env::DYN_TCP_TLS_CERT_PATH,
            env::DYN_TCP_TLS_KEY_PATH,
        ),
        (None, None) if client_ca.is_some() => anyhow::bail!(
            "{} requires {} and {} to also be set",
            env::DYN_TCP_TLS_CLIENT_CA_CERT_PATH,
            env::DYN_TCP_TLS_CERT_PATH,
            env::DYN_TCP_TLS_KEY_PATH,
        ),
        (None, None) if policy.tls13_only() => anyhow::bail!(
            "{plane} would serve plaintext, which FIPS/confidential mode forbids; set {} and {}",
            env::DYN_TCP_TLS_CERT_PATH,
            env::DYN_TCP_TLS_KEY_PATH,
        ),
        (None, None) => {
            let client_trust_set = std::env::var(env::DYN_TCP_TLS_CA_CERT_PATH).is_ok()
                || crate::config::env_is_truthy(env::DYN_TCP_TLS_INSECURE);
            if client_trust_set {
                tracing::warn!(
                    plane,
                    cert_var = env::DYN_TCP_TLS_CERT_PATH,
                    key_var = env::DYN_TCP_TLS_KEY_PATH,
                    "server is running in plaintext but client TLS env vars are set; set the server cert/key to enable TLS, or unset the client vars",
                );
            }
            Ok(None)
        }
    }
}

/// Build a rustls `ClientConfig` for outbound TLS connections.
///
/// - `ca_cert_path`: trust this CA for verifying the server certificate.
///   When `None`, the root store is empty — supply a CA cert or use `insecure`.
/// - `insecure`: skip certificate verification entirely. **Dev/test only.**
/// - `client_cert_path` + `client_key_path`: when both are `Some`, the client
///   presents this certificate to the server (mutual TLS). The identity is
///   served through a `ReloadingCertifiedKey`, so a rotated client cert/key on
///   disk is picked up without a process restart. Both must be set together.
///
/// The [`TlsPolicy`] comes from the environment (see [`TlsPolicy::from_env`]).
pub fn client_tls_config(
    ca_cert_path: Option<&Path>,
    insecure: bool,
    client_cert_path: Option<&Path>,
    client_key_path: Option<&Path>,
) -> Result<ClientConfig> {
    client_tls_config_with_policy(
        ca_cert_path,
        insecure,
        client_cert_path,
        client_key_path,
        TlsPolicy::from_env(),
    )
}

/// [`client_tls_config`] with an explicit [`TlsPolicy`].
pub fn client_tls_config_with_policy(
    ca_cert_path: Option<&Path>,
    insecure: bool,
    client_cert_path: Option<&Path>,
    client_key_path: Option<&Path>,
    policy: TlsPolicy,
) -> Result<ClientConfig> {
    if client_cert_path.is_some() != client_key_path.is_some() {
        anyhow::bail!("client cert and key paths must both be set or both be unset");
    }
    if insecure && policy.tls13_only() {
        anyhow::bail!(
            "insecure TLS certificate verification is forbidden under FIPS/confidential mode"
        );
    }

    let provider = crypto_provider();
    policy.check_provider(&provider)?;

    let builder = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(policy.protocol_versions())
        .context("configuring TLS protocol versions")?;

    let builder = if insecure {
        tracing::info!("TLS: certificate verification disabled (insecure mode)");
        builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(NoVerifier))
    } else {
        let mut root_store = RootCertStore::empty();
        if let Some(ca_path) = ca_cert_path {
            let ca_pem = std::fs::read(ca_path)
                .with_context(|| format!("reading CA cert: {}", ca_path.display()))?;
            let ca_certs = certs(&mut ca_pem.as_slice())
                .collect::<Result<Vec<_>, _>>()
                .context("parsing CA certificate PEM")?;
            for cert in ca_certs {
                root_store
                    .add(cert)
                    .context("adding CA certificate to root store")?;
            }
            if root_store.is_empty() {
                anyhow::bail!(
                    "CA certificate store is empty after parsing {}; \
                     ensure the file contains at least one valid PEM certificate",
                    ca_path.display()
                );
            }
        }
        // When no CA cert is provided, the root store is empty — the caller must
        // supply a CA cert or use `insecure = true`. This is intentional: in
        // cluster deployments, certs are issued by an internal CA and system roots
        // are not relevant.
        builder.with_root_certificates(root_store)
    };

    let config = match (client_cert_path, client_key_path) {
        (Some(cp), Some(kp)) => {
            builder.with_client_cert_resolver(Arc::new(ReloadingCertifiedKey::new(cp, kp)?))
        }
        _ => builder.with_no_client_auth(),
    };
    policy.check_config(config.fips(), "client")?;

    Ok(config)
}

/// Load a leaf certificate chain + private key from PEM bytes into a rustls
/// [`CertifiedKey`], validating that the certificate and key match.
fn load_certified_key(cert_pem: &[u8], key_pem: &[u8]) -> Result<CertifiedKey> {
    let mut cert_reader = cert_pem;
    let cert_chain = certs(&mut cert_reader)
        .collect::<Result<Vec<_>, _>>()
        .context("parsing certificate PEM")?;
    if cert_chain.is_empty() {
        anyhow::bail!("no certificates found in PEM");
    }

    let mut key_reader = key_pem;
    let key = private_key(&mut key_reader)
        .context("parsing private key PEM")?
        .context("no private key found in PEM")?;
    let signing_key = load_signing_key(&key)?;

    let certified_key = CertifiedKey::new(cert_chain, signing_key);
    certified_key
        .keys_match()
        .context("TLS certificate and private key do not match")?;
    Ok(certified_key)
}

/// Content fingerprint of a loaded identity. Change is detected by hashing the
/// file *contents* (blake3) rather than mtime, so atomic symlink swaps (where a
/// mounted directory of certs is rotated by relinking) are handled reliably.
#[derive(Debug, Eq, PartialEq)]
struct IdentityFingerprint {
    content_hash: [u8; 32],
}

impl IdentityFingerprint {
    fn from_loaded(cert_pem: &[u8], key_pem: &[u8]) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(cert_pem);
        hasher.update(&[0]); // domain separator between cert and key
        hasher.update(key_pem);
        Self {
            content_hash: *hasher.finalize().as_bytes(),
        }
    }
}

struct LoadedIdentity {
    fingerprint: IdentityFingerprint,
    certified_key: Arc<CertifiedKey>,
}

/// Shared reloadable identity. The current identity lives in an [`ArcSwap`]
/// read lock-free on the handshake path; a background thread owns the filesystem
/// reads and swaps in a new identity when the on-disk contents change.
struct ReloadingState {
    cert_path: PathBuf,
    key_path: PathBuf,
    current: ArcSwap<CertifiedKey>,
    /// Fingerprint of the last successfully loaded identity. Only the background
    /// reloader (and tests) touch this, so it never contends with handshakes.
    fingerprint: Mutex<IdentityFingerprint>,
}

impl ReloadingState {
    fn load(cert_path: &Path, key_path: &Path) -> Result<LoadedIdentity> {
        let cert_pem = std::fs::read(cert_path)
            .with_context(|| format!("reading cert: {}", cert_path.display()))?;
        let key_pem = std::fs::read(key_path)
            .with_context(|| format!("reading key: {}", key_path.display()))?;
        let certified_key = load_certified_key(&cert_pem, &key_pem)?;
        let fingerprint = IdentityFingerprint::from_loaded(&cert_pem, &key_pem);
        Ok(LoadedIdentity {
            fingerprint,
            certified_key: Arc::new(certified_key),
        })
    }

    /// Re-read the identity from disk and swap it in if the contents changed.
    /// Runs off the handshake path (background thread / tests). A failed read
    /// leaves the last valid identity in place and propagates the error so the
    /// caller can back off.
    fn refresh(&self) -> Result<()> {
        let reloaded = Self::load(&self.cert_path, &self.key_path)?;
        let mut fingerprint = self
            .fingerprint
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if *fingerprint != reloaded.fingerprint {
            let cert_count = reloaded.certified_key.cert.len();
            self.current.store(reloaded.certified_key);
            *fingerprint = reloaded.fingerprint;
            tracing::info!(
                cert_path = %self.cert_path.display(),
                cert_count,
                "Reloaded rotated TLS certificate and key from disk"
            );
        }
        Ok(())
    }

    /// Spawn a background thread that periodically refreshes the identity. It
    /// holds only a `Weak` reference, so it exits once the resolver is dropped.
    /// A plain OS thread (not a Tokio task) keeps the filesystem reads off every
    /// async runtime worker and avoids depending on a runtime being present when
    /// the resolver is built.
    fn spawn_reloader(state: &Arc<Self>) {
        let weak = Arc::downgrade(state);
        let spawned = std::thread::Builder::new()
            .name("tls-cert-reloader".to_string())
            .spawn(move || {
                let mut interval = ReloadingCertifiedKey::RELOAD_CHECK_INTERVAL;
                let mut consecutive_failures: u32 = 0;
                loop {
                    std::thread::sleep(interval);
                    let Some(state) = weak.upgrade() else {
                        break; // resolver dropped; stop reloading
                    };
                    match state.refresh() {
                        Ok(()) => {
                            if consecutive_failures > 0 {
                                tracing::info!(
                                    cert_path = %state.cert_path.display(),
                                    failed_attempts = consecutive_failures,
                                    "Recovered: reloaded TLS certificate after earlier failures"
                                );
                            }
                            consecutive_failures = 0;
                            interval = ReloadingCertifiedKey::RELOAD_CHECK_INTERVAL;
                        }
                        Err(error) => {
                            consecutive_failures = consecutive_failures.saturating_add(1);
                            // Exponential backoff from FAILURE_RETRY_INTERVAL, capped
                            // at the normal check interval, so a persistently broken
                            // file doesn't hammer the filesystem or the logs.
                            let backoff = 2u32.saturating_pow((consecutive_failures - 1).min(16));
                            interval = (ReloadingCertifiedKey::FAILURE_RETRY_INTERVAL * backoff)
                                .min(ReloadingCertifiedKey::RELOAD_CHECK_INTERVAL);
                            // Warn once when the failure begins; drop to debug while
                            // it persists so a permanently broken file isn't logged
                            // on every retry.
                            if consecutive_failures == 1 {
                                tracing::warn!(
                                    cert_path = %state.cert_path.display(),
                                    error = %format!("{error:#}"),
                                    "Failed to reload rotated TLS certificate; keeping the last valid identity"
                                );
                            } else {
                                tracing::debug!(
                                    cert_path = %state.cert_path.display(),
                                    error = %format!("{error:#}"),
                                    attempt = consecutive_failures,
                                    "TLS certificate reload still failing; retrying with backoff"
                                );
                            }
                        }
                    }
                }
            });
        if let Err(error) = spawned {
            tracing::warn!(
                error = %error,
                "Failed to spawn TLS certificate reloader thread; certificate hot-reload is disabled for this identity"
            );
        }
    }
}

/// A rustls certificate resolver whose served identity is refreshed from disk by
/// a background thread, so a rotated cert/key (in-place rewrite or atomic
/// symlink swap) is picked up without a process restart.
///
/// `resolve()` only reads the current identity from an [`ArcSwap`] — it performs
/// no filesystem I/O and never blocks, so it is safe to call from the
/// `tokio-rustls` handshake poll. A failed reload keeps the last valid identity.
///
/// The same type serves as both a [`ResolvesServerCert`] (server leaf cert) and
/// a [`rustls::client::ResolvesClientCert`] (mTLS client identity).
pub(crate) struct ReloadingCertifiedKey {
    state: Arc<ReloadingState>,
}

impl fmt::Debug for ReloadingCertifiedKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReloadingCertifiedKey")
            .field("cert_path", &self.state.cert_path)
            .field("key_path", &self.state.key_path)
            .finish_non_exhaustive()
    }
}

impl ReloadingCertifiedKey {
    const RELOAD_CHECK_INTERVAL: Duration = Duration::from_secs(30);
    const FAILURE_RETRY_INTERVAL: Duration = Duration::from_secs(1);

    fn new(cert_path: &Path, key_path: &Path) -> Result<Self> {
        let loaded = ReloadingState::load(cert_path, key_path)?;
        let state = Arc::new(ReloadingState {
            cert_path: cert_path.to_path_buf(),
            key_path: key_path.to_path_buf(),
            current: ArcSwap::from(loaded.certified_key),
            fingerprint: Mutex::new(loaded.fingerprint),
        });
        ReloadingState::spawn_reloader(&state);
        Ok(Self { state })
    }

    fn resolve_key(&self) -> Arc<CertifiedKey> {
        self.state.current.load_full()
    }

    /// Test-only: perform one synchronous reload cycle (what the background
    /// thread does on each tick) so tests can drive rotation deterministically.
    #[cfg(test)]
    fn reload_now(&self) -> Result<()> {
        self.state.refresh()
    }
}

impl ResolvesServerCert for ReloadingCertifiedKey {
    fn resolve(&self, _client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(self.resolve_key())
    }
}

impl rustls::client::ResolvesClientCert for ReloadingCertifiedKey {
    fn resolve(
        &self,
        _root_hint_subjects: &[&[u8]],
        _sigschemes: &[SignatureScheme],
    ) -> Option<Arc<CertifiedKey>> {
        Some(self.resolve_key())
    }

    fn has_certs(&self) -> bool {
        true
    }
}

#[cfg(test)]
pub(crate) mod test_certs {
    use std::io::Write;

    use rcgen::{
        BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, KeyPair,
    };
    use tempfile::NamedTempFile;

    pub(crate) type IdentityFiles = (NamedTempFile, NamedTempFile);
    pub(crate) type MtlsChainFiles = (
        NamedTempFile,
        NamedTempFile,
        NamedTempFile,
        NamedTempFile,
        NamedTempFile,
    );

    fn write_pem(contents: &str) -> NamedTempFile {
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(contents.as_bytes()).unwrap();
        file
    }

    pub(crate) fn self_signed_pem() -> (String, String) {
        let key_pair = KeyPair::generate().unwrap();
        let cert = CertificateParams::new(vec!["localhost".to_string()])
            .unwrap()
            .self_signed(&key_pair)
            .unwrap();
        (cert.pem(), key_pair.serialize_pem())
    }

    pub(crate) fn self_signed_pair() -> IdentityFiles {
        let (cert, key) = self_signed_pem();
        (write_pem(&cert), write_pem(&key))
    }

    pub(crate) fn mtls_chain() -> MtlsChainFiles {
        let ca_key = KeyPair::generate().unwrap();
        let mut ca_params = CertificateParams::new(Vec::new()).unwrap();
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        ca_params
            .distinguished_name
            .push(DnType::CommonName, "Dynamo Test CA");
        let ca_cert = ca_params.self_signed(&ca_key).unwrap();

        let server_key = KeyPair::generate().unwrap();
        let mut server_params = CertificateParams::new(vec!["localhost".to_string()]).unwrap();
        server_params
            .extended_key_usages
            .push(ExtendedKeyUsagePurpose::ServerAuth);
        let server_cert = server_params
            .signed_by(&server_key, &ca_cert, &ca_key)
            .unwrap();

        let client_key = KeyPair::generate().unwrap();
        let mut client_params = CertificateParams::new(vec!["dynamo-client".to_string()]).unwrap();
        client_params
            .extended_key_usages
            .push(ExtendedKeyUsagePurpose::ClientAuth);
        let client_cert = client_params
            .signed_by(&client_key, &ca_cert, &ca_key)
            .unwrap();

        (
            write_pem(&ca_cert.pem()),
            write_pem(&server_cert.pem()),
            write_pem(&server_key.serialize_pem()),
            write_pem(&client_cert.pem()),
            write_pem(&client_key.serialize_pem()),
        )
    }
}

/// Certificate verifier that accepts any certificate.
/// **Only for development/testing. Never use in production.**
#[derive(Debug)]
struct NoVerifier;

impl rustls::client::danger::ServerCertVerifier for NoVerifier {
    fn verify_server_cert(
        &self,
        _end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> std::result::Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &rustls::pki_types::CertificateDer<'_>,
        _dss: &rustls::DigitallySignedStruct,
    ) -> std::result::Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        Ok(rustls::client::danger::HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &rustls::pki_types::CertificateDer<'_>,
        _dss: &rustls::DigitallySignedStruct,
    ) -> std::result::Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        Ok(rustls::client::danger::HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        crypto_provider()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    #[test]
    fn server_config_roundtrip() {
        let (cert, key) = test_certs::self_signed_pair();
        server_tls_config(cert.path(), key.path(), None).unwrap();
    }

    #[test]
    fn server_config_with_mtls() {
        // A client CA turns on client-certificate verification (mTLS).
        let (cert, key) = test_certs::self_signed_pair();
        server_tls_config(cert.path(), key.path(), Some(cert.path())).unwrap();
    }

    #[test]
    fn server_config_mtls_empty_client_ca_errors() {
        let (cert, key) = test_certs::self_signed_pair();
        let empty = NamedTempFile::new().unwrap();
        assert!(
            server_tls_config(cert.path(), key.path(), Some(empty.path()))
                .unwrap_err()
                .to_string()
                .contains("client CA certificate store is empty")
        );
    }

    #[test]
    fn server_config_bad_paths() {
        let missing = std::path::Path::new("/nonexistent/x.pem");
        assert!(
            server_tls_config(missing, missing, None)
                .unwrap_err()
                .to_string()
                .contains("reading cert")
        );
        let (cert, _) = test_certs::self_signed_pair();
        assert!(
            server_tls_config(cert.path(), missing, None)
                .unwrap_err()
                .to_string()
                .contains("reading key")
        );
    }

    #[test]
    fn certified_key_reloads_rotated_files() {
        let (cert1, key1) = test_certs::self_signed_pem();
        let cert_file = NamedTempFile::new().unwrap();
        let key_file = NamedTempFile::new().unwrap();
        std::fs::write(cert_file.path(), &cert1).unwrap();
        std::fs::write(key_file.path(), &key1).unwrap();

        let resolver = ReloadingCertifiedKey::new(cert_file.path(), key_file.path()).unwrap();
        let before = resolver.resolve_key().cert[0].clone();

        // Rotate the file contents in place and force a re-check.
        let (cert2, key2) = test_certs::self_signed_pem();
        std::fs::write(cert_file.path(), &cert2).unwrap();
        std::fs::write(key_file.path(), &key2).unwrap();
        resolver.reload_now().unwrap();

        let after = resolver.resolve_key().cert[0].clone();
        assert_ne!(
            before, after,
            "resolver should serve the rotated certificate after the contents change"
        );
    }

    #[test]
    fn certified_key_reloads_symlinked_generation() {
        use std::os::unix::fs::symlink;

        // Mimic a symlink-based cert rotation: the mounted paths are symlinks
        // into a per-generation directory, rotated by an atomic rename over the
        // link.
        let dir = tempfile::tempdir().unwrap();
        let (c1, k1) = test_certs::self_signed_pem();
        let gen1 = dir.path().join("gen1");
        std::fs::create_dir(&gen1).unwrap();
        std::fs::write(gen1.join("tls.crt"), &c1).unwrap();
        std::fs::write(gen1.join("tls.key"), &k1).unwrap();

        let cert_link = dir.path().join("tls.crt");
        let key_link = dir.path().join("tls.key");
        symlink(gen1.join("tls.crt"), &cert_link).unwrap();
        symlink(gen1.join("tls.key"), &key_link).unwrap();

        let resolver = ReloadingCertifiedKey::new(&cert_link, &key_link).unwrap();
        let before = resolver.resolve_key().cert[0].clone();

        let (c2, k2) = test_certs::self_signed_pem();
        let gen2 = dir.path().join("gen2");
        std::fs::create_dir(&gen2).unwrap();
        std::fs::write(gen2.join("tls.crt"), &c2).unwrap();
        std::fs::write(gen2.join("tls.key"), &k2).unwrap();
        // Atomic symlink swap: create new links then rename over the live ones.
        let cert_tmp = dir.path().join("tls.crt.tmp");
        let key_tmp = dir.path().join("tls.key.tmp");
        symlink(gen2.join("tls.crt"), &cert_tmp).unwrap();
        symlink(gen2.join("tls.key"), &key_tmp).unwrap();
        std::fs::rename(&cert_tmp, &cert_link).unwrap();
        std::fs::rename(&key_tmp, &key_link).unwrap();
        resolver.reload_now().unwrap();

        let after = resolver.resolve_key().cert[0].clone();
        assert_ne!(
            before, after,
            "resolver should follow the swapped symlink to the new generation"
        );
    }

    #[test]
    fn certified_key_keeps_previous_on_corrupt_reload() {
        let (c1, k1) = test_certs::self_signed_pem();
        let cert_file = NamedTempFile::new().unwrap();
        let key_file = NamedTempFile::new().unwrap();
        std::fs::write(cert_file.path(), &c1).unwrap();
        std::fs::write(key_file.path(), &k1).unwrap();
        let resolver = ReloadingCertifiedKey::new(cert_file.path(), key_file.path()).unwrap();
        let before = resolver.resolve_key().cert[0].clone();

        // Simulate a partial write mid-rotation.
        std::fs::write(cert_file.path(), b"not a valid pem").unwrap();
        let reload_result = resolver.reload_now();

        assert!(
            reload_result.is_err(),
            "a corrupt reload should surface an error to the caller"
        );
        let after = resolver.resolve_key().cert[0].clone();
        assert_eq!(
            before, after,
            "a failed reload must keep serving the previously loaded certificate"
        );
    }

    #[cfg(not(feature = "fips"))]
    #[test]
    fn client_config_insecure() {
        client_tls_config(None, true, None, None).unwrap();
    }

    #[test]
    fn client_config_with_ca() {
        let (cert, _) = test_certs::self_signed_pair();
        client_tls_config(Some(cert.path()), false, None, None).unwrap();
    }

    #[test]
    fn client_config_with_mtls() {
        // A client cert/key pair is presented as the client identity (mTLS).
        let (cert, key) = test_certs::self_signed_pair();
        client_tls_config(
            Some(cert.path()),
            false,
            Some(cert.path()),
            Some(key.path()),
        )
        .unwrap();
    }

    #[cfg(not(feature = "fips"))]
    #[test]
    fn client_config_mtls_insecure() {
        // Client identity is also honored in insecure (no server verification) mode.
        let (cert, key) = test_certs::self_signed_pair();
        client_tls_config(None, true, Some(cert.path()), Some(key.path())).unwrap();
    }

    #[test]
    fn client_config_partial_mtls_errors() {
        // Cert without key (or vice versa) is rejected.
        let (cert, _) = test_certs::self_signed_pair();
        assert!(client_tls_config(Some(cert.path()), false, Some(cert.path()), None).is_err());
    }

    #[test]
    fn client_config_empty_ca_errors() {
        let empty = NamedTempFile::new().unwrap();
        assert!(
            client_tls_config(Some(empty.path()), false, None, None)
                .unwrap_err()
                .to_string()
                .contains("CA certificate store is empty")
        );
    }

    #[test]
    fn client_config_missing_ca_errors() {
        assert!(
            client_tls_config(
                Some(std::path::Path::new("/nonexistent/ca.pem")),
                false,
                None,
                None
            )
            .unwrap_err()
            .to_string()
            .contains("reading CA cert")
        );
    }

    /// Drive one in-memory handshake; returns the negotiated protocol version.
    fn handshake(
        server: ServerConfig,
        client: ClientConfig,
    ) -> std::result::Result<rustls::ProtocolVersion, rustls::Error> {
        let mut server = rustls::ServerConnection::new(Arc::new(server)).unwrap();
        let name = rustls::pki_types::ServerName::try_from("localhost").unwrap();
        let mut client = rustls::ClientConnection::new(Arc::new(client), name).unwrap();
        for _ in 0..16 {
            let mut buf = Vec::new();
            while client.wants_write() {
                client.write_tls(&mut buf).unwrap();
            }
            if !buf.is_empty() {
                server.read_tls(&mut buf.as_slice()).unwrap();
                server.process_new_packets()?;
            }
            let mut buf = Vec::new();
            while server.wants_write() {
                server.write_tls(&mut buf).unwrap();
            }
            if !buf.is_empty() {
                client.read_tls(&mut buf.as_slice()).unwrap();
                client.process_new_packets()?;
            }
            if !client.is_handshaking() && !server.is_handshaking() {
                return Ok(client.protocol_version().unwrap());
            }
        }
        panic!("handshake did not complete");
    }

    #[derive(Debug)]
    struct InMemoryResolver(Arc<CertifiedKey>);

    impl ResolvesServerCert for InMemoryResolver {
        fn resolve(&self, _client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
            Some(self.0.clone())
        }
    }

    fn in_memory_resolver() -> (Arc<dyn ResolvesServerCert>, NamedTempFile) {
        let (cert_pem, key_pem) = test_certs::self_signed_pem();
        let key = Arc::new(load_certified_key(cert_pem.as_bytes(), key_pem.as_bytes()).unwrap());
        let mut ca = NamedTempFile::new().unwrap();
        std::io::Write::write_all(&mut ca, cert_pem.as_bytes()).unwrap();
        (Arc::new(InMemoryResolver(key)), ca)
    }

    fn tls12_only_client(ca: &Path) -> ClientConfig {
        let ca_pem = std::fs::read(ca).unwrap();
        let mut roots = RootCertStore::empty();
        for cert in certs(&mut ca_pem.as_slice()) {
            roots.add(cert.unwrap()).unwrap();
        }
        ClientConfig::builder_with_provider(crypto_provider())
            .with_protocol_versions(&[&rustls::version::TLS12])
            .unwrap()
            .with_root_certificates(roots)
            .with_no_client_auth()
    }

    const CONFIDENTIAL: TlsPolicy = TlsPolicy {
        fips_mode: false,
        confidential_mode: true,
        allow_unvalidated_dev: false,
    };
    const FIPS_DEV: TlsPolicy = TlsPolicy {
        fips_mode: true,
        confidential_mode: false,
        allow_unvalidated_dev: true,
    };

    #[cfg(not(feature = "fips"))]
    #[test]
    fn default_policy_offers_tls12_outside_a_fips_build() {
        assert!(!TlsPolicy::default().tls13_only());
        assert_eq!(TlsPolicy::default().protocol_versions().len(), 2);
    }

    #[cfg(feature = "fips")]
    #[test]
    fn fips_build_default_policy_is_tls13_only() {
        let policy = TlsPolicy::default();
        assert!(policy.tls13_only());
        let versions = policy.protocol_versions();
        assert_eq!(versions.len(), 1);
        assert_eq!(versions[0].version, rustls::ProtocolVersion::TLSv1_3);
    }

    #[cfg(feature = "fips")]
    #[test]
    fn fips_build_refuses_plaintext_and_insecure_with_runtime_flags_off() {
        let policy = TlsPolicy::default();
        assert!(!policy.fips_mode && !policy.confidential_mode);

        let err = server_tls_acceptor_config_with_policy("test plane", None, None, None, policy)
            .unwrap_err();
        assert!(err.to_string().contains("plaintext"), "{err}");

        let err = client_tls_config_with_policy(None, true, None, None, policy).unwrap_err();
        assert!(
            err.to_string()
                .contains("insecure TLS certificate verification is forbidden"),
            "{err}"
        );
        let (cert, key) = test_certs::self_signed_pair();
        let err =
            client_tls_config_with_policy(None, true, Some(cert.path()), Some(key.path()), policy)
                .unwrap_err();
        assert!(
            err.to_string()
                .contains("insecure TLS certificate verification is forbidden"),
            "{err}"
        );
    }

    #[test]
    fn completed_config_fips_check_fails_closed() {
        // (required, config_is_fips) -> ok?
        let cases = [
            ((true, true), true),
            ((true, false), false),
            ((false, true), true),
            ((false, false), true),
        ];
        for ((required, config_is_fips), ok) in cases {
            let result = TlsPolicy::check_config_fips(required, config_is_fips, "server");
            assert_eq!(
                result.is_ok(),
                ok,
                "required={required} config_is_fips={config_is_fips}: {result:?}"
            );
        }
        let strict = TlsPolicy {
            fips_mode: true,
            confidential_mode: false,
            allow_unvalidated_dev: false,
        };
        assert!(strict.requires_fips_config());
        assert_eq!(FIPS_DEV.requires_fips_config(), cfg!(feature = "fips"));
        assert_eq!(CONFIDENTIAL.requires_fips_config(), cfg!(feature = "fips"));
        assert_eq!(
            TlsPolicy::default().requires_fips_config(),
            cfg!(feature = "fips")
        );
    }

    #[test]
    fn tls_policy_versions() {
        for policy in [CONFIDENTIAL, FIPS_DEV] {
            assert!(policy.tls13_only());
            let versions = policy.protocol_versions();
            assert_eq!(versions.len(), 1);
            assert_eq!(versions[0].version, rustls::ProtocolVersion::TLSv1_3);
        }
    }

    #[test]
    fn tls_policy_fips_provider_check_fails_closed() {
        // (provider_is_fips, fips_build, fips_mode, allow_dev) -> ok?
        let cases = [
            ((true, true, true, false), true),
            ((true, false, true, false), true),
            ((false, false, false, false), true),
            ((false, false, true, true), true),
            ((false, false, true, false), false),
            ((false, true, false, false), false),
            ((false, true, true, true), false),
        ];
        for ((provider_is_fips, fips_build, fips_mode, allow_dev), ok) in cases {
            let result =
                TlsPolicy::check_provider_fips(provider_is_fips, fips_build, fips_mode, allow_dev);
            assert_eq!(
                result.is_ok(),
                ok,
                "provider_is_fips={provider_is_fips} fips_build={fips_build} \
                 fips_mode={fips_mode} allow_dev={allow_dev}: {result:?}"
            );
        }
    }

    #[test]
    fn fips_mode_without_dev_override_refuses_server_and_client_configs() {
        if cfg!(feature = "fips") || crypto_provider().fips() {
            return;
        }
        let strict = TlsPolicy {
            fips_mode: true,
            confidential_mode: false,
            allow_unvalidated_dev: false,
        };
        let (cert, key) = test_certs::self_signed_pair();
        let err = server_tls_config_with_options(ServerTlsOptions {
            cert_source: ServerCertSource::Files {
                cert_path: cert.path(),
                key_path: key.path(),
            },
            client_ca_cert_path: None,
            policy: strict,
        })
        .unwrap_err();
        assert!(err.to_string().contains("DYN_FIPS_MODE"), "{err}");
        assert!(
            client_tls_config_with_policy(Some(cert.path()), false, None, None, strict).is_err()
        );
    }

    #[cfg(feature = "fips")]
    #[test]
    fn fips_build_links_a_validated_provider() {
        let provider = crypto_provider();
        assert!(
            provider.fips(),
            "a `fips` build must link the FIPS 140-3 validated AWS-LC module"
        );
        let strict = TlsPolicy {
            fips_mode: true,
            confidential_mode: true,
            allow_unvalidated_dev: false,
        };
        let result = strict.check_provider(&provider);
        assert!(result.is_ok(), "{result:?}");

        let (resolver, ca) = in_memory_resolver();
        let server = server_tls_config_with_options(ServerTlsOptions {
            cert_source: ServerCertSource::Resolver(resolver),
            client_ca_cert_path: None,
            policy: strict,
        })
        .unwrap();
        let client =
            client_tls_config_with_policy(Some(ca.path()), false, None, None, strict).unwrap();
        assert!(server.fips(), "the completed ServerConfig must report FIPS");
        assert!(client.fips(), "the completed ClientConfig must report FIPS");
        assert_eq!(
            handshake(server, client).unwrap(),
            rustls::ProtocolVersion::TLSv1_3
        );
    }

    #[test]
    fn in_memory_resolver_serves_tls13() {
        let (resolver, ca) = in_memory_resolver();
        let server = server_tls_config_with_options(ServerTlsOptions {
            cert_source: ServerCertSource::Resolver(resolver),
            client_ca_cert_path: None,
            policy: CONFIDENTIAL,
        })
        .unwrap();
        let client =
            client_tls_config_with_policy(Some(ca.path()), false, None, None, TlsPolicy::default())
                .unwrap();
        assert_eq!(
            handshake(server, client).unwrap(),
            rustls::ProtocolVersion::TLSv1_3
        );
    }

    #[test]
    fn confidential_and_fips_policies_reject_tls12_clients() {
        for policy in [CONFIDENTIAL, FIPS_DEV] {
            let (resolver, ca) = in_memory_resolver();
            let server = server_tls_config_with_options(ServerTlsOptions {
                cert_source: ServerCertSource::Resolver(resolver),
                client_ca_cert_path: None,
                policy,
            })
            .unwrap();
            assert!(
                handshake(server, tls12_only_client(ca.path())).is_err(),
                "{policy:?} accepted a TLS 1.2 client"
            );
        }
    }

    #[cfg(not(feature = "fips"))]
    #[test]
    fn default_policy_still_accepts_tls12_clients() {
        let (resolver, ca) = in_memory_resolver();
        let server = server_tls_config_with_options(ServerTlsOptions {
            cert_source: ServerCertSource::Resolver(resolver),
            client_ca_cert_path: None,
            policy: TlsPolicy::default(),
        })
        .unwrap();
        assert_eq!(
            handshake(server, tls12_only_client(ca.path())).unwrap(),
            rustls::ProtocolVersion::TLSv1_2
        );
    }

    #[test]
    fn confidential_client_policy_offers_only_tls13() {
        // The client trusts the CA of the TLS 1.2 server, so only the protocol
        // version can make the handshake fail.
        let (resolver, ca) = in_memory_resolver();
        let tls12_server = || {
            ServerConfig::builder_with_provider(crypto_provider())
                .with_protocol_versions(&[&rustls::version::TLS12])
                .unwrap()
                .with_no_client_auth()
                .with_cert_resolver(resolver.clone())
        };

        #[cfg(not(feature = "fips"))]
        {
            let permissive = client_tls_config_with_policy(
                Some(ca.path()),
                false,
                None,
                None,
                TlsPolicy::default(),
            )
            .unwrap();
            assert_eq!(
                handshake(tls12_server(), permissive).unwrap(),
                rustls::ProtocolVersion::TLSv1_2,
                "the TLS 1.2 fixture must complete with a permissive client"
            );
        }

        let client =
            client_tls_config_with_policy(Some(ca.path()), false, None, None, CONFIDENTIAL)
                .unwrap();
        let err = handshake(tls12_server(), client).unwrap_err();
        assert!(
            matches!(
                err,
                rustls::Error::PeerIncompatible(rustls::PeerIncompatible::Tls12NotOfferedOrEnabled)
            ),
            "expected a protocol-version failure, got {err:?}"
        );
    }

    #[test]
    fn protected_policies_refuse_insecure_client_verification() {
        for policy in [CONFIDENTIAL, FIPS_DEV] {
            let err = client_tls_config_with_policy(None, true, None, None, policy).unwrap_err();
            assert!(
                err.to_string()
                    .contains("insecure TLS certificate verification is forbidden"),
                "{policy:?}: {err}"
            );
        }
        #[cfg(not(feature = "fips"))]
        assert!(
            client_tls_config_with_policy(None, true, None, None, TlsPolicy::default()).is_ok()
        );
    }

    #[test]
    fn protected_policies_refuse_a_plaintext_acceptor() {
        for policy in [CONFIDENTIAL, FIPS_DEV] {
            let err =
                server_tls_acceptor_config_with_policy("test plane", None, None, None, policy)
                    .unwrap_err();
            assert!(err.to_string().contains("plaintext"), "{policy:?}: {err}");

            let (cert, key) = test_certs::self_signed_pair();
            let config = server_tls_acceptor_config_with_policy(
                "test plane",
                Some(cert.path()),
                Some(key.path()),
                None,
                policy,
            )
            .unwrap();
            assert!(config.is_some(), "{policy:?}");
        }
        #[cfg(not(feature = "fips"))]
        assert!(
            server_tls_acceptor_config_with_policy(
                "test plane",
                None,
                None,
                None,
                TlsPolicy::default()
            )
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn protected_acceptor_serves_only_tls13() {
        let (cert, key) = test_certs::self_signed_pair();
        let server = server_tls_acceptor_config_with_policy(
            "test plane",
            Some(cert.path()),
            Some(key.path()),
            None,
            CONFIDENTIAL,
        )
        .unwrap()
        .unwrap();
        assert!(handshake(server, tls12_only_client(cert.path())).is_err());
    }

    #[test]
    fn confidential_mode_refuses_the_unvalidated_dev_override() {
        let dev_in_confidential = TlsPolicy {
            fips_mode: true,
            confidential_mode: true,
            allow_unvalidated_dev: true,
        };
        let err = dev_in_confidential.check_dev_override(false).unwrap_err();
        assert!(
            err.to_string().contains("DYN_FIPS_ALLOW_UNVALIDATED_DEV"),
            "{err}"
        );
        assert!(dev_in_confidential.check_dev_override(true).is_ok());
        assert!(FIPS_DEV.check_dev_override(false).is_ok());
        assert!(CONFIDENTIAL.check_dev_override(false).is_ok());
    }
}
