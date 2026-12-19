// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Peer authentication by attested SPKI. Configure TLS 1.3 only and disable
//! session resumption on both ends so every connection checks the current pin.

use std::sync::Arc;

use rustls::{
    CertificateError, DigitallySignedStruct, DistinguishedName, Error, PeerIncompatible,
    SignatureScheme,
    client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    crypto::{CryptoProvider, verify_tls13_signature},
    pki_types::{CertificateDer, ServerName, UnixTime},
    server::{
        ParsedCertificate,
        danger::{ClientCertVerified, ClientCertVerifier},
    },
};

use super::{
    identity::sha256,
    peer_attestation::{PeerAttestationRegistry, PeerRole},
};

/// Authenticate the server pin on every TLS 1.3 connection.
pub fn peer_client_tls_config(
    registry: Arc<PeerAttestationRegistry>,
    peer_id: String,
    expected_role: PeerRole,
    client_cert_resolver: Arc<dyn rustls::client::ResolvesClientCert>,
    provider: Arc<CryptoProvider>,
) -> Result<rustls::ClientConfig, Error> {
    let mut config = rustls::ClientConfig::builder_with_provider(provider.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(PeerSpkiServerCertVerifier::new(
            registry,
            peer_id,
            expected_role,
            provider,
        )))
        .with_client_cert_resolver(client_cert_resolver);
    config.resumption = rustls::client::Resumption::disabled();
    Ok(config)
}

/// Require a fresh client certificate and pin check on every TLS 1.3 connection.
pub fn peer_server_tls_config(
    registry: Arc<PeerAttestationRegistry>,
    peer_id: String,
    expected_role: PeerRole,
    server_cert_resolver: Arc<dyn rustls::server::ResolvesServerCert>,
    provider: Arc<CryptoProvider>,
) -> Result<rustls::ServerConfig, Error> {
    let mut config = rustls::ServerConfig::builder_with_provider(provider.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_client_cert_verifier(Arc::new(PeerSpkiClientCertVerifier::new(
            registry,
            peer_id,
            expected_role,
            provider,
        )))
        .with_cert_resolver(server_cert_resolver);
    config.session_storage = Arc::new(rustls::server::NoServerSessionStorage {});
    config.send_tls13_tickets = 0;
    Ok(config)
}

/// Verify a server using an independently selected peer ID, not the certificate name.
pub struct PeerSpkiServerCertVerifier {
    registry: Arc<PeerAttestationRegistry>,
    peer_id: String,
    expected_role: PeerRole,
    provider: Arc<CryptoProvider>,
}

/// The same pin policy applies when authenticating a mandatory client certificate.
pub type PeerSpkiClientCertVerifier = PeerSpkiServerCertVerifier;

impl std::fmt::Debug for PeerSpkiServerCertVerifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PeerSpkiServerCertVerifier")
            .field("expected_role", &self.expected_role)
            .finish_non_exhaustive()
    }
}

impl PeerSpkiServerCertVerifier {
    pub fn new(
        registry: Arc<PeerAttestationRegistry>,
        peer_id: String,
        expected_role: PeerRole,
        provider: Arc<CryptoProvider>,
    ) -> Self {
        Self {
            registry,
            peer_id,
            expected_role,
            provider,
        }
    }

    fn check_pin(&self, leaf: &CertificateDer<'_>, now: UnixTime) -> Result<(), Error> {
        let denied = || Error::InvalidCertificate(CertificateError::UnknownIssuer);
        let cert = ParsedCertificate::try_from(leaf).map_err(|_| denied())?;
        let pin = sha256(cert.subject_public_key_info().as_ref());
        let now_ms = i64::try_from(now.as_secs())
            .ok()
            .and_then(|s| s.checked_mul(1000))
            .ok_or_else(denied)?;
        if self.registry.verify_peer_spki(&self.peer_id, &pin, now_ms) != Ok(self.expected_role) {
            return Err(denied());
        }
        Ok(())
    }
}

// rustls exposes the same CertificateVerify hooks on both traits.
macro_rules! signature_checks {
    () => {
        fn verify_tls12_signature(
            &self,
            _: &[u8],
            _: &CertificateDer<'_>,
            _: &DigitallySignedStruct,
        ) -> Result<HandshakeSignatureValid, Error> {
            Err(Error::PeerIncompatible(
                PeerIncompatible::Tls12NotOfferedOrEnabled,
            ))
        }

        fn verify_tls13_signature(
            &self,
            message: &[u8],
            cert: &CertificateDer<'_>,
            dss: &DigitallySignedStruct,
        ) -> Result<HandshakeSignatureValid, Error> {
            verify_tls13_signature(
                message,
                cert,
                dss,
                &self.provider.signature_verification_algorithms,
            )
        }

        fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
            use SignatureScheme::*;
            self.provider
                .signature_verification_algorithms
                .supported_schemes()
                .into_iter()
                .filter(|scheme| {
                    matches!(
                        scheme,
                        ECDSA_NISTP256_SHA256
                            | ECDSA_NISTP384_SHA384
                            | ECDSA_NISTP521_SHA512
                            | RSA_PSS_SHA256
                            | RSA_PSS_SHA384
                            | RSA_PSS_SHA512
                            | ED25519
                            | ED448
                            | ML_DSA_44
                            | ML_DSA_65
                            | ML_DSA_87
                    )
                })
                .collect()
        }
    };
}

impl ServerCertVerifier for PeerSpkiServerCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, Error> {
        self.check_pin(end_entity, now)?;
        Ok(ServerCertVerified::assertion())
    }
    signature_checks!();
}

impl ClientCertVerifier for PeerSpkiClientCertVerifier {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        now: UnixTime,
    ) -> Result<ClientCertVerified, Error> {
        self.check_pin(end_entity, now)?;
        Ok(ClientCertVerified::assertion())
    }
    signature_checks!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::confidential::{middleware::now_ms, peer_attestation::tests::tls_peer};
    use rustls::{ClientConfig, Connection, ServerConfig, sign::SingleCertAndKey};

    fn handshake(case: &str, check_server: bool) -> Result<(), Error> {
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let endpoint = |target: bool| {
            let now = if target && case == "expired" {
                0
            } else {
                now_ms()
            };
            let (registry, mut key) = tls_peer(now);
            let mut role = PeerRole::Prefill;
            if target {
                match case {
                    "revoked" => assert!(registry.revoke_peer("p")),
                    "role" => role = PeerRole::Decode,
                    "spki" => key = tls_peer(now).1,
                    _ => {}
                }
            }
            (registry, role, Arc::new(SingleCertAndKey::from(key)))
        };
        let (servers, server_role, server_key) = endpoint(check_server);
        let (clients, client_role, client_key) = endpoint(!check_server);
        let client = Arc::new(peer_client_tls_config(
            servers.clone(),
            "p".into(),
            server_role,
            client_key,
            provider.clone(),
        )?);
        let server = Arc::new(peer_server_tls_config(
            clients.clone(),
            "p".into(),
            client_role,
            server_key,
            provider,
        )?);
        if case == "reconnect" {
            connect(client.clone(), server.clone()).expect("initial handshake");
            let registry = if check_server { servers } else { clients };
            assert!(registry.revoke_peer("p"));
        }
        connect(client, server)
    }

    fn connect(client: Arc<ClientConfig>, server: Arc<ServerConfig>) -> Result<(), Error> {
        let mut client = Connection::Client(rustls::ClientConnection::new(
            client,
            "peer.test".try_into().unwrap(),
        )?);
        let mut server = Connection::Server(rustls::ServerConnection::new(server)?);
        fn transfer(from: &mut Connection, to: &mut Connection) -> Result<(), Error> {
            let mut flight = Vec::new();
            while from.wants_write() {
                assert!(from.write_tls(&mut flight).unwrap() > 0);
            }
            let mut bytes = flight.as_slice();
            while !bytes.is_empty() {
                assert!(to.read_tls(&mut bytes).unwrap() > 0);
                to.process_new_packets()?;
            }
            Ok(())
        }
        for _ in 0..8 {
            transfer(&mut client, &mut server)?;
            transfer(&mut server, &mut client)?;
            if !client.is_handshaking() && !server.is_handshaking() {
                assert_eq!(
                    client.protocol_version(),
                    Some(rustls::ProtocolVersion::TLSv1_3)
                );
                return Ok(());
            }
        }
        panic!("handshake stalled");
    }

    #[test]
    fn tls12_is_rejected_before_signature_processing() {
        use rustls::internal::msgs::codec::Codec;
        let (registry, key) = tls_peer(now_ms());
        let verifier = PeerSpkiServerCertVerifier::new(
            registry,
            "p".into(),
            PeerRole::Prefill,
            Arc::new(rustls::crypto::aws_lc_rs::default_provider()),
        );
        // ECDSA P-256 with a one-byte dummy signature.
        let dss = DigitallySignedStruct::read_bytes(&[4, 3, 0, 1, 0]).unwrap();
        let cert = &key.cert[0];
        for result in [
            ServerCertVerifier::verify_tls12_signature(&verifier, b"", cert, &dss),
            ClientCertVerifier::verify_tls12_signature(&verifier, b"", cert, &dss),
        ] {
            assert!(matches!(result, Err(Error::PeerIncompatible(_))));
        }
    }

    #[test]
    fn reconnect_with_same_configs_rechecks_revoked_pins() {
        for server in [true, false] {
            assert_eq!(
                handshake("reconnect", server),
                Err(Error::InvalidCertificate(CertificateError::UnknownIssuer))
            );
        }
    }

    #[test]
    fn mutual_tls_requires_current_pins_and_roles_on_both_ends() {
        handshake("valid", true).unwrap();
        for case in ["spki", "role", "revoked", "expired"] {
            for server in [true, false] {
                assert_eq!(
                    handshake(case, server),
                    Err(Error::InvalidCertificate(CertificateError::UnknownIssuer)),
                    "{case}, server={server}"
                );
            }
        }
    }
}
