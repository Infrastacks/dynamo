// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ephemeral in-memory enclave identity.
//!
//! At startup the frontend generates, inside the TEE:
//! - an ECDSA P-256 TLS key and a self-signed certificate,
//! - an X25519 key for HPKE (relay-mode payload encryption),
//! - a 32-byte HMAC key for tenant `cache_salt` derivation.
//!
//! No private key is written to disk. The private keys live in AWS-LC objects,
//! which zero their memory when freed; the transient PKCS#8 encoding and the
//! HMAC key are zeroized on drop.
//!
//! # Binding (wire contract)
//!
//! ```text
//! enclave_pubkey_binding = SHA-256(
//!     "infrastacks-confidential-v1"   ASCII, 27 bytes, no terminator
//!  || tls_spki_der                    DER SubjectPublicKeyInfo of the TLS key
//!  || hpke_pubkey_raw                 32-byte X25519 public key
//!  || model_manifest_sha256           32 raw digest bytes (not hex)
//!  || image_digest                    32 raw digest bytes of sha256:<hex> (not hex)
//! )
//! reportDataHash = SHA-256(enclave_pubkey_binding || nonce)   nonce: 32 raw bytes
//! TEE report_data (64 bytes) = reportDataHash || 32 zero bytes
//! ```

use std::sync::Arc;

use anyhow::Context;
use aws_lc_rs::agreement;
use aws_lc_rs::digest::{SHA256, digest};
use aws_lc_rs::rand::SystemRandom;
use aws_lc_rs::signature::{ECDSA_P256_SHA256_ASN1_SIGNING, EcdsaKeyPair, KeyPair as _};
use base64::Engine as _;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::server::{ClientHello, ResolvesServerCert};
use rustls::sign::CertifiedKey;
use zeroize::Zeroizing;

use super::hex_lower;

/// Domain-separation prefix of the enclave binding.
pub const BINDING_DOMAIN: &[u8] = b"infrastacks-confidential-v1";

/// Subject name of the ephemeral TLS certificate. Clients pin the SPKI from
/// the attestation bundle, not this name.
pub const CERT_SUBJECT: &str = "infrastacks-confidential-enclave";

/// `SHA-256(BINDING_DOMAIN || tls_spki_der || hpke_pubkey_raw || model_manifest_sha256 || image_digest)`.
pub fn compute_enclave_binding(
    tls_spki_der: &[u8],
    hpke_public_key: &[u8; 32],
    model_manifest_sha256: &[u8; 32],
    image_digest: &[u8; 32],
) -> [u8; 32] {
    let mut input = Vec::with_capacity(BINDING_DOMAIN.len() + tls_spki_der.len() + 96);
    input.extend_from_slice(BINDING_DOMAIN);
    input.extend_from_slice(tls_spki_der);
    input.extend_from_slice(hpke_public_key);
    input.extend_from_slice(model_manifest_sha256);
    input.extend_from_slice(image_digest);
    sha256(&input)
}

/// `SHA-256(enclave_pubkey_binding || nonce)`.
pub fn compute_report_data_hash(binding: &[u8; 32], nonce: &[u8; 32]) -> [u8; 32] {
    let mut input = [0u8; 64];
    input[..32].copy_from_slice(binding);
    input[32..].copy_from_slice(nonce);
    sha256(&input)
}

pub(crate) fn sha256(input: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(digest(&SHA256, input).as_ref());
    out
}

/// rcgen signs the self-signed certificate through this, so the P-256 key
/// stays inside AWS-LC instead of being copied into rcgen.
struct InEnclaveP256 {
    key: EcdsaKeyPair,
    rng: SystemRandom,
}

impl rcgen::RemoteKeyPair for InEnclaveP256 {
    fn public_key(&self) -> &[u8] {
        self.key.public_key().as_ref()
    }

    fn sign(&self, msg: &[u8]) -> Result<Vec<u8>, rcgen::Error> {
        self.key
            .sign(&self.rng, msg)
            .map(|signature| signature.as_ref().to_vec())
            .map_err(|_| rcgen::Error::RemoteKeyError)
    }

    fn algorithm(&self) -> &'static rcgen::SignatureAlgorithm {
        &rcgen::PKCS_ECDSA_P256_SHA256
    }
}

/// Serves the one in-memory certificate for every handshake.
#[derive(Debug)]
struct EphemeralCertResolver(Arc<CertifiedKey>);

impl ResolvesServerCert for EphemeralCertResolver {
    fn resolve(&self, _client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(self.0.clone())
    }
}

/// The ephemeral enclave identity. Debug output carries public values only.
pub struct EnclaveIdentity {
    cert_pem: String,
    tls_spki_der: Vec<u8>,
    certified_key: Arc<CertifiedKey>,
    // Held for HPKE decryption (relay mode); dropping it would orphan the published key.
    #[allow(dead_code)]
    hpke_private_key: agreement::PrivateKey,
    hpke_public_key: [u8; 32],
    cache_salt_hmac_key: Zeroizing<[u8; 32]>,
    binding: [u8; 32],
}

impl std::fmt::Debug for EnclaveIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnclaveIdentity")
            .field("tls_spki_sha256", &self.tls_spki_sha256_hex())
            .field("hpke_public_key", &self.hpke_public_key_base64())
            .field("binding", &hex_lower(&self.binding))
            .finish_non_exhaustive()
    }
}

impl EnclaveIdentity {
    /// Generate a fresh identity bound to the given model manifest and image digests.
    pub fn generate(
        model_manifest_sha256: &[u8; 32],
        image_digest: &[u8; 32],
    ) -> anyhow::Result<Self> {
        let rng = SystemRandom::new();

        // TLS key: the PKCS#8 encoding exists only long enough to build the
        // signer, and `pkcs8::Document` zeroizes it on drop.
        let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng)
            .map_err(|_| anyhow::anyhow!("generating the enclave TLS key"))?;
        let signing_key = dynamo_runtime::tls_utils::load_signing_key(&PrivateKeyDer::Pkcs8(
            PrivatePkcs8KeyDer::from(pkcs8.as_ref()),
        ))?;
        let cert_signer = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, pkcs8.as_ref())
            .map_err(|_| anyhow::anyhow!("loading the enclave TLS key"))?;
        drop(pkcs8);

        let cert_key = rcgen::KeyPair::from_remote(Box::new(InEnclaveP256 {
            key: cert_signer,
            rng: rng.clone(),
        }))
        .context("wrapping the enclave TLS key for certificate signing")?;
        let tls_spki_der = cert_key.public_key_der();
        let mut params = rcgen::CertificateParams::new(vec![CERT_SUBJECT.to_string()])
            .context("building the enclave certificate parameters")?;
        params
            .distinguished_name
            .push(rcgen::DnType::CommonName, CERT_SUBJECT);
        let cert = params
            .self_signed(&cert_key)
            .context("self-signing the enclave certificate")?;
        drop(cert_key);

        let cert_der: CertificateDer<'static> = cert.der().clone();
        let certified_key = CertifiedKey::new(vec![cert_der], signing_key);
        certified_key
            .keys_match()
            .context("enclave certificate does not match its key")?;

        let hpke_private_key = agreement::PrivateKey::generate(&agreement::X25519)
            .map_err(|_| anyhow::anyhow!("generating the enclave HPKE key"))?;
        let hpke_public = hpke_private_key
            .compute_public_key()
            .map_err(|_| anyhow::anyhow!("deriving the enclave HPKE public key"))?;
        let hpke_public_key: [u8; 32] = hpke_public
            .as_ref()
            .try_into()
            .context("X25519 public key is not 32 bytes")?;

        let mut cache_salt_hmac_key = Zeroizing::new([0u8; 32]);
        aws_lc_rs::rand::fill(cache_salt_hmac_key.as_mut())
            .map_err(|_| anyhow::anyhow!("generating the cache-salt key"))?;

        let binding = compute_enclave_binding(
            &tls_spki_der,
            &hpke_public_key,
            model_manifest_sha256,
            image_digest,
        );

        Ok(Self {
            cert_pem: cert.pem(),
            tls_spki_der,
            certified_key: Arc::new(certified_key),
            hpke_private_key,
            hpke_public_key,
            cache_salt_hmac_key,
            binding,
        })
    }

    /// PEM of the self-signed TLS certificate.
    pub fn tls_cert_pem(&self) -> &str {
        &self.cert_pem
    }

    /// DER SubjectPublicKeyInfo of the TLS key.
    pub fn tls_spki_der(&self) -> &[u8] {
        &self.tls_spki_der
    }

    /// Lowercase hex SHA-256 of [`Self::tls_spki_der`].
    pub fn tls_spki_sha256_hex(&self) -> String {
        hex_lower(&sha256(&self.tls_spki_der))
    }

    /// Raw 32-byte X25519 public key.
    pub fn hpke_public_key(&self) -> &[u8; 32] {
        &self.hpke_public_key
    }

    /// Standard base64 of [`Self::hpke_public_key`].
    pub fn hpke_public_key_base64(&self) -> String {
        base64::engine::general_purpose::STANDARD.encode(self.hpke_public_key)
    }

    /// The enclave binding digest (see the module docs).
    pub fn binding(&self) -> &[u8; 32] {
        &self.binding
    }

    /// The in-memory resolver for the TLS listener.
    pub fn cert_resolver(&self) -> Arc<dyn ResolvesServerCert> {
        Arc::new(EphemeralCertResolver(self.certified_key.clone()))
    }

    pub(crate) fn cache_salt_hmac_key(&self) -> &[u8; 32] {
        &self.cache_salt_hmac_key
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST: [u8; 32] = [0x11; 32];
    const IMAGE: [u8; 32] = [0x22; 32];

    /// Golden vector computed independently with Python `hashlib`:
    /// spki = bytes(range(91)), hpke = 0x33*32, manifest = 0x11*32,
    /// image = 0x22*32, nonce = 0x44*32.
    #[test]
    fn binding_and_report_data_match_golden_vector() {
        let spki: Vec<u8> = (0u8..91).collect();
        let binding = compute_enclave_binding(&spki, &[0x33; 32], &MANIFEST, &IMAGE);
        assert_eq!(
            hex_lower(&binding),
            "b2576ea0960035b6ddb4fe33e030c5b693871b3398b23406786e8c3d40193fa4"
        );
        assert_eq!(
            hex_lower(&compute_report_data_hash(&binding, &[0x44; 32])),
            "b3b4a23c9be08b79b8dbbd3e834546e4e23c2a9e978f15fb3b78f04c5c1be796"
        );
    }

    #[test]
    fn generated_identity_is_self_consistent() {
        let identity = EnclaveIdentity::generate(&MANIFEST, &IMAGE).unwrap();

        // P-256 SPKI DER is 91 bytes and appears verbatim in the certificate.
        assert_eq!(identity.tls_spki_der().len(), 91);
        let cert_der = &identity.certified_key.cert[0];
        assert!(
            cert_der
                .as_ref()
                .windows(identity.tls_spki_der().len())
                .any(|window| window == identity.tls_spki_der())
        );
        assert!(
            identity
                .tls_cert_pem()
                .starts_with("-----BEGIN CERTIFICATE-----")
        );

        let spki_hash = identity.tls_spki_sha256_hex();
        assert_eq!(spki_hash.len(), 64);
        assert_eq!(spki_hash, hex_lower(&sha256(identity.tls_spki_der())));

        let hpke = base64::engine::general_purpose::STANDARD
            .decode(identity.hpke_public_key_base64())
            .unwrap();
        assert_eq!(hpke.as_slice(), identity.hpke_public_key());

        assert_eq!(
            identity.binding(),
            &compute_enclave_binding(
                identity.tls_spki_der(),
                identity.hpke_public_key(),
                &MANIFEST,
                &IMAGE
            )
        );
    }

    #[test]
    fn binding_changes_with_every_input() {
        let identity = EnclaveIdentity::generate(&MANIFEST, &IMAGE).unwrap();
        let spki = identity.tls_spki_der();
        let hpke = identity.hpke_public_key();
        let base = *identity.binding();
        assert_ne!(
            base,
            compute_enclave_binding(spki, hpke, &[0x12; 32], &IMAGE)
        );
        assert_ne!(
            base,
            compute_enclave_binding(spki, hpke, &MANIFEST, &[0x23; 32])
        );
        assert_ne!(
            base,
            compute_enclave_binding(spki, &[0u8; 32], &MANIFEST, &IMAGE)
        );
    }

    #[test]
    fn each_identity_is_fresh() {
        let a = EnclaveIdentity::generate(&MANIFEST, &IMAGE).unwrap();
        let b = EnclaveIdentity::generate(&MANIFEST, &IMAGE).unwrap();
        assert_ne!(a.tls_spki_der(), b.tls_spki_der());
        assert_ne!(a.hpke_public_key(), b.hpke_public_key());
        assert_ne!(a.cache_salt_hmac_key(), b.cache_salt_hmac_key());
        assert_ne!(a.binding(), b.binding());
    }

    #[test]
    fn debug_output_has_no_private_material() {
        let identity = EnclaveIdentity::generate(&MANIFEST, &IMAGE).unwrap();
        let debug = format!("{identity:?}");
        assert!(debug.contains("tls_spki_sha256"));
        assert!(!debug.contains("hmac"));
        assert!(!debug.contains("private"));
        assert!(!debug.contains(&hex_lower(identity.cache_salt_hmac_key())));
    }

    #[test]
    fn resolver_serves_the_identity_over_tls13() {
        use dynamo_runtime::tls_utils::{
            ServerCertSource, ServerTlsOptions, TlsPolicy, server_tls_config_with_options,
        };
        let identity = EnclaveIdentity::generate(&MANIFEST, &IMAGE).unwrap();
        let server = server_tls_config_with_options(ServerTlsOptions {
            cert_source: ServerCertSource::Resolver(identity.cert_resolver()),
            client_ca_cert_path: None,
            policy: TlsPolicy {
                fips_mode: false,
                confidential_mode: true,
                allow_unvalidated_dev: false,
            },
        })
        .unwrap();

        let mut roots = rustls::RootCertStore::empty();
        roots.add(identity.certified_key.cert[0].clone()).unwrap();
        let client = rustls::ClientConfig::builder_with_provider(
            dynamo_runtime::tls_utils::crypto_provider(),
        )
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();

        let mut server = rustls::ServerConnection::new(Arc::new(server)).unwrap();
        let name = rustls::pki_types::ServerName::try_from(CERT_SUBJECT).unwrap();
        let mut client = rustls::ClientConnection::new(Arc::new(client), name).unwrap();
        for _ in 0..16 {
            let mut buf = Vec::new();
            while client.wants_write() {
                client.write_tls(&mut buf).unwrap();
            }
            if !buf.is_empty() {
                server.read_tls(&mut buf.as_slice()).unwrap();
                server.process_new_packets().unwrap();
            }
            let mut buf = Vec::new();
            while server.wants_write() {
                server.write_tls(&mut buf).unwrap();
            }
            if !buf.is_empty() {
                client.read_tls(&mut buf.as_slice()).unwrap();
                client.process_new_packets().unwrap();
            }
            if !client.is_handshaking() && !server.is_handshaking() {
                break;
            }
        }
        assert!(!client.is_handshaking());
        let peer = client.peer_certificates().unwrap();
        assert_eq!(peer[0], identity.certified_key.cert[0]);
    }
}
