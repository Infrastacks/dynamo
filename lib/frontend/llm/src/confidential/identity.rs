// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ephemeral in-memory enclave identity.
//!
//! At startup the frontend generates, inside the TEE:
//! - an ECDSA P-256 TLS key and a self-signed certificate,
//! - an X25519 key for HPKE (relay-mode payload encryption),
//! - a 32-byte HMAC key for tenant `cache_salt` derivation,
//! - when the policy asks for them: an ECDSA P-256 receipt key, an X-Wing
//!   (ML-KEM-768 + X25519) HPKE key, and an ML-DSA-65 receipt key.
//!
//! No private key is written to disk. The private keys live in AWS-LC objects,
//! which zero their memory when freed; the transient PKCS#8 encoding and the
//! HMAC key are zeroized on drop.
//!
//! # Binding (wire contract)
//!
//! ```text
//! v1 = SHA-256("infrastacks-confidential-v1" || tls_spki_der || hpke_pk_32 || model_32 || image_32)
//! v2 = SHA-256("infrastacks-confidential-v2" || lp(dep) || tls_spki_der || hpke_pk_32
//!              || model_32 || image_32)
//! v3 = SHA-256("infrastacks-confidential-v3" || lp(cls) || lp(dep) || lp(tls_spki_der)
//!              || lp(hpke_pk_32) || model_32 || image_32 || lp(gr_img) || lp(gr_man)
//!              || lp(gr_mode) || lp(receipt_pk_65))
//! v4 = v3 with domain "infrastacks-confidential-v4" || lp(pq_hpke_pk_1216) || lp(pq_receipt_pk_1952)
//! lp(x) = u32be(len(x)) || x; an absent optional field is lp(empty).
//!
//! reportDataHash = SHA-256(enclave_pubkey_binding || nonce)   nonce: 32 raw bytes
//! TEE report_data (64 bytes) = reportDataHash || 32 zero bytes
//! ```

use std::sync::Arc;

use anyhow::Context;
use aws_lc_rs::agreement;
use aws_lc_rs::digest::{SHA256, digest};
use aws_lc_rs::kem::{AlgorithmId, DecapsulationKey, ML_KEM_768};
use aws_lc_rs::rand::SystemRandom;
use aws_lc_rs::signature::{
    ECDSA_P256_SHA256_ASN1_SIGNING, ECDSA_P256_SHA256_FIXED_SIGNING, EcdsaKeyPair, KeyPair as _,
    ML_DSA_65_SIGNING, PqdsaKeyPair,
};
use base64::Engine as _;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::server::{ClientHello, ResolvesServerCert};
use rustls::sign::CertifiedKey;
use zeroize::Zeroizing;

use super::guardrails::ConfidentialPolicy;
use super::hex_lower;

/// Domain-separation prefix of the v1 enclave binding.
pub const BINDING_DOMAIN: &[u8] = b"infrastacks-confidential-v1";
/// Domain-separation prefix of the v2 enclave binding.
pub const BINDING_DOMAIN_V2: &[u8] = b"infrastacks-confidential-v2";
/// Domain-separation prefix of the v3 enclave binding.
pub const BINDING_DOMAIN_V3: &[u8] = b"infrastacks-confidential-v3";
/// Domain-separation prefix of the v4 enclave binding.
pub const BINDING_DOMAIN_V4: &[u8] = b"infrastacks-confidential-v4";

/// Uncompressed SEC1 P-256 public key length (`0x04 || X || Y`).
pub const RECEIPT_PUBLIC_KEY_BYTES: usize = 65;
/// ML-KEM-768 encapsulation key length.
pub const ML_KEM_768_EK_BYTES: usize = 1184;
/// ML-KEM-768 expanded decapsulation key length (FIPS 203).
pub const ML_KEM_768_DK_BYTES: usize = 2400;
/// X-Wing public key length: `ek_M (1184) || pk_X (32)`.
pub const PQ_HPKE_PUBLIC_KEY_BYTES: usize = ML_KEM_768_EK_BYTES + 32;
/// ML-DSA-65 public key length (FIPS 204).
pub const PQ_RECEIPT_PUBLIC_KEY_BYTES: usize = 1952;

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

/// Guardrail fields bound into Enclave Binding v3/v4.
#[derive(Debug, Clone, Copy)]
pub struct GuardrailBinding<'a> {
    pub image_digest: &'a [u8; 32],
    pub manifest_sha256: &'a [u8; 32],
    pub mode: &'a str,
}

/// Every input of the enclave binding. The version follows from which fields are present.
#[derive(Debug, Clone, Copy)]
pub struct BindingInputs<'a> {
    pub tls_spki_der: &'a [u8],
    pub hpke_public_key: &'a [u8; 32],
    pub model_manifest_sha256: &'a [u8; 32],
    pub image_digest: &'a [u8; 32],
    pub cluster_id: Option<&'a str>,
    pub deployment_id: Option<&'a str>,
    pub guardrail: Option<GuardrailBinding<'a>>,
    pub receipt_public_key: Option<&'a [u8]>,
    pub pq_hpke_public_key: Option<&'a [u8]>,
    pub pq_receipt_public_key: Option<&'a [u8]>,
}

/// The binding version that [`compute_enclave_binding_versioned`] selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingVersion {
    V1,
    V2,
    V3,
    V4,
}

impl<'a> BindingInputs<'a> {
    /// Inputs with no v2/v3/v4 field set.
    pub fn v1(
        tls_spki_der: &'a [u8],
        hpke_public_key: &'a [u8; 32],
        model_manifest_sha256: &'a [u8; 32],
        image_digest: &'a [u8; 32],
    ) -> Self {
        Self {
            tls_spki_der,
            hpke_public_key,
            model_manifest_sha256,
            image_digest,
            cluster_id: None,
            deployment_id: None,
            guardrail: None,
            receipt_public_key: None,
            pq_hpke_public_key: None,
            pq_receipt_public_key: None,
        }
    }

    /// The same selection rule as `compute_enclave_binding` in the SDKs.
    pub fn version(&self) -> BindingVersion {
        if self.pq_hpke_public_key.is_some() || self.pq_receipt_public_key.is_some() {
            BindingVersion::V4
        } else if self.cluster_id.is_some()
            || self.guardrail.is_some()
            || self.receipt_public_key.is_some()
        {
            BindingVersion::V3
        } else if self.deployment_id.is_some() {
            BindingVersion::V2
        } else {
            BindingVersion::V1
        }
    }
}

fn push_lp(out: &mut Vec<u8>, field: &[u8]) -> anyhow::Result<()> {
    let len = u32::try_from(field.len()).context("binding field exceeds u32 length")?;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(field);
    Ok(())
}

/// Enclave Binding v1, v2, v3, or v4 with byte parity to the TS and Python SDKs.
pub fn compute_enclave_binding_versioned(inputs: &BindingInputs<'_>) -> anyhow::Result<[u8; 32]> {
    use super::guardrails::is_authoritative_id;
    let version = inputs.version();
    match version {
        BindingVersion::V1 => Ok(compute_enclave_binding(
            inputs.tls_spki_der,
            inputs.hpke_public_key,
            inputs.model_manifest_sha256,
            inputs.image_digest,
        )),
        BindingVersion::V2 => {
            let dep = inputs.deployment_id.unwrap_or_default();
            let mut input = Vec::with_capacity(160 + inputs.tls_spki_der.len());
            input.extend_from_slice(BINDING_DOMAIN_V2);
            push_lp(&mut input, dep.as_bytes())?;
            input.extend_from_slice(inputs.tls_spki_der);
            input.extend_from_slice(inputs.hpke_public_key);
            input.extend_from_slice(inputs.model_manifest_sha256);
            input.extend_from_slice(inputs.image_digest);
            Ok(sha256(&input))
        }
        BindingVersion::V3 | BindingVersion::V4 => {
            let cluster = inputs
                .cluster_id
                .filter(|id| is_authoritative_id(id))
                .context("Enclave Binding v3/v4 needs a valid cluster ID")?;
            let deployment = inputs
                .deployment_id
                .filter(|id| is_authoritative_id(id))
                .context("Enclave Binding v3/v4 needs a valid deployment ID")?;
            let mut input = Vec::with_capacity(4096 + inputs.tls_spki_der.len());
            input.extend_from_slice(if version == BindingVersion::V4 {
                BINDING_DOMAIN_V4
            } else {
                BINDING_DOMAIN_V3
            });
            push_lp(&mut input, cluster.as_bytes())?;
            push_lp(&mut input, deployment.as_bytes())?;
            push_lp(&mut input, inputs.tls_spki_der)?;
            push_lp(&mut input, inputs.hpke_public_key)?;
            input.extend_from_slice(inputs.model_manifest_sha256);
            input.extend_from_slice(inputs.image_digest);
            match inputs.guardrail {
                Some(guardrail) => {
                    anyhow::ensure!(
                        matches!(guardrail.mode, "enforce" | "audit"),
                        "guardrail mode must be enforce or audit"
                    );
                    push_lp(&mut input, guardrail.image_digest)?;
                    push_lp(&mut input, guardrail.manifest_sha256)?;
                    push_lp(&mut input, guardrail.mode.as_bytes())?;
                }
                None => {
                    for _ in 0..3 {
                        push_lp(&mut input, &[])?;
                    }
                }
            }
            let receipt = inputs.receipt_public_key.unwrap_or_default();
            anyhow::ensure!(
                receipt.is_empty()
                    || (receipt.len() == RECEIPT_PUBLIC_KEY_BYTES && receipt[0] == 0x04),
                "receipt public key must be 65-byte uncompressed SEC1 P-256"
            );
            push_lp(&mut input, receipt)?;
            if version == BindingVersion::V4 {
                let pq_hpke = inputs.pq_hpke_public_key.unwrap_or_default();
                anyhow::ensure!(
                    pq_hpke.is_empty() || pq_hpke.len() == PQ_HPKE_PUBLIC_KEY_BYTES,
                    "X-Wing public key must be {PQ_HPKE_PUBLIC_KEY_BYTES} bytes"
                );
                let pq_receipt = inputs.pq_receipt_public_key.unwrap_or_default();
                anyhow::ensure!(
                    pq_receipt.is_empty() || pq_receipt.len() == PQ_RECEIPT_PUBLIC_KEY_BYTES,
                    "ML-DSA-65 public key must be {PQ_RECEIPT_PUBLIC_KEY_BYTES} bytes"
                );
                push_lp(&mut input, pq_hpke)?;
                push_lp(&mut input, pq_receipt)?;
            }
            Ok(sha256(&input))
        }
    }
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

/// An X-Wing (`draft-connolly-cfrg-xwing-kem`) recipient key:
/// an ML-KEM-768 decapsulation key plus a distinct X25519 key.
pub struct XWingKey {
    dk: DecapsulationKey<AlgorithmId>,
    sk_x: agreement::PrivateKey,
    public_key: Vec<u8>,
}

impl std::fmt::Debug for XWingKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XWingKey")
            .field("public_key_sha256", &hex_lower(&sha256(&self.public_key)))
            .finish_non_exhaustive()
    }
}

impl XWingKey {
    /// Generate a fresh key whose X25519 half differs from `classical_hpke_public_key`.
    pub fn generate(classical_hpke_public_key: &[u8; 32]) -> anyhow::Result<Self> {
        let dk = DecapsulationKey::generate(&ML_KEM_768)
            .map_err(|_| anyhow::anyhow!("generating the ML-KEM-768 key"))?;
        let ek = dk
            .encapsulation_key()
            .and_then(|ek| ek.key_bytes())
            .map_err(|_| anyhow::anyhow!("deriving the ML-KEM-768 encapsulation key"))?;
        let sk_x = agreement::PrivateKey::generate(&agreement::X25519)
            .map_err(|_| anyhow::anyhow!("generating the X-Wing X25519 key"))?;
        let key = Self::assemble(dk, ek.as_ref(), sk_x)?;
        anyhow::ensure!(
            key.x25519_public_key() != classical_hpke_public_key,
            "X-Wing X25519 key must differ from the classical HPKE key"
        );
        Ok(key)
    }

    fn assemble(
        dk: DecapsulationKey<AlgorithmId>,
        ek: &[u8],
        sk_x: agreement::PrivateKey,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            ek.len() == ML_KEM_768_EK_BYTES,
            "ML-KEM-768 encapsulation key is not {ML_KEM_768_EK_BYTES} bytes"
        );
        let pk_x = sk_x
            .compute_public_key()
            .map_err(|_| anyhow::anyhow!("deriving the X-Wing X25519 public key"))?;
        let mut public_key = Vec::with_capacity(PQ_HPKE_PUBLIC_KEY_BYTES);
        public_key.extend_from_slice(ek);
        public_key.extend_from_slice(pk_x.as_ref());
        anyhow::ensure!(public_key.len() == PQ_HPKE_PUBLIC_KEY_BYTES);
        Ok(Self {
            dk,
            sk_x,
            public_key,
        })
    }

    /// Load a key from a FIPS 203 expanded decapsulation key and a raw X25519
    /// private key. Used only by golden-vector tests.
    #[cfg(test)]
    pub(crate) fn from_parts(dk_bytes: &[u8], sk_x: &[u8]) -> anyhow::Result<Self> {
        anyhow::ensure!(dk_bytes.len() == ML_KEM_768_DK_BYTES);
        // dk = dk_pke (1152) || ek (1184) || H(ek) (32) || z (32)
        let ek = dk_bytes[1152..1152 + ML_KEM_768_EK_BYTES].to_vec();
        let dk = DecapsulationKey::new(&ML_KEM_768, dk_bytes)
            .map_err(|_| anyhow::anyhow!("loading the ML-KEM-768 key"))?;
        let sk_x = agreement::PrivateKey::from_private_key(&agreement::X25519, sk_x)
            .map_err(|_| anyhow::anyhow!("loading the X25519 key"))?;
        Self::assemble(dk, &ek, sk_x)
    }

    /// `ek_M || pk_X` (1216 bytes).
    pub fn public_key(&self) -> &[u8] {
        &self.public_key
    }

    /// The X25519 half `pk_X`.
    pub fn x25519_public_key(&self) -> &[u8] {
        &self.public_key[ML_KEM_768_EK_BYTES..]
    }

    pub(crate) fn decapsulation_key(&self) -> &DecapsulationKey<AlgorithmId> {
        &self.dk
    }

    pub(crate) fn x25519_private_key(&self) -> &agreement::PrivateKey {
        &self.sk_x
    }
}

/// Which optional keys and binding fields an identity carries.
#[derive(Debug, Clone, Default)]
pub struct IdentityOptions {
    pub cluster_id: Option<String>,
    pub deployment_id: Option<String>,
    /// `(image_digest, manifest_sha256, mode)`.
    pub guardrail: Option<([u8; 32], [u8; 32], &'static str)>,
    pub signed_receipts: bool,
    pub pq_hpke: bool,
    pub pq_receipts: bool,
}

impl IdentityOptions {
    /// The options a validated policy asks for.
    pub fn from_policy(policy: &ConfidentialPolicy) -> Self {
        let features = &policy.features;
        Self {
            cluster_id: features.cluster_id.clone(),
            deployment_id: features.deployment_id.clone(),
            guardrail: features
                .guardrail
                .as_ref()
                .map(|g| (g.image_digest, g.manifest_sha256, g.mode.as_str())),
            signed_receipts: features.require_signed_receipts,
            pq_hpke: features.require_pq_hpke,
            pq_receipts: features.require_pq_receipts,
        }
    }
}

/// The ephemeral enclave identity. Debug output carries public values only.
pub struct EnclaveIdentity {
    key_epoch: u64,
    rotated_at_ms: i64,
    cert_pem: String,
    tls_spki_der: Vec<u8>,
    certified_key: Arc<CertifiedKey>,
    hpke_private_key: agreement::PrivateKey,
    hpke_public_key: [u8; 32],
    cache_salt_hmac_key: Zeroizing<[u8; 32]>,
    receipt_signing_key: Option<EcdsaKeyPair>,
    pq_hpke_key: Option<XWingKey>,
    pq_receipt_key: Option<PqdsaKeyPair>,
    options: IdentityOptions,
    binding: [u8; 32],
    binding_hex: String,
}

impl std::fmt::Debug for EnclaveIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnclaveIdentity")
            .field("tls_spki_sha256", &self.tls_spki_sha256_hex())
            .field("hpke_public_key", &self.hpke_public_key_base64())
            .field("receipt_key", &self.receipt_signing_key.is_some())
            .field("pq_hpke_key", &self.pq_hpke_key.is_some())
            .field("pq_receipt_key", &self.pq_receipt_key.is_some())
            .field("binding", &self.binding_hex)
            .finish_non_exhaustive()
    }
}

impl EnclaveIdentity {
    /// Generate a fresh v1 identity bound to the given model manifest and image digests.
    pub fn generate(
        model_manifest_sha256: &[u8; 32],
        image_digest: &[u8; 32],
    ) -> anyhow::Result<Self> {
        Self::generate_with(
            model_manifest_sha256,
            image_digest,
            IdentityOptions::default(),
        )
    }

    /// Generate the identity a validated policy asks for.
    pub fn generate_for_policy(policy: &ConfidentialPolicy) -> anyhow::Result<Self> {
        Self::generate_with(
            &policy.model_manifest_sha256,
            &policy.image_digest,
            IdentityOptions::from_policy(policy),
        )
    }

    /// Generate a fresh identity. Each optional key exists iff `options` asks for it.
    pub fn generate_with(
        model_manifest_sha256: &[u8; 32],
        image_digest: &[u8; 32],
        options: IdentityOptions,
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

        let receipt_signing_key = if options.signed_receipts {
            let key = EcdsaKeyPair::generate(&ECDSA_P256_SHA256_FIXED_SIGNING)
                .map_err(|_| anyhow::anyhow!("generating the receipt signing key"))?;
            let public = key.public_key().as_ref();
            anyhow::ensure!(
                public.len() == RECEIPT_PUBLIC_KEY_BYTES && public[0] == 0x04,
                "receipt public key is not uncompressed SEC1 P-256"
            );
            Some(key)
        } else {
            None
        };
        let pq_hpke_key = if options.pq_hpke {
            Some(XWingKey::generate(&hpke_public_key)?)
        } else {
            None
        };
        let pq_receipt_key = if options.pq_receipts {
            let key = PqdsaKeyPair::generate(&ML_DSA_65_SIGNING)
                .map_err(|_| anyhow::anyhow!("generating the ML-DSA-65 receipt key"))?;
            anyhow::ensure!(key.public_key().as_ref().len() == PQ_RECEIPT_PUBLIC_KEY_BYTES);
            Some(key)
        } else {
            None
        };

        let receipt_public = receipt_signing_key
            .as_ref()
            .map(|key| key.public_key().as_ref().to_vec());
        let pq_receipt_public = pq_receipt_key
            .as_ref()
            .map(|key| key.public_key().as_ref().to_vec());
        let binding = compute_enclave_binding_versioned(&BindingInputs {
            tls_spki_der: &tls_spki_der,
            hpke_public_key: &hpke_public_key,
            model_manifest_sha256,
            image_digest,
            cluster_id: options.cluster_id.as_deref(),
            deployment_id: options.deployment_id.as_deref(),
            guardrail: options
                .guardrail
                .as_ref()
                .map(|(image, manifest, mode)| GuardrailBinding {
                    image_digest: image,
                    manifest_sha256: manifest,
                    mode,
                }),
            receipt_public_key: receipt_public.as_deref(),
            pq_hpke_public_key: pq_hpke_key.as_ref().map(XWingKey::public_key),
            pq_receipt_public_key: pq_receipt_public.as_deref(),
        })?;

        Ok(Self {
            key_epoch: 1,
            rotated_at_ms: super::middleware::now_ms(),
            cert_pem: cert.pem(),
            tls_spki_der,
            certified_key: Arc::new(certified_key),
            hpke_private_key,
            hpke_public_key,
            cache_salt_hmac_key,
            receipt_signing_key,
            pq_hpke_key,
            pq_receipt_key,
            options,
            binding_hex: hex_lower(&binding),
            binding,
        })
    }

    pub fn key_epoch(&self) -> u64 {
        self.key_epoch
    }
    pub fn rotated_at_ms(&self) -> i64 {
        self.rotated_at_ms
    }
    pub(super) fn set_epoch(&mut self, epoch: u64, now: i64) {
        self.key_epoch = epoch;
        self.rotated_at_ms = now;
    }
    pub(super) fn certified_key(&self) -> Arc<CertifiedKey> {
        self.certified_key.clone()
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

    pub(crate) fn hpke_private_key(&self) -> &agreement::PrivateKey {
        &self.hpke_private_key
    }

    /// The receipt key, present iff signed receipts are required.
    pub fn receipt_signing_key(&self) -> Option<&EcdsaKeyPair> {
        self.receipt_signing_key.as_ref()
    }

    /// The 65-byte uncompressed SEC1 receipt public key.
    pub fn receipt_public_key(&self) -> Option<&[u8]> {
        self.receipt_signing_key
            .as_ref()
            .map(|key| key.public_key().as_ref())
    }

    /// The X-Wing HPKE key, present iff post-quantum HPKE is required.
    pub fn pq_hpke_key(&self) -> Option<&XWingKey> {
        self.pq_hpke_key.as_ref()
    }

    /// The ML-DSA-65 receipt key, present iff post-quantum receipts are required.
    pub fn pq_receipt_key(&self) -> Option<&PqdsaKeyPair> {
        self.pq_receipt_key.as_ref()
    }

    /// The 1952-byte ML-DSA-65 receipt public key.
    pub fn pq_receipt_public_key(&self) -> Option<&[u8]> {
        self.pq_receipt_key
            .as_ref()
            .map(|key| key.public_key().as_ref())
    }

    /// The binding options this identity was generated with.
    pub fn options(&self) -> &IdentityOptions {
        &self.options
    }

    /// The enclave binding digest (see the module docs).
    pub fn binding(&self) -> &[u8; 32] {
        &self.binding
    }

    /// Lowercase hex of [`Self::binding`].
    pub fn binding_hex(&self) -> &str {
        &self.binding_hex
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
        let state = crate::confidential::test_support::mock_state();
        let server = server_tls_config_with_options(ServerTlsOptions {
            cert_source: ServerCertSource::Resolver(state.cert_resolver()),
            client_ca_cert_path: None,
            policy: TlsPolicy {
                fips_mode: false,
                confidential_mode: true,
                allow_unvalidated_dev: false,
            },
        })
        .unwrap();

        let server = Arc::new(server);
        for epoch in 1..=2 {
            if epoch == 2 {
                state.rotate_identity().unwrap();
            }
            let identity = state.identity();
            assert_eq!(identity.key_epoch(), epoch);
            let mut roots = rustls::RootCertStore::empty();
            roots.add(identity.certified_key.cert[0].clone()).unwrap();
            let client = rustls::ClientConfig::builder_with_provider(
                dynamo_runtime::tls_utils::crypto_provider(),
            )
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_root_certificates(roots)
            .with_no_client_auth();

            let mut server = rustls::ServerConnection::new(server.clone()).unwrap();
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
}

/// Enclave Binding v1–v4 golden vectors from
/// `packages/private-sdk-py/tests/test_golden_vectors.py`.
#[cfg(test)]
mod sdk_golden {
    use super::super::test_vectors::SDK_CERT_SPKI_DER_HEX;
    use super::*;

    const MODEL: &str = "af862f7b1abfc56b313380b8680192247d54e5d8109d76babe1338f416c2e413";
    const IMAGE: &str = "6105d6cc76af400325e94d588ce511be5bfdbb73b437dc51eca43917d7a43e3d";
    const V1: &str = "3f798da3fdd5b700497f8398da7f7aa3db6c48f54a709dffc9af6d2f72a4bbd4";
    const V2: &str = "66bd2bede63effc3f9fe144825ef2b1ed71eeafecbdcebf8bf4df54a12c3a396";
    const V3: &str = "e749a783bed5623eb410e5f78155c115c3826b84a437c1e81536868715dec15c";
    const V4_HPKE_ONLY: &str = "eb80d31ba03830c9d690692413b6f295d158478ca1a8be5d8881408bc8715172";
    const V4_BOTH: &str = "816e8201026ca2e8ddd244e8b1c2f23487b033ffe07b6f8f69a075439b04e906";
    const V4_RECEIPT_ONLY: &str =
        "2c1e54350234261e83e12e72209d65814e2a130f060c7e059f86ae78021acf89";

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn hex32(s: &str) -> [u8; 32] {
        unhex(s).try_into().unwrap()
    }

    /// `_make_valid_ml_kem768_ek(0xCD) + [0x77] * 32`.
    fn xwing_pk() -> Vec<u8> {
        let mut ek = vec![0u8; ML_KEM_768_EK_BYTES];
        let mut c: u32 = 0;
        for i in (0..1152).step_by(3) {
            let d0 = (c * 17) % 3329;
            let d1 = ((c + 1) * 31) % 3329;
            ek[i] = (d0 & 0xff) as u8;
            ek[i + 1] = (((d0 >> 8) & 0x0f) | ((d1 & 0x0f) << 4)) as u8;
            ek[i + 2] = ((d1 >> 4) & 0xff) as u8;
            c += 2;
        }
        ek[1152..].fill(0xcd);
        ek.extend_from_slice(&[0x77; 32]);
        ek
    }

    #[test]
    fn binding_v1_to_v4_match_sdk_golden_vectors() {
        let spki = unhex(SDK_CERT_SPKI_DER_HEX);
        assert_eq!(
            hex_lower(&sha256(&spki)),
            "8d1c281cbe28be116265c8aecd8d781fb0e58be2820bd5e52ca390388ec70748"
        );
        let hpke: [u8; 32] = core::array::from_fn(|i| i as u8 + 1);
        let (model, image) = (hex32(MODEL), hex32(IMAGE));
        let receipt = &spki[spki.len() - RECEIPT_PUBLIC_KEY_BYTES..];
        let pq_hpke = xwing_pk();
        assert_eq!(pq_hpke.len(), PQ_HPKE_PUBLIC_KEY_BYTES);
        let pq_receipt = vec![0x42u8; PQ_RECEIPT_PUBLIC_KEY_BYTES];

        let base = BindingInputs::v1(&spki, &hpke, &model, &image);
        let binding = |inputs: BindingInputs<'_>| {
            hex_lower(&compute_enclave_binding_versioned(&inputs).unwrap())
        };
        assert_eq!(base.version(), BindingVersion::V1);
        assert_eq!(binding(base), V1);
        assert_eq!(
            hex_lower(&compute_enclave_binding(&spki, &hpke, &model, &image)),
            V1
        );

        let v2 = BindingInputs {
            deployment_id: Some("env_dep1"),
            ..base
        };
        assert_eq!(v2.version(), BindingVersion::V2);
        assert_eq!(binding(v2), V2);

        let v3 = BindingInputs {
            cluster_id: Some("cls_1"),
            deployment_id: Some("env_1"),
            receipt_public_key: Some(receipt),
            ..base
        };
        assert_eq!(v3.version(), BindingVersion::V3);
        assert_eq!(binding(v3), V3);

        let v4_hpke = BindingInputs {
            pq_hpke_public_key: Some(&pq_hpke),
            ..v3
        };
        assert_eq!(v4_hpke.version(), BindingVersion::V4);
        assert_eq!(binding(v4_hpke), V4_HPKE_ONLY);
        assert_eq!(
            binding(BindingInputs {
                pq_receipt_public_key: Some(&pq_receipt),
                ..v4_hpke
            }),
            V4_BOTH
        );
        assert_eq!(
            binding(BindingInputs {
                pq_receipt_public_key: Some(&pq_receipt),
                ..v3
            }),
            V4_RECEIPT_ONLY
        );
    }

    #[test]
    fn generated_identity_keys_exist_iff_requested() {
        let (model, image) = (hex32(MODEL), hex32(IMAGE));
        let v1 = EnclaveIdentity::generate(&model, &image).unwrap();
        assert!(v1.receipt_signing_key().is_none());
        assert!(v1.pq_hpke_key().is_none());
        assert!(v1.pq_receipt_key().is_none());

        let options = IdentityOptions {
            cluster_id: Some("cls_1".into()),
            deployment_id: Some("env_1".into()),
            guardrail: None,
            signed_receipts: true,
            pq_hpke: true,
            pq_receipts: true,
        };
        let id = EnclaveIdentity::generate_with(&model, &image, options).unwrap();
        let receipt = id.receipt_public_key().unwrap();
        assert_eq!(
            (receipt.len(), receipt[0]),
            (RECEIPT_PUBLIC_KEY_BYTES, 0x04)
        );
        let xwing = id.pq_hpke_key().unwrap();
        assert_eq!(xwing.public_key().len(), PQ_HPKE_PUBLIC_KEY_BYTES);
        assert_ne!(xwing.x25519_public_key(), &id.hpke_public_key()[..]);
        assert_eq!(
            id.pq_receipt_public_key().unwrap().len(),
            PQ_RECEIPT_PUBLIC_KEY_BYTES
        );
        let debug = format!("{id:?}");
        assert!(debug.contains(id.binding_hex()));

        // The published fields reproduce the binding.
        let inputs = BindingInputs {
            cluster_id: Some("cls_1"),
            deployment_id: Some("env_1"),
            receipt_public_key: Some(receipt),
            pq_hpke_public_key: Some(xwing.public_key()),
            pq_receipt_public_key: id.pq_receipt_public_key(),
            ..BindingInputs::v1(id.tls_spki_der(), id.hpke_public_key(), &model, &image)
        };
        assert_eq!(
            &compute_enclave_binding_versioned(&inputs).unwrap(),
            id.binding()
        );
        assert_eq!(id.binding_hex(), hex_lower(id.binding()));
    }
}
