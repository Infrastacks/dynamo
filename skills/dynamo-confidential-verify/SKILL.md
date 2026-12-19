---
name: dynamo-confidential-verify
description: Independently verify a running Confidential NVIDIA Dynamo endpoint before trusting it with sensitive inference traffic. Checks /.well-known/attestation with a fresh 64-hex nonce, Enclave Binding v1–v4 hashes, CPU TEE (SEV-SNP/TDX) and NVIDIA GPU CC evidence (H100 CC single-cvm vs. Blackwell CC TEE-I/O), fail-closed HPKE envelope enforcement, key-epoch headers, and ES256 / ES256+ML-DSA-65 metadata-only receipts, then emits confidential_verify_artifact.json. Do not use to deploy a DGD manifest (dynamo-deploy-recipe), validate NIXL/RDMA transport (dynamo-interconnect-check), diagnose broken pods (dynamo-troubleshoot), or search the recipe catalog (dynamo-find-serving-recipe).
license: Apache-2.0
metadata:
  author: NVIDIA Dynamo Team <dynamo@nvidia.com> (InfraStacks confidential-computing contribution)
  tags:
    - dynamo
    - confidential-computing
    - attestation
    - hpke
    - post-quantum
    - fips
    - verification
---

# Verify Confidential Dynamo Endpoint

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-FileCopyrightText: InfraStacks confidential-computing contribution.
SPDX-License-Identifier: Apache-2.0
-->

## Purpose

Independently verify that a live Confidential NVIDIA Dynamo v1.8.0+ inference endpoint is genuinely running inside an
attested CPU+GPU Confidential Computing (CC) enclave with pinned measurements, fail-closed HPKE encryption, and valid
cryptographic inference receipts. Emit a machine-readable `confidential_verify_artifact.json` summarizing the exact
posture and honest hardware/cryptographic boundaries.

This skill does not deploy manifests, mutate cluster state, tune router policies, validate NIXL/RDMA fabric health, or
triage crashing pods.

## Execution Modes

- **Standalone Verification Mode (direct user invocation):** The user supplies a target endpoint URL (`ENDPOINT_URL`),
  expected measurement pins (`imageDigest`, `modelManifestSha256`), and optional cluster/deployment identifiers
  (`clusterId`, `deploymentId`). Create `./verify-runs/<host-or-name>-<UTC-timestamp>/` as `VERIFY_ROOT`, execute steps
  1 through 4, and write `${VERIFY_ROOT}/confidential_verify_artifact.json`.
- **Pre-Promotion Gate Mode (pipeline or release handoff):** Invoked after `dynamo-deploy-recipe` passes its smoke test
  and before routing production or regulated tenant traffic. Requires strict pin matching against the promotion contract
  (`expected_image_digest`, `expected_model_manifest_sha256`, `expected_attestation_mode`, `expected_fips_mode`,
  `require_pq_hpke`, `require_pq_receipts`). Any missing claim, stale nonce, mismatched binding hash, plaintext fallback,
  or unverified hardware quote sets `"verified": false` and blocks promotion (fail-closed).

## When Not To Use

| Request | Correct Skill | Why |
| --- | --- | --- |
| Deploy a `DynamoGraphDeployment` (DGD) manifest and run an OpenAI-compatible smoke test | `dynamo-deploy-recipe` | Manifest deployment happens before confidential attestation verification |
| Confirm NIXL/UCX/RDMA/NVLink transport health after a disaggregated deploy | `dynamo-interconnect-check` | Fabric validation checks data-plane interconnect, not TEE attestation or HPKE |
| Diagnose an already-broken deployment, `CrashLoopBackOff`, or stuck PVC | `dynamo-troubleshoot` | Pod failure triage comes before confidential endpoint verification |
| Search catalogs or choose the best serving recipe for a model and GPU budget | `dynamo-find-serving-recipe` | Recipe discovery happens before deployment and verification |

When a request matches any row above, do not invoke `dynamo-confidential-verify`. Name the correct sibling skill,
explain why `dynamo-confidential-verify` does not apply, and stop.

## Inputs

Required:

- Target endpoint base URL (`ENDPOINT_URL`), reachable over TLS 1.3 (e.g., `https://inference.example.internal`).
- Expected container image digest (`sha256:<64-hex>`) and model weight manifest SHA-256 (`<64-hex>`).

Optional (recommended in Pre-Promotion Gate Mode):

- Expected attestation hardware mode: `sev-snp-h100`, `tdx-h100`, or `blackwell-cc`.
- Expected `clusterId` and `deploymentId` (each matching `^[A-Za-z0-9_-]{1,64}$`) for Enclave Binding v3/v4 verification.
- Expected `fipsMode` (`true` / `false`), `pqHpke` (`true` / `false`), and `pqReceipts` (`true` / `false`).
- Previous accepted `keyEpoch` (integer) when verifying a live key-epoch rotation overlap window.
- Offline/air-gapped evidence bundle path (captured attestation JSON + response headers + receipt) when the verifier
  cannot reach the cluster or external silicon CRL/VCEK endpoints.

## Secrets and Safety Guardrails

- **Never** print, log, request, or store HPKE private keys, tenant HMAC keys (`DYN_CONFIDENTIAL_TENANT_HMAC_KEY`), or
  bearer/API token values.
- **Never** inspect host credential files, mounted service-account token paths, `/proc`, or run `env` or `printenv`.
- **Never** log or persist plaintext prompt or response bodies. Receipt verification operates strictly on metadata-only
  fields (digests, timestamps, model/key identifiers, signatures).
- **Fail closed on missing tools or offline environments:** If `ENDPOINT_URL`, silicon root certificates, or CRL/VCEK
  services are unreachable (e.g., air-gapped or sandboxed environment), stop probing immediately, report the exact
  environment blocker honestly, do **not** fabricate quote verification or `"verified": true`, emit
  `"verified": false` with the blocker recorded, and output the exact offline verification commands for the operator.
- Never silently downgrade from `blackwell-cc` to H100 CC, from hybrid PQ (`X-Wing` / `ES256+ML-DSA-65`) to classical
  cryptography, or from HPKE-sealed inference to plaintext TLS.

## Verification Procedure

### 1. Fetch Fresh Attestation Document & Verify Enclave Binding (v1–v4)

Generate a cryptographically random 32-byte nonce formatted as 64 lowercase hexadecimal characters:

```bash
NONCE="$(openssl rand -hex 32)"
curl -sS --tlsv1.3 --fail-with-body \
  "${ENDPOINT_URL}/.well-known/attestation?nonce=${NONCE}" \
  -o "${VERIFY_ROOT}/attestation.json"
```

Verify every required field strictly (fail closed if any field is absent, malformed, or mismatched):

1. `schemaVersion`: Supported attestation document schema version.
2. `confidentialMode`: Must be boolean `true`.
3. `fipsMode`: Must match policy (must be `true` when `DYN_FIPS_MODE=1` is required).
4. `imageDigest`: Must equal the pinned `sha256:<64-hex>` value from `DYN_CONFIDENTIAL_IMAGE_DIGEST` / promotion contract.
5. `modelManifestSha256`: Must equal the pinned `<64-hex>` value from `DYN_CONFIDENTIAL_MODEL_MANIFEST_SHA256` / promotion contract.
6. `kvOffloadMode`: Must match policy (typically `disabled`; `encrypted-enclave-only` only when explicitly approved).
7. `disaggregationMode`: Must match policy (`single-cvm` or `aggregated` for H100 CC; `blackwell-tee-io` or `disaggregated` only on Blackwell CC with `DYN_CONFIDENTIAL_ALLOW_DISAGG_BLACKWELL=1`).
8. `keyEpoch`: Monotonic non-negative integer identifying the active ephemeral enclave key generation.
   - During a key rotation overlap window, record both the active `keyEpoch` and any overlapping previous epoch advertised
     for in-flight draining, and confirm retired epochs are no longer accepted for new requests.
9. `reportDataHash` (Enclave Binding v1–v4): Recompute locally as:
   ```text
   SHA-256(enclave_pubkey_binding || nonce)
   ```
   where `nonce` is the exact 64-hex nonce sent in the request and `enclave_pubkey_binding` covers the versioned canonical
   enclave binding payload:
   - **v1/v2**: Ephemeral TLS/HPKE public key material and core confidential flags.
   - **v3/v4**: Additionally binds authoritative `clusterId` (`DYN_CONFIDENTIAL_CLUSTER_ID`), `deploymentId`
     (`DYN_CONFIDENTIAL_DEPLOYMENT_ID`), `keyEpoch`, PQ public keys (X-Wing / ML-DSA-65 when enabled), and receipt key
     commitments.
   Reject immediately if the recomputed digest does not match `reportDataHash` byte-for-byte.

### 2. Verify CPU TEE Quote & NVIDIA GPU CC Evidence

Validate both halves of the hardware root of trust and record the exact `hardwareMode`:

- **CPU TEE quote (`sev-snp` / `tdx`):**
  - **AMD SEV-SNP:** Verify the SNP attestation report signature chain against AMD ARK → ASK → VCEK (or pinned offline
    VCEK bundle in air-gapped environments), confirm the report `REPORT_DATA` carries the verified `reportDataHash`,
    and check launch measurement/TCB policy.
  - **Intel TDX:** Verify the TDX quote against Intel PCS/SGX-TDX collateral (or pinned offline collateral bundle),
    confirm `reportdata` carries the verified `reportDataHash`, and check `MRTD`/`RTMR` policy.
- **NVIDIA GPU CC evidence (`sev-snp-h100`, `tdx-h100`, `blackwell-cc`):**
  - Verify the NVIDIA NRAS / local GPU CC verifier attestation token or SPDM measurement chain, GPU driver/VBIOS RIM
    measurements, and binding to the same CVM session/nonce.
  - Enforce **honest hardware boundaries** in your report:
    - **Hopper H100 CC (`sev-snp-h100` / `tdx-h100`):** Must declare `single-cvm` (or `aggregated`) topology. Multi-node
      disaggregated NIXL serving is **not** permitted on H100 CC because H100 lacks TEE-I/O link protection.
    - **Blackwell CC (`blackwell-cc`):** Supports `blackwell-tee-io` and multi-node disaggregated serving only when
      `DYN_CONFIDENTIAL_ALLOW_DISAGG_BLACKWELL` is explicitly enabled and all participating nodes pass attestation.
    - **Silicon roots vs. application PQ layer:** Hardware TEE quotes (`SEV-SNP`, `TDX`, GPU CC) currently terminate in
      **classical ECDSA silicon roots** from AMD/Intel/NVIDIA. Do **not** claim silicon quotes are post-quantum; report
      quantum resistance specifically at the application layer via **NIST Level 3 hybrid X-Wing HPKE**
      (`ML-KEM-768 + X25519`) and **hybrid `ES256+ML-DSA-65` receipts**.

### 3. Verify HPKE Envelope Enforcement, Headers & Metadata-Only Receipts

1. **Fail-closed plaintext rejection:**
   - Send a minimal non-sensitive plaintext probe (no secrets, no real tenant data) to the inference endpoint without an
     HPKE envelope.
   - Unless `DYN_CONFIDENTIAL_ALLOW_DIRECT_TLS` is explicitly enabled by the deployment contract, the endpoint **must**
     reject the unsealed plaintext request (HTTP `4xx`, e.g., `400`/`415`/`426` depending on gateway policy). If it
     returns `2xx` when plaintext is disallowed, fail verification immediately.
2. **Header binding & key epoch match:**
   - Issue a test HPKE-sealed request (using X-Wing `ML-KEM-768 + X25519` when `DYN_CONFIDENTIAL_REQUIRE_PQ_HPKE=1`)
     without logging prompt or response bodies.
   - Verify the response includes:
     - `x-infrastacks-enclave-binding`: Must match the canonical binding digest computed in step 1.
     - `x-infrastacks-key-epoch`: Must match the active `keyEpoch` (or an explicitly valid overlap epoch during rotation).
3. **Metadata-only receipt verification:**
   - When `DYN_CONFIDENTIAL_REQUIRE_SIGNED_RECEIPTS=1`, verify the returned receipt signature over the metadata-only
     payload (no prompt/response plaintext) using the attested receipt public key from step 1:
     - Classical mode: `ES256` (ECDSA P-256).
     - Post-quantum hybrid mode (`DYN_CONFIDENTIAL_REQUIRE_PQ_RECEIPTS=1`): **`ES256+ML-DSA-65`** — **both** the
       ECDSA P-256 signature and the ML-DSA-65 signature must verify. Partial verification (only one of the two) fails.

### 4. Emit `confidential_verify_artifact.json`

Write `${VERIFY_ROOT}/confidential_verify_artifact.json` with zero secret values and zero prompt/response bodies:

```json
{
  "verified": true,
  "bindingVersion": 4,
  "keyEpoch": 7,
  "hardwareMode": "blackwell-cc",
  "fipsMode": true,
  "pqHpke": true,
  "pqReceipts": true,
  "disaggregationMode": "blackwell-tee-io",
  "kvOffloadMode": "disabled",
  "imageDigest": "sha256:<64-hex>",
  "modelManifestSha256": "<64-hex>",
  "plaintextRejected": true,
  "enclaveBindingHeaderMatched": true,
  "receiptSignatureAlgorithm": "ES256+ML-DSA-65",
  "receiptVerified": true,
  "siliconRootAlgorithm": "ECDSA (classical AMD/Intel/NVIDIA silicon root)",
  "blockers": [],
  "checkedAt": "2026-12-19T00:00:00Z"
}
```

Set `"verified": true` **only** when every applicable check in steps 1–3 passes with live or operator-verified offline
evidence. Otherwise set `"verified": false` and list concrete, non-secret reasons in `"blockers"`.

## Canonical `DYN_CONFIDENTIAL_*` & `DYN_FIPS_*` Environment Variables

Only reference verified constants from `lib/env-names/src/lib.rs`:

| Variable | Purpose |
| --- | --- |
| `DYN_CONFIDENTIAL_MODE` | Enable confidential mode (attested ephemeral identity, TLS 1.3, zero-content logging, server-enforced `cache_salt`) |
| `DYN_CONFIDENTIAL_ATTESTATION_MODE` | Hardware mode: `sev-snp-h100`, `tdx-h100`, or `blackwell-cc` |
| `DYN_CONFIDENTIAL_MODEL_MANIFEST_SHA256` | Pinned SHA-256 (64 hex chars) of the served model weight manifest |
| `DYN_CONFIDENTIAL_IMAGE_DIGEST` | Pinned container image digest (`sha256:<64 hex chars>`) |
| `DYN_CONFIDENTIAL_ALLOW_DISAGG_BLACKWELL` | Permit disaggregated (multi-node NIXL) serving on Blackwell CC hardware only |
| `DYN_CONFIDENTIAL_KV_OFFLOAD_MODE` | KV offload mode: `disabled` (default) or `encrypted-enclave-only` |
| `DYN_CONFIDENTIAL_DISAGGREGATION_MODE` | Serving topology: `aggregated` (default), `single-cvm`, `disaggregated`, or `blackwell-tee-io` |
| `DYN_CONFIDENTIAL_TENANT_HMAC_KEY` | 64-hex (32-byte) key verifying `x-infrastacks-org-sig` (**never print or log**) |
| `DYN_CONFIDENTIAL_CLUSTER_ID` | Authoritative cluster ID (`^[A-Za-z0-9_-]{1,64}$`) bound into Enclave Binding v3/v4 |
| `DYN_CONFIDENTIAL_DEPLOYMENT_ID` | Authoritative deployment ID (`^[A-Za-z0-9_-]{1,64}$`) |
| `DYN_CONFIDENTIAL_ALLOW_DIRECT_TLS` | Permit Direct TLS plaintext requests (default `false`; fail-closed HPKE required) |
| `DYN_CONFIDENTIAL_REQUIRE_AKR` | Require adapter weights to be unsealed through attested key release |
| `DYN_CONFIDENTIAL_REQUIRE_PQ_HPKE` | Generate and strictly require X-Wing (`ML-KEM-768 + X25519`) HPKE requests |
| `DYN_CONFIDENTIAL_REQUIRE_SIGNED_RECEIPTS` | Generate ECDSA P-256 receipt key and sign every inference response |
| `DYN_CONFIDENTIAL_REQUIRE_PQ_RECEIPTS` | Generate ML-DSA-65 receipt key and sign hybrid `ES256+ML-DSA-65` receipts |
| `DYN_FIPS_MODE` | Require FIPS 140-3 validated cryptography and TLS 1.3 on every TLS config |
