<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 InfraStacks LLC. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# InfraStacks Fork of NVIDIA Dynamo

This repository (`Infrastacks/dynamo`) tracks upstream [`ai-dynamo/dynamo`](https://github.com/ai-dynamo/dynamo) and layers production security, confidential computing, and metering capabilities on top.

> **Upstream hygiene:** `README.md` and `docs/fern/` are kept intentionally identical to `upstream/main` so upstream syncs stay conflict-free and vendor-neutral features can be contributed back cleanly to `ai-dynamo/dynamo`.

---

## 1. Fork Capabilities

### A. Vendor-Neutral Capabilities (Structured for Upstream PRs)

| Capability | Key Paths | Description |
|---|---|---|
| **FIPS 140-3 Validated TLS 1.3** | `Cargo.toml`, `lib/runtime/Cargo.toml`, `lib/runtime/src/tls_utils.rs`, `lib/http-server/src/server.rs` | Switches rustls crypto provider to `aws-lc-rs` and wires `fips = ["rustls/fips"]` (`aws-lc-fips-sys`). When `DYN_FIPS_MODE=true` is set, startup fails closed unless the active crypto provider reports `fips() == true` (unless `DYN_FIPS_ALLOW_UNVALIDATED_DEV=true` is explicitly set for non-confidential local development). |
| **Phase 1 Confidential Mode** | `lib/llm/src/confidential/{mod,identity,guardrails,attestation}.rs`, `lib/llm/src/http/service/{openai,anthropic,service_v2}.rs` | Activates when `DYN_CONFIDENTIAL_MODE=true` (implies FIPS TLS 1.3 with no unvalidated-dev escape hatch). Enforces ephemeral in-memory keypair & session identity, zero prompt/error body logging, HMAC-SHA-256 tenant `cache_salt` isolation, and blocks disk/external KV offload and multi-node disaggregation unless Blackwell TEE-I/O is explicitly enabled. |
| **Hardware Attestation Endpoint** | `lib/llm/src/confidential/attestation.rs` | Exposes `GET /.well-known/attestation` (bounded concurrency semaphore) returning hardware attestation evidence bound via canonical SHA-256 `report_data` over TLS SPKI, pinned container image digest (`DYN_CONFIDENTIAL_IMAGE_DIGEST`), model weight manifest hash (`DYN_CONFIDENTIAL_MODEL_MANIFEST_SHA256`), and caller challenge nonce. |
| **Enclave Binding v1–v4** | `lib/llm/src/confidential/identity.rs`, `lib/llm/src/confidential/attestation.rs` | The binding covers the TLS SPKI, the X25519 HPKE key, and the image and model digests (v1), plus the deployment ID (v2), the cluster ID, guardrail digests and mode, and the ES256 receipt key (v3), and the X-Wing HPKE key and the ML-DSA-65 receipt key (v4). Each optional key is generated in memory only when its setting asks for it. The attestation bundle publishes exactly the fields that the binding hashes, so a verifier can recompute it. All keys come from `aws-lc-rs`. |
| **HPKE Relay Encryption** | `lib/llm/src/confidential/{hpke,padding}.rs` | Opens RFC 9180 HPKE envelopes (`DHKEM_X25519_HKDF_SHA256_AES_256_GCM` and `XWING_HKDF_SHA256_AES_256_GCM`) and seals buffered and SSE responses with a fresh response salt per response. Rejects stale requests, replays (`409`, `503` when the replay cache holds only live entries), binding mismatches (`409`), and inner headers outside a fixed allowlist (`422`). Verifies and produces size-bucket padding with an order-preserving compact JSON encoder. |
| **Signed Receipts** | `lib/llm/src/confidential/receipts.rs` | Signs a metadata-only receipt for each request: `ES256` with low-S signatures, or `ES256+ML-DSA-65` when post-quantum receipts are required. A receipt holds hashes, IDs, the guardrail verdict, and token counts, never prompt or completion text. |
| **In-Enclave Guardrails** | `lib/llm/src/confidential/enclave_guardrail.rs` | Calls a guardrail sidecar on a literal loopback address (no proxy, no redirects, bounded timeout and response size). Content that cannot be evaluated as text gets `422`. When guardrails are on, streamed output is held in the enclave (16 MiB per request, 128 MiB in total) until the whole output is evaluated. In `enforce` mode blocked output never leaves the enclave. In `audit` mode a block is recorded in the receipt. In both modes an evaluation error or a buffer overflow withholds the output. |
| **Default-Deny Confidential Routes** | `lib/llm/src/confidential/middleware.rs`, `lib/llm/src/http/service/service_v2.rs` | In confidential mode the frontend serves only `POST` on `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages`, and `/v1/responses` (through the HPKE, guardrail, and receipt middleware), and `GET` on `/.well-known/attestation`, `/health`, `/live`, `/metrics`, and `/v1/models`. Every other route answers `404`. Startup fails when a `DYN_HTTP_SVC_*_PATH` override, the admin API, or the batch gateway proxy is configured. |

### B. Fork-Only Infrastructure & Integrations

| Capability | Key Paths | Description |
|---|---|---|
| **Per-Request Metering** | `lib/runtime/src/config/environment_names.rs` (`metering` module) | Optional webhook batching for token and request metering (`MeteringGuard`) into the InfraStacks control plane. |
| **Supply-Chain & FIPS CI** | `.github/workflows/build-infrastacks-vllm-runtime.yml`, `.github/workflows/verify-fips-build.yml` | Generates CycloneDX SBOMs + Cosign image signatures on runtime builds and verifies real `aws-lc-fips-sys` FIPS compilation and tests. |

---

## 2. Environment Variables (FIPS & Confidential Mode)

| Variable | Purpose |
|---|---|
| `DYN_FIPS_MODE` | Enforces TLS 1.3 and a FIPS 140-3 validated rustls provider (`aws-lc-fips-sys`). |
| `DYN_FIPS_ALLOW_UNVALIDATED_DEV` | Development-only override allowing `DYN_FIPS_MODE` on non-FIPS builds (rejected when `DYN_CONFIDENTIAL_MODE=true`). |
| `DYN_CONFIDENTIAL_MODE` | Enables Phase 1 Confidential Mode guardrails, ephemeral identity, and `GET /.well-known/attestation`. |
| `DYN_CONFIDENTIAL_ATTESTATION_MODE` | Selects hardware TEE profile: `sev-snp-h100`, `tdx-h100`, or `blackwell-cc`. |
| `DYN_CONFIDENTIAL_IMAGE_DIGEST` | Pinned `sha256:<hex>` container image digest bound into attestation evidence. |
| `DYN_CONFIDENTIAL_MODEL_MANIFEST_SHA256` | SHA-256 digest of the model weight manifest bound into attestation evidence. |
| `DYN_CONFIDENTIAL_TENANT_HMAC_KEY` | Secret key used to derive per-tenant HMAC-SHA-256 `cache_salt` values. |
| `DYN_CONFIDENTIAL_KV_OFFLOAD_MODE` | Guardrail check rejecting disk/external KV offload in Confidential Mode. |
| `DYN_CONFIDENTIAL_ALLOW_DISAGG_BLACKWELL` | Permits disaggregated prefill/decode only on Blackwell TEE-I/O deployments. |
| `DYN_CONFIDENTIAL_CLUSTER_ID` | Cluster ID (`^[A-Za-z0-9_-]{1,64}$`) bound into Enclave Binding v3/v4 and receipts. Needs `DYN_CONFIDENTIAL_DEPLOYMENT_ID`. |
| `DYN_CONFIDENTIAL_DEPLOYMENT_ID` | Deployment ID bound into the binding, the HPKE request AAD, and receipts. HPKE requests get `503` when it is not set. |
| `DYN_CONFIDENTIAL_ALLOW_DIRECT_TLS` | Accepts plaintext JSON over the attested TLS listener. Off by default: plaintext inference requests get `422 hpke_required`. |
| `DYN_CONFIDENTIAL_REQUIRE_AKR` | Recorded in the confidential policy. The `lora-preload` init container enforces attested key release for adapter weights. |
| `DYN_CONFIDENTIAL_REQUIRE_PQ_HPKE` | Generates an X-Wing key and refuses the classical HPKE suite (`422`). Needs both IDs and contradicts `DYN_CONFIDENTIAL_ALLOW_DIRECT_TLS`. |
| `DYN_CONFIDENTIAL_REQUIRE_SIGNED_RECEIPTS` | Generates an ES256 receipt key and signs a receipt for each request. Needs both IDs. |
| `DYN_CONFIDENTIAL_REQUIRE_PQ_RECEIPTS` | Adds an ML-DSA-65 key; receipts become `ES256+ML-DSA-65`. Needs `DYN_CONFIDENTIAL_REQUIRE_SIGNED_RECEIPTS=true` and both IDs. |
| `DYN_CONFIDENTIAL_GUARDRAIL_ENABLED` | Turns on the in-enclave guardrail. When it is off, any other `DYN_CONFIDENTIAL_GUARDRAIL_*` setting fails startup. |
| `DYN_CONFIDENTIAL_GUARDRAIL_MODEL` | Guardrail model ID (`<org>/<model>`). |
| `DYN_CONFIDENTIAL_GUARDRAIL_IMAGE_DIGEST` | Non-zero `sha256:<hex>` digest of the guardrail sidecar image. |
| `DYN_CONFIDENTIAL_GUARDRAIL_MANIFEST_SHA256` | Non-zero SHA-256 of the guardrail model manifest. |
| `DYN_CONFIDENTIAL_GUARDRAIL_MODE` | `enforce` or `audit`. |
| `DYN_CONFIDENTIAL_GUARDRAIL_FAILURE_POLICY` | Absent or `fail_closed`. |
| `DYN_CONFIDENTIAL_GUARDRAIL_ENDPOINT` | `http://127.0.0.1:<port>` or `http://[::1]:<port>` (default `http://127.0.0.1:8085`). |
| `DYN_CONFIDENTIAL_GUARDRAIL_TIMEOUT_MS` | Sidecar timeout, `100`–`30000` ms (default `5000`). |

---

## 3. Local Verification Commands

```bash
# Verify FIPS 140-3 validated provider (requires Go + CMake/Ninja for aws-lc-fips-sys)
cargo test -p dynamo-runtime --features fips tls_utils

# Verify Confidential Mode: startup policy, Enclave Binding v1–v4 and HPKE/receipt
# golden vectors shared with the private SDKs, replay defense, padding, guardrails,
# the route gate, and /.well-known/attestation
cargo test --locked -p dynamo-llm --lib confidential
```

---

## 4. Branching & Upstream OSS Contribution Playbook

This fork follows upstream [`ai-dynamo/dynamo` contribution guidelines](CONTRIBUTING.md):

1. **Keep `dev` / `main` clean of upstream doc edits:** Never edit `README.md` or `docs/fern/` for fork-only branding; document fork deltas here in `INFRASTACKS.md`.
2. **Syncing upstream:** Merge `upstream/main` into `dev`, verify CI and local tests, then open a documented PR from `dev` to `main`.
3. **Sending features upstream to `ai-dynamo/dynamo`:**
   - Open a **Dynamo Enhancement Proposal (DEP)** or feature issue on `ai-dynamo/dynamo` first for architectural features (e.g., FIPS TLS, Confidential Mode).
   - Create a fresh, single-purpose branch directly off `upstream/main` (never from `dev` or `main`), and cherry-pick only the vendor-neutral commits — excluding `INFRASTACKS.md`, metering hooks, and `.github/workflows/build-infrastacks-*.yml`.
   - Include **Apache-2.0 SPDX headers** on every new file.
   - Sign every commit with both **DCO sign-off (`git commit -s`)** and **GPG/SSH cryptographic signing (`git commit -S`)** so GitHub displays `Verified` per `CONTRIBUTING.md`.
