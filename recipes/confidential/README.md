<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-FileCopyrightText: InfraStacks confidential-computing contribution.
SPDX-License-Identifier: Apache-2.0
-->

# Confidential NVIDIA Dynamo Recipes (v1.8.0+)

Certified production `DynamoGraphDeployment` (DGD) recipes for running vLLM on attested CPU+GPU Confidential Computing
(CC) nodes with fail-closed HPKE encryption, post-quantum hybrid cryptography, and metadata-only signed receipts.

For interactive DGD generation, hardening checklists, and hands-on learning labs:

- **InfraStacks Academy — Dynamo:** <https://academy.infrastacks.com/dynamo>
- **Interactive Dynamo DGD Generator:** <https://academy.infrastacks.com/resources/dynamo-dgd>

## Available Recipes

| Recipe | Hardware Mode | Topology | FIPS 140-3 | PQ HPKE & Receipts |
| --- | --- | --- | --- | --- |
| [`vllm/agg-h100-cc/deploy.yaml`](vllm/agg-h100-cc/deploy.yaml) | `sev-snp-h100` (AMD SEV-SNP + H100 CC) | `single-cvm` | Optional (`DYN_FIPS_MODE=1`) | X-Wing HPKE + `ES256+ML-DSA-65` |
| [`vllm/agg-blackwell-cc/deploy.yaml`](vllm/agg-blackwell-cc/deploy.yaml) | `blackwell-cc` (Blackwell CC / TEE-I/O) | `blackwell-tee-io` | Enabled (`DYN_FIPS_MODE=1`) | X-Wing HPKE + `ES256+ML-DSA-65` |

## Honest Hardware & Cryptographic Boundaries

1. **Hopper H100 CC (`sev-snp-h100` / `tdx-h100`):** Use `single-cvm` (or `aggregated`) topology. Multi-node
   disaggregated NIXL serving is disallowed on H100 CC because H100 does not provide TEE-I/O link protection.
2. **Blackwell CC (`blackwell-cc`):** Supports `blackwell-tee-io` and multi-node disaggregated serving when
   `DYN_CONFIDENTIAL_ALLOW_DISAGG_BLACKWELL=1` is explicitly configured and every node passes attestation.
3. **Classical silicon roots vs. application PQ layer:** Hardware TEE quotes (`SEV-SNP`, `TDX`, NVIDIA GPU CC) terminate
   in **classical ECDSA silicon roots**. Post-quantum protection applies at the application layer via **NIST Level 3
   hybrid X-Wing HPKE** (`ML-KEM-768 + X25519`) and **hybrid `ES256+ML-DSA-65` metadata-only receipts**.

## Prerequisites

1. **Pin real digests before applying:** Replace every placeholder `sha256:...` value in `DYN_CONFIDENTIAL_IMAGE_DIGEST`
   and `DYN_CONFIDENTIAL_MODEL_MANIFEST_SHA256` with the exact SHA-256 digests of your deployed runtime image and model
   weight manifest.
2. **Pre-create referenced Kubernetes secrets** (never commit secret values into YAML):
   - `hf-token-secret` with key `HF_TOKEN` (if pulling gated model weights)
   - `confidential-tenant-hmac` with key `DYN_CONFIDENTIAL_TENANT_HMAC_KEY` (64-hex / 32-byte key for verifying
     `x-infrastacks-org-sig`)
3. **Key rotation note:** These manifests use only verified `DYN_CONFIDENTIAL_*` and `DYN_FIPS_*` constants from
   `lib/env-names/src/lib.rs`. Key epoch rotation timing (`keyEpoch` and overlap windows) is governed by the runtime
   key-rotation configuration rather than separate `DYN_CONFIDENTIAL_*` env-name constants.

## Deploy & Verify Workflow

1. Deploy the selected recipe with the **`dynamo-deploy-recipe`** skill.
2. Before promoting tenant or regulated traffic, run the **`dynamo-confidential-verify`** skill to validate:
   - `GET /.well-known/attestation?nonce=<64-hex>` and Enclave Binding v1–v4 hashes
   - CPU TEE quote and NVIDIA GPU CC evidence
   - Fail-closed HPKE plaintext rejection (`DYN_CONFIDENTIAL_ALLOW_DIRECT_TLS` unset/false)
   - `x-infrastacks-enclave-binding` and `x-infrastacks-key-epoch` headers
   - `ES256+ML-DSA-65` metadata-only receipt signatures
   - Emitted `confidential_verify_artifact.json`
