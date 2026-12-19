## Description: <br>
Independently verify a running Confidential NVIDIA Dynamo endpoint (TEE attestation, Enclave Binding v1–v4, fail-closed HPKE enforcement, key epochs, and hybrid PQ receipts) and emit `confidential_verify_artifact.json`. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA / InfraStacks (confidential-computing contribution) <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Security engineers, platform operators, and automated release gates verify a live Confidential Dynamo v1.8.0+ inference endpoint—either standalone or as a pre-promotion gate—before routing regulated or sensitive tenant traffic. Validates fresh nonce-bound `/.well-known/attestation` claims, Enclave Binding v1–v4 hashes, CPU TEE (`sev-snp` / `tdx`) and NVIDIA GPU CC evidence (`sev-snp-h100`, `tdx-h100`, `blackwell-cc`), plaintext HPKE rejection, `x-infrastacks-enclave-binding` / `x-infrastacks-key-epoch` headers, and `ES256` or `ES256+ML-DSA-65` metadata-only receipts. Deployment, fabric diagnostics, pod troubleshooting, and recipe discovery are out of scope. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [No] <br>
**Credential Type(s):** [Other [Optional TLS client certs / offline silicon root certificates for air-gapped environments]] <br>

Do not include secrets, HPKE private keys, tenant HMAC keys, or plaintext prompt/response bodies in prompts/logs/output; use least-privilege access and verify receipts strictly from metadata. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills, or misrepresent classical silicon roots as post-quantum. <br>
Mitigation: Enforce explicit honest hardware/cryptographic boundaries (classical ECDSA silicon roots vs. application-layer NIST Level 3 hybrid X-Wing HPKE and ML-DSA-65 receipts; H100 CC `single-cvm` vs. Blackwell CC `blackwell-tee-io`). Fail closed on missing claims, unreachable verifiers, or partial hybrid signature checks. <br>

## Reference(s): <br>
- [SKILL.md](SKILL.md) <br>
- [Confidential Recipes README](../../recipes/confidential/README.md) <br>
- [InfraStacks Academy — Dynamo](https://academy.infrastacks.com/dynamo) <br>
- [InfraStacks DGD Generator](https://academy.infrastacks.com/resources/dynamo-dgd) <br>

## Skill Output: <br>
**Output Type(s):** [Files, Shell commands, Analysis] <br>
**Output Format:** [JSON `confidential_verify_artifact.json` verification artifact, captured non-secret attestation metadata, and verification/offline commands] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Verification succeeds (`"verified": true`) only when nonce freshness, Enclave Binding v1–v4, pinned image/model digests, hardware CC quotes, fail-closed HPKE rejection, header binding, key epoch, and receipt signatures all pass. In offline or air-gapped environments without reachable CRL/VCEK services, the skill reports the blocker honestly, sets `"verified": false`, and provides exact offline verification commands without fabricating live attestation results.] <br>

## Evaluation Tasks: <br>
6 evaluation tasks (4 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions
- **Security:** Is it safe to use? Scored by `security` (100%).
- **Correctness:** Is the answer correct? Scored by `accuracy` (100%).
- **Discoverability:** Was the right skill loaded when needed? Scored by `skill_execution` (100%).
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight combination of `skill_efficiency` (50%) and `token_efficiency` (50%).
- **Overall:** Gates publication verdict on every configured dimension passing for at least one supported agent.

### Underlying signals
- `security`: Checks unsafe operations, secret/key/body leakage, and fail-closed verification behavior.
- `skill_execution`: Checks whether `dynamo-confidential-verify` was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: Measures tool-call productivity.
- `accuracy`: Checks final-answer correctness, including honest hardware and PQ boundaries.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks whether expected workflow behavior was followed.
- `token_efficiency`: Uses actual uncached prompt plus completion usage.
