# Master key and licensing (early-release checklist)

## Today (phase 1): one master key, embedded
**It isn't per-user or per-licence.** Every copy of a given release build embeds the same master key, and every `.hxm` model in that release is sealed under it (`key_id` 0). A licence doesn't unlock models yet: anyone with a copy of the binary can load its models. Phase 1 deters casual extraction, model swapping and tampering. It is not licence enforcement.

| Item | Where it lives | Rules |
|---|---|---|
| **Production master key** | A 64-hex-digit text file **outside the repo**, e.g. on the release build machine and in the password manager or CI secret store. Never on G:, never in git or in artefact uploads. | One per release line. Back it up offline. Losing it means re-sealing every model. |
| **Build input** | `HALIDE_ONNX_MASTER_KEY_FILE=<path>` at CMake configure time. | Release builds must set it. CI fails the release job if it's unset. |
| **Development keys** | `cmake-build-*/hxm-development.key`, auto-generated per build folder. | Not cryptographically random. Never ship a build made with one. |
| **In the shipped binary** | The runtime library holds the key XOR-split with a random per-build mask (`hxm_master_key.h`, generated). `halide_onnx_aot` holds it too, but it's a build tool and never ships. | No plain-string key in the binary. Determined reverse engineering can still recover it. |
| **Model files** | `<model>_cuda.hxm` next to the backend executable (or a models folder), on the CDN with the installer. | Each file is bound to its compiled model (fingerprint) and is tamper-checked (HMAC). |

**Rotation:** to retire a key:
1. Change the key file.
2. Reconfigure and rebuild (the key file is a configure dependency), so every encrypted model is re-sealed.
3. Ship the new binary and the new `.hxm` files together. Old `.hxm` files won't load in the new build, and vice versa.

## Phase 2: licence-bound model keys
The goal is that a model only decrypts on a machine with a valid licence:
- The server never ships the master key. It returns that release's model key (`key_id` ≥ 1) **wrapped to this machine**, using a per-machine key pair:
  1. At activation, the app generates an ECDH P-256 key pair (Windows CNG). It stores the private key DPAPI-protected and sends the public key with the licence key and HWID hash.
  2. The server records the public key against the activation. Per model key, it derives `wrap = HKDF(ECDH(server_ephemeral, machine_public), "hxm-wrap" || licence_id || key_id)` and returns `AES-256-GCM(wrap, model_key)` together with its ephemeral public key.
  3. The client recomputes the same ECDH secret with its private key and unwraps. Nothing the client needs is a server secret, and nothing a copied cache needs is portable: the private key is bound to this Windows user and machine by DPAPI.
  - A simpler fallback, deliberately weaker: `wrap = HKDF(licence_key, HWID hash || key_id)`. The server can compute it because it stores the licence key, and so can the client. But anyone holding the licence key and a matching HWID can unwrap. Prefer ECDH.
- The backend's `LicensedKeys : ModelKeys` unwraps in memory at load. `Session` and `YunetDetector` already accept a `ModelKeys`, so no API change is needed.
- Models for phase 2 are sealed under `key_id` ≥ 1 masters that live **only on the server and the release build machine**, never in the binary.
- **This gives real enforcement:** a copied binary without activation can't load the models. A patched binary still can't, because the key isn't in it.
- **Limitation:** once decrypted, the weights live in process memory. A determined attacker on an activated machine can still extract them.

## Registration loop (proposed)
```mermaid
sequenceDiagram
  participant U as User
  participant P as polar.sh
  participant S as Licence server (Postgres)
  participant A as App / backend
  U->>P: Pay
  P->>S: Webhook: order → create licence (key, plan, expiry)
  P-->>U: Licence key + CDN download link
  U->>A: First run (no cached activation)
  A->>U: Ask for licence key
  A->>S: Activate(licence key, HWID, app version, nonce)
  S-->>A: Signed activation token (+ wrapped model keys, phase 2)
  A->>A: Cache token (DPAPI-protected)
  Note over A,S: Every later run
  A->>S: Validate(token, HWID, nonce)
  S-->>A: Signed status (valid / expired / revoked) + refreshed token
```

## Checklist: decisions and problems to solve
**Server and payments**
- [ ] polar.sh webhook → licence row (licence key, customer, plan, status, expiry, max machines). Verify webhook signatures; make it idempotent on order ID.
- [ ] Subscription states: renew, cancel (valid until period end), refund/chargeback (revoke), upgrade.
- [ ] Postgres tables: `licences`, `activations (licence, hwid_hash, first_seen, last_seen, app_version)`, `events` (audit).
- [ ] Rate-limit activate/validate per IP and per licence; lock out brute-forcing of licence keys.

**HWID**
- [ ] Composition, hashed and salted, never stored raw. Candidates: Windows `MachineGuid`, the system volume serial, CPU brand, the primary disk serial.
- [ ] Tolerance: survive one changed component (fuzzy match, e.g. 2 of 3 must match). A GPU swap shouldn't deactivate.
- [ ] Machine limit per licence, plus a self-service "deactivate this machine" / transfer.

**Client storage**
- [ ] Cache the activation token in `%LOCALAPPDATA%\<product>\activation.bin`, encrypted with DPAPI (`CryptProtectData`, user scope), so a copy to another account or machine is useless.
- [ ] Never store the licence key in plain text after activation; the token is enough.

**Token integrity**
- [ ] The server signs tokens and status responses (ECDSA P-256, available in Windows CNG). The app pins the server's public key in the binary and verifies before trusting anything.
- [ ] Include the HWID hash, licence ID, expiry, issued-at and the client nonce in the signed payload, which prevents replay and moving a token between machines.
- [ ] TLS with certificate validation for all calls; a signature check even over TLS.

**Validation policy**
- [ ] Online check every run, or at most every N hours to be kind to the server.
- [ ] **Offline grace period:** e.g. 7 days since the last successful validation, then degrade (no model loads) with a clear message.
- [ ] Clock tampering: track the monotonic last-seen time in the token cache. If the clock goes backwards past the last check, require online validation.
- [ ] What "invalid" does: show a clear UI reason (expired / revoked / machine limit) and a renew link. Never crash mid-conversion.

**Models (phase 2)**
- [ ] Per-release `key_id`. The server returns wrapped model keys only for releases the licence covers.
- [ ] Wrapped keys are cached inside the DPAPI token, so offline-grace runs can still load models.
- [ ] Revocation stops future validations. Already-cached keys expire with the grace period.

**Distribution**
- [ ] CDN download links signed and time-limited. Publish the installer hash; Authenticode-sign the binaries.
- [ ] Models ship with the installer, or download on first activation (smaller installer, models gated by licence).

**Hardening (later, cost/benefit)**
- [ ] Binary integrity self-check, anti-debug and string obfuscation are all deterrents only. Phase 2's server-held keys are the real protection.
- [ ] Telemetry/privacy: only send what licensing needs (licence ID, HWID hash, version); document it in the privacy policy.
