# Encrypted model format (`.hxm`)

## Why
AOT compilation already turns the ONNX graph into native code. What would otherwise ship in the clear is the weights blob `<stem>.weights.bin`. With `ENCRYPT` on `halide_onnx_add_model` (or `halide_onnx_aot --encrypt`), the compiler writes `<stem>.hxm` instead, and the descriptor's `weights_filename` points at it.

The `CompiledModel` API is unchanged:
- `Session` and `YunetDetector` take an optional `const ModelKeys&`, defaulting to `embedded_keys()`.
- They accept either format, detected by the magic bytes.
- Either way, the decrypted bytes must still match the descriptor's `weights_sha256`.

YuNet (`yunet`, `yunet_profile`) ships encrypted. The test fixtures and `sa_controller` stay plaintext.

## Container (`src/platform/hxm.cpp`)
| Offset | Field | Content |
|---|---|---|
| 0 | magic | `HXM1` |
| 4 | version, reserved | u16 = 1, u16 = 0 |
| 8 | key id | u32 BE: which master key (0 = embedded; licensed keys later) |
| 12 | model fingerprint | `Graph::model_sha256` (32 bytes) of the source ONNX |
| 44 | nonce | 16 bytes from the system RNG, the AES-CTR initial counter |
| 60 | length | u64 BE plaintext byte count (must equal `weight_bytes`) |
| 68 | payload | AES-256-CTR ciphertext of the serialized weights |
| end − 32 | tag | HMAC-SHA-256 over bytes 0 … end − 33 |

The weight table stays in the compiled descriptor and is not duplicated in the file.

Crypto uses Windows CNG (`bcrypt`): AES-ECB keystream for CTR, HMAC-SHA-256 and `BCryptGenRandom`. It's the same OS library the SHA-256 code already uses, so it adds no third-party dependency.

## Key derivation
Two domain-separated 32-byte keys, from one context `ctx = key_id || model_fingerprint`:
- `enc_key = HMAC-SHA-256(master_key, "hxm-enc" || ctx)`, the AES-256-CTR key;
- `mac_key = HMAC-SHA-256(master_key, "hxm-mac" || ctx)`, the HMAC-SHA-256 tag key.

"File key" below means this pair.
- **The fingerprint binds weights to their compiled code:** a `.hxm` only loads in the binary compiled from the same ONNX.
- **Load:** check length and fingerprint, verify the tag in constant time, decrypt straight into the session's weight buffer, then wipe the derived and master keys.
- **Failure modes:** a wrong file, a wrong binary, tampering or a wrong key all give one clean load error. Weights are never partially used.

## Phase 1 (now): master key in the binary
- CMake (`cmake/MasterKey.cmake`) generates `hxm_master_key.h`, holding the key XOR-split with a random mask, so neither the key nor the mask appears as a plain string.
- **Release builds set `HALIDE_ONNX_MASTER_KEY_FILE`** to a 64-hex-digit key kept outside the repo.
- Without it, each build directory generates its own development key (`hxm-development.key`, not cryptographically random). Never ship that.
- The key is compiled into both `halide_onnx_aot` (sealing) and the runtime (opening). Changing it rebuilds every encrypted model.
- This deters casual copying, model swapping and tampering.
- **Not protection against a determined reverse engineer:** the key is in the binary, and the decrypted weights live in process memory.

## Phase 2 (later): licence-bound keys
Planned licensing flow, not built yet:
1. A purchase through polar.sh issues a licence key.
2. The app registers the key with our server, which binds it to the machine's HWID in Postgres (key ↔ HWID match).

How models plug into it:
- **The server issues a model key** for that licence and machine: it wraps the per-model `file_key` (or a `key_id` master) under a key derived from the licence key plus the HWID.
- The client caches the wrapped key and unwraps it locally at load, so it works offline after activation.
- Revoking or rebinding a licence on the server stops new model keys from being issued. Re-encrypting models under a new `key_id` invalidates old caches.
- Phase 1 files keep working: `key_id` 0 means the embedded master key.

**Open questions:**
- HWID composition and how much hardware change it tolerates;
- the offline grace period;
- whether the server ever ships weights rather than just keys.
