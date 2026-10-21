# Encrypted model format (`.hxm`): design, not implemented

## Why
AOT compilation already turns the ONNX graph into native code. What still ships in the clear is the weights blob `<stem>.weights.bin` (`src/aot.cpp`), described by `WeightSpec` (`include/halide_onnx/compiled_model.h`) and validated in `src/session.cpp`. `.hxm` replaces that blob. The compiled code, the `CompiledModel` API and the runtime behaviour stay the same; only the weight loader changes.

## Container
| Field | Content |
|---|---|
| magic, version | `HXM1`, u16 |
| model fingerprint | `Graph::model_sha256` (32 bytes) of the source ONNX |
| key id | u32: which key decrypts it (rotation, and licensed keys later) |
| nonce | 16 bytes, random per file |
| weight table | `WeightSpec` offsets and counts (inside the ciphertext) |
| payload | AES-256-CTR ciphertext of the table + weights |
| tag | HMAC-SHA-256 over everything above |

Crypto comes from FFmpeg's libavutil (`av_aes_ctr_*`, `av_hmac_*`), so Halide and FFmpeg remain the only native dependencies.

## Key derivation
Two domain-separated 32-byte keys, from one context `ctx = key_id || model_fingerprint`:
- `enc_key = HMAC-SHA-256(master_key, "hxm-enc" || ctx)`, the AES-256-CTR key;
- `mac_key = HMAC-SHA-256(master_key, "hxm-mac" || ctx)`, the HMAC-SHA-256 tag key.

"File key" below means this pair.
- **The fingerprint binds weights to their compiled code:** a `.hxm` only loads in the binary compiled from the same ONNX.
- **Load:** verify the tag first, decrypt straight into the session's weight buffer, then wipe the keys and the plaintext staging.
- **Failure modes:** a wrong file, a wrong binary, tampering or a wrong key all give the same clean load error. Never partial weights.

## Phase 1 (now): master key in the binary
- The master key is embedded in the runtime, split and XOR-masked so it isn't a plain string. This deters casual copying, model swapping and tampering.
- **Not protection against a determined reverse engineer:** the decrypted weights live in process memory.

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
