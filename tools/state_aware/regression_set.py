"""Pinned inputs for the approved research-only regression study."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs/research/regression-gate-skin-look-ablation.json"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path=MANIFEST):
    raw = Path(path).read_bytes()
    manifest = json.loads(raw)
    keys = [c["key"] for c in manifest["clips"]]
    if manifest["schema"] != 1 or len(keys) != 30 or len(set(keys)) != len(keys):
        raise ValueError("expected the frozen 30-clip research manifest")
    return manifest, hashlib.sha256(raw).hexdigest()


def work(manifest):
    return ROOT / manifest["work"]


def media(manifest, side):
    return work(manifest) / "media" / side


def provenance(path, key, side, manifest_hash):
    path = Path(path)
    receipt = json.loads(path.with_suffix(".json").read_text())
    if (receipt["key"] != key or receipt["side"] != side or
            receipt["manifest_sha256"] != manifest_hash):
        raise ValueError(f"render provenance mismatch: {path}")
    if digest(path) != receipt["video_sha256"]:
        raise ValueError(f"render bytes changed: {path}")
    return receipt
