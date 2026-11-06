"""Scene encoder: small-CNN SSL pretraining + 8D context export (SceneEncoder-owned).

Input schema (written by OvernightData via prepare_overnight_views.py):
  cmake-build-director/overnight-v1/encoder-data/dataset.json
  cmake-build-director/overnight-v1/contract.json (frozen v5 freeze)

Method (honest label): VICReg-style view-consistency + variance/covariance
anti-collapse on same-shot pairs. NOT an exact reproduction of the supplied
PRH paper / LeJEPA. No colour jitter, no labels, no cross-cut positives.

Embedding export: for each baseline choice-data decision id, read TRUE SDR
source frames from the local v5 C: cache only (no G: reads): pair decisions
use manifest pairs[] S-array, damage decisions use shots[] S-array, slider
decisions use sliders[] S-array. A/B/H arrays are HDR renders and are NEVER
loaded as source context. Same preprocess for all (aspect-fit LANCZOS +
black pad 160x96, dtype-branched uint16->8bit scale), frame-averaged, PCA
32->8 fit on ssl_train pretraining images only. Damage variants use same
original source as clean; both sides share source context. Per-decision
source-array byte hashes recorded in provenance.

Usage:
  python tools/state_aware/train_scene_encoder.py            # full run
  python tools/state_aware/train_scene_encoder.py --export-only  # reuse checkpoint
"""
import argparse
import ast
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "state_aware"))


def _lazy_deps():
    from PIL import Image  # noqa: E402 (documented PIL LANCZOS path; do not swap)
    from loupe import title_group  # noqa: E402
    from training_progress import Progress  # noqa: E402
    return Image, title_group, Progress


Image, title_group, Progress = None, None, None


def _ensure_deps():
    global Image, title_group, Progress
    if Image is None:
        Image, title_group, Progress = _lazy_deps()
    return Image, title_group, Progress


OUT = REPO / "cmake-build-director" / "overnight-v1"
DATA = OUT / "encoder-data"
ENC = OUT / "encoder"
V5 = REPO / "cmake-build-director" / "loupe-pixels-v5"

SEED = 20261021
EPOCHS = 60
BATCH = 32
LR = 3e-3
WD = 1e-4
TARGET_W, TARGET_H = 160, 96
EMB_D, PROJ_D = 32, 64
W_INV, W_VAR, W_COV = 1.0, 1.0, 0.04
VAR_TARGET = 1.0
CKPT_EVERY = 10
GRAD_CLIP = 1.0


def sha_file(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(n), b""):
            h.update(chunk)
    return h.hexdigest()


_FILE_HASH_CACHE = {}


def sha_file_cached(path):
    key = str(path)
    if key not in _FILE_HASH_CACHE:
        _FILE_HASH_CACHE[key] = sha_file(path)
    return _FILE_HASH_CACHE[key]


def decode_identity_hash(ent):
    ident = ent.get("identity", {})
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()


def preprocess_arr(arr):
    _ensure_deps()
    """RGB frame -> 160x96 uint8 RGB, aspect-fit LANCZOS + black pad.

    Dtype-branched (never value-branched): uint16 scales /257, uint8 is
    identity. A dark uint16 frame with max<=255 must NOT take a uint8 path.
    Anything else is rejected.
    """
    if arr.dtype == np.uint16:
        a8 = (arr / 257.0).round().clip(0, 255).astype(np.uint8)
    elif arr.dtype == np.uint8:
        a8 = arr
    else:
        raise ValueError(f"unsupported frame dtype {arr.dtype}; want uint16 or uint8")
    if a8.ndim != 3 or a8.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB, got {a8.shape}")
    img = Image.fromarray(a8, "RGB")
    w, h = img.size
    s = min(TARGET_W / w, TARGET_H / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    small = img.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (TARGET_W, TARGET_H), (0, 0, 0))
    canvas.paste(small, ((TARGET_W - nw) // 2, (TARGET_H - nh) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def check_preprocess_contract(a8):
    assert a8.dtype == np.uint8 and a8.shape == (TARGET_H, TARGET_W, 3), (
        f"preprocess contract violated: {a8.dtype} {a8.shape}")


def build_model():
    import torch
    import torch.nn as nn

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            )
            self.head = nn.Sequential(
                nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64))

        def forward(self, x, proj=False):
            z = self.body(x)
            return self.head(z) if proj else z

    return Enc


def vicreg_loss(za, zb):
    """VICReg-style loss; covariance term is off-diagonal SUM/d (standard)."""
    import torch
    inv = torch.mean((za - zb) ** 2)
    std_a = torch.sqrt(za.var(dim=0, unbiased=False) + 1e-4)
    std_b = torch.sqrt(zb.var(dim=0, unbiased=False) + 1e-4)
    var_a = torch.mean(torch.relu(VAR_TARGET - std_a))
    var_b = torch.mean(torch.relu(VAR_TARGET - std_b))
    var = 0.5 * (var_a + var_b)
    xa = za - za.mean(dim=0, keepdim=True)
    xb = zb - zb.mean(dim=0, keepdim=True)
    n = za.shape[0]
    d = za.shape[1]
    ca = (xa.T @ xa) / max(n - 1, 1)
    cb = (xb.T @ xb) / max(n - 1, 1)
    off = ~torch.eye(d, dtype=torch.bool, device=ca.device)
    cov = (ca[off].pow(2).sum() / d + cb[off].pow(2).sum() / d) / 2.0
    return W_INV * inv + W_VAR * var + W_COV * cov, float(inv), float(var), float(cov)


def load_pairs():
    ds = json.loads((DATA / "dataset.json").read_text())
    contract = json.loads((OUT / "contract.json").read_text())
    return ds, contract


def validate_leakage(ds, contract):
    _ensure_deps()
    """Leakage guards; called BEFORE optimizer creation in run_train."""
    rated_groups = set(contract["canonical_title_groups"])
    split = json.loads((REPO / "tools" / "state_aware" / "split.json").read_text())
    excluded = sorted(rated_groups | set(split["validation"]) | set(split["test"]))
    pre_titles = sorted({p["title"] for p in ds["pairs"]})
    assert not (set(pre_titles) & rated_groups), "pretraining/ratings overlap"
    held_out = set(split["validation"]) | set(split["test"])
    for t in pre_titles:
        assert title_group(t) not in rated_groups, t
        assert title_group(t) not in held_out, t
    tr = [p for p in ds["pairs"] if p["split"] == "ssl_train"]
    va = [p for p in ds["pairs"] if p["split"] == "ssl_val"]
    assert len(tr) >= 100, f"too few train pairs: {len(tr)}"
    assert len({p["title"] for p in ds["pairs"]}) >= 4, "need >=4 pretraining titles"
    tr_groups = {(p["title"], p["source"], p["scene"]) for p in tr}
    va_groups = {(p["title"], p["source"], p["scene"]) for p in va}
    assert not (tr_groups & va_groups), "ssl_train/ssl_val shot groups overlap"
    return tr, va, pre_titles, excluded


def run_train(prog):
    import torch
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing silent CPU fallback")
    dev = torch.device("cuda")
    try:
        torch.cuda.set_per_process_memory_fraction(0.4, 0)
    except Exception as e:
        raise RuntimeError(f"GPU memory-fraction cap failed: {e}")
    torch.cuda.empty_cache()

    ds, contract = load_pairs()
    tr, va, pre_titles, excluded = validate_leakage(ds, contract)
    steps_per_epoch = (len(tr) + BATCH - 1) // BATCH
    total_steps = steps_per_epoch * EPOCHS

    def load(rec, side):
        a = np.asarray(Image.open(REPO / rec[f"path_{side}"]).convert("RGB"))
        check_preprocess_contract(a)
        return torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1)

    Enc = build_model()
    torch.manual_seed(SEED)
    model = Enc().to(dev)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(init_state, ENC / "init_random.pt")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    hist = []
    t0 = time.monotonic()
    peak = 0.0
    step = 0

    for ep in range(1, EPOCHS + 1):
        model.train()
        idx = np.random.RandomState(SEED + ep).permutation(len(tr))
        tot = tinv = tvar = tcov = 0.0
        nb = 0
        for s in range(0, len(tr), BATCH):
            chunk = [tr[i] for i in idx[s:s + BATCH]]
            xa = torch.stack([load(r, "a") for r in chunk]).to(dev)
            xb = torch.stack([load(r, "b") for r in chunk]).to(dev)
            opt.zero_grad()
            loss, inv, var, cov = vicreg_loss(model(xa, True), model(xb, True))
            if not np.isfinite(float(loss.item())):
                raise RuntimeError(f"nonfinite loss at epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            step += 1
            tot += float(loss.item())
            tinv += inv
            tvar += var
            tcov += cov
            nb += 1
        model.eval()
        if va:
            with torch.no_grad():
                vt = vinv = vvar = vcov = 0.0
                nvb = 0
                for s in range(0, len(va), BATCH):
                    chunk = va[s:s + BATCH]
                    xa = torch.stack([load(r, "a") for r in chunk]).to(dev)
                    xb = torch.stack([load(r, "b") for r in chunk]).to(dev)
                    loss, inv, var, cov = vicreg_loss(model(xa, True), model(xb, True))
                    lv = float(loss.item())
                    if not np.isfinite(lv):
                        raise RuntimeError(f"nonfinite val loss at epoch {ep}")
                    vt += lv
                    vinv += inv
                    vvar += var
                    vcov += cov
                    nvb += 1
            vrow = {"ssl_val_loss": vt / nvb, "val_inv": vinv / nvb,
                    "val_var": vvar / nvb, "val_cov": vcov / nvb}
        else:
            vrow = {"ssl_val_loss": None, "val_inv": None,
                    "val_var": None, "val_cov": None}
        peak = max(peak, torch.cuda.max_memory_allocated(0) / 1e9)
        row = {"epoch": ep, "total_epochs": EPOCHS, "step": step,
               "total_steps": total_steps, "batches_this_epoch": nb,
               "train_loss": tot / nb, "train_inv": tinv / nb,
               "train_var": tvar / nb, "train_cov": tcov / nb,
               **vrow, "peak_vram_gb": round(peak, 3)}
        hist.append(row)
        prog("train", **{k: v for k, v in row.items() if v is not None})
        if ep % CKPT_EVERY == 0 or ep == EPOCHS:
            torch.save(model.state_dict(), ENC / f"ckpt_e{ep:03d}.pt")
    torch.save(model.state_dict(), ENC / "trained.pt")
    elapsed = time.monotonic() - t0
    return model, ds, contract, hist, elapsed, peak, dev


def embed_frames(model, dev, arr4d, idxs):
    import torch
    vecs = []
    with torch.no_grad():
        for i in idxs:
            a8 = preprocess_arr(arr4d[i])
            check_preprocess_contract(a8)
            t = torch.from_numpy(a8.astype(np.float32) / 255.0
                                 ).permute(2, 0, 1).unsqueeze(0).to(dev)
            vecs.append(model(t).detach().cpu().numpy()[0])
    return np.stack(vecs)


def collapse_checks(Z, label=""):
    Z = np.asarray(Z, dtype=np.float64)
    if not np.all(np.isfinite(Z)):
        raise ValueError(f"nonfinite descriptors in {label}")
    std = Z.std(axis=0)
    if float(std.max()) == 0.0:
        raise ValueError(f"constant descriptors in {label}")
    _, s, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    if s[0] == 0:
        raise ValueError(f"zero singular value in {label}")
    rank = int((s > 0.01 * s[0]).sum())
    return {"mean_std": float(std.mean()), "min_std": float(std.min()),
            "frac_dims_std_gt_0.05": float((std > 0.05).mean()),
            "effective_rank": rank, "top_sv": float(s[0]), "sv10": [float(x) for x in s[:10]]}


def run_export(model, dev, ds, contract, hist, elapsed, peak, prog):
    _ensure_deps()
    import torch
    manifest = json.loads((V5 / "manifest.json").read_text())
    choice = json.loads((V5 / "choice-data.json").read_text())
    pair_by_id = {p["id"]: p for p in manifest["pairs"]}
    shot_by_id = {s["id"]: s for s in manifest.get("shots", [])}
    slider_by_shot = {}
    for s in manifest.get("sliders", []):
        slider_by_shot[s["record"]["shot"]] = s

    tr, va, pre_titles, excluded = validate_leakage(ds, contract)
    train_recs = [p for p in tr]  # PCA fit scope: ssl_train only
    fit_keys = [(p["path_a"], p["sha_a"]) for p in train_recs]
    fit_keys += [(p["path_b"], p["sha_b"]) for p in train_recs]

    def _sdr_array(entry, key, dec_id):
        # Fail-closed: key MUST be the literal "S" source array (never A/B/H),
        # chosen from the manifest entry — never a constructed label — and the
        # recorded decode identity role MUST be sdr.
        assert key == "S", f"{dec_id}: source key must be 'S', got {key!r}"
        ent = entry[key]
        ident = ent.get("identity", {})
        if ident.get("role") != "sdr":
            raise ValueError(f"{dec_id}: expected sdr source, got role={ident.get('role')!r}")
        return np.load(REPO / ent["array"], mmap_mode="r"), ent

    def ctx_source(dec_id):
        if dec_id in pair_by_id:
            return _sdr_array(pair_by_id[dec_id], "S", dec_id)
        if dec_id.startswith("damage/"):
            return _sdr_array(shot_by_id[dec_id.split("/")[1]], "S", dec_id)
        if dec_id.startswith("slider/"):
            return _sdr_array(slider_by_shot[dec_id.split("/")[1]], "S", dec_id)
        return None, None

    def embed_id_cache(cache, model, dev, arr, idxs):
        key = [(int(i)) for i in idxs]
        vals = []
        for i in key:
            if i not in cache:
                a8 = preprocess_arr(arr[i])
                check_preprocess_contract(a8)
                import torch as _t
                t = _t.from_numpy(a8.astype(np.float32) / 255.0
                                  ).permute(2, 0, 1).unsqueeze(0).to(dev)
                with _t.no_grad():
                    cache[i] = model(t).detach().cpu().numpy()[0]
            vals.append(cache[i])
        return np.stack(vals)

    # PCA fit on ssl_train pretraining images only (bounded RAM, frame cache)
    cache, pre_vecs = {}, []
    with torch.no_grad():
        for path, sha in fit_keys:
            if path not in cache:
                a = np.asarray(Image.open(REPO / path).convert("RGB"))
                check_preprocess_contract(a)
                t = torch.from_numpy(a.astype(np.float32) / 255.0
                                     ).permute(2, 0, 1).unsqueeze(0).to(dev)
                cache[path] = model(t).detach().cpu().numpy()[0]
            pre_vecs.append(cache[path])
    P = np.stack(pre_vecs)
    mu = P.mean(0)
    C = np.cov((P - mu).T) + 1e-6 * np.eye(P.shape[1])
    vals, vecs = np.linalg.eigh(C)
    W = vecs[:, np.argsort(vals)[::-1][:8]]  # 32->8
    np.save(ENC / "pca_mean.npy", mu)
    np.save(ENC / "pca_basis.npy", W)
    diag_pre = collapse_checks(P, "pretraining descriptors (trained)")

    feat = [f"scene_z{i:02d}" for i in range(8)]
    frame_cache, trained_emb, missing, src_hashes = {}, [], [], {}
    for d in choice["decisions"]:
        arr, ent = ctx_source(d["id"])
        if ent is None:
            missing.append(d["id"])
            continue
        n = len(arr)
        idxs = [0, n // 2, n - 1] if n >= 3 else list(range(n))
        Z = embed_frames(model, dev, arr, idxs)
        trained_emb.append({"id": d["id"],
                            "vector": [float(x) for x in (Z.mean(0) - mu) @ W]})
        p = Path(REPO / ent["array"])
        src_hashes[d["id"]] = {"array_sha256": sha_file_cached(p),
                               "identity_sha256": decode_identity_hash(ent)}
    assert not missing, f"unmapped decision ids: {missing}"

    data_sha = sha_file(DATA / "dataset.json")
    ckpt_sha = sha_file(ENC / "trained.pt")
    Ztr = np.array([e["vector"] for e in trained_emb])
    diag = collapse_checks(Ztr, "exported 8D (trained)")
    Zpre8 = (P - mu) @ W
    diag_pre8 = collapse_checks(Zpre8, "pretraining 8D (trained)")

    # Matched view retrieval on held SSL pairs only (train-title-only val):
    # for each ssl_val pair, is view-b nearer its own view-a than any other
    # view-a? chance = 1/n_val. Damage-duplicate rated contexts excluded.
    def view_vecs(m, pp):
        out = []
        with torch.no_grad():
            for p in pp:
                a = np.asarray(Image.open(REPO / p["path_a"]).convert("RGB"))
                ta = torch.from_numpy(a.astype(np.float32) / 255.0
                                      ).permute(2, 0, 1).unsqueeze(0).to(dev)
                b = np.asarray(Image.open(REPO / p["path_b"]).convert("RGB"))
                tb = torch.from_numpy(b.astype(np.float32) / 255.0
                                      ).permute(2, 0, 1).unsqueeze(0).to(dev)
                out.append((m(ta).detach().cpu().numpy()[0],
                            m(tb).detach().cpu().numpy()[0]))
        return out
    vv = view_vecs(model, va)
    top1 = 0
    if vv:
        A = np.stack([a for a, _ in vv])
        for i, (_, b) in enumerate(vv):
            if int((((A - b) ** 2).sum(1)).argmin()) == i:
                top1 += 1
    retr = {"n_val_pairs": len(vv), "top1": top1,
            "top1_rate": (top1 / len(vv)) if vv else None,
            "chance_rate": (1.0 / len(vv)) if vv else None}

    # Matched random control: same arch/preprocess/dataset/PCA scope
    Enc = build_model()
    rmodel = Enc().to(dev)
    rmodel.load_state_dict(torch.load(ENC / "init_random.pt", map_location=dev,
                                      weights_only=True))
    rmodel.eval()
    rcache, rvecs = {}, []
    with torch.no_grad():
        for path, sha in fit_keys:
            if path not in rcache:
                a = np.asarray(Image.open(REPO / path).convert("RGB"))
                t = torch.from_numpy(a.astype(np.float32) / 255.0
                                     ).permute(2, 0, 1).unsqueeze(0).to(dev)
                rcache[path] = rmodel(t).detach().cpu().numpy()[0]
            rvecs.append(rcache[path])
    Pr = np.stack(rvecs)
    mur = Pr.mean(0)
    Cr = np.cov((Pr - mur).T) + 1e-6 * np.eye(Pr.shape[1])
    vr, wr = np.linalg.eigh(Cr)
    Wr = wr[:, np.argsort(vr)[::-1][:8]]
    np.save(ENC / "pca_mean_random.npy", mur)
    np.save(ENC / "pca_basis_random.npy", Wr)
    diag_pre_r = collapse_checks(Pr, "pretraining descriptors (random)")
    rand_emb = []
    for d in choice["decisions"]:
        arr, ent = ctx_source(d["id"])
        if ent is None:
            continue
        n = len(arr)
        idxs = [0, n // 2, n - 1] if n >= 3 else list(range(n))
        Z = embed_frames(rmodel, dev, arr, idxs)
        rand_emb.append({"id": d["id"],
                         "vector": [float(x) for x in (Z.mean(0) - mur) @ Wr]})
    diag_r = collapse_checks(np.array([e["vector"] for e in rand_emb]),
                             "exported 8D (random)")
    vvr = view_vecs(rmodel, va)
    rtop1 = 0
    for i, (_, b) in enumerate(vvr):
        Ar = np.stack([a for a, _ in vvr])
        if int((((Ar - b) ** 2).sum(1)).argmin()) == i:
            rtop1 += 1
    retr_r = {"n_val_pairs": len(vvr), "top1": rtop1,
              "top1_rate": (rtop1 / len(vvr)) if vvr else None,
              "chance_rate": (1.0 / len(vvr)) if vvr else None}

    prov = {"pretraining_titles": pre_titles, "eval_title_overlap": False,
            "excluded_titles": excluded, "checkpoint_sha256": ckpt_sha,
            "data_sha256": data_sha,
            "pca_fit_scope": "ssl_train pretraining images only (no rated images, "
            "no ssl_val images); mean/basis saved",
            "preprocess": "aspect-fit LANCZOS + black pad to 160x96 RGB; "
            "dtype-branched uint16/257 else uint8 identity",
            "source_mapping": "pair->pairs[].S + damage->shots[].S + slider->sliders[].S; "
            "A/B/H HDR renders never loaded as source context",
            "source_array_hashes": src_hashes,
            "method": "VICReg-style same-shot view consistency + variance/covariance "
            "(honest label; not exact PRH/LeJEPA reproduction)",
            "missing_ids": missing}
    trained = {"feature_names": feat, "embeddings": trained_emb,
               "provenance": dict(prov, kind="trained")}
    (ENC / "trained_context.json").write_text(json.dumps(trained, indent=1))
    random_ctx = {"feature_names": feat, "embeddings": rand_emb,
                  "provenance": dict(prov, kind="random",
                                     checkpoint_sha256=sha_file(ENC / "init_random.pt"))}
    (ENC / "random_context.json").write_text(json.dumps(random_ctx, indent=1))

    n_params = sum(p.numel() for p in model.parameters())
    rep = {
        "train_ssl": {k: hist[-1][k] for k in
                      ("train_loss", "train_inv", "train_var", "train_cov")},
        "ssl_val": {k: hist[-1][k] for k in
                    ("ssl_val_loss", "val_inv", "val_var", "val_cov")},
        "loss_history": hist,
        "collapse_pretrain_trained": diag_pre,
        "collapse_pretrain8_trained": diag_pre8,
        "collapse_exported_trained": diag,
        "collapse_pretrain_random": diag_pre_r,
        "collapse_exported_random": diag_r,
        "matched_view_retrieval_trained": retr,
        "matched_view_retrieval_random": retr_r,
        "n_params": n_params, "n_decisions_exported": len(trained_emb),
        "n_random_exported": len(rand_emb), "missing_ids": missing,
        "elapsed_s": round(elapsed, 1), "peak_vram_gb": round(peak, 3),
        "epochs": EPOCHS, "batch": BATCH, "seed": SEED,
        "total_steps": hist[-1]["total_steps"],
        "onnx": "not exported: offline teacher feature only, no native runtime speed claim",
    }
    return rep


TRAINING_REPORT_KEYS = ("train_ssl", "ssl_val", "loss_history", "elapsed_s",
                        "peak_vram_gb", "epochs", "batch", "seed", "total_steps",
                        "environment")


def merge_export_report(prior, fresh, export_elapsed):
    rep = dict(prior)
    rep.update(fresh)
    for k in TRAINING_REPORT_KEYS:
        if k in prior:
            rep[k] = prior[k]
    rep["export_only_elapsed_s"] = round(export_elapsed, 1)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--progress", default=None)
    a = ap.parse_args(argv)
    ENC.mkdir(parents=True, exist_ok=True)
    import torch
    _ensure_deps()
    prog = Progress("scene-encoder",
                    a.progress or str(ENC / "training_progress.jsonl"))
    if not (DATA / "dataset.json").exists():
        print("waiting on OvernightData: encoder-data/dataset.json absent; "
              "GPU training held until release")
        return 2
    if a.export_only:
        ds, contract = load_pairs()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; refusing silent CPU fallback")
        dev = torch.device("cuda")
        Enc = build_model()
        model = Enc().to(dev)
        model.load_state_dict(torch.load(ENC / "trained.pt", map_location=dev,
                                         weights_only=True))
        model.eval()
        prior = json.loads((ENC / "report.json").read_text())
        t0 = time.monotonic()
        rep = run_export(model, dev, ds, contract, prior["loss_history"],
                         prior["elapsed_s"], prior["peak_vram_gb"], prog)
        rep = merge_export_report(prior, rep, time.monotonic() - t0)
        (ENC / "report.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps({k: rep[k] for k in
                          ("train_ssl", "ssl_val", "matched_view_retrieval_trained",
                           "n_decisions_exported", "n_params")}, indent=1))
        return 0
    torch.manual_seed(SEED)
    model, ds, contract, hist, elapsed, peak, dev = run_train(prog)
    rep = run_export(model, dev, ds, contract, hist, elapsed, peak, prog)
    (ENC / "report.json").write_text(json.dumps(rep, indent=1))
    lines = [
        "# Scene encoder overnight report",
        "",
        f"- train SSL: {rep['train_ssl']}  val SSL: {rep['ssl_val']}",
        f"- collapse pretrain trained: {rep['collapse_pretrain_trained']}",
        f"- collapse exported trained: {rep['collapse_exported_trained']}",
        f"- matched view retrieval trained: {rep['matched_view_retrieval_trained']}",
        f"- matched view retrieval random: {rep['matched_view_retrieval_random']}",
        f"- params: {rep['n_params']} epochs: {EPOCHS} batch: {BATCH} seed: {SEED}",
        f"- exported {rep['n_decisions_exported']} trained / {rep['n_random_exported']} random; "
        f"missing: {rep['missing_ids']}",
        f"- elapsed {rep['elapsed_s']}s peak VRAM {rep['peak_vram_gb']} GB "
        f"total_steps {rep['total_steps']}",
        "- method: VICReg-style view consistency + variance/covariance (honest label; "
        "not exact PRH/LeJEPA reproduction); cov term is off-diagonal SUM/d",
        "- checkpoint selection: final epoch only; never human performance",
        "- ONNX: not exported (offline teacher feature; no native speed claim)",
    ]
    (REPO / "results-scene-encoder-overnight.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: rep[k] for k in
                      ("train_ssl", "ssl_val", "matched_view_retrieval_trained",
                       "n_decisions_exported", "n_params")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
