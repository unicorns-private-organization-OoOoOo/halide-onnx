"""Overnight self-supervised dataset + v5 freeze for encoder pretraining.

Reads ONLY local C:/ caches and G:/state-aware/frames-v2 PNGs (G: media read by
this agent only). Produces:
  cmake-build-director/overnight-v1/contract.json      (v5 freeze)
  cmake-build-director/overnight-v1/encoder-data/...   (selfsup pairs)
  cmake-build-director/overnight-v1/comparison-frames/ (frozen SDR refs per rating)
  results-overnight-data.md                            (repo doc, written by caller)

Self-supervised pairs: two DIFFERENT still observations inside one existing
same-source scene (frames-v2 stills only, never window kinds or synthetic
derivatives). A frame-change heuristic rejects large changes, not every cut
or flash. No colour jitter. Correlated shot samples, NOT human labels.
"""
import argparse, hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
V5 = REPO / "cmake-build-director" / "loupe-pixels-v5"
FRAMES_MANIFEST = Path("G:/state-aware/frames-v2/manifest.json")
OUT = REPO / "cmake-build-director" / "overnight-v1"

sys.path.insert(0, str(REPO / "tools" / "state_aware"))
from loupe import title_group  # noqa: E402  (canonical grouping, single source of truth)

# Train-only trailer titles: absent from every v5 rated/slider title group,
# validation/test/nevertrain lists. See tools/state_aware/split.json.
TRAIN_SPLIT = json.loads((REPO / "tools" / "state_aware" / "split.json").read_text())["train"]
TRAIN_ONLY_TITLES = list(TRAIN_SPLIT)  # narrowed at runtime; see freeze step
TARGET_W, TARGET_H = 160, 96
MAX_PAIRS_DEFAULT = 2000
MAX_PAIRS = MAX_PAIRS_DEFAULT
PER_TITLE_FRAC = 0.25
SEED = 20261021


def sha_file(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(n), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze_contract():
    manifest = json.loads((V5 / "manifest.json").read_text())
    choice = json.loads((V5 / "choice-data.json").read_text())
    results = json.loads((V5 / "results.json").read_text())
    pairs = manifest["pairs"]
    canon = sorted({p["title"] for p in pairs})
    raw = sorted({p["raw_title"] for p in pairs})
    # canonical regroup check: every raw title must map to its stored group
    regroup_errors = [p["id"] for p in pairs if title_group(p["raw_title"]) != p["title"]]
    contract = {
        "v5_dir": "cmake-build-director/loupe-pixels-v5",
        "manifest_version": manifest.get("version"),
        "n_pairs": len(pairs),
        "n_decisions": len(choice["decisions"]),
        "decision_ids": [d["id"] for d in choice["decisions"]],
        "canonical_title_groups": canon,
        "raw_titles": raw,
        "regroup_errors": regroup_errors,
        "ratings_sha256": manifest.get("ratings_sha256"),
        "slider_sha256": manifest.get("slider_sha256"),
        "model_files": {
            name: sha_file(V5 / name)
            for name in ("features.npz", "model.npz", "results.json",
                         "manifest.json", "choice-data.json")
        },
        "results_summary": {
            "scores": results.get("scores"),
            "fixed125": results.get("fixed125"),
            "slider": results.get("slider"),
            "lodo": results.get("lodo"),
        },
        "code_sha256": results.get("code_sha256"),
        "evaluation_scope": {
            "held_unit": "nested held-title groups (same as v5 LODO/slider OOF)",
            "excluded_from_pretraining": "EVERY rated/slider title group + "
            "validation/test/nevertrain titles",
        },
    }
    return contract, manifest, choice


def preprocess(img):
    """Aspect-preserving fit into 160x96, black pad. Returns (array, transform)."""
    w, h = img.size
    scale = min(TARGET_W / w, TARGET_H / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    small = img.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (TARGET_W, TARGET_H), (0, 0, 0))
    ox, oy = (TARGET_W - nw) // 2, (TARGET_H - nh) // 2
    canvas.paste(small, (ox, oy))
    return np.asarray(canvas, dtype=np.uint8), {
        "src_w": w, "src_h": h, "scaled_w": nw, "scaled_h": nh,
        "pad_left": ox, "pad_top": oy, "resample": "LANCZOS", "pad_value": 0,
    }


def build_selfsup(state_path):
    entries = json.loads(FRAMES_MANIFEST.read_text())
    split = json.loads((REPO / "tools" / "state_aware" / "split.json").read_text())
    val_test = set(split["validation"]) | set(split["test"])
    rej = Counter()
    eligible = {t for t in TRAIN_ONLY_TITLES
                if title_group(t) not in FORBIDDEN_CANON and t not in val_test}
    stills = [e for e in entries if e["kind"] == "still" and e["title"] in eligible]
    rej["ineligible_title_frames_skipped"] = sum(
        1 for e in entries if e["kind"] == "still" and e["title"] not in eligible)
    by_scene = defaultdict(list)
    for e in stills:
        by_scene[(e["title"], e["source"], e["scene"])].append(e)
    # safety: drop any scene whose canonical group collides with rated titles
    scenes = {}
    for key, frames in by_scene.items():
        title = key[0]
        if title_group(title) in FORBIDDEN_CANON:
            rej["forbidden_title_group"] += len(frames)
            continue
        frames = sorted(frames, key=lambda e: e["frame"])
        if len(frames) < 2:
            rej["single_still_scene"] += 1
            continue
        scenes[key] = frames
    for key in scenes:
        assert len(scenes[key]) == len({f["frame"] for f in scenes[key]}), key

    rng = np.random.default_rng(SEED)
    keys = sorted(scenes)
    rng.shuffle(keys)
    # reserve 10% of scenes per title for ssl_val (train-title-only selfsup val)
    val_keys, train_keys = set(), []
    per_title = defaultdict(list)
    for k in keys:
        per_title[k[0]].append(k)
    for title, ks in per_title.items():
        n_val = max(1, len(ks) // 10)
        for k in ks[:n_val]:
            val_keys.add(k)
        train_keys.extend(ks[n_val:])
    rng.shuffle(train_keys)

    accepted, pairs = [], []
    state = {"done_pair_keys": [], "records": []}
    if state_path.exists():
        state = json.loads(state_path.read_text())
    done = set(state["done_pair_keys"])
    pairs = state["records"]

    def emit(fr_a, fr_b, split, scene_key):
        title, source, scene = scene_key
        pk = "|".join(map(str, (title, source, scene, fr_a["frame"], fr_b["frame"], split)))
        if pk in done:
            rej["already_done_resume"] += 1
            return
        try:
            ia = Image.open(fr_a["path"]).convert("RGB")
            ib = Image.open(fr_b["path"]).convert("RGB")
        except Exception:
            rej["unreadable_png"] += 1
            return
        if ia.size != (fr_a["width"], fr_a["height"]) or ib.size != (fr_b["width"], fr_b["height"]):
            rej["geometry_mismatch"] += 1
            return
        pa, ta = preprocess(ia)
        pb, tb = preprocess(ib)
        mad = float(np.mean(np.abs(pa.astype(np.float32) - pb.astype(np.float32))))
        if mad > 60.0:
            rej["content_change_gate_mad_gt_60"] += 1
            return
        ha, hb = hashlib.sha256(pa.tobytes()).hexdigest(), hashlib.sha256(pb.tobytes()).hexdigest()
        # Source-hash disambiguation: multi-trailer titles can share
        # (scene, frame); tag paths/ids so distinct sources never overwrite.
        stag = hashlib.sha256(source.encode()).hexdigest()[:8]
        pid = f"{title}/src{stag}/scene_{scene:03d}/{fr_a['frame']:06d}_{fr_b['frame']:06d}_{split}"
        imgdir = OUT / "encoder-data" / "images" / title / f"scene_{scene:03d}"
        imgdir.mkdir(parents=True, exist_ok=True)
        na = f"{fr_a['frame']:06d}_{split}a_{stag}.png"
        nb = f"{fr_b['frame']:06d}_{split}b_{stag}.png"
        rec = {
            "pair_id": pid, "split": split, "title": title,
            "canonical_group": title_group(title), "source": source, "scene": scene,
            "frame_a": fr_a["frame"], "frame_b": fr_b["frame"],
            "frame_gap": abs(fr_b["frame"] - fr_a["frame"]),
            "path_a": str((imgdir / na).relative_to(REPO)).replace("\\", "/"),
            "path_b": str((imgdir / nb).relative_to(REPO)).replace("\\", "/"),
            "sha_a": ha, "sha_b": hb,
            "src_bit_depth": fr_a["bit_depth"], "src_size": [fr_a["width"], fr_a["height"]],
            "preprocess": {"target": [TARGET_W, TARGET_H], "a": ta, "b": tb},
            "pair_mad": round(mad, 3),
            "correlated_shot_sample": True,
        }
        pairs.append(rec)
        done.add(pk)
        accepted.append(rec)

    # Two-phase deterministic build: emit all eligible pairs whole-scene, then
    # iteratively cap the dominant title to <=25% of the FINAL total.
    for k in sorted(val_keys):
        fr = scenes[k]
        for i in range(0, len(fr) - 1, 2):
            emit(fr[i], fr[i + 1], "ssl_val", k)
    for k in train_keys:
        fr = scenes[k]
        for i in range(0, len(fr) - 1, 2):
            emit(fr[i], fr[i + 1], "ssl_train", k)
    while True:
        counts = Counter(p["title"] for p in pairs)
        total = len(pairs)
        dom = max(counts, key=counts.get)
        if counts[dom] <= 0.25 * total:
            break
        others = total - counts[dom]
        allowed = int(0.25 / 0.75 * others)
        keep_keys = set()
        for sk in sorted({(p["source"], p["scene"], p["split"]) for p in pairs
                          if p["title"] == dom}):
            n = sum(1 for p in pairs if p["title"] == dom and
                    (p["source"], p["scene"], p["split"]) == sk)
            if sum(1 for p in pairs if p["title"] == dom and
                   (p["source"], p["scene"], p["split"]) in keep_keys) + n <= allowed:
                keep_keys.add(sk)
        rej["rebalance_dropped"] = int(rej.get("rebalance_dropped", 0)) + (
            counts[dom] - sum(1 for p in pairs if p["title"] == dom and
                              (p["source"], p["scene"], p["split"]) in keep_keys))
        pairs = [p for p in pairs if p["title"] != dom or
                 (p["source"], p["scene"], p["split"]) in keep_keys]
        done = {"|".join(map(str, (p["title"], p["source"], p["scene"],
                                   p["frame_a"], p["frame_b"], p["split"]))) for p in pairs}
    counts = Counter(p["title"] for p in pairs)
    assert all(v <= 0.25 * len(pairs) for v in counts.values()), dict(counts)

    state["records"] = pairs
    state["done_pair_keys"] = sorted(done)
    state_path.write_text(json.dumps(state, indent=1))
    stats = {
        "n_pairs": len(pairs), "n_ssl_train": sum(1 for p in pairs if p["split"] == "ssl_train"),
        "n_ssl_val": sum(1 for p in pairs if p["split"] == "ssl_val"),
        "titles": sorted({p["title"] for p in pairs}),
        "per_title": dict(sorted(Counter(p["title"] for p in pairs).items())),
        "n_scenes": len({(p["title"], p["source"], p["scene"]) for p in pairs}),
        "rejected": dict(sorted((k, int(v)) for k, v in rej.items())),
        "cap_rule": "per-title <= 25% of shipped final total (iterative whole-scene cap)",
        "note": "selfsup pairs are correlated within-shot samples, not independent labels",
    }
    return pairs, stats, sorted(eligible)


def build_comparison_frames(manifest, choice):
    """Frozen display-referred SDR refs for ALL 123 choice-data ids, local C: only.

    Convention (loupe.py prepare): pairs[] S = original trailer source SDR
    (bt709+crop); sliders[] S = original film source SDR; shots[] S = original
    film source SDR. A/B/H are converter HDR renders, NEVER SDR references.
    """
    outdir = OUT / "comparison-frames"
    outdir.mkdir(parents=True, exist_ok=True)
    by_pair = {p["id"]: p for p in manifest["pairs"]}
    by_slider = {s["record"]["shot"]: s for s in manifest["sliders"]}
    by_shot = {s["id"]: s for s in manifest["shots"]}
    recs, missing = [], []
    for d in choice["decisions"]:
        did, kind = d["id"], d["kind"]
        src, entry = None, None
        if kind == "pair":
            src = by_pair.get(did)
            entry = src.get("S") if src else None
        elif kind == "slider":
            shot = did.split("/", 1)[1]
            src = by_slider.get(shot)
            entry = src.get("S") if src else None
        elif kind == "damage":
            _, shot, _name = did.split("/", 2)
            src = by_shot.get(shot)
            entry = src.get("S") if src else None
        if entry is None or src is None:
            missing.append(did)
            continue
        arr = np.load(REPO / entry["array"], mmap_mode="r")
        assert arr.dtype == np.uint16 and arr.ndim == 4 and arr.shape[3] == 3, did
        assert entry["identity"].get("role") == "sdr", did
        mid = arr[len(arr) // 2]  # uint16 RGB; frozen display-referred SDR ref
        h = hashlib.sha256(mid.tobytes()).hexdigest()
        name = hashlib.sha256(did.encode()).hexdigest()[:16] + ".npy"
        np.save(outdir / name, np.ascontiguousarray(mid))
        cmd = entry["identity"].get("command", [])
        recs.append({
            "decision_id": did, "kind": kind, "role": "frozen_S_array_middle_frame",
            "source_array": entry["array"], "frame_index": len(arr) // 2,
            "shape": list(mid.shape), "dtype": str(mid.dtype),
            "sha256": h, "cache_file": f"comparison-frames/{name}",
            "decode_identity": entry["identity"],
            "provenance": {
                "manifest_entry": kind,
                "original_source": src.get("source"),
                "entry_start": src.get("start"), "entry_crop": src.get("crop"),
                "decode_role": entry["identity"].get("role"),
                "decode_ss": cmd[cmd.index("-ss") + 1] if "-ss" in cmd else None,
                "decode_input": cmd[cmd.index("-i") + 1] if "-i" in cmd else None,
                "decode_vf": cmd[cmd.index("-vf") + 1] if "-vf" in cmd else None,
            },
        })
    if missing:
        raise ValueError(f"comparison refs missing for ids: {missing}")
    return recs


def main(argv=None):
    global MAX_PAIRS
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pairs", type=int, default=MAX_PAIRS)
    args = ap.parse_args(argv)
    MAX_PAIRS = args.max_pairs
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "encoder-data" / "images").mkdir(parents=True, exist_ok=True)

    contract, manifest, choice = freeze_contract()
    global FORBIDDEN_CANON
    FORBIDDEN_CANON = set(contract["canonical_title_groups"]) | {
        "blade_runner_2049", "inside_out_2", "wonka", "the_batman",
        "top_gun_maverick", "black_panther_wakanda_forever",
    }
    (OUT / "contract.json").write_text(json.dumps(contract, indent=1))

    pairs, stats, eligible_titles = build_selfsup(OUT / "encoder-data" / "_resume_state.json")
    cmp_recs = build_comparison_frames(manifest, choice)
    dataset = {
        "root": "cmake-build-director/overnight-v1/encoder-data",
        "input_shape": [TARGET_H, TARGET_W, 3], "dtype": "uint8", "colorspace": "RGB",
        "transform": "aspect-fit LANCZOS + black pad to 160x96 (per-image params in records)",
        "no_colour_jitter": True, "no_crosscut_positives": True,
        "correlated_shot_samples": True,
        "grayscale_p010_note": "frames-v2 PNGs are converted to 8-bit RGB by Pillow; "
        "16-bit RGB inputs retain their high byte; source metadata is recorded per pair; no p010 claims",
        "pairs": pairs, "stats": stats,
        "eligible_titles": sorted(eligible_titles),
    }
    (OUT / "encoder-data" / "dataset.json").write_text(json.dumps(dataset, indent=1))
    (OUT / "comparison-frames.json").write_text(json.dumps(cmp_recs, indent=1))
    print(json.dumps({"contract_titles": len(contract["canonical_title_groups"]),
                      "regroup_errors": contract["regroup_errors"],
                      "selfsup": stats,
                      "comparison_frames": len(cmp_recs)}, indent=1))


if __name__ == "__main__":
    main()
