"""First preference model (early Loupe): linear utility over observer + YuNet face features, Bradley-Terry fit.

Each side of a preference row is described by the observer measurements of the stimulus actually shown: the v3 table
for D>J>F renders, the v4 table for D>J>V renders, linearly interpolated in look between the measured looks 1.1, 1.25
and 1.5 (extrapolated outside). Explicit picks (A/B/v3/v4) are hard labels; ties, no-preference, weak, implied, mixed
and unclear picks are soft targets; controls are excluded. Accuracy is leave-one-title-out on hard rows only.
Row weights: an explicit row weight, else the observer entries' own weight metadata, else the shot manifest matched by
exact identity (key/file/pair_uid), then exact title+start, then a title whose manifest rows all share one weight;
unmatched rows (legacy trailers) weigh 1.0. Ambiguous matches with different weights are errors.
Run: python sd_preference.py --v4 DIR --v3 DIR --barbie-native EXE --model ONNX --ffmpeg EXE --output preference.json
     [--manifest G:/state-aware/sd-labels-films/manifest.json | --no-manifest]"""
import argparse
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np

import calib_features as C
import render_ab as R
import sample_weights as SW

PREFERENCES = Path("G:/state-aware/director/preferences.jsonl")
MANIFEST = Path("G:/state-aware/sd-labels-films/manifest.json")
LOOKS = C.LOOKS
OBS = ("chroma_ratio", "outside_709", "outside_p3", "neutralized_fraction", "apl_ratio")
NAMES = ("look", "look_sq", "chroma_ratio", "outside_709", "outside_p3", "neutralized_fraction", "apl_ratio",
         "face_x_chroma", "emult", "v4")
SOFT = {"same": 0.5, "nopref": 0.5, "unclear": 0.5, "mixed": 0.5, "A-weak": 0.7, "B-weak": 0.3,
        "A-implied": 0.6, "B-implied": 0.4}
LAMBDAS = (0.3, 1.0, 3.0)
FIT_LAMBDA = 1.0
BARBIE = {"uid": "review/barbie_full44", "title": "barbie", "part": "Full Trailer", "start": 44.56, "seconds": 10.0}


def load_table(directory):
    rows = [json.loads(l) for l in (Path(directory) / "features.jsonl").read_text(encoding="utf-8").splitlines() if l]
    return {r["pair_uid"]: {"title": r["title"], "looks": r["looks"], "face": r["faces"]["face_fraction"]["mean"],
                            "meta": {"pair_uid": r["pair_uid"],
                                     **{k: r[k] for k in ("weight", "start", "key") if r.get(k) is not None}}}
            for r in rows}


def measure_barbie(native, model, ffmpeg, cache):
    inventory = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    source = next(s for s in inventory["sources"] if s["title"] == BARBIE["title"] and BARBIE["part"] in s["path"])
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "barbie_full44_v3.json"
    if path.exists():
        record = json.loads(path.read_text())
    else:
        R.FFMPEG = ffmpeg
        args = types.SimpleNamespace(sample_every=12, native=native, order="D>J>F")
        detector = cv2.FaceDetectorYN.create(model, "", (640, 640), 0.6, 0.3, 5000)
        pair = {"uid": BARBIE["uid"], "source": source, "start": BARBIE["start"], "seconds": BARBIE["seconds"]}
        signature, identity = C.window_signature(pair, {"order": "D>J>F", "native_sha256": C.sha256(native)})
        record = C.measure_window(pair, signature, identity, args, detector, path)
    agg = record["aggregate"]
    return {"title": "barbie", "looks": agg["looks"], "face": agg["faces"]["face_fraction"]["mean"]}


def observe(entry, look):
    xs = np.array(LOOKS)
    values = []
    for field in OBS:
        ys = np.array([entry["looks"][str(l)][field]["mean"] for l in LOOKS], dtype=np.float64)
        i = 0 if look <= xs[1] else 1
        t = (look - xs[i]) / (xs[i + 1] - xs[i])
        values.append(ys[i] + t * (ys[i + 1] - ys[i]))
    return dict(zip(OBS, values))


def phi(entry, look, emult, v4):
    o = observe(entry, look)
    face = entry["face"] or 0.0
    return np.array([look - 1.25, (look - 1.25) ** 2, o["chroma_ratio"], o["outside_709"], o["outside_p3"],
                     o["neutralized_fraction"], o["apl_ratio"], face * (o["chroma_ratio"] - 1.0), emult - 1.0,
                     1.0 if v4 else 0.0])


def side_setting(row, side):
    value = row[side]
    if isinstance(value, str):
        return {"look": float(row["look"]), "emult": 1.0, "v4": value == "v4"}
    return {"look": float(value.get("look", 1.25)), "emult": float(value.get("emult", 1.0)), "v4": False}


def target(row):
    pick = row["pick"]
    if "set" in row and isinstance(row["A"], str):
        names = {row["A"]: "A", row["B"]: "B"}
        if pick in names:
            return (1.0 if names[pick] == "A" else 0.0), True
        if pick.endswith("-weak"):
            return (0.7 if names[pick.split("-")[0]] == "A" else 0.3), False
        return SOFT[pick], False
    if pick in ("A", "B"):
        return (1.0 if pick == "A" else 0.0), True
    return SOFT[pick], False


def is_control(row):
    return "control" in (row.get("note") or "") or row["A"] == row["B"]


def side_weight(entry, uid, title, weights):
    meta = entry.get("meta") or {}
    own = SW.explicit(meta, f"observer entry {uid}")
    if own is not None:
        return own
    if weights is None:
        return 1.0
    return weights.lookup((uid, meta.get("pair_uid"), meta.get("key")), title, meta.get("start"))


def row_weight(row, entry_a, entry_b, uid, title, weights):
    if row.get("weight") is not None:
        return SW.positive(row["weight"], f"preference row {uid}")
    wa, wb = side_weight(entry_a, uid, title, weights), side_weight(entry_b, uid, title, weights)
    if wa != wb:
        raise ValueError(f"preference row {uid}: A/B sources resolve to different weights {wa} and {wb}")
    return wa


def build(rows, v4, v3, barbie, weights=None):
    data = []
    for row in rows:
        if is_control(row):
            continue
        if "set" not in row:
            entry_a = entry_b = barbie
            a = {"look": 1.25, "emult": 1.0, "v4": False}
            b = {"look": 1.15, "emult": 1.0, "v4": False}
            uid, title = BARBIE["uid"], "barbie"
        else:
            uid = f"{row['set']}/{row['clip']}"
            a, b = side_setting(row, "A"), side_setting(row, "B")
            entry_a = (v4 if a["v4"] else v3)[uid]
            entry_b = (v4 if b["v4"] else v3)[uid]
            title = v3[uid]["title"]
        y, hard = target(row)
        d = phi(entry_a, a["look"], a["emult"], a["v4"]) - phi(entry_b, b["look"], b["emult"], b["v4"])
        w = row_weight(row, entry_a, entry_b, uid, title, weights)
        data.append({"uid": uid, "title": title, "pick": row["pick"], "y": y, "hard": hard, "d": d, "A": a, "B": b,
                     "weight": w})
    return data


def fit(D, y, s, lam, scale):
    X = D / scale
    w = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-X @ w))
        r = s * (p - y)
        g = X.T @ r + lam * w
        H = X.T @ (X * (s * p * (1 - p))[:, None]) + lam * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w / scale


def evaluate(data, lam):
    D = np.array([r["d"] for r in data])
    y = np.array([r["y"] for r in data])
    titles = sorted({r["title"] for r in data})
    correct, total, per_title = 0, 0, {}
    for t in titles:
        train = np.array([r["title"] != t for r in data])
        scale = np.maximum(np.abs(D[train]).std(axis=0), 1e-6)
        w = fit(D[train], y[train], np.array([r["weight"] for r in data])[train], lam, scale)
        hits = [int((r["d"] @ w > 0) == (r["y"] > 0.5)) for r in data if r["title"] == t and r["hard"]]
        if hits:
            per_title[t] = [sum(hits), len(hits)]
            correct += sum(hits)
            total += len(hits)
    return correct, total, per_title


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4", required=True)
    parser.add_argument("--v3", required=True)
    parser.add_argument("--barbie-native", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--no-manifest", action="store_true")
    args = parser.parse_args()
    weights = None if args.no_manifest else SW.ManifestWeights.load(args.manifest)
    rows = [json.loads(l) for l in PREFERENCES.read_text(encoding="utf-8").splitlines() if l.strip()]
    v4, v3 = load_table(args.v4), load_table(args.v3)
    barbie = measure_barbie(args.barbie_native, args.model, args.ffmpeg, Path(args.v3) / "extra")
    data = build(rows, v4, v3, barbie, weights)
    hard = [r for r in data if r["hard"]]
    majority = max(sum(r["y"] > 0.5 for r in hard), sum(r["y"] < 0.5 for r in hard))
    lower = sum((r["y"] > 0.5) == (r["A"]["look"] < r["B"]["look"]) for r in hard if r["A"]["look"] != r["B"]["look"])
    lower_n = sum(r["A"]["look"] != r["B"]["look"] for r in hard)
    loto = {}
    for lam in LAMBDAS:
        c, n, per = evaluate(data, lam)
        loto[str(lam)] = {"correct": c, "total": n, "accuracy": c / n if n else None, "per_title": per}
    D = np.array([r["d"] for r in data])
    y = np.array([r["y"] for r in data])
    scale = np.maximum(np.abs(D).std(axis=0), 1e-6)
    w = fit(D, y, np.array([r["weight"] for r in data]), FIT_LAMBDA, scale)
    train_hits = sum(int((r["d"] @ w > 0) == (r["y"] > 0.5)) for r in hard)
    out = {"rows_total": len(rows), "rows_used": len(data), "controls_excluded": len(rows) - len(data),
           "hard_rows": len(hard), "soft_rows": len(data) - len(hard),
           "titles": sorted({r["title"] for r in data}), "features": NAMES, "fit_lambda": FIT_LAMBDA,
           "weight_manifest": None if weights is None else weights.source,
           "weights": dict(zip(NAMES, w.tolist())), "scale": dict(zip(NAMES, scale.tolist())),
           "train_accuracy_hard": [train_hits, len(hard)], "loto": loto,
           "baselines": {"majority_side": [int(majority), len(hard)], "prefer_lower_look": [int(lower), lower_n]},
           "rows": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in data]}
    Path(args.output).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("rows_used", "controls_excluded", "hard_rows", "soft_rows",
                                          "train_accuracy_hard", "baselines", "weights")}, indent=1))
    for lam, v in loto.items():
        print("LOTO lambda", lam, v["correct"], "/", v["total"], v["per_title"])


def toy_check():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 3))
    w_true = np.array([1.0, -0.5, 0.25])
    y = (1.0 / (1.0 + np.exp(-X @ w_true)) > 0.5).astype(float)
    scale = np.maximum(np.abs(X).std(axis=0), 1e-6)
    w_dup = fit(np.vstack([X, X]), np.r_[y, y], np.full(80, 0.5), 1.0, scale)
    w_one = fit(X, y, np.ones(40), 1.0, scale)
    diff = float(np.abs(w_dup - w_one).max())
    print(f"toy dup0.5={w_dup.tolist()} one1.0={w_one.tolist()} maxdiff={diff:.3e}")
    assert diff < 1e-8, diff
    s = np.r_[np.full(20, 0.2), np.ones(20)]
    w_mix = fit(np.vstack([X, X[:20]]), np.r_[y, y[:20]], np.r_[s, s[:20]], 1.0, scale)
    w_ref = fit(X, y, np.r_[np.full(20, 0.4), np.ones(20)], 1.0, scale)
    diff2 = float(np.abs(w_mix - w_ref).max())
    print(f"toy split-weight maxdiff={diff2:.3e}")
    assert diff2 < 1e-8, diff2
    manifest = SW.ManifestWeights(SW.manifest_entries({"shots": [
        {"file": "f/a.json", "title": "film", "start": 1.0, "weight": 0.5},
        {"file": "f/b.json", "title": "film", "start": 2.0, "weight": 0.5},
        {"file": "s/c.json", "title": "show", "start": 1.0, "weight": 0.2},
        {"file": "s/d.json", "title": "show", "start": 2.0, "weight": 0.3}]}))
    entry = {"meta": {}}
    assert row_weight({}, entry, entry, "f/a.json", "film", manifest) == 0.5
    assert row_weight({}, entry, entry, "x/y", "film", manifest) == 0.5
    assert row_weight({}, {"meta": {"start": 2.0}}, {"meta": {"start": 2.0}}, "x/y", "show", manifest) == 0.3
    assert row_weight({}, entry, entry, "x/y", "trailer", manifest) == 1.0
    assert row_weight({"weight": 2.0}, entry, entry, "x/y", "show", manifest) == 2.0
    for bad in (lambda: row_weight({}, entry, entry, "x/y", "show", manifest),
                lambda: row_weight({}, {"meta": {"weight": 0.5}}, {"meta": {"weight": 1.0}}, "u", "t", None),
                lambda: row_weight({"weight": float("nan")}, entry, entry, "u", "t", None)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
    print("TOY PASS")


if __name__ == "__main__":
    try:
        main()
    except (C.Failure, KeyError, OSError, ValueError) as error:
        print(f"sd_preference: {type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)
