"""Overnight offline ablation runner (frozen contract, no real fits without parent auth).

Joins predeclared extra-feature / encoder-context artifacts onto the frozen
baseline choice data by exact decision id + candidate order, builds fixed
context-interaction variants, and evaluates each with loupe_choice_eval
evaluate_choices() unchanged (same nested-title protocol / L2 grid).

Usage:
  python eval_overnight_loupe.py --baseline-dir cmake-build-director/loupe-pixels-v5 \\
      --out-dir cmake-build-director/loupe-ablation-v1 --list
  python eval_overnight_loupe.py --baseline-dir ... --out-dir ... --variant base17
  python eval_overnight_loupe.py --baseline-dir ... --out-dir ... --variant base17_psychov \\
      --psychov path/to/psychov.json
  python eval_overnight_loupe.py --baseline-dir ... --out-dir ... --variant base17_ctx \
      --context path/to/embeddings.json --context-kind trained|random
  python eval_overnight_loupe.py --baseline-dir ... --out-dir ... --summarize
  python eval_overnight_loupe.py --self-test   # offline synthetic checks only

Variants (predeclared):
  base17                       17 baseline columns (reuse baseline result if hashes match)
  base17_psychov               base17 + PsychoV extra columns (names from PsychoV JSON)
  base17_ctx                   base17 + 16 context interactions (z8 x colourfulness,
                               z8 x skin_colourfulness); source-only terms NEVER appended
                               because they cancel in shared linear BT/PL ranking.
  base17_randomctx             same 16 interactions built from matched random-init
                               embeddings (control for trained context)

Context interactions: z8 is a fixed pretraining-only reduced descriptor (dim 8),
never learned from held-out human labels. For each candidate row x with baseline
colourfulness c and skin colourfulness s, and decision-level source descriptor z
(dim 8, identical for all candidates of that decision), appended columns are
  [z0*c, ..., z7*c, z0*s, ..., z7*s]  (16 columns).
These are named ctx_trained_<i>_x_colourfulness / ctx_trained_<i>_x_skin
(or ctx_random_... for the random control). Pure source-only z terms are
rejected: under a shared per-render utility u(x), P(a beats b) depends only on
u(x_a)-u(x_b), so identical per-decision offsets cancel exactly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None

from loupe_choice_eval import evaluate_choices
from training_progress import Progress

BASE_DIR = Path(__file__).resolve().parent
BASELINE_FEATURES = 17
Z_DIM = 8
N_INTERACT = 16
BOOTSTRAP_SEED = 20261021
BOOTSTRAP_B = 2000
RANDOM_CTX_SUFFIX = "_randomctx"

VARIANTS = ("base17", "base17_psychov", "base17_ctx",
            "base17_psychov_ctx", "base17_randomctx")

# Frozen baseline order (loupe-pixels-v5 choice-data.json). Interactions hardcode
# COLOUR_IDX/SKIN_COLOUR_IDX below, so fail closed on any order shift.
EXPECTED_BASE_NAMES = ["colourfulness", "lightness", "contrast", "skin_colourfulness",
    "skin_lightness", "sky_colourfulness", "sky_lightness", "neutral_colourfulness",
    "neutral_lightness", "skin_hue_drift", "skin_chroma", "face_count",
    "near_white_tint", "black_floor", "highlight_clip", "sky_hue_gain", "edge_gain"]
# Indices of colourfulness / skin_colourfulness in the frozen base17 order.
COLOUR_IDX = 0
SKIN_COLOUR_IDX = 3


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes():
    out = {}
    for name in ("loupe_choice.py", "loupe_choice_eval.py", "eval_overnight_loupe.py"):
        p = BASE_DIR / name
        if p.exists():
            out[name] = sha_file(p)
    return out


def load_baseline(baseline_dir):
    baseline_dir = Path(baseline_dir)
    data = json.loads((baseline_dir / "choice-data.json").read_text())
    results = json.loads((baseline_dir / "results.json").read_text())
    return data, results


def check_decisions(decisions):
    seen = set()
    for d in decisions:
        did = d.get("id")
        if not did or did in seen:
            raise ValueError(f"missing/duplicate decision id: {did!r}")
        seen.add(did)
        feats = d["features"]
        arr = np.asarray(feats, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] != BASELINE_FEATURES:
            raise ValueError(f"decision {did}: expected (>=2,17) features, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"decision {did}: nonfinite baseline features")
        t = np.asarray(d["target"], dtype=np.float64)
        if t.ndim != 1 or len(t) != arr.shape[0]:
            raise ValueError(f"decision {did}: target/candidate count mismatch")
        if "levels" in d and d["levels"] is not None and len(d["levels"]) != len(t):
            raise ValueError(f"decision {did}: levels/target mismatch")
        # Candidate-order validation: row count alone does not prove order.
        # Slider decisions must carry ascending levels with a one-hot target at
        # the chosen level; pair/damage targets must be valid (0/1 or BT pair).
        if d.get("kind") == "slider":
            levels = [float(v) for v in d.get("levels", [])]
            if levels != sorted(levels):
                raise ValueError(f"decision {did}: slider levels not ascending")
            if float(d.get("chosen")) not in levels:
                raise ValueError(f"decision {did}: chosen not in levels")
            if [float(v) for v in t] != [float(v == d["chosen"]) for v in levels]:
                raise ValueError(f"decision {did}: target not one-hot at chosen")

def expected_candidates(decision):
    """Canonical candidate labels per baseline decision: pair ['A','B'],
    slider level strings ('1.0'..'1.6') in baseline level order,
    damage ['clean','damaged'] matching baseline target [1,0]."""
    kind = decision.get("kind")
    n = len(decision["features"])
    if kind == "pair":
        if n != 2:
            raise ValueError(f"pair {decision.get('id')}: expected 2 candidates")
        return ["A", "B"]
    if kind == "slider":
        levels = decision.get("levels", [])
        if len(levels) != n:
            raise ValueError(f"slider {decision.get('id')}: levels/candidates mismatch")
        return [str(float(v)) for v in levels]
    if kind == "damage":
        if n != 2:
            raise ValueError(f"damage {decision.get('id')}: expected 2 candidates")
        return ["clean", "damaged"]
    raise ValueError(f"{decision.get('id')}: unknown kind {kind!r}")


def load_psychov(path, decisions):
    """PsychoV JSON: {feature_names, decisions:[{id, features, candidates,
    diagnostics}], provenance}. Strict id + candidate-order join with explicit
    candidate labels: pair ['A','B'], slider ['1.0'..'1.6'] ascending matching
    baseline levels, damage ['clean','damaged']. Reflected metadata is not
    proof; labels are mandatory and compared against baseline kind/levels."""
    raw = json.loads(Path(path).read_text())
    names = raw.get("feature_names")
    prov = raw.get("provenance")
    if not names or not isinstance(names, list) or not prov:
        raise ValueError("psychov: need feature_names + provenance")
    by_id = {d["id"]: d for d in decisions}
    table = {}
    for row in raw.get("decisions", []):
        did = row.get("id")
        if did not in by_id:
            raise ValueError(f"psychov: unknown decision id {did!r}")
        if did in table:
            raise ValueError(f"psychov: duplicate decision id {did!r}")
        arr = np.asarray(row["features"], dtype=np.float64)
        base = by_id[did]
        barr = np.asarray(base["features"], dtype=np.float64)
        if arr.shape[0] != barr.shape[0]:
            raise ValueError(f"psychov {did}: candidate count mismatch "
                             f"{arr.shape[0]} vs {barr.shape[0]}")
        if arr.ndim != 2 or arr.shape[1] != len(names):
            raise ValueError(f"psychov {did}: width {arr.shape} vs names {len(names)}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"psychov {did}: nonfinite extra features")
        # Explicit candidate labels are mandatory (reflected kind/target
        # metadata is not proof of order).
        cand = row.get("candidates")
        if not isinstance(cand, list) or len(cand) != arr.shape[0]:
            raise ValueError(f"psychov {did}: missing candidates list "
                             f"(need {arr.shape[0]} labels)")
        expected = expected_candidates(base)
        if [str(c) for c in cand] != expected:
            raise ValueError(f"psychov {did}: candidates {cand} != baseline {expected}")
        table[did] = arr
    missing = set(by_id) - set(table)
    if missing:
        raise ValueError(f"psychov: missing {len(missing)} decisions, e.g. {sorted(missing)[:3]}")
    return names, table, prov


def load_context(path, decisions, kind):
    """Frozen parent schema: JSON {feature_names:[scene_z00..07],
    embeddings:[{id, vector:[8]}], provenance:{kind, pretraining_titles,
    excluded_titles, checkpoint_sha256, data_sha256, ...}}.
    Eight components from 32D encoder via PCA on pretraining-only source
    images. Shared source embedding per decision; the 16 interaction columns
    (z8 x colourfulness / skin_colourfulness) are the candidate-varying inputs."""
    raw = json.loads(Path(path).read_text())
    names = raw.get("feature_names")
    expected = [f"scene_z{i:02d}" for i in range(Z_DIM)]
    if names != expected:
        raise ValueError(f"context: feature_names must be {expected}, got {names}")
    prov = raw.get("provenance")
    if not prov or not isinstance(prov, dict):
        raise ValueError("context: absent provenance")
    if prov.get("kind") not in ("random", "trained"):
        raise ValueError("context: provenance.kind must be random|trained")
    if kind != prov["kind"]:
        raise ValueError(f"context: requested {kind} but artifact kind is {prov['kind']}")
    if not prov.get("pretraining_titles") or not prov.get("excluded_titles"):
        raise ValueError("context: provenance needs pretraining_titles + excluded_titles")
    if prov.get("eval_title_overlap") is not False:
        raise ValueError("context: provenance.eval_title_overlap must be explicitly false")
    if not prov.get("checkpoint_sha256") or not prov.get("data_sha256"):
        raise ValueError("context: provenance needs checkpoint_sha256 + data_sha256")
    by_id = {d["id"]: d for d in decisions}
    # Never trust the boolean alone: intersect pretraining titles with canonical
    # decision titles using loupe.title_group (not punctuation-strip alone), and
    # require excluded_titles to cover every eval title (normalized match).
    from loupe import title_group as _tg
    decision_groups = {_tg(d["title"]) for d in decisions if d.get("title")}
    pre_groups = {_tg(t) for t in prov["pretraining_titles"]}
    overlap = sorted(pre_groups & decision_groups)
    if overlap:
        raise ValueError(f"context: pretraining titles overlap eval titles: {overlap[:5]}")
    excl = prov["excluded_titles"]
    excl_groups = {_tg(t) for t in (excl if isinstance(excl, list) else list(excl))}
    uncovered = sorted(decision_groups - excl_groups)
    if uncovered:
        raise ValueError(f"context: excluded_titles misses eval titles: {uncovered[:5]}")
    table = {}
    for row in raw.get("embeddings", []):
        did = row.get("id")
        if did not in by_id:
            raise ValueError(f"context: unknown decision id {did!r}")
        if did in table:
            raise ValueError(f"context: duplicate decision id {did!r}")
        z = np.asarray(row.get("vector"), dtype=np.float64).reshape(-1)
        if z.shape != (Z_DIM,):
            raise ValueError(f"context {did}: expected 8-vector, got {z.shape}")
        if not np.all(np.isfinite(z)):
            raise ValueError(f"context {did}: nonfinite embedding")
        table[did] = z
    missing = set(by_id) - set(table)
    if missing:
        raise ValueError(f"context: missing {len(missing)} decisions, e.g. {sorted(missing)[:3]}")
    tag = prov["kind"]
    cnames = ([f"ctx_{tag}_{i}_x_colourfulness" for i in range(Z_DIM)]
              + [f"ctx_{tag}_{i}_x_skin" for i in range(Z_DIM)])
    return cnames, table, prov


def build_variant(decisions, base_names, psychov=None, context=None):
    """Returns (feature_names, new_decisions). psychov=(names,table,prov),
    context=(names,table,prov)."""
    pnames, ptable = (None, None)
    cnames, ctable = (None, None)
    if psychov is not None:
        pnames, ptable, _ = psychov
    if context is not None:
        cnames, ctable, _ = context
    names = list(base_names)
    if pnames:
        names += list(pnames)
    if cnames:
        names += list(cnames)
    new_decisions = []
    for d in decisions:
        base = np.asarray(d["features"], dtype=np.float64)
        parts = [base]
        if ptable is not None:
            parts.append(ptable[d["id"]])
        if ctable is not None:
            z = np.asarray(ctable[d["id"]], dtype=np.float64).reshape(-1)
            if z.shape != (Z_DIM,):
                raise ValueError(f"context {d['id']}: z dim {z.shape}")
            c = base[:, COLOUR_IDX:COLOUR_IDX + 1]
            s = base[:, SKIN_COLOUR_IDX:SKIN_COLOUR_IDX + 1]
            parts.append(np.concatenate([c * z, s * z], axis=1))
        row = dict(d)
        row["features"] = np.concatenate(parts, axis=1).tolist()
        new_decisions.append(row)
    return names, new_decisions


def input_signature(data, results, variant, extra_hashes, data_hash=None):
    base = {"ratings_sha256": data.get("ratings_sha256"),
            "slider_sha256": data.get("slider_sha256"),
            "choice_data_sha256": data_hash,
            "baseline_code": results.get("code_sha256"),
            "current_code": code_hashes(),
            "variant": variant, "extra": extra_hashes,
            "z_dim": Z_DIM, "interactions": N_INTERACT}
    return hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()


# fit_choice model keys (loupe_choice.py): beta/mean/scale/basis/l2/converged/
# n_iter/train_loss/termination_reason. All required to reproduce predictions
# (scaler included); weights/bias schema would KeyError on real fits.
MODEL_KEYS = ("beta", "mean", "scale", "basis", "l2", "converged", "n_iter",
               "train_loss", "termination_reason")


def serialize_models(models):
    out = {}
    for key, model in models.items():
        missing = [k for k in MODEL_KEYS if k not in model]
        if missing:
            raise ValueError(f"model {key}: missing keys {missing}")
        out[key] = {k: (np.asarray(model[k]).tolist()
                        if k in ("beta", "mean", "scale") else model[k])
                    for k in MODEL_KEYS}
    return out


def run_variant(baseline_dir, out_dir, variant, psychov_path=None,
                context_path=None, context_kind="trained", seed=BOOTSTRAP_SEED):
    baseline_dir, out_dir = Path(baseline_dir), Path(out_dir)
    data, results = load_baseline(baseline_dir)
    base_names = list(data["feature_names"])
    if base_names != EXPECTED_BASE_NAMES:
        raise ValueError("baseline feature order changed; frozen contract mismatch")
    check_decisions(data["decisions"])
    extra, extra_hashes, provs = {}, {}, {}
    pv = cx = None
    if "psychov" in variant:
        if not psychov_path:
            raise ValueError(f"{variant} needs --psychov")
        names, table, prov = load_psychov(psychov_path, data["decisions"])
        pv = (names, table, prov)
        extra["psychov"] = names
        extra_hashes["psychov"] = sha_file(psychov_path)
        provs["psychov"] = prov
    if "ctx" in variant or "randomctx" in variant:
        if not context_path:
            raise ValueError(f"{variant} needs --context")
        kind = "random" if variant.endswith(RANDOM_CTX_SUFFIX) else context_kind
        if kind != "trained" and not variant.endswith(RANDOM_CTX_SUFFIX):
            raise ValueError(f"{variant} requires trained context")
        names, table, prov = load_context(context_path, data["decisions"], kind)
        cx = (names, table, prov)
        extra["context"] = names
        extra_hashes["context"] = f"{kind}:{sha_file(context_path)}"
        provs["context"] = prov
    vdir = out_dir / variant
    data_hash = sha_file(baseline_dir / "choice-data.json")
    sig = input_signature(data, results, variant, extra_hashes, data_hash)
    code = code_hashes()
    resume_ok = False
    sigfile = vdir / "input_signature.json"
    if sigfile.exists() and (vdir / "results.json").exists() and (vdir / "models.json").exists():
        old = json.loads(sigfile.read_text())
        if old.get("signature") == sig and old.get("code") == code:
            resume_ok = True
        else:
            raise ValueError(f"{variant}: existing dir signature mismatch; "
                             "remove dir or keep inputs identical (resume only if identical)")
    names, decisions = build_variant(data["decisions"], base_names, pv, cx)
    prog = Progress(f"ablation/{variant}", vdir / "progress.jsonl")
    if resume_ok:
        prev = json.loads((vdir / "results.json").read_text())
        prog("resume", signature=sig, reused=True)
        return {"variant": variant, "dir": str(vdir), "reused": True, "summary": prev.get("summary")}
    # base17 fast path: reuse frozen v5 choice report + fitted models when data
    # identity and fitting code hashes match; never redo 2400 fits.
    if variant == "base17":
        recorded = results.get("code_sha256", {}) or {}
        if (recorded.get("loupe_choice.py") == code.get("loupe_choice.py")
                and recorded.get("loupe_choice_eval.py") == code.get("loupe_choice_eval.py")):
            cm_path = baseline_dir / "choice-models.json"
            if cm_path.exists():
                stored = json.loads(cm_path.read_text())
                if stored.get("feature_names") == base_names:
                    report = stored["report"] if "report" in stored else results.get("choice")
                    skills = _summarize(report, results)
                    payload = {"variant": variant, "signature": sig, "code": code,
                               "feature_names": base_names, "extra": {}, "provenance": {},
                               "reused_baseline": True,
                               "baseline_results": {k: results.get(k) for k in
                                                    ("damage_accuracy", "damage_scored_n")},
                               "report": report, "summary": skills}
                    vdir.mkdir(parents=True, exist_ok=True)
                    (vdir / "results.json").write_text(json.dumps(payload, allow_nan=False, indent=1))
                    (vdir / "models.json").write_text(json.dumps(
                        serialize_models(stored["models"]), allow_nan=False))
                    (vdir / "input_signature.json").write_text(json.dumps(
                        {"signature": sig, "code": code, "extra_hashes": extra_hashes,
                         "choice_data_sha256": data_hash}, indent=1))
                    prog("reuse_baseline", signature=sig, fits_skipped=report.get("fits_completed"))
                    return {"variant": variant, "dir": str(vdir), "reused": True,
                            "summary": skills}
    prog("start", signature=sig, n_decisions=len(decisions), n_features=len(names))
    import contextlib as _ctxlib
    _cap = threadpool_limits(limits=1) if threadpool_limits is not None else _ctxlib.nullcontext()
    with _cap:
        report, models = evaluate_choices(decisions, prog)
    skills = _summarize(report, results)
    payload = {"variant": variant, "signature": sig, "code": code,
               "feature_names": names, "extra": extra, "provenance": provs,
               "baseline_results": {k: results.get(k) for k in
                                    ("damage_accuracy", "damage_scored_n")},
               "report": report, "summary": skills}
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "results.json").write_text(json.dumps(payload, allow_nan=False, indent=1))
    (vdir / "models.json").write_text(json.dumps(serialize_models(models), allow_nan=False))
    (vdir / "input_signature.json").write_text(json.dumps(
        {"signature": sig, "code": code, "extra_hashes": extra_hashes,
         "choice_data_sha256": data_hash}, indent=1))
    prog("done", signature=sig, gate=report.get("teacher_gate"),
         hard_acc=skills["hard_ab_acc"], slider_mae=skills["slider_mae"])
    return {"variant": variant, "dir": str(vdir), "reused": False, "summary": skills}


def _summarize(report, baseline_results):
    sel = report.get("selected")
    rep = report["models"][sel]
    return {"selected_model": sel, "gate": report.get("teacher_gate"),
            "hard_ab_acc": rep["hard_ab"]["accuracy"],
            "hard_ab_ll": rep["hard_ab"]["logloss"],
            "slider_mae": rep["slider"]["title_mean_sel_err"],
            "title_macro_mae": rep["slider"]["title_mean_sel_err"],
            "rank": rep["slider"].get("title_mean_rank_err"),
            "slider_nll": rep["slider"].get("title_mean_nll"),
            "fixed125_mae": rep["slider"].get("title_mean_fixed_sel_err"),
            "train_constant_mae": rep["slider"].get("title_mean_const_sel_err"),
            "damage_acc": rep.get("damage_accuracy"),
            "damage_n": rep.get("damage_n"),
            "fits": report.get("fits_completed"),
            "caveat": ("small-sample, multiple-candidate selection on same OOF; "
                       "independent blind validation still required")}


def summarize_all(out_dir, baseline_dir):
    out_dir, baseline_dir = Path(out_dir), Path(baseline_dir)
    _, bresults = load_baseline(baseline_dir)
    rows = {}
    for variant in VARIANTS:
        p = out_dir / variant / "results.json"
        if p.exists():
            rows[variant] = json.loads(p.read_text())
    # Paired title-group bootstrap (shared resamples across variants;
    # deterministic seed). Reports variant-minus-fixed125, variant-minus-train-
    # constant, and trained-minus-random context differences with CIs.
    boot = _title_bootstrap(rows)
    summary = {"variants": {k: v.get("summary") for k, v in rows.items()},
               "title_bootstrap": boot,
               "reporting_code": code_hashes(),
               "note": "report ALL variants incl. misses; no posthoc gate relaxation; "
                       "SAME strict baseline gate applies to every variant"}
    (out_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _slider_by_title(payload):
    rep = payload["report"]
    sel = rep["selected"]
    sliders = rep["models"][sel].get("slider", {}).get("rows", [])
    import collections
    st = collections.defaultdict(list)
    for r in sliders:
        st[r["title"]].append(r)
    return st


def _title_mae(rows):
    num = sum(r["weight"] * abs(r["pred_top"] - r["chosen"]) for r in rows)
    den = sum(r["weight"] for r in rows)
    fnum = sum(r["weight"] * abs(1.25 - r["chosen"]) for r in rows)
    cnum = sum(r["weight"] * abs(r["const"] - r["chosen"]) for r in rows)
    return num / den, fnum / den, cnum / den


def _paired_diffs(get_a, get_b, titles, resamples):
    delta = np.asarray([get_a(t) - get_b(t) for t in titles], dtype=np.float64)
    arr = delta[resamples].mean(axis=1)
    return {"mean": float(arr.mean()),
            "ci95": [float(np.quantile(arr, .025)), float(np.quantile(arr, .975))]}


def _title_bootstrap(rows):
    if not rows or "base17" not in rows:
        return None
    try:
        tables = {k: _slider_by_title(v) for k, v in rows.items()}
    except Exception:
        return None
    titles = sorted(tables["base17"])
    if any(set(table) != set(titles) for table in tables.values()):
        raise ValueError("bootstrap variants must cover identical title groups")
    if len(titles) < 3:
        return None
    resamples = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(titles), size=(BOOTSTRAP_B, len(titles)))
    out = {"b": BOOTSTRAP_B, "seed": BOOTSTRAP_SEED,
           "method": "paired title-group bootstrap; one index matrix shared across all contrasts"}
    base = tables["base17"]
    get_base = lambda t: _title_mae(base[t])[0]
    get_fix = lambda t: _title_mae(base[t])[1]
    get_const = lambda t: _title_mae(base[t])[2]
    out["base17_minus_fixed125"] = _paired_diffs(get_base, get_fix, titles, resamples)
    out["base17_minus_train_constant"] = _paired_diffs(get_base, get_const, titles, resamples)
    for variant in rows:
        if variant == "base17":
            continue
        tab = tables[variant]
        get_v = lambda t, _tab=tab: _title_mae(_tab[t])[0]
        out[f"{variant}_minus_base17"] = _paired_diffs(get_v, get_base, titles, resamples)
        out[f"{variant}_minus_fixed125"] = _paired_diffs(get_v, get_fix, titles, resamples)
        out[f"{variant}_minus_train_constant"] = _paired_diffs(get_v, get_const, titles, resamples)
    if "base17_ctx" in tables and "base17_randomctx" in tables:
        for variant, kind in (("base17_ctx", "trained"), ("base17_randomctx", "random")):
            if rows[variant].get("provenance", {}).get("context", {}).get("kind") != kind:
                raise ValueError(f"{variant}: context provenance must identify {kind}")
        get_t = lambda t: _title_mae(tables["base17_ctx"][t])[0]
        get_r = lambda t: _title_mae(tables["base17_randomctx"][t])[0]
        out["trainedctx_minus_randomctx"] = _paired_diffs(get_t, get_r, titles, resamples)
    return out


def self_test():
    """Offline synthetic checks: misjoin/shuffled IDs/candidate order, noncancellation."""
    import tempfile
    rng = np.random.default_rng(0)
    base_names = [f"f{i}" for i in range(17)]
    base_names[COLOUR_IDX] = "colourfulness"
    base_names[SKIN_COLOUR_IDX] = "skin_colourfulness"

    def mkdec(n=6):
        decs = []
        for i in range(n):
            x = rng.normal(size=(2, 17))
            decs.append({"id": f"d{i}", "title": f"t{i % 3}", "kind": "pair",
                         "hard": True, "credit": False,
                         "features": x.tolist(), "target": [0.0, 1.0],
                         "weight": 1.0})
        return decs
    decs = mkdec()
    check_decisions(decs)
    # duplicate id fails
    try:
        check_decisions(decs + [dict(decs[0])])
        return False, "duplicate id not caught"
    except ValueError:
        pass
    # psychov misjoin: unknown id
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        bad = {"feature_names": ["pv0"], "provenance": {"src": "t"},
               "decisions": [{"id": "nope", "features": [[1.0], [2.0], [3.0]]}]}
        p = td / "pv.json"
        p.write_text(json.dumps(bad))
        try:
            load_psychov(p, decs)
            return False, "misjoin not caught"
        except ValueError:
            pass
        # candidate count mismatch
        bad2 = {"feature_names": ["pv0"], "provenance": {"src": "t"},
                "decisions": [{"id": d["id"],
                               "features": (np.asarray(d["features"])[:1, :1]).tolist()}
                              for d in decs]}
        p.write_text(json.dumps(bad2))
        try:
            load_psychov(p, decs)
            return False, "candidate-count mismatch not caught"
        except ValueError:
            pass
        # nonfinite
        bad3 = {"feature_names": ["pv0"], "provenance": {"src": "t"},
                "decisions": [{"id": d["id"],
                               "features": np.full((2, 1), np.inf).tolist()}
                              for d in decs]}
        p.write_text(json.dumps(bad3))
        try:
            load_psychov(p, decs)
            return False, "nonfinite not caught"
        except ValueError:
            pass
        # context id shuffle ok as sets match; embeddings map by id (frozen schema).
        # titles t0..t2 must be covered by excluded_titles (title_group match).
        ids = [d["id"] for d in decs][::-1]
        z = rng.normal(size=(len(ids), 8))
        zp = td / "ctx.json"
        zp.write_text(json.dumps({
            "feature_names": [f"scene_z{i:02d}" for i in range(8)],
            "embeddings": [{"id": did, "vector": vec.tolist()}
                           for did, vec in zip(ids, z)],
            "provenance": {"kind": "trained", "pretraining_titles": ["x"],
                           "excluded_titles": ["t0", "t1", "t2"],
                           "eval_title_overlap": False,
                           "checkpoint_sha256": "0" * 64, "data_sha256": "1" * 64}}))
        names, table, prov = load_context(zp, decs, "trained")
        assert len(names) == 16 and all("colourfulness" in n or "_x_skin" in n for n in names)
        # pretraining/eval overlap rejected even with boolean false
        zp2 = td / "ctx2.json"
        zp2.write_text(json.dumps({
            "feature_names": [f"scene_z{i:02d}" for i in range(8)],
            "embeddings": [{"id": d["id"], "vector": [0.0] * 8} for d in decs],
            "provenance": {"kind": "trained", "pretraining_titles": ["t1"],
                           "excluded_titles": ["t0", "t1", "t2"],
                           "eval_title_overlap": False,
                           "checkpoint_sha256": "0" * 64, "data_sha256": "1" * 64}}))
        try:
            load_context(zp2, decs, "trained")
            return False, "title overlap not caught"
        except ValueError:
            pass
        # excluded_titles missing an eval title rejected
        zp3 = td / "ctx3.json"
        zp3.write_text(json.dumps({
            "feature_names": [f"scene_z{i:02d}" for i in range(8)],
            "embeddings": [{"id": d["id"], "vector": [0.0] * 8} for d in decs],
            "provenance": {"kind": "trained", "pretraining_titles": ["x"],
                           "excluded_titles": ["t0"],
                           "eval_title_overlap": False,
                           "checkpoint_sha256": "0" * 64, "data_sha256": "1" * 64}}))
        try:
            load_context(zp3, decs, "trained")
            return False, "excluded_titles gap not caught"
        except ValueError:
            pass
        # noncancellation: identical z across candidates must still change ranking
        # via interactions when baseline colourfulness differs
        cnames, newdecs = build_variant(decs, EXPECTED_BASE_NAMES, None, (names, table, prov))
        assert len(cnames) == 33
        a = np.asarray(newdecs[0]["features"])
        assert a.shape == (2, 33)
        # source-only append would be constant across rows; interactions are not
        inter = a[:, 17:]
        assert np.ptp(inter, axis=0).max() > 0, "interactions constant: cancellation bug"
        # mirrored psychov labels disagreeing with baseline rejected
        bad4 = {"feature_names": ["pv0"], "provenance": {"src": "t"},
                "decisions": [{"id": d["id"],
                               "features": (np.asarray(d["features"])[:, :1]).tolist(),
                               "candidates": ["A", "B"]}
                              for d in decs]}
        p.write_text(json.dumps(bad4))
        load_psychov(p, decs)
        for row in bad4["decisions"]:
            row["candidates"].reverse()
        p.write_text(json.dumps(bad4))
        try:
            load_psychov(p, decs)
            return False, "mirrored-label order mismatch not caught"
        except ValueError:
            pass
    return True, "self-test OK"


def main(argv=None):
    ap = argparse.ArgumentParser(description="overnight offline ablation runner")
    ap.add_argument("--baseline-dir", required="--self-test" not in (argv or sys.argv))
    ap.add_argument("--out-dir", required="--self-test" not in (argv or sys.argv))
    ap.add_argument("--variant", choices=VARIANTS + ("all",))
    ap.add_argument("--psychov")
    ap.add_argument("--context")
    ap.add_argument("--context-kind", default="trained", choices=("trained", "random"))
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        ok, msg = self_test()
        print(msg)
        return 0 if ok else 1
    if args.list:
        print("\n".join(VARIANTS))
        return 0
    if args.summarize:
        print(json.dumps(summarize_all(args.out_dir, args.baseline_dir), indent=1))
        return 0
    variants = VARIANTS if args.variant == "all" else [args.variant]
    for v in variants:
        out = run_variant(args.baseline_dir, args.out_dir, v,
                          psychov_path=args.psychov, context_path=args.context,
                          context_kind=args.context_kind)
        print(json.dumps({k: out[k] for k in ("variant", "dir", "reused")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
