"""Score the sealed brightness2 panel only after every candidate has a terminal verdict."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit

import audit_brightness_loupe as A
import brightness2_review as R
import experiment_brightness_critic as E

PROCEDURES = ("bounded_dense_mean", "bounded_sparse_mean", "bounded_dense_extrema", "unbounded_dense_mean", "old_training_prevalence_constant")
PRIMARY, CONSTANT, EPS = PROCEDURES[0], PROCEDURES[-1], 1e-12


def ll(y, z):
    return float(np.logaddexp(0, z) - y * z)


def summarize(manifest, predictions, critic):
    universe = {(s["id"], c["id"]): c for s in manifest["shots"] for c in s["candidates"]}
    if len(manifest["shots"]) != 12 or len(universe) != sum(len(s["candidates"]) for s in manifest["shots"]):
        raise ValueError("prospective panel requires 12 shots and unique identities")
    if any(key not in universe for key in critic):
        raise ValueError("foreign critic identity")
    missing = [key for key in universe if key not in critic]
    if missing:
        return {"complete": False, "status": "INCOMPLETE", "missing_terminal": ["/".join(k) for k in missing]}
    if any(r["verdict"] not in ("usable", "reject", "uncertain", "skipped") for r in critic.values()):
        raise ValueError("invalid terminal verdict")
    by_key = {}
    for row in predictions["candidates"]:
        key = (row["shot_id"], row["candidate_id"])
        if key in by_key or key not in universe or row["id"] != "/".join(key):
            raise ValueError("prediction candidate identity mismatch")
        if any(row[k] != universe[key][k] for k in ("file", "sha256")):
            raise ValueError("predictions do not bind exact public stimulus")
        if set(row["scores"]) != set(PROCEDURES):
            raise ValueError("prediction procedure set mismatch")
        for score in row["scores"].values():
            z, p = score["logit"], score["probability"]
            if not math.isfinite(z) or not math.isfinite(p) or abs(float(expit(z)) - p) > 1e-12:
                raise ValueError("nonfinite or inconsistent sealed prediction")
        by_key[key] = row
    if set(by_key) != set(universe):
        raise ValueError("prediction universe differs from public candidates")
    shot_title = {}
    for (sid, _), row in by_key.items():
        title = row["title_group"]
        if sid in shot_title and shot_title[sid] != title:
            raise ValueError("shot mixes source titles")
        shot_title[sid] = title
    titles = sorted(set(shot_title.values()))
    if len(titles) != 6 or any(sum(t == title for t in shot_title.values()) != 2 for title in titles):
        raise ValueError("panel must have six titles and two shots each")
    labels = {key: (1.0 if r["verdict"] == "usable" else 0.0 if r["verdict"] == "reject" else None) for key, r in critic.items()}
    models = {}
    for proc in PROCEDURES:
        rows = []
        for key, y in labels.items():
            if y is None:
                continue
            record, score = by_key[key], by_key[key]["scores"][proc]
            rows.append({"id": record["id"], "shot_id": key[0], "title": record["title_group"], "target": y,
                         "logit": score["logit"], "probability": score["probability"], "logloss": ll(y, score["logit"])})
        selection_rows = []
        mass = dict.fromkeys(("usable", "reject", "uncertain", "skipped", "unreviewed"), 0.0)
        for shot in manifest["shots"]:
            keys = [(shot["id"], c["id"]) for c in shot["candidates"]]
            best = max(by_key[k]["scores"][proc]["logit"] for k in keys)
            top = [k for k in keys if abs(by_key[k]["scores"][proc]["logit"] - best) <= EPS]
            one = {v: sum(critic[k]["verdict"] == v for k in top) / len(top) for v in mass}
            for v in mass:
                mass[v] += one[v]
            selection_rows.append({"shot_id": shot["id"], "title": shot_title[shot["id"]], "top_ids": ["/".join(k) for k in top], "verdict_mass": one})
        unknown = mass["uncertain"] + mass["skipped"] + mass["unreviewed"]
        models[proc] = {"metrics": E.metrics(rows, "usability"), "per_title": {t: E.metrics([r for r in rows if r["title"] == t], "usability") for t in titles},
            "predictions": rows, "selection": {"per_shot": selection_rows, "mass": mass, "observed_reject_fraction": mass["reject"] / 12,
            "unknown_top_fraction": unknown / 12, "reject_fraction_bounds": [mass["reject"] / 12, (mass["reject"] + unknown) / 12]}}
    coverage, bounds, deltas = {}, {}, {}
    for title in titles:
        shots = [s for s in manifest["shots"] if shot_title[s["id"]] == title]
        keys = [k for k in universe if shot_title[k[0]] == title]
        coverage[title] = {"candidates": len(keys), "status_counts": {v: sum(critic[k]["verdict"] == v for k in keys) for v in ("usable", "reject", "uncertain", "skipped")},
            "shots": [{"shot_id": s["id"], "unique_candidates": len(s["candidates"]), "definite": sum(labels[(s["id"], c["id"])] is not None for c in s["candidates"])} for s in shots]}
        lower_ll = upper_ll = lower_br = upper_br = 0.0
        for shot in shots:
            weight = 1 / (2 * len(shot["candidates"]))
            for c in shot["candidates"]:
                key = (shot["id"], c["id"])
                primary, constant = by_key[key]["scores"][PRIMARY], by_key[key]["scores"][CONSTANT]
                outcomes = (labels[key],) if labels[key] is not None else (0.0, 1.0)
                loss_delta = [ll(y, primary["logit"]) - ll(y, constant["logit"]) for y in outcomes]
                brier_delta = [(primary["probability"] - y) ** 2 - (constant["probability"] - y) ** 2 for y in outcomes]
                lower_ll += weight * min(loss_delta); upper_ll += weight * max(loss_delta)
                lower_br += weight * min(brier_delta); upper_br += weight * max(brier_delta)
        bounds[title] = {"logloss": [lower_ll, upper_ll], "brier": [lower_br, upper_br]}
        p = models[PRIMARY]["per_title"][title]["definite"]["macro"]
        q = models[CONSTANT]["per_title"][title]["definite"]["macro"]
        deltas[title] = None if p is None else {k: p[k] - q[k] for k in ("logloss", "brier")}
    eligible = [d for d in deltas.values() if d is not None]
    overall_delta = {k: float(np.mean([d[k] for d in eligible])) if eligible else None for k in ("logloss", "brier")}
    global_bounds = {k: [float(np.mean([b[k][i] for b in bounds.values()])) for i in (0, 1)] for k in ("logloss", "brier")}
    observed = bool(eligible and overall_delta["logloss"] < -EPS and sum(d["logloss"] < -EPS for d in eligible) >= 4 and overall_delta["brier"] <= EPS)
    guard = global_bounds["logloss"][1] < -EPS and global_bounds["brier"][1] <= EPS and sum(b["logloss"][1] < -EPS for b in bounds.values()) >= 4
    impossible = global_bounds["logloss"][0] >= -EPS or global_bounds["brier"][0] > EPS or sum(b["logloss"][0] < -EPS for b in bounds.values()) < 4
    status = "INCONCLUSIVE" if len(eligible) < 5 else "GO" if observed and guard else "MISS" if not observed and impossible else "INCONCLUSIVE"
    return {"complete": True, "status": status, "observed_screen": "PASS" if observed else "MISS", "definite_titles": len(eligible),
        "primary": PRIMARY, "models": models, "coverage": coverage, "paired_title_deltas": deltas, "paired_macro_deltas": overall_delta,
        "fixed_panel_bounds": {"per_title": bounds, "global": global_bounds}, "all_candidate_predictions": predictions["candidates"],
        "limitations": ["GO is research advancement only, not deployment or statistical significance.", "Unknown-outcome bounds are not confidence intervals or imputed truths.",
                        "Single reviewer, six title clusters; all optional missing issues remain unreported."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    root = args.root
    manifest, digest = R.load_session(root, verify_media=not args.progress)
    lock = R.BR._lock_ratings(root)
    try:
        critic = R.load_ratings(root, manifest, digest)
        counts = R.progress_counts(manifest, critic)
        if args.progress:
            print(json.dumps(counts))
            return
        if counts["unreviewed"]:
            raise ValueError(f"incomplete review: {counts['unreviewed']} candidates lack a terminal verdict; predictions remain sealed")
        receipt = A.load(root / "key/freeze-receipt.json")
        if A.sha(__file__) != receipt["analysis_code_sha256"]:
            raise ValueError("analysis implementation changed after the pre-review freeze")
        ratings = root / "ratings/critic.jsonl"
        rating_bytes = ratings.read_bytes()
        rating_sha = hashlib.sha256(rating_bytes).hexdigest()
        frozen_log = root / "key/ratings-frozen.jsonl"
        if frozen_log.exists():
            if frozen_log.read_bytes() != rating_bytes:
                raise ValueError("ratings changed after analysis freeze; refusing another unblinding")
        else:
            with frozen_log.open("xb") as stream:
                stream.write(rating_bytes)
        for filename, field in (("predictions.json", "predictions_sha256"), ("models.json", "models_sha256"), ("features.json", "features_sha256"),
                                ("cohort.json", "cohort_sha256"), ("render.json", "render_sha256"), ("protocol.json", "protocol_sha256"), ("source-colour-amendment.json", "amendment_sha256")):
            if A.sha(root / "key" / filename) != receipt[field]:
                raise ValueError(f"sealed artifact changed: {filename}")
        prediction = A.load(root / "key/predictions.json")
        if prediction["manifest_sha256"] != digest or prediction["models_sha256"] != receipt["models_sha256"] or prediction["features_sha256"] != receipt["features_sha256"]:
            raise ValueError("sealed prediction binding mismatch")
        for key in ("protocol_sha256", "amendment_sha256"):
            if prediction[key] != manifest[key]:
                raise ValueError("prediction protocol/amendment mismatch")
        result = summarize(manifest, prediction, critic)
        if ratings.read_bytes() != rating_bytes:
            raise ValueError("ratings mutated despite the analysis lock")
        result.update(manifest_sha256=digest, predictions_sha256=receipt["predictions_sha256"],
                      ratings_sha256=rating_sha, analysis_code_sha256=receipt["analysis_code_sha256"])
        target = root / "key/results.json"
        if target.exists():
            if A.load(target) != result:
                raise ValueError("completed results already exist with different inputs; refusing replacement")
        else:
            A.atomic_json(target, result)
        print(json.dumps({"status": result["status"], "observed_screen": result["observed_screen"], "macro_deltas": result["paired_macro_deltas"],
                          "unknown_bounds": result["fixed_panel_bounds"]["global"], "result": str(target)}, indent=1))
    finally:
        lock.close()


if __name__ == "__main__":
    main()
