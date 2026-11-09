"""Freeze prospective brightness2 predictors using only old brightness1 labels."""
import argparse
import datetime
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

import audit_brightness_loupe as A
import brightness_critic_model as M
import experiment_brightness_bounded as B
import experiment_brightness_critic as E
from brightness2_sources import PROTOCOL, PROTOCOL_SHA, ROOT

PROCEDURES = {"bounded_dense_mean": ("dense_mean", True), "bounded_sparse_mean": ("sparse_mean", True),
              "bounded_dense_extrema": ("dense_extrema", True), "unbounded_dense_mean": ("dense_mean", False)}


def score(model, x):
    if model["kind"] == "constant":
        return np.full(len(x), model["logit"])
    return B.utility(model["fit"], x) if model["kind"] == "bounded" else M.utility(model["fit"], x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "cmake-build-director/brightness2-validation")
    args = parser.parse_args()
    work = args.work
    destination = work / "models.json"
    if destination.exists():
        raise ValueError("model freeze already exists; do not refit")
    if not (work / "cohort.json").is_file():
        raise ValueError("bind the source cohort before final model freeze")
    protocol = A.load(PROTOCOL)
    if A.sha(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("protocol changed")
    E.check_pins(protocol["input_sha256"])
    cohort = A.load(work / "cohort.json")
    families = A.load(work / "family-ledger.json")
    family_of = {r["title_group"]: r["family_alias"] for r in families["families"]}
    groups = {s["source"]["title_group"] for s in cohort["shots"]}
    if groups != set(family_of) or len(set(family_of.values())) != 6 or groups & set(protocol["exposure"]["excluded_canonical_groups"]):
        raise ValueError("six independent eligible source families were not bound")
    source = ROOT / "cmake-build-director/brightness1-critic-experiment-v1"
    old = A.load(source / "designs.json")
    observations, candidates = old["observations"]["usability"], old["candidates"]
    if sorted(r["candidate"] for r in observations) != protocol["final_model_recipe"]["training_candidate_ids"]:
        raise ValueError("old-label training cohort differs from protocol")
    eligible_titles = sorted({r["title"] for r in observations})
    if len(eligible_titles) != 5 or len(observations) != 33:
        raise ValueError("expected five old definite-label titles and 33 candidates")
    pins = {str(Path(__file__).resolve()): A.sha(__file__), str(work / "cohort.json"): A.sha(work / "cohort.json"),
            str(work / "source-colour-amendment.json"): A.sha(work / "source-colour-amendment.json")}
    pins[str(work / "family-ledger.json")] = A.sha(work / "family-ledger.json")
    records, fit_count = {}, 0
    ids = [c["id"] for c in candidates]
    positions = {token: i for i, token in enumerate(ids)}
    with threadpool_limits(limits=1):
        for name, (representation, bounded) in PROCEDURES.items():
            x = np.asarray(old["matrices"][representation], dtype=float)
            folds, losses = [], {}
            for lam in protocol["final_model_recipe"]["lambdas"]:
                title_losses = []
                for held in eligible_titles:
                    training = [r for r in observations if r["title"] != held]
                    validation = [r for r in observations if r["title"] == held]
                    model = B.fit(x, candidates, training, lam, 3.0) if bounded else M.fit(x, candidates, training, "usability", lam)
                    fit_count += 1
                    if held in model["train_titles"]:
                        raise ValueError("old CV leakage")
                    z = (B.utility(model, x) if bounded else M.utility(model, x))[[positions[r["candidate"]] for r in validation]]
                    value = float(M.weights(validation) @ M.loss([r["target"] for r in validation], z))
                    title_losses.append(value)
                    folds.append({"held_title": held, "lambda": lam, "fit": model, "validation_ids": [r["id"] for r in validation],
                                  "validation_logits": z.tolist(), "validation_loss": value})
                losses[lam] = float(np.mean(title_losses))
            minimum = min(losses.values())
            chosen = max(lam for lam, value in losses.items() if value <= minimum + 1e-12)
            final = B.fit(x, candidates, observations, chosen, 3.0) if bounded else M.fit(x, candidates, observations, "usability", chosen)
            fit_count += 1
            if sorted(final["train_candidate_ids"]) != protocol["final_model_recipe"]["training_candidate_ids"]:
                raise ValueError("final training identity mismatch")
            records[name] = {"kind": "bounded" if bounded else "unbounded", "representation": representation,
                             "columns": old["columns"][representation], "fit": final,
                             "cv": folds, "cv_mean_losses": losses, "selected_lambda": chosen}
            print(f"FROZEN {name}: old-label-only CV and final fit completed", flush=True)
    prevalence = float(M.weights(observations) @ np.asarray([r["target"] for r in observations]))
    records["old_training_prevalence_constant"] = {"kind": "constant", "probability": prevalence,
        "logit": float(np.log(prevalence / (1 - prevalence))), "training_ids": [r["id"] for r in observations]}
    E.check_pins(protocol["input_sha256"])
    E.check_pins(pins)
    for name, record in records.items():
        if record["kind"] == "constant":
            continue
        model = record["fit"]
        x = np.asarray(old["matrices"][record["representation"]], dtype=float)
        keep = np.asarray(model["preprocess"]["keep"])
        raw = x[:, keep]
        med = np.asarray([v for v, ok in zip(model["preprocess"]["median"], keep) if ok])
        z = (np.where(np.isnan(raw), med, raw) - model["preprocess"]["mean"]) / model["preprocess"]["scale"]
        h = 3 * np.tanh(z / 3) if record["kind"] == "bounded" else z
        independent = h @ np.asarray(model["beta"]) + model["intercept"]
        if not np.allclose(independent, score(record, x), atol=1e-10, rtol=0):
            raise ValueError("final-model parameter replay failed")
    document = {"schema": 1, "experiment": protocol["experiment"], "protocol_sha256": PROTOCOL_SHA,
        "amendment_sha256": pins[str(work / "source-colour-amendment.json")], "cohort_sha256": pins[str(work / "cohort.json")],
        "trained_on": "brightness1-only", "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "models": records, "input_sha256": {**protocol["input_sha256"], **pins},
        "verification": {"status": "passed", "fit_count": fit_count, "old_label_count": 33,
                         "old_label_titles": 5, "fresh_feature_reads": 0, "fresh_label_reads": 0, "final_parameter_replay": True}}
    A.atomic_json(destination, document)
    print(f"MODEL FREEZE SEALED: {A.sha(destination)}", flush=True)


if __name__ == "__main__":
    main()
