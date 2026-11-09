"""Run the frozen brightness1 nested title-held-out experiment on local measurements."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

import audit_brightness_coverage as C
import audit_brightness_loupe as A
import brightness_critic_model as M

ROOT = Path(__file__).resolve().parents[2]
CONTRACT_SHA256 = "1bfe317acb5f902075ca1c4e7958ac8c3d1831eea7039336c51a46fb03697eba"
TASKS = ("preference", "usability")
TOL = 1e-12


def check_pins(pins):
    for path, expected in pins.items():
        if A.sha(path) != expected:
            raise ValueError(f"input changed: {path}")


def load_data(coverage, audit, output):
    contract_path = output / "contract.json"
    if A.sha(contract_path) != CONTRACT_SHA256:
        raise ValueError("experiment contract differs from the pre-fit freeze")
    contract = A.load(contract_path)
    pins = dict(contract["input_sha256"])
    pins[str(contract_path)] = CONTRACT_SHA256
    for name in ("experiment_brightness_critic.py", "brightness_critic_model.py"):
        path = Path(__file__).with_name(name).resolve()
        pins[str(path)] = A.sha(path)
    required = [coverage / name for name in ("features.json", "features.npz", "summary.json", "manifest.json", "verification.json")]
    required += [audit / name for name in ("features.json", "session_snapshot.json", "manifest.json", "verification.json")]
    pinned_paths = {Path(p).resolve() for p in pins}
    if any(p.resolve() not in pinned_paths for p in required):
        raise ValueError("requested input directories are not pinned by the contract")
    check_pins(pins)
    verified = A.load(coverage / "verification.json")
    if verified["status"] != "PASS":
        raise ValueError("full-shot verification must pass")
    for name, digest in verified["outputs"].items():
        if A.sha(coverage / name) != digest:
            raise ValueError(f"full-shot output hash mismatch: {name}")
    coverage_manifest = A.load(coverage / "manifest.json")
    coverage_pins = {Path(p).resolve(): h for p, h in coverage_manifest["protected_inputs"].items()}
    for path in (Path(C.__file__).resolve(), Path(A.__file__).resolve()):
        if A.sha(path) != coverage_pins[path]:
            raise ValueError(f"measurement helper changed: {path}")
        pins[str(path)] = coverage_pins[path]
    snapshot = A.load(audit / "session_snapshot.json")
    old = A.load(audit / "features.json")
    with np.load(coverage / "features.npz", allow_pickle=False) as archive:
        ids = archive["candidate_ids"].tolist()
        names = archive["feature_names"].tolist()
        features = archive["features"].copy()
        availability = archive["availability"].copy()
        if not np.array_equal(archive["frame_indices"], np.arange(144)):
            raise ValueError("full-shot frame index mismatch")
    if names != contract["base_feature_names"] or features.shape != (39, 144, 17) or availability.shape != features.shape:
        raise ValueError("full-shot feature identity/shape mismatch")
    if len(set(ids)) != 39 or set(ids) != set(old["candidates"]) or availability.dtype != np.dtype(bool):
        raise ValueError("candidate identities or availability type mismatch")
    title_of = {s["id"]: s["source"]["title_group"] for s in snapshot["private"]["shots"]}
    candidates = [{"id": token, "shot_id": token.split("/")[0],
                   "title": title_of[token.split("/")[0]], "verdict": snapshot["critic"][token]["verdict"]} for token in ids]
    titles = sorted(set(title_of.values()))
    if len(titles) != 6 or len(title_of) != 12 or set(titles) != set(contract["cohort"]):
        raise ValueError("frozen title/shot cohort mismatch")
    if Counter(c["verdict"] for c in candidates) != Counter(usable=17, reject=16, uncertain=6):
        raise ValueError("frozen usability counts mismatch")
    anchors = contract["sparse_offsets"]
    for index, token in enumerate(ids):
        previous = old["candidates"][token]
        if not np.array_equal(features[index, anchors], previous["frame_vectors"]):
            raise ValueError(f"sparse feature anchors changed: {token}")
        for j, offset in enumerate(anchors):
            gates = C.available(previous["frame_diagnostics"][j]["coverage"])
            if not np.array_equal(availability[index, offset], [gates[n] for n in names]):
                raise ValueError(f"sparse availability changed: {token}/{offset}")
    preferences, seen = [], set()
    for trial in snapshot["manifest"]["trials"]:
        recorded = snapshot["preferences"][trial["id"]]
        if any(recorded[k] != trial[k] for k in ("shot_id", "A", "B")):
            raise ValueError("preference identities differ from manifest")
        sid, choice = trial["shot_id"], recorded["choice"]
        a, b = f"{sid}/{trial['A']}", f"{sid}/{trial['B']}"
        pair = tuple(sorted((a, b)))
        if a == b or pair in seen or a not in ids or b not in ids:
            raise ValueError("duplicate, identical or missing preference endpoints")
        seen.add(pair)
        preferences.append({"id": trial["id"], "title": title_of[sid], "shot_id": sid,
                            "A": a, "B": b, "choice": choice, "target": {"A": 0.0, "B": 1.0, "same": 0.5}[choice]})
    if len(preferences) != 36 or Counter(p["choice"] == "same" for p in preferences) != Counter({True: 17, False: 19}):
        raise ValueError("preference cohort counts mismatch")
    usability = [{"id": c["id"], "candidate": c["id"], "title": c["title"], "shot_id": c["shot_id"],
                  "target": float(c["verdict"] == "usable")} for c in candidates if c["verdict"] != "uncertain"]
    designs, columns = {}, {}
    for rep, statistics in contract["representations"].items():
        offsets = anchors if rep == "sparse_mean" else contract["dense_offsets"]
        designs[rep], columns[rep] = M.aggregate(features, availability, names, statistics, offsets)
    if {r: x.shape for r, x in designs.items()} != {"sparse_mean": (39, 34), "dense_mean": (39, 34), "dense_extrema": (39, 68)}:
        raise ValueError("declared representation dimensions mismatch")
    return contract, pins, candidates, {"preference": preferences, "usability": usability}, titles, designs, columns


def logits(rows, scores, task):
    return np.asarray([scores[r["B"]] - scores[r["A"]] if task == "preference" else scores[r["candidate"]] for r in rows])


def predictions(rows, scores, task):
    eta = logits(rows, scores, task)
    probability = expit(eta)
    nll = M.loss([r["target"] for r in rows], eta)
    return [{**row, "logit": float(z), "probability": float(p), "logloss": float(ll)}
            for row, z, p, ll in zip(rows, eta, probability, nll)]


def candidate_predictions(candidates, scores, task):
    output = []
    for c in candidates:
        row = {**c, "score": float(scores[c["id"]])}
        if task == "usability":
            row.update(probability=float(expit(row["score"])),
                       target=None if c["verdict"] == "uncertain" else float(c["verdict"] == "usable"))
        output.append(row)
    return output


def metric_group(rows, kind):
    counts = {"observations": len(rows), "shots": len({r["shot_id"] for r in rows}), "titles": len({r["title"] for r in rows})}
    if not rows:
        return {"counts": counts, "pooled": None, "macro": None}
    target = np.asarray([r["target"] for r in rows])
    p = np.asarray([r["probability"] for r in rows])
    measures = {"logloss": np.asarray([r["logloss"] for r in rows])}
    if kind in ("strict", "usability"):
        measures["accuracy"] = np.where(np.abs(p - .5) <= TOL, .5, (p > .5) == target)
    if kind == "usability":
        measures["brier"] = (p - target) ** 2
    if kind == "ties":
        measures["mean_abs_p_minus_half"] = np.abs(p - .5)
    w = M.weights(rows)
    return {"counts": counts, "pooled": {k: float(v.mean()) for k, v in measures.items()},
            "macro": {k: float(w @ v) for k, v in measures.items()}}


def metrics(rows, task):
    if task == "preference":
        return {"strict": metric_group([r for r in rows if r["target"] != .5], "strict"),
                "ties": metric_group([r for r in rows if r["target"] == .5], "ties"),
                "all_pairs": metric_group(rows, "soft")}
    return {"definite": metric_group(rows, "usability")}


def selection(candidates, scores, titles):
    verdicts = ("usable", "reject", "uncertain")
    per_shot = []
    for sid in sorted({c["shot_id"] for c in candidates}):
        members = [c for c in candidates if c["shot_id"] == sid]
        best = max(scores[c["id"]] for c in members)
        top = [c for c in members if abs(scores[c["id"]] - best) <= TOL]
        mass = {v: sum(c["verdict"] == v for c in top) / len(top) for v in verdicts}
        per_shot.append({"shot_id": sid, "title": members[0]["title"], "top_ids": [c["id"] for c in top],
                         "verdict_mass": mass, "scores": {c["id"]: scores[c["id"]] for c in members}})
    per_title = {t: {v: float(np.mean([s["verdict_mass"][v] for s in per_shot if s["title"] == t]))
                     for v in verdicts} for t in titles}
    mass = {v: sum(s["verdict_mass"][v] for s in per_shot) for v in verdicts}
    if not np.isclose(sum(mass.values()), 12, rtol=0, atol=1e-12):
        raise ValueError("selection mass does not cover all 12 shots")
    return {"per_shot": per_shot, "shot_mass_totals": mass, "per_title": per_title,
            "equal_title_mass": {v: float(np.mean([per_title[t][v] for t in titles])) for v in verdicts}}


def evaluate(designs, candidates, observations, titles, grid):
    fits, cache = {}, {}
    candidate_ids = [c["id"] for c in candidates]

    def fit_id(rep, task, excluded, regularization):
        key = (rep, task, tuple(sorted(excluded)), regularization)
        if key in cache:
            return cache[key]
        training = [r for r in observations[task] if r["title"] not in excluded]
        model = M.fit(designs[rep], candidates, training, task, regularization)
        if set(model["train_titles"]) & set(excluded):
            raise ValueError("held-out title entered a fit")
        identity = f"fit{len(fits) + 1:04d}"
        model.update(id=identity, representation=rep, excluded_titles=sorted(excluded))
        fits[identity] = model
        cache[key] = identity
        return identity

    results = {name: {} for name in ("constant", *designs)}
    for rep in results:
        for task in TASKS:
            node = {"folds": [], "predictions": [], "candidate_predictions": []}
            for held in titles:
                training = [r for r in observations[task] if r["title"] != held]
                held_rows = [r for r in observations[task] if r["title"] == held]
                held_candidates = [c for c in candidates if c["title"] == held]
                if rep == "constant":
                    probability = .5 if task == "preference" else float(M.weights(training) @ np.asarray([r["target"] for r in training]))
                    if not 0 < probability < 1:
                        raise ValueError("constant baseline must have both training classes")
                    value = float(np.log(probability / (1 - probability)))
                    scores = {c["id"]: value for c in held_candidates}
                    fold = {"held_title": held, "train_observation_ids": [r["id"] for r in training],
                            "constant_probability": probability}
                else:
                    inner = []
                    for validation_title in titles:
                        if validation_title == held:
                            continue
                        validation = [r for r in training if r["title"] == validation_title]
                        record = {"validation_title": validation_title, "observation_ids": [r["id"] for r in validation]}
                        if not validation:
                            record.update(skipped=True, reason="no definite usability validation labels")
                            inner.append(record)
                            continue
                        losses = []
                        for regularization in grid:
                            fid = fit_id(rep, task, {held, validation_title}, regularization)
                            values = M.utility(fits[fid], designs[rep])
                            lookup = dict(zip(candidate_ids, values))
                            eta = logits(validation, lookup, task)
                            score = float(M.weights(validation) @ M.loss([r["target"] for r in validation], eta))
                            losses.append({"lambda": regularization, "loss": score, "fit_id": fid})
                        record.update(skipped=False, losses=losses)
                        inner.append(record)
                    eligible = [r for r in inner if not r["skipped"]]
                    if not eligible:
                        raise ValueError("no eligible inner validation titles")
                    mean_losses = [{"lambda": lam, "loss": float(np.mean([next(v["loss"] for v in row["losses"] if v["lambda"] == lam) for row in eligible]))}
                                   for lam in grid]
                    best = min(r["loss"] for r in mean_losses)
                    chosen = max(r["lambda"] for r in mean_losses if r["loss"] <= best + TOL)
                    fid = fit_id(rep, task, {held}, chosen)
                    values = M.utility(fits[fid], designs[rep])
                    scores = {token: float(v) for token, v in zip(candidate_ids, values) if token in {c["id"] for c in held_candidates}}
                    fold = {"held_title": held, "inner_validation": inner, "inner_mean_losses": mean_losses,
                            "selected_lambda": chosen, "fit_id": fid}
                fold.update(held_observation_ids=[r["id"] for r in held_rows], held_candidate_ids=[c["id"] for c in held_candidates])
                node["folds"].append(fold)
                node["predictions"].extend(predictions(held_rows, scores, task))
                node["candidate_predictions"].extend(candidate_predictions(held_candidates, scores, task))
            if len(node["predictions"]) != len(observations[task]) or len(node["candidate_predictions"]) != 39:
                raise ValueError("incomplete out-of-fold prediction coverage")
            node["metrics"] = metrics(node["predictions"], task)
            node["per_title"] = {t: metrics([r for r in node["predictions"] if r["title"] == t], task) for t in titles}
            node["selection"] = selection(candidates, {r["id"]: r["score"] for r in node["candidate_predictions"]}, titles)
            results[rep][task] = node
            primary = "strict" if task == "preference" else "definite"
            print(f"EVALUATED {rep}/{task}: {node['metrics'][primary]}", flush=True)
    for rep in designs:
        for task in TASKS:
            primary = "strict" if task == "preference" else "definite"
            comparisons = {}
            for comparator in ("constant", "sparse_mean"):
                deltas = {}
                for title in titles:
                    left = results[rep][task]["per_title"][title][primary]["macro"]
                    right = results[comparator][task]["per_title"][title][primary]["macro"]
                    deltas[title] = None if left is None or right is None else left["logloss"] - right["logloss"]
                values = [d for d in deltas.values() if d is not None]
                comparisons[comparator] = {"per_title_loss_delta": deltas, "eligible_titles": len(values),
                    "macro_loss_delta": float(np.mean(values)), "improved": sum(d < -TOL for d in values),
                    "worse": sum(d > TOL for d in values), "tied": sum(abs(d) <= TOL for d in values)}
            results[rep][task]["comparisons"] = comparisons
    return results, fits


def independent_scores(model, matrix):
    prep = model["preprocess"]
    keep = np.asarray(prep["keep"], dtype=bool)
    values = matrix[:, keep].copy()
    median = np.asarray([v for v, retained in zip(prep["median"], keep) if retained])
    values = np.where(np.isnan(values), median, values)
    standardized = (values - np.asarray(prep["mean"])) / np.asarray(prep["scale"])
    return standardized @ np.asarray(model["beta"]) + model["intercept"]


def verify(results, fits, designs, candidates, observations, titles, grid):
    by_id = {c["id"]: c for c in candidates}
    candidate_ids = [c["id"] for c in candidates]
    replayed_candidates = replayed_rows = replayed_inner = 0
    max_error = 0.0
    for model in fits.values():
        excluded = set(model["excluded_titles"])
        if not excluded or len(excluded) not in (1, 2) or not excluded <= set(titles):
            raise ValueError("fit is not an inner or outer held-title fit")
        expected = [r for r in observations[model["task"]] if r["title"] not in excluded]
        if model["train_observation_ids"] != [r["id"] for r in expected]:
            raise ValueError("fit observation IDs differ from its fold")
        endpoints = sorted({token for r in expected for token in ([r["A"], r["B"]] if model["task"] == "preference" else [r["candidate"]])})
        if endpoints != model["train_candidate_ids"] or any(by_id[t]["title"] in excluded for t in endpoints):
            raise ValueError("held candidate entered preprocessing")
        if sorted({r["title"] for r in expected}) != model["train_titles"]:
            raise ValueError("fit title metadata mismatch")
        if not np.array_equal(M.weights(expected), model["weights"]) or abs(sum(model["weights"]) - 1) > 1e-12:
            raise ValueError("training observation weights mismatch")
    for rep, tasks in results.items():
        for task, node in tasks.items():
            if sorted(r["id"] for r in node["predictions"]) != sorted(r["id"] for r in observations[task]):
                raise ValueError("missing/duplicate held-out observation")
            if sorted(r["id"] for r in node["candidate_predictions"]) != sorted(candidate_ids):
                raise ValueError("missing/duplicate held-out candidate")
            for fold in node["folds"]:
                held = fold["held_title"]
                if rep == "constant":
                    training = [r for r in observations[task] if r["title"] != held]
                    if fold["train_observation_ids"] != [r["id"] for r in training]:
                        raise ValueError("baseline training IDs mismatch")
                    p = .5 if task == "preference" else float(M.weights(training) @ np.asarray([r["target"] for r in training]))
                    scores = {token: float(np.log(p / (1 - p))) for token in candidate_ids}
                else:
                    model = fits[fold["fit_id"]]
                    if model["excluded_titles"] != [held]:
                        raise ValueError("outer model is not the selected title fold")
                    scores = dict(zip(candidate_ids, independent_scores(model, designs[rep])))
                    inner_losses = {lam: [] for lam in grid}
                    for row in fold["inner_validation"]:
                        validation = [r for r in observations[task] if r["title"] == row["validation_title"]]
                        if row["skipped"] != (len(validation) == 0):
                            raise ValueError("incorrect empty inner fold handling")
                        if row["skipped"]:
                            continue
                        for candidate in row["losses"]:
                            inner_model = fits[candidate["fit_id"]]
                            if set(inner_model["excluded_titles"]) != {held, row["validation_title"]}:
                                raise ValueError("outer title leaked into inner training")
                            predicted = dict(zip(candidate_ids, independent_scores(inner_model, designs[rep])))
                            value = float(M.weights(validation) @ M.loss([r["target"] for r in validation], logits(validation, predicted, task)))
                            if abs(value - candidate["loss"]) > 1e-10:
                                raise ValueError("inner loss replay mismatch")
                            inner_losses[candidate["lambda"]].append(value)
                            replayed_inner += 1
                    means = {lam: float(np.mean(v)) for lam, v in inner_losses.items()}
                    chosen = max(lam for lam, value in means.items() if value <= min(means.values()) + TOL)
                    if chosen != fold["selected_lambda"] or model["l2"] != chosen:
                        raise ValueError("regularization selection mismatch")
                for row in node["candidate_predictions"]:
                    if row["title"] != held:
                        continue
                    error = abs(scores[row["id"]] - row["score"])
                    max_error = max(max_error, error)
                    if error > 1e-10:
                        raise ValueError("outer candidate utility replay mismatch")
                    if task == "usability":
                        truth = None if by_id[row["id"]]["verdict"] == "uncertain" else float(by_id[row["id"]]["verdict"] == "usable")
                        if row["target"] != truth or abs(float(expit(row["score"])) - row["probability"]) > 1e-14:
                            raise ValueError("candidate uncertainty/probability mismatch")
                    replayed_candidates += 1
                for row in node["predictions"]:
                    if row["title"] != held:
                        continue
                    z = scores[row["B"]] - scores[row["A"]] if task == "preference" else scores[row["candidate"]]
                    err = abs(z - row["logit"])
                    max_error = max(max_error, err)
                    if err > 1e-10 or abs(float(expit(z)) - row["probability"]) > 1e-14 or abs(float(M.loss(row["target"], z)) - row["logloss"]) > 1e-10:
                        raise ValueError("outer observation replay mismatch")
                    replayed_rows += 1
    return {"status": "PASS", "fit_count": len(fits), "candidate_predictions_replayed": replayed_candidates,
            "observation_predictions_replayed": replayed_rows, "inner_validation_losses_replayed": replayed_inner,
            "max_prediction_replay_difference": max_error, "sparse_feature_anchor_checks": 117,
            "sparse_availability_anchor_checks": 117, "outer_titles": 6, "fit_title_isolation": True,
            "training_weights_verified": True, "held_identities_exactly_once": True,
            "uncertain_usability_targets_preserved": True, "all_data_final_fits": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, default=ROOT / "cmake-build-director/brightness1-fullshot-v1")
    parser.add_argument("--audit", type=Path, default=ROOT / "cmake-build-director/brightness1-critic-audit-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "cmake-build-director/brightness1-critic-experiment-v1")
    args = parser.parse_args()
    output = args.output.resolve()
    if not (output / "contract.json").is_file() or any(p.name != "contract.json" for p in output.iterdir()):
        parser.error("output must contain only the frozen contract.json")
    contract, pins, candidates, observations, titles, designs, columns = load_data(args.coverage.resolve(), args.audit.resolve(), output)
    with threadpool_limits(limits=1):
        results, fits = evaluate(designs, candidates, observations, titles, contract["regularization_grid"])
        verification = verify(results, fits, designs, candidates, observations, titles, contract["regularization_grid"])
    check_pins(pins)
    design_json = {"candidate_ids": [c["id"] for c in candidates], "candidates": candidates,
                   "observations": observations, "columns": columns,
                   "matrices": {rep: [[None if np.isnan(v) else float(v) for v in row] for row in x] for rep, x in designs.items()}}
    A.atomic_json(output / "designs.json", design_json)
    temporary = output / "designs.npz.tmp"
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, candidate_ids=np.asarray(design_json["candidate_ids"]),
                            **{f"X_{rep}": x for rep, x in designs.items()},
                            **{f"columns_{rep}": np.asarray(cols) for rep, cols in columns.items()})
    temporary.replace(output / "designs.npz")
    A.atomic_json(output / "fits.json", fits)
    A.atomic_json(output / "results.json", {"schema": 1, "titles": titles, "models": results,
        "limitations": ["Previously inspected six-title calibration, not a fresh preregistered holdout.",
                        "Preference and usability remain separate targets; no semantic defect labels inferred.",
                        "All three fixed procedures are reported; no independently validated winner selected.",
                        "Extrema omit temporal order/duration and alter ridge geometry as well as coverage.",
                        "Selection mass is diagnostic; uncertain candidates are not successful abstentions.",
                        "No new rendering/decoding/ratings, all-data final model, shipping change or deployment."]})
    outputs = {name: A.sha(output / name) for name in ("designs.json", "designs.npz", "fits.json", "results.json")}
    A.atomic_json(output / "manifest.json", {"schema": 1, "input_sha256": pins, "outputs": outputs,
        "contract_sha256": CONTRACT_SHA256, "cohort": {"titles": 6, "shots": 12, "candidates": 39,
        "preference_pairs": 36, "strict_preferences": 19, "ties": 17, "definite_usability": 33, "uncertain_usability": 6}})
    outputs["manifest.json"] = A.sha(output / "manifest.json")
    verification.update(inputs_unchanged=True, outputs=outputs, new_renders=0, new_ratings=0, shipping_changes=0)
    A.atomic_json(output / "verification.json", verification)
    print(f"PASS: {verification}; output={output}", flush=True)


if __name__ == "__main__":
    main()
