"""Fixed smooth-bound follow-up for usability only; previous experiments stay immutable."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

import audit_brightness_loupe as A
import brightness_critic_model as M
import experiment_brightness_critic as E
import loupe_choice as LC

ROOT = Path(__file__).resolve().parents[2]
CONTRACT_SHA256 = "c8e4d7160f45ad006cad08bc1aaa74221e789e268825297aae814d2ae07518bf"
TOL = 1e-12


def bounded_design(preprocess, x, bound):
    z = M.transform(preprocess, x)
    h = bound * np.tanh(z / bound)
    if not np.isfinite(h).all() or np.any(np.abs(h) > bound):
        raise ValueError("invalid bounded features")
    return z, h


def fit(x, candidates, observations, l2, bound):
    if not np.isfinite(bound) or bound <= 0 or not np.isfinite(l2) or l2 <= 0:
        raise ValueError("bound and regularization must be finite and positive")
    if not observations or len({r["id"] for r in observations}) != len(observations):
        raise ValueError("training observations must be unique and nonempty")
    index = {c["id"]: i for i, c in enumerate(candidates)}
    if len(index) != len(candidates) or np.asarray(x).shape[0] != len(candidates):
        raise ValueError("candidate/design identity mismatch")
    for row in observations:
        c = candidates[index[row["candidate"]]]
        if c["verdict"] not in ("usable", "reject") or row["target"] != float(c["verdict"] == "usable"):
            raise ValueError("uncertain or mismatched training target")
        if row["title"] != c["title"] or row["shot_id"] != c["shot_id"]:
            raise ValueError("training title/shot mismatch")
    targets = np.asarray([r["target"] for r in observations])
    if set(targets) != {0.0, 1.0}:
        raise ValueError("unpenalized intercept requires both classes")
    ids = sorted({r["candidate"] for r in observations})
    training = np.asarray(x)[[index[token] for token in ids]]
    preprocess = M.preprocessing(training)
    z, h = bounded_design(preprocess, training, bound)
    training_index = {token: i for i, token in enumerate(ids)}
    design = np.asarray([np.r_[1.0, h[training_index[r["candidate"]]]] for r in observations])
    weights = M.weights(observations)
    decisions = [{"features": np.stack((np.zeros_like(row), row)), "target": [1 - target, target], "weight": float(w)}
                 for row, target, w in zip(design, targets, weights)]

    def objective(theta):
        value, gradient = LC.objective_gradient(theta, decisions, l2=0)
        penalty = np.r_[0.0, theta[1:]]
        return value + .5 * l2 * float(theta @ penalty), gradient + l2 * penalty

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 1000, "gtol": 1e-8, "ftol": 1e-12})
    value, gradient = objective(result.x)
    if not result.success or not np.isfinite(value) or not np.isfinite(result.x).all():
        raise RuntimeError(f"bounded usability fit failed: {result.message}")
    return {"task": "usability", "bound": float(bound), "l2": float(l2),
            "train_observation_ids": [r["id"] for r in observations], "train_candidate_ids": ids,
            "train_titles": sorted({r["title"] for r in observations}), "weights": weights.tolist(),
            "preprocess": preprocess, "beta": result.x[1:].tolist(), "intercept": float(result.x[0]),
            "converged": bool(result.success), "n_iter": int(result.nit), "termination_reason": str(result.message),
            "train_loss": float(value), "gradient_max_abs": float(np.max(np.abs(gradient))),
            "training_prebound_max_abs": float(np.abs(z).max()) if z.size else 0.0,
            "training_bounded_max_abs": float(np.abs(h).max()) if h.size else 0.0}


def utility(model, x):
    _, h = bounded_design(model["preprocess"], x, model["bound"])
    beta = np.asarray(model["beta"])
    result = h @ beta + model["intercept"]
    if not np.isfinite(result).all():
        raise ValueError("nonfinite bounded-model logits")
    if np.any(np.abs(result - model["intercept"]) > model["bound"] * np.abs(beta).sum() + 1e-12):
        raise ValueError("bounded logit contribution invariant failed")
    return result


def load_inputs(source, output):
    contract_path = output / "contract.json"
    if A.sha(contract_path) != CONTRACT_SHA256:
        raise ValueError("bounded contract differs from pre-fit freeze")
    contract = A.load(contract_path)
    if source != Path(contract["source_experiment"]).resolve():
        raise ValueError("source experiment differs from frozen contract")
    pins = dict(contract["input_sha256"])
    pins[str(contract_path)] = CONTRACT_SHA256
    pins[str(Path(__file__).resolve())] = A.sha(__file__)
    E.check_pins(pins)
    if any(str(Path(module.__file__).resolve()) not in pins for module in (A, M, E, LC)):
        raise ValueError("imported helpers are outside the pinned source paths")
    verification = A.load(source / "verification.json")
    if verification["status"] != "PASS":
        raise ValueError("source experiment verification must pass")
    for name, digest in verification["outputs"].items():
        if A.sha(source / name) != digest:
            raise ValueError(f"source experiment output changed: {name}")
    data = A.load(source / "designs.json")
    old = A.load(source / "results.json")
    candidates = data["candidates"]
    observations = data["observations"]["usability"]
    ids = [c["id"] for c in candidates]
    titles = old["titles"]
    if len(set(ids)) != 39 or ids != data["candidate_ids"] or len(set(titles)) != 6:
        raise ValueError("candidate/title cohort identity mismatch")
    if Counter(c["verdict"] for c in candidates) != Counter(usable=17, reject=16, uncertain=6):
        raise ValueError("recorded usability verdict counts changed")
    if len(observations) != 33 or {r["candidate"] for r in observations} != {c["id"] for c in candidates if c["verdict"] != "uncertain"}:
        raise ValueError("definite usability observations changed")
    if titles != contract["validation"]["outer_titles"]:
        raise ValueError("outer title list differs from frozen contract")
    designs = {}
    with np.load(source / "designs.npz", allow_pickle=False) as saved:
        if saved["candidate_ids"].tolist() != ids:
            raise ValueError("design archive candidate order mismatch")
        for rep in contract["representations"]:
            matrix = saved[f"X_{rep}"].copy()
            if not np.array_equal(matrix, np.asarray(data["matrices"][rep], dtype=float), equal_nan=True):
                raise ValueError("JSON/NPZ design matrices disagree")
            if saved[f"columns_{rep}"].tolist() != data["columns"][rep]:
                raise ValueError("design column order mismatch")
            designs[rep] = matrix
    return contract, pins, candidates, observations, titles, designs, data["columns"], old


def diagnostics(model, x, columns, candidates):
    z, h = bounded_design(model["preprocess"], x, model["bound"])
    kept = [n for n, keep in zip(columns, model["preprocess"]["keep"]) if keep]
    terms = h * np.asarray(model["beta"])
    logits = terms.sum(axis=1) + model["intercept"]
    records = []
    for i, c in enumerate(candidates):
        probability = float(expit(logits[i]))
        records.append({**c, "prebound": z[i].tolist(), "bounded": h[i].tolist(),
                        "logit_contributions": terms[i].tolist(), "intercept": model["intercept"],
                        "logit": float(logits[i]), "probability_usable": probability,
                        "probability_reject": 1 - probability,
                        "abs_z_over_bound": int((np.abs(z[i]) > model["bound"]).sum()),
                        "near_saturation_columns": int((np.abs(h[i]) >= .99 * model["bound"]).sum())})
    ranges = [{"column": name, "prebound_min": float(z[:, j].min()), "prebound_max": float(z[:, j].max()),
               "bounded_min": float(h[:, j].min()), "bounded_max": float(h[:, j].max()),
               "abs_z_over_bound": int((np.abs(z[:, j]) > model["bound"]).sum()),
               "near_saturation_count": int((np.abs(h[:, j]) >= .99 * model["bound"]).sum())} for j, name in enumerate(kept)]
    return {"retained_columns": kept, "ranges": ranges, "candidates": records}


def evaluate(contract, candidates, observations, titles, designs, columns, old):
    fits, cache, reports = {}, {}, {}
    index = {c["id"]: i for i, c in enumerate(candidates)}
    bound, grid = contract["transform"]["bound"], contract["fit"]["regularization_grid"]

    def fit_id(rep, excluded, regularization):
        key = (rep, tuple(sorted(excluded)), regularization)
        if key not in cache:
            training = [r for r in observations if r["title"] not in excluded]
            model = fit(designs[rep], candidates, training, regularization, bound)
            if set(model["train_titles"]) & set(excluded):
                raise ValueError("held-out title entered bounded fit")
            fid = f"fit{len(fits) + 1:04d}"
            model.update(id=fid, representation=rep, excluded_titles=sorted(excluded))
            fits[fid] = model
            cache[key] = fid
        return cache[key]

    for rep, matrix in designs.items():
        node = {"folds": [], "predictions": [], "candidate_predictions": []}
        for held in titles:
            inner = []
            for validation_title in titles:
                if validation_title == held:
                    continue
                validation = [r for r in observations if r["title"] == validation_title]
                record = {"validation_title": validation_title, "observation_ids": [r["id"] for r in validation]}
                if not validation:
                    record.update(skipped=True, reason="no definite usability validation labels")
                    inner.append(record)
                    continue
                losses = []
                for regularization in grid:
                    fid = fit_id(rep, {held, validation_title}, regularization)
                    score = utility(fits[fid], matrix)
                    eta = score[[index[r["candidate"]] for r in validation]]
                    value = float(M.weights(validation) @ M.loss([r["target"] for r in validation], eta))
                    losses.append({"lambda": regularization, "fit_id": fid, "loss": value})
                record.update(skipped=False, losses=losses)
                inner.append(record)
            mean_losses = [{"lambda": lam, "loss": float(np.mean([next(v["loss"] for v in row["losses"] if v["lambda"] == lam)
                            for row in inner if not row["skipped"]]))} for lam in grid]
            minimum = min(r["loss"] for r in mean_losses)
            chosen = max(r["lambda"] for r in mean_losses if r["loss"] <= minimum + TOL)
            fid = fit_id(rep, {held}, chosen)
            model = fits[fid]
            held_candidates = [c for c in candidates if c["title"] == held]
            held_matrix = matrix[[index[c["id"]] for c in held_candidates]]
            scores = dict(zip([c["id"] for c in held_candidates], utility(model, held_matrix).tolist()))
            held_rows = [r for r in observations if r["title"] == held]
            node["folds"].append({"held_title": held, "inner_validation": inner, "inner_mean_losses": mean_losses,
                "selected_lambda": chosen, "fit_id": fid, "held_candidate_ids": [c["id"] for c in held_candidates],
                "held_observation_ids": [r["id"] for r in held_rows], "diagnostics": diagnostics(model, held_matrix, columns[rep], held_candidates)})
            node["predictions"].extend(E.predictions(held_rows, scores, "usability"))
            node["candidate_predictions"].extend(E.candidate_predictions(held_candidates, scores, "usability"))
        node["metrics"] = E.metrics(node["predictions"], "usability")
        node["per_title"] = {t: E.metrics([r for r in node["predictions"] if r["title"] == t], "usability") for t in titles}
        node["selection"] = E.selection(candidates, {r["id"]: r["score"] for r in node["candidate_predictions"]}, titles)
        node["comparisons"] = {}
        for name, reference in (("constant", old["models"]["constant"]["usability"]), ("unbounded_same_representation", old["models"][rep]["usability"])):
            deltas = {t: None if node["per_title"][t]["definite"]["macro"] is None else
                      node["per_title"][t]["definite"]["macro"]["logloss"] - reference["per_title"][t]["definite"]["macro"]["logloss"] for t in titles}
            values = [v for v in deltas.values() if v is not None]
            node["comparisons"][name] = {"per_title_loss_delta": deltas, "eligible_titles": len(values),
                "macro_loss_delta": float(np.mean(values)), "improved": sum(v < -TOL for v in values),
                "worse": sum(v > TOL for v in values), "tied": sum(abs(v) <= TOL for v in values)}
        reports[rep] = node
        print(f"BOUNDED {rep}: {node['metrics']['definite']}; selection={node['selection']['shot_mass_totals']}", flush=True)
    return reports, fits


def independent_transform(model, matrix):
    prep = model["preprocess"]
    keep = np.asarray(prep["keep"], dtype=bool)
    median = np.asarray([m for m, yes in zip(prep["median"], keep) if yes])
    selected = np.asarray(matrix)[:, keep]
    imputed = np.where(np.isnan(selected), median, selected)
    z = (imputed - np.asarray(prep["mean"])) / np.asarray(prep["scale"])
    return model["bound"] * np.tanh(z / model["bound"])


def verify(contract, reports, fits, candidates, observations, titles, designs):
    index = {c["id"]: i for i, c in enumerate(candidates)}
    max_objective_error = max_gradient = max_prediction_error = max_bound = 0.0
    for model in fits.values():
        excluded = set(model["excluded_titles"])
        if len(excluded) not in (1, 2) or not excluded <= set(titles):
            raise ValueError("bounded fit is not an inner/outer title holdout")
        training = [r for r in observations if r["title"] not in excluded]
        ids = sorted({r["candidate"] for r in training})
        if model["train_observation_ids"] != [r["id"] for r in training] or ids != model["train_candidate_ids"]:
            raise ValueError("fit/preprocessing IDs do not match actual training fold")
        if model["train_titles"] != sorted({r["title"] for r in training}) or model["bound"] != contract["transform"]["bound"]:
            raise ValueError("fit title/bound metadata mismatch")
        raw = designs[model["representation"]][[index[t] for t in ids]]
        medians = [float(np.median(col[np.isfinite(col)])) if np.isfinite(col).any() else None for col in raw.T]
        fill = np.asarray([0 if m is None else m for m in medians])
        imputed = np.where(np.isnan(raw), fill, raw)
        mean, scale = imputed.mean(axis=0), imputed.std(axis=0, ddof=0)
        keep = np.asarray([m is not None for m in medians]) & (scale > 1e-12)
        prep = model["preprocess"]
        if prep["median"] != medians or prep["keep"] != keep.tolist() or not np.array_equal(mean[keep], prep["mean"]) or not np.array_equal(scale[keep], prep["scale"]):
            raise ValueError("independent training-only preprocessing replay failed")
        h = independent_transform(model, raw)
        if h.size:
            max_bound = max(max_bound, float(np.abs(h).max()))
        if np.any(np.abs(h) > model["bound"]):
            raise ValueError("training transform exceeded fixed bound")
        lookup = {token: h[i] for i, token in enumerate(ids)}
        design = np.asarray([np.r_[1.0, lookup[r["candidate"]]] for r in training])
        theta = np.r_[model["intercept"], model["beta"]]
        eta = design @ theta
        targets = np.asarray([r["target"] for r in training])
        weights = []
        eligible_titles = {r["title"] for r in training}
        for row in training:
            eligible_shots = {r["shot_id"] for r in training if r["title"] == row["title"]}
            count = sum(r["title"] == row["title"] and r["shot_id"] == row["shot_id"] for r in training)
            weights.append(1 / (len(eligible_titles) * len(eligible_shots) * count))
        weights = np.asarray(weights)
        if not np.array_equal(weights, model["weights"]):
            raise ValueError("independent hierarchical weight replay failed")
        objective = float(weights @ (np.logaddexp(0, eta) - targets * eta) + .5 * model["l2"] * np.square(model["beta"]).sum())
        error = abs(objective - model["train_loss"])
        max_objective_error = max(max_objective_error, error)
        gradient = design.T @ (weights * (expit(eta) - targets)) + model["l2"] * np.r_[0.0, model["beta"]]
        max_gradient = max(max_gradient, float(np.abs(gradient).max()))
        if error > 1e-9 or not model["converged"]:
            raise ValueError("independent fitted objective replay failed")
    inner_count = candidate_count = row_count = 0
    for rep, node in reports.items():
        if sorted(r["id"] for r in node["candidate_predictions"]) != sorted(index) or sorted(r["id"] for r in node["predictions"]) != sorted(r["id"] for r in observations):
            raise ValueError("held-out candidate/observation coverage mismatch")
        for fold in node["folds"]:
            held = fold["held_title"]
            model = fits[fold["fit_id"]]
            if model["excluded_titles"] != [held]:
                raise ValueError("outer title leaked into bounded fit")
            inner_means = {lam: [] for lam in contract["fit"]["regularization_grid"]}
            for row in fold["inner_validation"]:
                validation = [r for r in observations if r["title"] == row["validation_title"]]
                if row["skipped"] != (len(validation) == 0):
                    raise ValueError("incorrect empty inner validation handling")
                if row["skipped"]:
                    continue
                for candidate in row["losses"]:
                    inner = fits[candidate["fit_id"]]
                    if set(inner["excluded_titles"]) != {held, row["validation_title"]}:
                        raise ValueError("nested title exclusion mismatch")
                    h = independent_transform(inner, designs[rep][[index[r["candidate"]] for r in validation]])
                    score = h @ np.asarray(inner["beta"]) + inner["intercept"]
                    value = float(M.weights(validation) @ M.loss([r["target"] for r in validation], score))
                    if abs(value - candidate["loss"]) > 1e-10:
                        raise ValueError("inner validation loss replay failed")
                    inner_means[candidate["lambda"]].append(value)
                    inner_count += 1
            averages = {lam: float(np.mean(v)) for lam, v in inner_means.items()}
            chosen = max(lam for lam, value in averages.items() if value <= min(averages.values()) + TOL)
            if chosen != fold["selected_lambda"] or model["l2"] != chosen:
                raise ValueError("inner regularization selection replay failed")
            held_rows = [r for r in node["candidate_predictions"] if r["title"] == held]
            h = independent_transform(model, designs[rep][[index[r["id"]] for r in held_rows]])
            if h.size:
                max_bound = max(max_bound, float(np.abs(h).max()))
            if np.any(np.abs(h) > model["bound"]):
                raise ValueError("held-out features exceeded fixed bound")
            values = h @ np.asarray(model["beta"]) + model["intercept"]
            scores = {}
            for row, score in zip(held_rows, values):
                error = abs(score - row["score"])
                max_prediction_error = max(max_prediction_error, error)
                truth = None if row["verdict"] == "uncertain" else float(row["verdict"] == "usable")
                if error > 1e-10 or row["target"] != truth or abs(float(expit(score)) - row["probability"]) > 1e-14:
                    raise ValueError("candidate prediction/uncertainty replay failed")
                scores[row["id"]] = score
                candidate_count += 1
            for row in node["predictions"]:
                if row["title"] == held:
                    score = scores[row["id"]]
                    if abs(score - row["logit"]) > 1e-10 or abs(float(M.loss(row["target"], score)) - row["logloss"]) > 1e-10:
                        raise ValueError("observation loss replay failed")
                    row_count += 1
            for row in fold["diagnostics"]["candidates"]:
                if abs(sum(row["logit_contributions"]) + row["intercept"] - scores[row["id"]]) > 1e-10:
                    raise ValueError("exact logit attribution sum mismatch")
    return {"status": "PASS", "fits_replayed": len(fits), "candidate_predictions_replayed": candidate_count,
            "observation_predictions_replayed": row_count, "inner_losses_replayed": inner_count,
            "max_objective_replay_difference": max_objective_error, "max_gradient_abs": max_gradient,
            "max_prediction_replay_difference": max_prediction_error, "max_abs_transformed_feature": max_bound,
            "training_only_preprocessing_verified": True, "fold_isolation_verified": True,
            "uncertain_targets_preserved": True, "all_data_fits": 0, "preference_fits": 0, "old_models_refitted": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "cmake-build-director/brightness1-critic-experiment-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "cmake-build-director/brightness1-critic-bounded-v1")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if not (output / "contract.json").is_file() or any(p.name != "contract.json" for p in output.iterdir()):
        parser.error("output must contain only the frozen bounded contract")
    contract, pins, candidates, observations, titles, designs, columns, old = load_inputs(source, output)
    with threadpool_limits(limits=1):
        reports, fits = evaluate(contract, candidates, observations, titles, designs, columns, old)
        verification = verify(contract, reports, fits, candidates, observations, titles, designs)
    E.check_pins(pins)
    references = {name: old["models"][name]["usability"] for name in ("constant", *designs)}
    results = {"schema": 1, "titles": titles, "bounded": reports, "pinned_references": references,
               "review_required_before_or_to_complete": False,
               "limitations": contract["limitations"], "review_note": contract["human_review"]}
    A.atomic_json(output / "fits.json", fits)
    A.atomic_json(output / "results.json", results)
    outputs = {name: A.sha(output / name) for name in ("fits.json", "results.json")}
    A.atomic_json(output / "manifest.json", {"schema": 1, "input_sha256": pins, "outputs": outputs,
        "contract_sha256": CONTRACT_SHA256, "source_experiment": str(source),
        "cohort": {"titles": 6, "shots": 12, "candidates": 39, "definite_usability": 33, "uncertain": 6}})
    outputs["manifest.json"] = A.sha(output / "manifest.json")
    verification.update(outputs=outputs, old_inputs_unchanged=True, new_renders=0, new_ratings=0, shipping_changes=0)
    A.atomic_json(output / "verification.json", verification)
    print(f"PASS: {verification}; output={output}", flush=True)


if __name__ == "__main__":
    main()
