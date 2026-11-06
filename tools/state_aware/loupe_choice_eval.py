"""Title-held-out evaluation of a shared BT / top-choice Plackett-Luce utility."""
import math

import numpy as np

from loupe_choice import fit_choice, predict_choice, predict_utility


L2_GRID = (0.01, 0.1, 1.0)
BASES = ("linear", "quadratic")
_MAX_ITERATIONS = 1000


def _loss(decision, probabilities):
    target = np.asarray(decision["target"], dtype=np.float64)
    return float(-target @ np.log(np.maximum(probabilities, 1e-12)))


def _hard_metrics(rows):
    if not rows:
        return {"n": 0, "accuracy": None, "logloss": None}
    probabilities = np.array([row["probabilities"][1] for row in rows])
    targets = np.array([row["target"][1] for row in rows])
    correct = np.where(np.isclose(probabilities, .5, atol=1e-12, rtol=0), .5,
                       (probabilities > .5) == targets)
    return {"n": len(rows), "accuracy": float(correct.mean()),
            "logloss": float(np.mean([row["nll"] for row in rows]))}


def _best_level(levels, values):
    maximum = max(values)
    ties = [level for level, value in zip(levels, values) if abs(value - maximum) <= 1e-12]
    return min(ties, key=lambda level: (abs(level - 1.25), level))


def _slider_metrics(rows):
    if not rows:
        return {"n": 0, "rows": []}
    def average(name):
        return float(np.mean([row[name] for row in rows]))
    def macro(name):
        return float(np.mean([np.average([row[name] for row in rows if row["title"] == title],
                                        weights=[row["weight"] for row in rows if row["title"] == title])
                              for title in sorted({row["title"] for row in rows})]))
    names = ("sel_err", "rank_err", "nll", "prior_nll", "fixed_sel_err", "const_sel_err",
             "fixed12_sel_err", "fixed13_sel_err")
    return {"n": len(rows), "titles": len({row["title"] for row in rows}), "rows": rows,
            **{"mean_" + name: average(name) for name in names},
            **{"title_mean_" + name: macro(name) for name in names},
            "uniform_choice_nll": math.log(7)}


def evaluate_choices(decisions, emit):
    human = [row for row in decisions if row["kind"] != "damage" and not row["credit"]]
    damage = [row for row in decisions if row["kind"] == "damage"]
    scored = [row for row in human if row["hard"] or row["kind"] == "slider"]
    titles = sorted({row["title"] for row in scored})
    if len(titles) < 3:
        raise ValueError("nested title validation needs at least three rated title groups")
    fitted, selections = {}, {}
    fit_count = 0

    def fit(basis, l2, excluded=(), damage_excluded=(), live=False):
        nonlocal fit_count
        key = (basis, l2, tuple(sorted(excluded)), tuple(sorted(damage_excluded)))
        if key not in fitted:
            training = [row for row in human + damage if row["title"] not in excluded
                        and row.get("damage") not in damage_excluded]
            def callback(values):
                values = dict(values)
                values["fit_elapsed_s"] = values.pop("elapsed_s")
                emit("fit", model="pl_" + basis, **values)
            model = fit_choice(training, basis=basis, l2=l2, maxiter=_MAX_ITERATIONS,
                               callback=callback if live else None)
            if not model["converged"]:
                raise RuntimeError(f"PL {basis} did not converge (l2={l2}, excluded={excluded}, "
                                   f"damage_excluded={damage_excluded}, iterations={model['n_iter']}): "
                                   f"{model['termination_reason']}")
            fitted[key] = model
            fit_count += 1
            if fit_count % 20 == 0:
                emit("choice_search", model="pl_" + basis, fits_completed=fit_count,
                     last_iterations=model["n_iter"], max_iterations=_MAX_ITERATIONS)
        return fitted[key]

    def select(basis, excluded=(), damage_excluded=()):
        key = (basis, tuple(sorted(excluded)), tuple(sorted(damage_excluded)))
        if key not in selections:
            rows = [row for row in scored if row["title"] not in excluded]
            groups = sorted({row["title"] for row in rows})
            candidates = []
            for l2 in L2_GRID:
                losses = []
                for title in groups:
                    model = fit(basis, l2, (*excluded, title), damage_excluded)
                    held = [row for row in rows if row["title"] == title]
                    losses.append(float(np.average([
                        _loss(row, predict_choice(model, row["features"])) / math.log(len(row["target"]))
                        for row in held], weights=[row["weight"] for row in held])))
                candidates.append({"l2": l2, "normalized_title_nll": float(np.mean(losses))})
            chosen = min(candidates, key=lambda row: (row["normalized_title_nll"], -row["l2"]))
            selections[key] = (chosen["l2"], candidates)
        return selections[key]

    reports, models = {}, {}
    for basis in BASES:
        name = "pl_" + basis
        pairs, sliders, folds = [], [], []
        for index, title in enumerate(titles):
            emit("choice_validation", model=name, completed=index, total=len(titles))
            l2, grid = select(basis, (title,))
            model = fit(basis, l2, (title,))
            folds.append({"title": title, "l2": l2, "grid": grid, "iterations": model["n_iter"]})
            for row in (row for row in scored if row["title"] == title):
                probabilities = predict_choice(model, row["features"])
                record = {"id": row["id"], "title": title, "target": row["target"],
                          "probabilities": probabilities.tolist(), "nll": _loss(row, probabilities),
                          "weight": row["weight"]}
                if row["kind"] == "pair":
                    pairs.append(record)
                    continue
                levels = row["levels"]
                chosen = row["chosen"]
                predicted = _best_level(levels, probabilities)
                picked = levels.index(chosen)
                ranking = float(np.count_nonzero(probabilities > probabilities[picked] + 1e-12))
                ranking += .5 * (int(np.count_nonzero(np.abs(probabilities - probabilities[picked]) <= 1e-12)) - 1)
                others = [other for other in human if other["kind"] == "slider" and other["title"] != title]
                constant = min(levels, key=lambda level: (
                    sum(other["weight"] * abs(level - other["chosen"]) for other in others),
                    abs(level - 1.25), level))
                counts = np.full(len(levels), 1.0 / len(levels))
                for other in others:
                    counts[levels.index(other["chosen"])] += other["weight"]
                prior = counts / counts.sum()
                record.update(chosen=chosen, pred_top=predicted, levels=levels, censored=row["censored"],
                              rank_err=ranking, sel_err=abs(predicted - chosen),
                              const=constant, const_sel_err=abs(constant - chosen),
                              fixed_sel_err=abs(1.25 - chosen), fixed12_sel_err=abs(1.2 - chosen),
                              fixed13_sel_err=abs(1.3 - chosen), prior_nll=float(-np.log(prior[picked])))
                sliders.append(record)
            current = _hard_metrics(pairs)
            metrics = {"validation_logloss": current["logloss"], "validation_accuracy": current["accuracy"]} if pairs else {}
            emit("choice_validation", model=name, completed=index + 1, total=len(titles), **metrics)
        final_l2, grid = select(basis)
        models[name] = fit(basis, final_l2, live=True)
        lodo, damage_correct = [], []
        for index, damage_name in enumerate(sorted({row["damage"] for row in damage})):
            held = [row for row in damage if row["damage"] == damage_name]
            l2, _ = select(basis, damage_excluded=(damage_name,))
            model = fit(basis, l2, damage_excluded=(damage_name,))
            successes = [bool(predict_choice(model, row["features"])[0] > .5) for row in held]
            damage_correct.extend(successes)
            lodo.append({"damage": damage_name, "n": len(held), "accuracy": float(np.mean(successes)), "l2": l2})
            emit("choice_damage_validation", model=name, completed=index + 1,
                 total=len({row["damage"] for row in damage}), scored=len(held))
        train_sliders = []
        for row in (row for row in human if row["kind"] == "slider"):
            predicted = _best_level(row["levels"], predict_choice(models[name], row["features"]))
            train_sliders.append(abs(predicted - row["chosen"]))
        reports[name] = {"hard_ab": _hard_metrics(pairs), "pair_predictions": pairs,
                         "slider": _slider_metrics(sliders), "folds": folds, "l2": final_l2,
                         "parameter_grid": grid, "train_slider_mae": float(np.mean(train_sliders)),
                         "damage_accuracy": float(np.mean(damage_correct)) if damage_correct else None,
                         "damage_n": len(damage_correct), "lodo": lodo,
                         "iterations": models[name]["n_iter"], "train_loss": models[name]["train_loss"],
                         "converged": models[name]["converged"]}
    selected = min(reports, key=lambda name: reports[name]["slider"]["title_mean_sel_err"])
    best = reports[selected]["slider"]
    baseline = min(best["title_mean_fixed_sel_err"], best["title_mean_const_sel_err"],
                   best["title_mean_fixed12_sel_err"], best["title_mean_fixed13_sel_err"])
    return {"models": reports, "selected": selected,
            "teacher_gate": "PASS" if best["title_mean_sel_err"] < baseline else "MISS",
            "teacher_baseline_mae": baseline,
            "selection_caveat": "candidate selected on these OOF results; independent blind validation still required",
            "objective": "shared per-render utility; two-choice BT plus seven-way PL first choice; no loser order or distance margins",
            "hyperparameter_selection": "inner title-macro mean NLL/log(number of choices), scored on hard pairs and sliders",
            "l2_grid": list(L2_GRID), "fits_completed": fit_count}, models
