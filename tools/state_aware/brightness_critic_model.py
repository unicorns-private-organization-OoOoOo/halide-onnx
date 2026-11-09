"""Training-only linear preference and usability models for the fixed brightness audit."""
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize

from loupe_choice import objective_gradient


def aggregate(features, availability, feature_names, statistics, offsets):
    features = np.asarray(features, dtype=np.float64)
    availability = np.asarray(availability, dtype=bool)
    if features.ndim != 3 or availability.shape != features.shape or features.shape[2] != len(feature_names):
        raise ValueError("feature/availability shape mismatch")
    if not np.isfinite(features).all() or not offsets or len(set(offsets)) != len(offsets):
        raise ValueError("invalid feature values or sampling offsets")
    if min(offsets) < 0 or max(offsets) >= features.shape[1]:
        raise ValueError("sampling offset outside the measured clip")
    allowed = {"valid_mean", "valid_min", "valid_max", "valid_fraction"}
    if not statistics or not set(statistics) <= allowed or len(set(statistics)) != len(statistics):
        raise ValueError("invalid summary statistics")
    names = [f"{name}:{stat}" for name in feature_names for stat in statistics]
    output = np.full((len(features), len(names)), np.nan, dtype=np.float64)
    for candidate in range(len(features)):
        for column in range(len(feature_names)):
            valid = availability[candidate, offsets, column]
            values = features[candidate, offsets, column][valid]
            summaries = {"valid_fraction": float(valid.mean()),
                         "valid_mean": float(values.mean()) if values.size else np.nan,
                         "valid_min": float(values.min()) if values.size else np.nan,
                         "valid_max": float(values.max()) if values.size else np.nan}
            for stat_index, stat in enumerate(statistics):
                output[candidate, column * len(statistics) + stat_index] = summaries[stat]
    return output, names


def weights(rows):
    if not rows:
        raise ValueError("no eligible observations")
    shots = defaultdict(set)
    counts = Counter()
    for row in rows:
        shots[row["title"]].add(row["shot_id"])
        counts[row["title"], row["shot_id"]] += 1
    return np.asarray([1.0 / (len(shots) * len(shots[r["title"]]) * counts[r["title"], r["shot_id"]])
                       for r in rows], dtype=np.float64)


def preprocessing(training):
    if training.ndim != 2 or not len(training) or np.isinf(training).any():
        raise ValueError("invalid training feature matrix")
    median = np.zeros(training.shape[1], dtype=np.float64)
    observed = np.any(~np.isnan(training), axis=0)
    for column in np.flatnonzero(observed):
        median[column] = np.median(training[~np.isnan(training[:, column]), column])
    imputed = np.where(np.isnan(training), median, training)
    mean = imputed.mean(axis=0)
    scale = imputed.std(axis=0, ddof=0)
    keep = observed & (scale > 1e-12)
    return {"median": [float(v) if ok else None for v, ok in zip(median, observed)],
            "keep": keep.tolist(), "mean": mean[keep].tolist(), "scale": scale[keep].tolist()}


def transform(preprocess, x):
    x = np.asarray(x, dtype=np.float64)
    keep = np.asarray(preprocess["keep"], dtype=bool)
    if x.ndim != 2 or x.shape[1] != len(keep) or np.isinf(x).any():
        raise ValueError("prediction feature shape/values mismatch")
    chosen = x[:, keep]
    median = np.asarray([v for v, ok in zip(preprocess["median"], keep) if ok], dtype=np.float64)
    imputed = np.where(np.isnan(chosen), median, chosen)
    z = (imputed - np.asarray(preprocess["mean"])) / np.asarray(preprocess["scale"])
    if not np.isfinite(z).all():
        raise ValueError("nonfinite standardized features")
    return z


def loss(target, logit):
    target, logit = np.asarray(target, dtype=np.float64), np.asarray(logit, dtype=np.float64)
    return np.logaddexp(0.0, logit) - target * logit


def fit(x, candidates, observations, task, l2):
    if task not in ("preference", "usability") or not np.isfinite(l2) or l2 <= 0:
        raise ValueError("invalid task or positive regularization")
    if not observations or len({r["id"] for r in observations}) != len(observations):
        raise ValueError("training observations must be nonempty and unique")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or len(x) != len(candidates):
        raise ValueError("candidate feature matrix mismatch")
    candidate_index = {c["id"]: i for i, c in enumerate(candidates)}
    if len(candidate_index) != len(candidates):
        raise ValueError("candidate IDs must be unique")
    endpoints = []
    targets = []
    for row in observations:
        ids = [row["A"], row["B"]] if task == "preference" else [row["candidate"]]
        if len(set(ids)) != len(ids):
            raise ValueError("preference endpoints must be distinct candidates")
        for token in ids:
            candidate = candidates[candidate_index[token]]
            if candidate["title"] != row["title"] or candidate["shot_id"] != row["shot_id"]:
                raise ValueError("observation/candidate title or shot mismatch")
            if task == "usability" and candidate["verdict"] not in ("usable", "reject"):
                raise ValueError("uncertain usability candidate cannot enter training")
        target = float(row["target"])
        if target not in ((0.0, 0.5, 1.0) if task == "preference" else (0.0, 1.0)):
            raise ValueError("invalid target")
        endpoints.append(ids)
        targets.append(target)
    if task == "usability" and set(targets) != {0.0, 1.0}:
        raise ValueError("unpenalized usability intercept requires both training classes")
    train_ids = sorted({token for ids in endpoints for token in ids})
    train_x = x[[candidate_index[token] for token in train_ids]]
    preprocess = preprocessing(train_x)
    z = transform(preprocess, train_x)
    train_index = {token: i for i, token in enumerate(train_ids)}
    row_weights = weights(observations)
    design = np.asarray([z[train_index[ids[1]]] - z[train_index[ids[0]]] if task == "preference"
                         else z[train_index[ids[0]]] for ids in endpoints])
    intercept = task == "usability"
    if intercept:
        design = np.column_stack((np.ones(len(design)), design))
    model = {"task": task, "l2": float(l2), "train_observation_ids": [r["id"] for r in observations],
             "train_candidate_ids": train_ids, "train_titles": sorted({r["title"] for r in observations}),
             "weights": row_weights.tolist(), "preprocess": preprocess}
    if design.shape[1] == 0:
        model.update(beta=[], intercept=0.0, converged=True, n_iter=0,
                     termination_reason="analytic zero-dimensional preference utility",
                     train_loss=float(np.log(2.0)), gradient_max_abs=0.0)
        return model
    decisions = [{"features": np.stack((np.zeros_like(row), row)), "target": [1 - target, target],
                  "weight": float(weight)} for row, target, weight in zip(design, targets, row_weights)]
    penalty = np.ones(design.shape[1], dtype=np.float64)
    if intercept:
        penalty[0] = 0.0

    def objective(beta):
        value, gradient = objective_gradient(beta, decisions, l2=0)
        penalized = penalty * beta
        return value + 0.5 * l2 * float(beta @ penalized), gradient + l2 * penalized

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 1000, "gtol": 1e-8, "ftol": 1e-12})
    value, gradient = objective(result.x)
    if not result.success or not np.isfinite(value) or not np.isfinite(result.x).all():
        raise RuntimeError(f"{task} fit failed: {result.message}")
    model.update(beta=result.x[1:].tolist() if intercept else result.x.tolist(),
                 intercept=float(result.x[0]) if intercept else 0.0,
                 converged=bool(result.success), n_iter=int(result.nit),
                 termination_reason=str(result.message), train_loss=float(value),
                 gradient_max_abs=float(np.max(np.abs(gradient))))
    return model


def utility(model, x):
    z = transform(model["preprocess"], x)
    beta = np.asarray(model["beta"], dtype=np.float64)
    if z.shape[1] != len(beta):
        raise ValueError("model coefficient dimension mismatch")
    result = z @ beta + float(model["intercept"])
    if not np.isfinite(result).all():
        raise ValueError("nonfinite candidate utility")
    return result
