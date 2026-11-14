"""Small shared-utility choice model; no rankings are inferred among unpicked choices.

A decision contains ``features`` (candidates by D), ``target`` (a probability
vector), and a positive ``weight``. Each decision contributes one weighted
multinomial cross-entropy. With two candidates this is exactly Bradley-Terry,
including soft A/B targets. Quadratic utility adds only squared standardized
features, permitting interior optima without pairwise feature interactions.

Only the decisions passed to fit_choice determine its scaler. Callers own train/
validation splits. This module neither loads observations nor prints their data.
"""
from collections.abc import Mapping
from numbers import Integral, Real
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def _nonnegative(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite nonnegative number")
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return value


def _array(value, name):
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite numeric array") from error
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite numeric array")
    return result


def _features(value, dimension=None, minimum=2):
    features = _array(value, "features")
    if features.ndim != 2 or features.shape[0] < minimum or features.shape[1] < 1:
        raise ValueError(f"features must have shape (at least {minimum} candidates, D >= 1)")
    if dimension is not None and features.shape[1] != dimension:
        raise ValueError("feature dimensions must match")
    return features


def _decisions(decisions):
    rows = []
    dimension = None
    for decision in decisions:
        if not isinstance(decision, Mapping) or not all(
                key in decision for key in ("features", "target", "weight")):
            raise ValueError("each decision requires features, target, and weight")
        features = _features(decision["features"], dimension)
        dimension = features.shape[1]
        target = _array(decision["target"], "target")
        if (target.shape != (len(features),) or np.any(target < 0)
                or not np.isclose(target.sum(), 1.0, rtol=1e-10, atol=1e-12)):
            raise ValueError("target must be a nonnegative candidate probability vector summing to one")
        weight = _nonnegative(decision["weight"], "weight")
        if weight == 0:
            raise ValueError("weight must be positive")
        rows.append((features, target, weight))
    if not rows:
        raise ValueError("at least one decision is required")
    # Scaling by the largest weight avoids overflowing the total weight.
    weights = np.array([row[2] for row in rows], dtype=np.float64)
    weights /= weights.max()
    weights /= weights.sum()
    return rows, weights


def _basis(features, mean, scale, basis):
    if basis not in ("linear", "quadratic"):
        raise ValueError("basis must be 'linear' or 'quadratic'")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        standardized = (features - mean) / scale
        design = (standardized if basis == "linear" else
                  np.concatenate((standardized, standardized * standardized), axis=1))
    if not np.all(np.isfinite(design)):
        raise ValueError("standardized features exceed finite float64 range")
    return design


def _objective(beta, rows, weights, l2):
    data_loss = 0.0
    gradient = np.zeros_like(beta)
    for (features, target, _), weight in zip(rows, weights):
        with np.errstate(over="ignore", invalid="ignore"):
            utility = features @ beta
            shifted = utility - np.max(utility)
        if not np.all(np.isfinite(shifted)):
            raise ValueError("utilities exceed finite float64 range")
        # Center before logsumexp: stable for large positive/negative utilities
        # and avoids cancellation when all utilities share a large offset.
        log_probability = shifted - logsumexp(shifted)
        probability = np.exp(log_probability)
        data_loss -= weight * float(target @ log_probability)
        gradient += weight * (features.T @ (probability * target.sum() - target))
    regularization_gradient = l2 * beta
    regularization = float((0.5 * beta) @ regularization_gradient)
    gradient += regularization_gradient
    loss = data_loss + regularization
    if not np.isfinite(loss) or not np.all(np.isfinite(gradient)):
        raise ValueError("objective exceeds finite float64 range")
    return loss, gradient, data_loss, regularization


def objective_gradient(beta, decisions, l2=1.0):
    """Return (loss, gradient) without fitting, scaling, or mutating inputs.

    Here decisions' features MUST already be in design coordinates: use raw
    design matrices for numerical checks, or standardized features (followed by
    their elementwise squares for quadratic models) to reproduce a fitted loss.
    Loss is weighted mean cross-entropy + 0.5 * l2 * ||beta||**2.
    """
    rows, weights = _decisions(decisions)
    beta = _array(beta, "beta")
    if beta.shape != (rows[0][0].shape[1],):
        raise ValueError("beta must be a vector matching the design dimension")
    loss, gradient, _, _ = _objective(beta, rows, weights, _nonnegative(l2, "l2"))
    return loss, gradient


def fit_choice(decisions, *, basis="linear", l2=1.0, maxiter=250, callback=None):
    """Fit only supplied training decisions using analytic-gradient L-BFGS-B.

    Each decision's scaler mass is its weight, divided evenly among candidates;
    scale is weighted population standard deviation (one for constant columns).
    There is no intercept. Quadratic beta is ordered [linear D, squared D].

    callback(metrics) receives iteration zero and each accepted optimizer
    iteration, not line-search evaluations. train_loss includes regularization;
    converged, n_iter, and termination_reason report SciPy's actual outcome.
    """
    started = perf_counter()
    l2 = _nonnegative(l2, "l2")
    if basis not in ("linear", "quadratic"):
        raise ValueError("basis must be 'linear' or 'quadratic'")
    if isinstance(maxiter, (bool, np.bool_)) or not isinstance(maxiter, Integral) or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")
    if callback is not None and not callable(callback):
        raise ValueError("callback must be callable")
    rows, weights = _decisions(decisions)
    features = np.concatenate([row[0] for row in rows], axis=0)
    candidate_weights = np.concatenate([
        np.full(len(row[0]), weight / len(row[0])) for row, weight in zip(rows, weights)
    ])
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.sum(candidate_weights[:, None] * features, axis=0)
        variance = np.sum(candidate_weights[:, None] * (features - mean) ** 2, axis=0)
        scale = np.sqrt(variance)
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)):
        raise ValueError("training scaler exceeds finite float64 range")
    # Constant columns must remain exactly zero after standardization, including
    # when floating-point weighted summation would slightly perturb their mean.
    constant = np.all(features == features[0], axis=0)
    mean[constant] = features[0, constant]
    scale[constant | (scale == 0)] = 1.0
    design_rows = [(_basis(x, mean, scale, basis), target, weight) for x, target, weight in rows]
    initial = np.zeros(design_rows[0][0].shape[1], dtype=np.float64)
    iteration = 0

    def objective(beta):
        loss, gradient, _, _ = _objective(beta, design_rows, weights, l2)
        return loss, gradient

    def report(beta):
        loss, gradient, data_loss, regularization = _objective(beta, design_rows, weights, l2)
        callback({"iteration": iteration, "max_iterations": int(maxiter),
                  "loss": loss, "data_loss": data_loss, "regularization": regularization,
                  "gradient_norm": float(np.linalg.norm(gradient)),
                  "elapsed_s": perf_counter() - started})

    def accepted(beta):
        nonlocal iteration
        iteration += 1
        report(beta)

    if callback is not None:
        report(initial)
    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      callback=accepted if callback is not None else None,
                      options={"maxiter": int(maxiter), "gtol": 1e-8, "ftol": 1e-12})
    return {"beta": result.x.copy(), "mean": mean, "scale": scale, "basis": basis,
            "l2": l2, "converged": bool(result.success), "n_iter": int(result.nit),
            "train_loss": float(result.fun), "termination_reason": str(result.message)}


def predict_utility(model, features):
    """Return one utility per candidate using the unchanged training scaler.

    Single-candidate evaluation is allowed here; predict_choice requires at
    least two candidates. Lists loaded from a serialized model are accepted.
    """
    mean = _array(model["mean"], "mean")
    scale = _array(model["scale"], "scale")
    if mean.ndim != 1 or not mean.size or scale.shape != mean.shape or np.any(scale <= 0):
        raise ValueError("model mean and positive scale must be matching nonempty vectors")
    features = _features(features, len(mean), minimum=1)
    design = _basis(features, mean, scale, model["basis"])
    beta = _array(model["beta"], "beta")
    if beta.shape != (design.shape[1],):
        raise ValueError("model beta must match its design dimension")
    with np.errstate(over="ignore", invalid="ignore"):
        utility = design @ beta
    if not np.all(np.isfinite(utility)):
        raise ValueError("utilities exceed finite float64 range")
    return utility


def predict_choice(model, features):
    """Return stable softmax probabilities over the supplied candidates only."""
    return softmax(predict_utility(model, _features(features)))
