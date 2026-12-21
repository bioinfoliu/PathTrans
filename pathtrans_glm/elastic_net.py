"""Binomial elastic-net models and blocked cross-validated tuning.

The objective follows glmnet's binomial convention:

    mean(log(1 + exp(eta)) - y * eta)
      + lambda * [alpha * sum(pf_j * |beta_j|)
                  + (1-alpha)/2 * sum(pf_j * beta_j**2)]

Predictors are not standardized here; preprocessing owns that decision, just as
in the current R pipeline (``standardize = FALSE``). Proximal gradient is
checked by the KKT conditions, with a SciPy convex fallback when needed.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize

from .metrics import bernoulli_log_loss


def _sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1 / (1 + np.exp(-z[positive]))
    ez = np.exp(z[~positive])
    out[~positive] = ez / (1 + ez)
    return out


def _check_xy(x, y, offset=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if x.ndim != 2 or x.shape[0] != len(y):
        raise ValueError("x must be a 2D matrix aligned with y")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("x and y must be finite")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y must contain only binary 0/1 labels")
    if offset is None:
        offset = np.zeros(len(y), dtype=float)
    else:
        offset = np.asarray(offset, dtype=float).reshape(-1)
        if len(offset) != len(y) or not np.isfinite(offset).all():
            raise ValueError("offset must be finite and aligned with y")
    return x, y, offset


@dataclass
class ElasticNetFit:
    intercept: float
    coefficients: np.ndarray
    alpha: float
    lambda_: float
    lambda_rule: str
    cv_deviance: float
    cv_fallback: bool = False
    converged: bool = True
    iterations: int = 0
    kkt_violation: float = 0.0
    objective_value: float = float("nan")

    def predict_probability(self, x, offset=None):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.coefficients):
            raise ValueError("prediction matrix has the wrong number of columns")
        if offset is None:
            offset = np.zeros(x.shape[0])
        offset = np.asarray(offset, dtype=float).reshape(-1)
        if len(offset) != x.shape[0]:
            raise ValueError("prediction offset has the wrong length")
        return _sigmoid(self.intercept + offset + x @ self.coefficients)


def _objective(theta, x, y, offset, alpha, lam, penalty_factor):
    eta = theta[0] + offset + x @ theta[1:]
    loss = np.mean(np.logaddexp(0.0, eta) - y * eta)
    beta = theta[1:]
    penalty = lam * (
        alpha * np.sum(penalty_factor * np.abs(beta))
        + 0.5 * (1 - alpha) * np.sum(penalty_factor * beta**2)
    )
    return float(loss + penalty)


def _kkt_violation(theta, x, y, offset, alpha, lam, penalty_factor):
    """Maximum first-order residual for the exact convex penalized objective."""
    residual = _sigmoid(theta[0] + offset + x @ theta[1:]) - y
    gradient = x.T @ residual / len(y) + lam * (1 - alpha) * penalty_factor * theta[1:]
    threshold = lam * alpha * penalty_factor
    beta = theta[1:]
    violation = np.where(
        np.abs(beta) > 1e-9,
        np.abs(gradient + threshold * np.sign(beta)),
        np.maximum(np.abs(gradient) - threshold, 0.0),
    )
    return float(max(abs(residual.mean()), np.max(violation, initial=0.0)))


def _fit_lbfgsb(x, y, offset, alpha, lam, penalty_factor, initial,
                max_iter=3000):
    """Convex split-variable fallback; beta = positive - negative."""
    n, p = x.shape
    beta = initial[1:]
    start = np.r_[initial[0], np.maximum(beta, 0), np.maximum(-beta, 0)]
    ridge = lam * (1 - alpha) * penalty_factor
    l1 = lam * alpha * penalty_factor

    def value_gradient(z):
        coefficients = z[1:p + 1] - z[p + 1:]
        eta = z[0] + offset + x @ coefficients
        residual = _sigmoid(eta) - y
        value = (np.mean(np.logaddexp(0, eta) - y * eta)
                 + np.dot(l1, z[1:p + 1] + z[p + 1:])
                 + 0.5 * np.dot(ridge, coefficients**2))
        gradient = x.T @ residual / n + ridge * coefficients
        jac = np.r_[residual.mean(), gradient + l1, -gradient + l1]
        return float(value), jac

    result = minimize(value_gradient, start, jac=True, method="L-BFGS-B",
                      bounds=[(None, None)] + [(0, None)] * (2 * p),
                      options={"maxiter": max_iter, "ftol": 1e-13,
                               "gtol": 1e-8, "maxls": 40})
    theta = np.r_[result.x[0], result.x[1:p + 1] - result.x[p + 1:]]
    return theta, int(result.nit)


def _solve_checked(x, y, offset, alpha, lam, penalty_factor, initial=None,
                   max_iter=4000, lipschitz=None, kkt_tolerance=1e-5):
    theta, iterations, _ = _fit_fixed_lambda(
        x, y, offset, alpha, lam, penalty_factor, max_iter=max_iter,
        initial=initial, lipschitz=lipschitz,
    )
    violation = _kkt_violation(theta, x, y, offset, alpha, lam, penalty_factor)
    if violation <= kkt_tolerance:
        return theta, iterations, True, violation
    fallback, extra = _fit_lbfgsb(
        x, y, offset, alpha, lam, penalty_factor, theta,
    )
    fallback_violation = _kkt_violation(
        fallback, x, y, offset, alpha, lam, penalty_factor,
    )
    if fallback_violation < violation:
        theta, violation = fallback, fallback_violation
    return theta, iterations + extra, violation <= kkt_tolerance, violation


def _initial_lipschitz(x):
    """Power-iterate the spectral norm rather than recomputing a full SVD."""
    n, p = x.shape
    vector = np.full(n, 1 / np.sqrt(n))
    for _ in range(20):
        projected = np.concatenate(([vector.sum()], x.T @ vector))
        updated = np.full(n, projected[0]) + x @ projected[1:]
        norm = np.linalg.norm(updated)
        if norm <= 1e-15:
            return 1.0
        vector = updated / norm
    projected = np.concatenate(([vector.sum()], x.T @ vector))
    updated = np.full(n, projected[0]) + x @ projected[1:]
    eigenvalue = max(float(vector @ updated), 1e-12)
    return max(0.25 * eigenvalue / n, 1e-8)


def _fit_fixed_lambda(x, y, offset, alpha, lam, penalty_factor,
                      max_iter=4000, tolerance=1e-8, initial=None,
                      lipschitz=None):
    n, p = x.shape
    if p == 0:
        # The offset-only correction is a one-dimensional unpenalized fit.
        theta = np.array([0.0])
        eta0 = offset.copy()
        for iteration in range(1, max_iter + 1):
            prob = _sigmoid(theta[0] + eta0)
            grad = np.mean(prob - y)
            hess = np.mean(prob * (1 - prob))
            step = grad / max(hess, 1e-10)
            theta[0] -= step
            if abs(step) < tolerance:
                return theta, iteration, True
        return theta, max_iter, False

    # A global Lipschitz estimate for the smooth logistic + ridge part; back-
    # tracking below corrects any small underestimate from power iteration.
    if lipschitz is None:
        lipschitz = _initial_lipschitz(x)
    theta = (np.zeros(p + 1, dtype=float) if initial is None
             else np.asarray(initial, dtype=float).copy())
    accelerated = theta.copy()
    momentum = 1.0
    ridge = lam * (1 - alpha) * penalty_factor
    l1 = lam * alpha * penalty_factor
    previous_obj = _objective(theta, x, y, offset, alpha, lam, penalty_factor)

    for iteration in range(1, max_iter + 1):
        eta = accelerated[0] + offset + x @ accelerated[1:]
        residual = _sigmoid(eta) - y
        grad_intercept = residual.mean()
        grad_beta = x.T @ residual / n + ridge * accelerated[1:]

        # Backtracking protects against an overly conservative floating-point
        # Lipschitz estimate, especially for unusually scaled features.
        local_l = lipschitz
        while True:
            trial = accelerated.copy()
            trial[0] -= grad_intercept / local_l
            raw = accelerated[1:] - grad_beta / local_l
            trial[1:] = np.sign(raw) * np.maximum(np.abs(raw) - l1 / local_l, 0.0)
            trial_obj = _objective(trial, x, y, offset, alpha, lam, penalty_factor)
            delta = trial - accelerated
            smooth_bound = (
                np.mean(np.logaddexp(0.0, eta) - y * eta)
                + 0.5 * np.sum(ridge * accelerated[1:] ** 2)
                + grad_intercept * delta[0]
                + np.dot(grad_beta, delta[1:])
                + 0.5 * local_l * np.dot(delta, delta)
                + lam * alpha * np.sum(penalty_factor * np.abs(trial[1:]))
            )
            if trial_obj <= smooth_bound + 1e-12 or local_l > 1e16:
                break
            local_l *= 2
        lipschitz = local_l

        # Monotone restart avoids the rare objective increase of accelerated
        # proximal gradient on ill-conditioned feature blocks.
        if trial_obj > previous_obj + 1e-12:
            accelerated = theta.copy()
            momentum = 1.0
            eta = accelerated[0] + offset + x @ accelerated[1:]
            residual = _sigmoid(eta) - y
            grad_intercept = residual.mean()
            grad_beta = x.T @ residual / n + ridge * accelerated[1:]
            trial = accelerated.copy()
            trial[0] -= grad_intercept / lipschitz
            raw = accelerated[1:] - grad_beta / lipschitz
            trial[1:] = np.sign(raw) * np.maximum(np.abs(raw) - l1 / lipschitz, 0.0)
            trial_obj = _objective(trial, x, y, offset, alpha, lam, penalty_factor)

        relative_change = np.linalg.norm(trial - theta) / max(1.0, np.linalg.norm(theta))
        next_momentum = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        accelerated = trial + ((momentum - 1) / next_momentum) * (trial - theta)
        theta, momentum, previous_obj = trial, next_momentum, trial_obj
        if relative_change < tolerance:
            return theta, iteration, True
    return theta, max_iter, False


def _lambda_path(x, y, offset, alpha, penalty_factor, n_lambdas=60,
                 lambda_min_ratio=1e-4):
    n = len(y)
    intercept = fit_intercept_offset(y, offset)
    residual = _sigmoid(offset + intercept) - y
    gradient = np.abs(x.T @ residual / n)
    active = penalty_factor > 0
    if alpha > 1e-8:
        maximum = np.max(gradient[active] / (alpha * penalty_factor[active])) if active.any() else 1.0
    else:
        # Ridge has no finite all-zero threshold. Use a scale matched to the
        # largest score gradient and let CV select along the regularization path.
        maximum = np.max(gradient[active] / penalty_factor[active]) / 0.01 if active.any() else 1.0
    maximum = max(float(maximum), 1e-5)
    return np.geomspace(maximum, maximum * lambda_min_ratio, n_lambdas)


def fit_elastic_net(x, y, foldid, penalty_factor=None,
                    alpha_grid=(0, 0.25, 0.5, 0.75, 1),
                    lambda_rule="lambda.1se", n_lambdas=40):
    """Tune alpha/lambda using fixed blocked folds, then refit all observations."""
    return fit_elastic_net_offset(
        x, y, np.zeros(len(y)), foldid, penalty_factor=penalty_factor,
        alpha_grid=alpha_grid, lambda_rule=lambda_rule, n_lambdas=n_lambdas,
    )


def fit_elastic_net_offset(x, y, offset, foldid, penalty_factor=None,
                           alpha_grid=(0, 0.25, 0.5, 0.75, 1),
                           lambda_rule="lambda.1se", n_lambdas=40):
    """Fit a binomial elastic net with a fixed offset and blocked CV.

    ``lambda.1se`` chooses the largest lambda whose mean held-out deviance is
    within one standard error of the minimum for the selected alpha.
    """
    x, y, offset = _check_xy(x, y, offset)
    foldid = np.asarray(foldid).reshape(-1)
    if len(foldid) != len(y) or not np.isfinite(foldid.astype(float)).all():
        raise ValueError("foldid must be finite and aligned with y")
    if len(np.unique(y)) != 2:
        raise ValueError("elastic-net fitting requires both outcome classes")
    if lambda_rule not in {"lambda.min", "lambda.1se"}:
        raise ValueError("lambda_rule must be 'lambda.min' or 'lambda.1se'")
    p = x.shape[1]
    if penalty_factor is None:
        penalty_factor = np.ones(p)
    penalty_factor = np.asarray(penalty_factor, dtype=float).reshape(-1)
    if len(penalty_factor) != p or np.any(~np.isfinite(penalty_factor)) or np.any(penalty_factor < 0):
        raise ValueError("penalty_factor must be finite, nonnegative, and match x columns")
    # glmnet rescales penalty factors to sum to p.
    if p and penalty_factor.sum() > 0:
        penalty_factor = penalty_factor * p / penalty_factor.sum()
    if p == 0:
        intercept = fit_intercept_offset(y, offset)
        return ElasticNetFit(
            intercept=intercept, coefficients=np.empty(0), alpha=0.0,
            lambda_=0.0, lambda_rule="none",
            cv_deviance=bernoulli_log_loss(y, _sigmoid(intercept + offset)),
        )
    folds = np.unique(foldid)
    if len(folds) < 3:
        raise ValueError("at least three folds are required")

    per_alpha = []
    for alpha in alpha_grid:
        alpha = float(alpha)
        if not 0 <= alpha <= 1:
            raise ValueError("all alpha values must be in [0, 1]")
        path = _lambda_path(x, y, offset, alpha, penalty_factor, n_lambdas)
        probability = np.full((len(y), len(path)), np.nan)
        for fi, fold in enumerate(folds):
            train, valid = foldid != fold, foldid == fold
            if len(np.unique(y[train])) < 2:
                continue
            warm = None
            fold_lipschitz = _initial_lipschitz(x[train])
            for li, lam in enumerate(path):
                theta, _, ok, _ = _solve_checked(
                    x[train], y[train], offset[train], alpha, lam,
                    penalty_factor, max_iter=1000, initial=warm,
                    lipschitz=fold_lipschitz,
                )
                if not ok:
                    continue
                warm = theta
                probability[valid, li] = _sigmoid(theta[0] + offset[valid] + x[valid] @ theta[1:])
        valid_observations = np.isfinite(probability)
        safe_probability = np.clip(probability, 1e-8, 1 - 1e-8)
        observation_loss = -(y[:, None] * np.log(safe_probability)
                             + (1 - y[:, None]) * np.log1p(-safe_probability))
        observation_loss[~valid_observations] = np.nan
        valid_counts = np.sum(valid_observations, axis=0)
        mean_loss = np.full(len(path), np.nan)
        se_loss = np.full(len(path), np.nan)
        for li, count in enumerate(valid_counts):
            # Never compare a partially evaluated lambda with complete CV fits.
            if count == len(y):
                values = observation_loss[np.isfinite(observation_loss[:, li]), li]
                mean_loss[li] = values.mean()
                if count > 1:
                    se_loss[li] = values.std(ddof=1) / np.sqrt(count)
        if not np.isfinite(mean_loss).any():
            per_alpha.append(None)
            continue
        min_index = int(np.nanargmin(mean_loss))
        per_alpha.append({"alpha": alpha, "path": path, "mean": mean_loss,
                          "se": se_loss, "min_index": min_index})

    valid_alpha = [item for item in per_alpha if item is not None]
    if not valid_alpha:
        raise RuntimeError("all elastic-net CV fits failed")
    chosen = min(valid_alpha, key=lambda item: item["mean"][item["min_index"]])
    min_i = chosen["min_index"]
    if lambda_rule == "lambda.min":
        selected_i = min_i
    else:
        min_se = chosen["se"][min_i]
        threshold = chosen["mean"][min_i] + (min_se if np.isfinite(min_se) else 0.0)
        eligible = np.flatnonzero(chosen["mean"] <= threshold)
        selected_i = int(eligible[0])  # path is descending: largest admissible lambda
    lam = float(chosen["path"][selected_i])
    # The CV models were fitted on different training folds. Refit the full
    # data along a short descending lambda path so the selected fit is not
    # initialized at zero at a potentially ill-conditioned small lambda.
    warm = None
    iterations = 0
    kkt = float("inf")
    for path_i in np.unique(np.linspace(0, selected_i, min(selected_i + 1, 6), dtype=int)):
        theta, used, converged, kkt = _solve_checked(
            x, y, offset, chosen["alpha"], float(chosen["path"][path_i]),
            penalty_factor, initial=warm,
        )
        iterations += used
        if not converged:
            raise RuntimeError(
                f"elastic-net final refit failed at alpha={chosen['alpha']:.4g}, "
                f"lambda={chosen['path'][path_i]:.6g}, "
                f"objective={_objective(theta, x, y, offset, chosen['alpha'], float(chosen['path'][path_i]), penalty_factor):.8g}, "
                f"KKT={kkt:.3g}, iterations={used}"
            )
        warm = theta
    return ElasticNetFit(
        intercept=float(theta[0]), coefficients=theta[1:].copy(),
        alpha=chosen["alpha"], lambda_=lam, lambda_rule=lambda_rule,
        cv_deviance=float(2 * chosen["mean"][min_i]), iterations=iterations,
        kkt_violation=kkt,
        objective_value=_objective(theta, x, y, offset, chosen["alpha"], lam,
                                   penalty_factor),
    )


def fit_intercept_offset(y, offset):
    """Fit an unpenalized intercept while holding the linear offset fixed."""
    y = np.asarray(y, dtype=float).reshape(-1)
    offset = np.asarray(offset, dtype=float).reshape(-1)
    if len(y) != len(offset) or len(y) == 0 or not np.isin(y, [0, 1]).all():
        raise ValueError("y and offset must align and y must be binary")
    if len(np.unique(y)) != 2:
        raise ValueError("intercept calibration requires both outcome classes")
    theta, iterations, converged = _fit_fixed_lambda(
        np.empty((len(y), 0)), y, offset, 0, 0, np.empty(0),
    )
    if not converged:
        raise RuntimeError("offset-intercept calibration did not converge")
    return float(theta[0])
