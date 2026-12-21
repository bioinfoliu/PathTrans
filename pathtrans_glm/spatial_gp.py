"""Coordinate-based spatial Gaussian-process mixed models.

Stationary spatial processes are approximated by a low-rank Nyström basis.  Each
section has an independent spatial process; K-means spatial blocks are used
only for validation splits, not as random-effect groups.  The Bernoulli model
uses a Laplace approximation and a small, declared grid of GP standard
deviations, so its likelihood-ratio p-values are approximate.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import brentq, minimize
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import chi2
from numpy.polynomial.hermite import hermgauss


def _matrix(x, n=None):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or (n is not None and len(x) != n) or not np.isfinite(x).all():
        raise ValueError("features must be a finite two-dimensional matrix")
    return x


def _coordinates(coords, n=None):
    coords = _matrix(coords, n)
    if coords.shape[1] != 2:
        raise ValueError("spatial coordinates must have exactly two columns")
    return coords


def _sections(sections, n):
    sections = np.zeros(n, dtype=object) if sections is None else np.asarray(sections).reshape(-1)
    if len(sections) != n or any(value is None for value in sections):
        raise ValueError("section identifiers must align with coordinates")
    return sections.astype(str)


def _matern32(a, b, lengthscale):
    distance = cdist(a, b) * (np.sqrt(3.0) / lengthscale)
    return (1.0 + distance) * np.exp(-distance)


def _kernel(a, b, lengthscale, kernel_name):
    """Unit-variance stationary kernels with a common distance/lengthscale convention.

    The rational-quadratic shape parameter is fixed at alpha=1 in this
    sensitivity analysis, so only the covariance family changes.
    """
    if kernel_name == "matern32":
        return _matern32(a, b, lengthscale)
    distance = cdist(a, b)
    if kernel_name == "matern12":
        q = distance / lengthscale
        return np.exp(-q)
    if kernel_name == "matern52":
        q = np.sqrt(5.0) * distance / lengthscale
        return (1.0 + q + q**2 / 3.0) * np.exp(-q)
    if kernel_name == "rbf":
        q = distance / lengthscale
        return np.exp(-0.5 * q**2)
    if kernel_name == "rational_quadratic":
        alpha = 1.0
        q = distance / lengthscale
        return (1.0 + q**2 / (2.0 * alpha)) ** (-alpha)
    raise ValueError(f"unsupported spatial GP kernel: {kernel_name}")


@lru_cache(maxsize=5)
def _half_correlation_distance(kernel_name):
    """Distance at which a unit-lengthscale kernel has correlation 0.5."""
    unit = np.zeros((1, 2))
    return float(brentq(lambda distance: _kernel(
        unit, np.array([[distance, 0.0]]), 1.0, kernel_name)[0, 0] - 0.5,
        1e-8, 20.0))


def _landmarks(coords, count):
    """Deterministic farthest-point inducing sites, using geometry only."""
    first = int(np.argmin(np.sum((coords - coords.mean(axis=0)) ** 2, axis=1)))
    chosen = [first]
    smallest = np.sum((coords - coords[first]) ** 2, axis=1)
    for _ in range(1, min(count, len(coords))):
        next_index = int(np.argmax(smallest))
        if smallest[next_index] < 1e-12:
            break
        chosen.append(next_index)
        smallest = np.minimum(smallest, np.sum((coords - coords[next_index]) ** 2, axis=1))
    return coords[chosen]


@dataclass
class RelativeLengthscale:
    """Multiply the training-coordinate heuristic lengthscale in each GP fit."""

    factor: float

    def __post_init__(self):
        if not np.isfinite(self.factor) or self.factor <= 0:
            raise ValueError("relative GP lengthscale factor must be positive and finite")


@dataclass(frozen=True)
class SpatialGPKernel:
    """Candidate kernel matched to Matérn-3/2's half-correlation distance."""

    name: str

    def __post_init__(self):
        if self.name not in {"matern12", "matern32", "matern52",
                             "rbf", "rational_quadratic"}:
            raise ValueError("unsupported GP kernel")


@dataclass
class SpatialGPBasis:
    """Nyström features for independent section-specific spatial processes."""

    section_models: dict
    n_basis: int
    kernel_name: str = "matern32"

    @classmethod
    def fit(cls, coords, sections=None, inducing_per_section=24, lengthscale=None):
        coords = _coordinates(coords)
        sections = _sections(sections, len(coords))
        if inducing_per_section < 1:
            raise ValueError("inducing_per_section must be positive")
        kernel_name = lengthscale.name if isinstance(lengthscale, SpatialGPKernel) else "matern32"
        models = {}
        position = 0
        for section in dict.fromkeys(sections):
            local = coords[sections == section]
            center = local.mean(axis=0)
            scale = local.std(axis=0, ddof=1) if len(local) > 1 else np.ones(2)
            scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.0
            scaled = (local - center) / scale
            sites = _landmarks(scaled, inducing_per_section)
            if len(sites) > 1:
                distances = cdist(sites, sites)
                typical = float(np.median(distances[np.triu_indices(len(sites), 1)]))
            else:
                typical = 1.0
            default_ell = max(0.25, 0.35 * typical)
            if isinstance(lengthscale, SpatialGPKernel):
                # Equal correlation-0.5 distance isolates kernel smoothness
                # while matern32 reproduces the original default exactly.
                ell = (default_ell * _half_correlation_distance("matern32")
                       / _half_correlation_distance(kernel_name))
            elif isinstance(lengthscale, RelativeLengthscale):
                ell = default_ell * lengthscale.factor
            else:
                ell = float(lengthscale) if lengthscale is not None else default_ell
            if ell <= 0 or not np.isfinite(ell):
                raise ValueError("GP lengthscale must be positive and finite")
            kernel = _kernel(sites, sites, ell, kernel_name)
            chol = np.linalg.cholesky(kernel + 1e-6 * np.eye(len(sites)))
            models[section] = (center, scale, sites, chol, ell, slice(position, position + len(sites)))
            position += len(sites)
        return cls(models, position, kernel_name)

    def transform(self, coords, sections=None):
        coords = _coordinates(coords)
        sections = _sections(sections, len(coords))
        features = np.zeros((len(coords), self.n_basis))
        for section, (center, scale, sites, chol, ell, columns) in self.section_models.items():
            rows = np.flatnonzero(sections == section)
            if len(rows):
                kernel = _kernel((coords[rows] - center) / scale, sites, ell, self.kernel_name)
                features[rows, columns] = solve_triangular(chol, kernel.T, lower=True).T
        return features


@dataclass
class LinearFit:
    intercept: float
    coefficients: np.ndarray
    ridge_lambda: float = float("nan")

    def predict(self, x):
        x = _matrix(x)
        return self.intercept + x @ self.coefficients


def fit_linear_baseline(x, y):
    """Ordinary least squares baseline for a continuous target."""
    y = np.asarray(y, dtype=float).reshape(-1)
    x = _matrix(x, len(y))
    if not np.isfinite(y).all():
        raise ValueError("target values must be finite")
    beta = np.linalg.lstsq(np.column_stack((np.ones(len(y)), x)), y, rcond=None)[0]
    return LinearFit(float(beta[0]), beta[1:])


def fit_ridge_baseline(x, y, folds, offset=None):
    """Gaussian fixed effects with spatial-fold CV ridge regularization.

    An unpenalized LM is saturated when the labeled sample has fewer rows than
    pathway features. The intercept is never penalized; the offset is fixed.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    x = _matrix(x, len(y))
    folds = np.asarray(folds).reshape(-1)
    offset = np.zeros(len(y)) if offset is None else np.asarray(offset, dtype=float).reshape(-1)
    if len(folds) != len(y) or len(offset) != len(y) or not np.isfinite(y - offset).all():
        raise ValueError("ridge folds, response and offset must align and be finite")
    if len(np.unique(folds)) < 2:
        raise ValueError("ridge tuning requires at least two spatial folds")
    response = y - offset
    if x.shape[1] == 0:
        return LinearFit(float(response.mean()), np.empty(0), 0.0)
    strength = max(float(np.sum(np.var(x, axis=0))) / x.shape[1], 1e-8)
    penalties = strength * np.logspace(-3, 3, 19)
    squared_error = np.zeros(len(penalties))

    def solve(train):
        x_train, y_train = x[train], response[train]
        mean_x, mean_y = x_train.mean(axis=0), float(y_train.mean())
        centered = x_train - mean_x
        u, singular, vt = np.linalg.svd(centered, full_matrices=False)
        projected = u.T @ (y_train - mean_y)
        return mean_y, mean_x, singular, vt, projected

    for fold in np.unique(folds):
        train, held = folds != fold, folds == fold
        mean_y, mean_x, singular, vt, projected = solve(train)
        for j, penalty in enumerate(penalties):
            coefficients = vt.T @ ((singular / (singular**2 + int(train.sum()) * penalty)) * projected)
            prediction = mean_y + (x[held] - mean_x) @ coefficients
            squared_error[j] += np.sum((response[held] - prediction)**2)
    penalty = float(penalties[int(np.argmin(squared_error))])
    mean_y, mean_x, singular, vt, projected = solve(np.ones(len(y), dtype=bool))
    coefficients = vt.T @ ((singular / (singular**2 + len(y) * penalty)) * projected)
    return LinearFit(float(mean_y - mean_x @ coefficients), coefficients, penalty)


@dataclass
class SpatialGPLMMFit:
    intercept: float
    coefficients: np.ndarray
    gp_sd: float
    noise_sd: float
    loglik: float
    iterations: int
    basis: SpatialGPBasis
    random_coefficients: np.ndarray

    def predict(self, x, coords, sections=None):
        x = _matrix(x)
        phi = self.basis.transform(coords, sections)
        if len(x) != len(phi) or x.shape[1] != len(self.coefficients):
            raise ValueError("prediction features and coordinates do not align with the fitted model")
        return self.intercept + x @ self.coefficients + phi @ self.random_coefficients


def fit_spatial_gp_lmm(x, y, coords, sections=None, *, inducing_per_section=24,
                       lengthscale=None, basis=None):
    """Gaussian LMM with an independent low-rank spatial GP in each section.

    Fixed effects and the two variance components maximize the Gaussian
    marginal likelihood. Prediction conditions the GP on observed training
    targets, so held-out locations require their coordinates.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    x = _matrix(x, len(y))
    coords = _coordinates(coords, len(y))
    if not np.isfinite(y).all() or len(y) < 3:
        raise ValueError("at least three finite target values are required")
    basis = (SpatialGPBasis.fit(coords, sections, inducing_per_section, lengthscale)
             if basis is None else basis)
    phi = basis.transform(coords, sections)
    design = np.column_stack((np.ones(len(y)), x))
    gram = phi.T @ phi
    scale = max(float(np.var(y)), 1e-4)

    def profile(log_variances, return_fit=False):
        gp_var, noise_var = np.exp(log_variances)
        middle = np.eye(basis.n_basis) + (gp_var / noise_var) * gram
        factor = cho_factor(middle, lower=True, check_finite=False)

        def inverse(values):
            return (values / noise_var - (gp_var / noise_var**2) * phi @
                    cho_solve(factor, phi.T @ values, check_finite=False))

        weighted_design = inverse(design)
        information = design.T @ weighted_design
        rhs = design.T @ inverse(y)
        beta = np.linalg.lstsq(information, rhs, rcond=1e-10)[0]
        residual = y - design @ beta
        logdet = len(y) * np.log(noise_var) + 2 * np.log(np.diag(factor[0])).sum()
        loglik = -0.5 * (len(y) * np.log(2 * np.pi) + logdet + residual @ inverse(residual))
        if return_fit:
            random_mean = (gp_var / noise_var) * cho_solve(
                factor, phi.T @ residual, check_finite=False,
            )
            return beta, random_mean, float(loglik)
        return -float(loglik)

    limits = (np.log(scale) - 12, np.log(scale) + 6)
    starts = ([scale * 0.5, scale * 0.5], [scale * 0.1, scale * 0.9],
              [scale * 0.9, scale * 0.1])
    attempts = []
    for start in starts:
        result = minimize(profile, np.log(start), method="L-BFGS-B",
                          bounds=[limits, limits],
                          options={"maxiter": 250, "ftol": 1e-8, "maxls": 50})
        attempts.append(result)
        if result.success and np.isfinite(result.fun):
            break
    else:
        # L-BFGS-B sometimes reports a line-search failure near a flat variance
        # boundary. Powell supplies an independent bounded optimization check.
        result = minimize(profile, attempts[-1].x, method="Powell",
                          bounds=[limits, limits],
                          options={"maxiter": 400, "ftol": 1e-7, "xtol": 1e-4})
        attempts.append(result)
    valid = [attempt for attempt in attempts if attempt.success and np.isfinite(attempt.fun)]
    if not valid:
        detail = "; ".join(str(attempt.message) for attempt in attempts)
        raise RuntimeError(f"spatial GP-LMM marginal likelihood did not converge: {detail}")
    result = min(valid, key=lambda attempt: attempt.fun)
    beta, random_mean, loglik = profile(result.x, return_fit=True)
    return SpatialGPLMMFit(float(beta[0]), beta[1:],
                           float(np.sqrt(np.exp(result.x[0]))),
                           float(np.sqrt(np.exp(result.x[1]))),
                           loglik, int(result.nit), basis, random_mean)


def spatial_gp_lmm_lrt(y, offset, x, coords, sections=None, *,
                       inducing_per_section=24, lengthscale=None, basis=None):
    """Likelihood-ratio screen for fixed effects under a Gaussian spatial GP-LMM.

    The reduced and full models share the same coordinate-derived GP basis;
    each model profiles its own GP and residual variance components. The
    likelihood-ratio statistic is compared with a chi-square reference using
    the number of added fixed-effect columns as degrees of freedom.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    offset = np.asarray(offset, dtype=float).reshape(-1)
    x = _matrix(x)
    if len(y) != len(offset) or len(y) != len(x):
        raise ValueError("response, offset and LRT features must align")
    if x.shape[1] == 0:
        raise ValueError("LRT requires at least one added fixed-effect column")
    basis = (SpatialGPBasis.fit(coords, sections, inducing_per_section, lengthscale)
             if basis is None else basis)
    response = y - offset
    null = fit_spatial_gp_lmm(
        np.empty((len(y), 0)), response, coords, sections,
        inducing_per_section=inducing_per_section, lengthscale=lengthscale,
        basis=basis,
    )
    full = fit_spatial_gp_lmm(
        x, response, coords, sections,
        inducing_per_section=inducing_per_section, lengthscale=lengthscale,
        basis=basis,
    )
    statistic = max(0.0, 2.0 * (full.loglik - null.loglik))
    return float(chi2.sf(statistic, x.shape[1])), statistic, null.gp_sd


def _laplace_logistic(y, offset, design, phi, gp_sd, initial_beta=None):
    """Joint posterior mode and Laplace log marginal likelihood over GP weights."""
    n_fixed, n_random = design.shape[1], phi.shape[1]
    if gp_sd == 0:
        phi = np.empty((len(y), 0))
        n_random = 0
    combined = np.column_stack((design, phi))
    theta = np.zeros(n_fixed + n_random)
    if initial_beta is not None:
        theta[:n_fixed] = np.asarray(initial_beta, dtype=float)
    else:
        rate = np.clip(np.mean(y), 1e-5, 1 - 1e-5)
        theta[0] = np.log(rate / (1 - rate)) - float(np.mean(offset))
    precision = 1.0 / gp_sd**2 if n_random else 0.0

    def joint(value):
        eta = np.clip(offset + combined @ value, -35, 35)
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)) -
                     0.5 * precision * np.sum(value[n_fixed:] ** 2))

    iterations = 0
    converged = False
    for iterations in range(1, 81):
        eta = np.clip(offset + combined @ theta, -35, 35)
        probability = expit(eta)
        weights = np.maximum(probability * (1 - probability), 1e-7)
        gradient = combined.T @ (y - probability)
        gradient[n_fixed:] -= precision * theta[n_fixed:]
        hessian = (combined.T * weights) @ combined
        hessian.flat[::len(hessian) + 1] += 1e-7
        if n_random:
            hessian[n_fixed:, n_fixed:] += precision * np.eye(n_random)
        step = np.linalg.solve(hessian, gradient)
        old = joint(theta)
        fraction = 1.0
        while fraction >= 2**-20 and joint(theta + fraction * step) < old - 1e-10:
            fraction *= 0.5
        if fraction < 2**-20:
            break
        theta += fraction * step
        if np.max(np.abs(fraction * step)) < 1e-6:
            converged = True
            break
    eta = np.clip(offset + combined @ theta, -35, 35)
    weights = np.maximum(expit(eta) * (1 - expit(eta)), 1e-7)
    if n_random:
        curvature = np.eye(n_random) + gp_sd**2 * (phi.T * weights) @ phi
        sign, logdet = np.linalg.slogdet(curvature)
        if sign <= 0:
            raise RuntimeError("GP posterior curvature is not positive definite")
        posterior_precision = (phi.T * weights) @ phi + precision * np.eye(n_random)
        posterior_covariance = np.linalg.inv(posterior_precision)
    else:
        logdet = 0.0
        posterior_covariance = np.empty((0, 0))
    return {
        "beta": theta[:n_fixed], "random_mean": theta[n_fixed:],
        "random_covariance": posterior_covariance,
        "loglik": joint(theta) - 0.5 * logdet,
        "iterations": iterations,
        "converged": converged,
    }


@dataclass
class SpatialGPGLMMFit:
    intercept: float
    coefficients: np.ndarray
    gp_sd: float
    loglik: float
    iterations: int
    basis: SpatialGPBasis
    random_coefficients: np.ndarray
    random_covariance: np.ndarray
    converged: bool

    def predict_probability(self, x, coords, sections=None, offset=None):
        x = _matrix(x)
        phi = self.basis.transform(coords, sections)
        if len(x) != len(phi) or x.shape[1] != len(self.coefficients):
            raise ValueError("prediction features and coordinates do not align with the fitted model")
        offset = np.zeros(len(x)) if offset is None else np.asarray(offset, dtype=float).reshape(-1)
        if len(offset) != len(x):
            raise ValueError("prediction offset must align with features")
        spatial_mean = (phi @ self.random_coefficients
                        if len(self.random_coefficients) else np.zeros(len(x)))
        mean = self.intercept + x @ self.coefficients + spatial_mean + offset
        if not self.gp_sd:
            return expit(mean)
        variance = np.einsum("ij,jk,ik->i", phi, self.random_covariance, phi)
        nodes, weights = hermgauss(15)
        eta = mean[:, None] + np.sqrt(2 * np.maximum(variance, 0))[:, None] * nodes[None, :]
        return expit(eta) @ (weights / np.sqrt(np.pi))


def fit_spatial_gp_glmm(x, y, coords, sections=None, offset=None, *,
                        inducing_per_section=24, lengthscale=None,
                        gp_sd_grid=(0.0, 0.25, 0.5, 1.0, 2.0),
                        initial_beta=None, basis=None):
    """Bernoulli logistic GP-GLMM with Laplace-integrated random effects."""
    y = np.asarray(y, dtype=float).reshape(-1)
    x = _matrix(x, len(y))
    coords = _coordinates(coords, len(y))
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) < 2:
        raise ValueError("Bernoulli GP-GLMM requires both 0 and 1 labels")
    offset = np.zeros(len(y)) if offset is None else np.asarray(offset, dtype=float).reshape(-1)
    if len(offset) != len(y) or not np.isfinite(offset).all():
        raise ValueError("training offset must be finite and align with labels")
    basis = basis or SpatialGPBasis.fit(coords, sections, inducing_per_section, lengthscale)
    phi = basis.transform(coords, sections)
    design = np.column_stack((np.ones(len(y)), x))
    candidates = []
    for gp_sd in gp_sd_grid:
        if gp_sd < 0:
            raise ValueError("GP standard deviations must be nonnegative")
        result = _laplace_logistic(y, offset, design, phi, float(gp_sd), initial_beta)
        candidates.append((result["loglik"], float(gp_sd), result))
    loglik, gp_sd, best = max(candidates, key=lambda item: item[0])
    return SpatialGPGLMMFit(
        float(best["beta"][0]), best["beta"][1:].copy(), gp_sd,
        float(loglik), int(best["iterations"]), basis,
        best["random_mean"].copy(), best["random_covariance"].copy(),
        bool(best["converged"]),
    )


def spatial_gp_glmm_lrt(y, offset, x, coords, sections=None, *,
                        inducing_per_section=24, lengthscale=None, basis=None):
    """Approximate fixed-effect LRT under the same coordinate-derived GP basis."""
    x = _matrix(x)
    y = np.asarray(y).reshape(-1)
    if len(x) != len(y):
        raise ValueError("LRT features and labels must align")
    basis = (SpatialGPBasis.fit(coords, sections, inducing_per_section, lengthscale)
             if basis is None else basis)
    null = fit_spatial_gp_glmm(np.empty((len(y), 0)), y, coords, sections,
                                offset, basis=basis)
    full = fit_spatial_gp_glmm(x, y, coords, sections, offset, basis=basis)
    statistic = max(0.0, 2 * (full.loglik - null.loglik))
    return float(chi2.sf(statistic, x.shape[1])), statistic, null.gp_sd
