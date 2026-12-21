"""Exploratory spatial screening for source-pathway corrections.

The GLMM has a Gaussian random intercept per contiguous spatial block.  The
conditional randomization test fixes each block's case count and samples label
allocations with probability proportional to exp(sum(offset_i * y_i)).  Under
the reduced logistic random-intercept model, conditioning on the block case
count removes both the fixed and random intercepts.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import chi2


def fit_block_glmm(y, offset, x, blocks, quadrature_points=13,
                   initial_beta=None):
    """Fit a Bernoulli GLMM with a Gaussian random intercept per block."""
    y = np.asarray(y, dtype=float)
    offset = np.asarray(offset, dtype=float)
    x = np.asarray(x, dtype=float)
    if x.ndim == 1 and x.size == 0:
        x = np.empty((len(y), 0), dtype=float)
    elif x.ndim != 2 or x.shape[0] != len(y):
        x = x.reshape(len(y), -1)
    blocks = np.asarray(blocks)
    design = np.column_stack((np.ones(len(y)), x))
    if len(np.unique(blocks)) < 2:
        return None
    indices = [np.flatnonzero(blocks == block) for block in np.unique(blocks)]
    nodes, weights = hermgauss(quadrature_points)
    log_weights = np.log(weights) - .5 * np.log(np.pi)
    sqrt2_nodes = np.sqrt(2.) * nodes

    def objective(theta):
        beta, sigma = theta[:-1], np.exp(theta[-1])
        eta = offset + design @ beta
        total, grad_beta, grad_log_sigma = 0., np.zeros_like(beta), 0.
        for idx in indices:
            shifted = eta[idx, None] + sigma * sqrt2_nodes[None, :]
            log_terms = (y[idx, None] * shifted - np.logaddexp(0., shifted)).sum(axis=0)
            posterior = np.exp(log_weights + log_terms - logsumexp(log_weights + log_terms))
            residual = y[idx, None] - expit(shifted)
            total += logsumexp(log_weights + log_terms)
            grad_beta += design[idx].T @ (residual @ posterior)
            grad_log_sigma += float(np.sum((residual.sum(axis=0) * sigma * sqrt2_nodes) * posterior))
        return -total, -np.r_[grad_beta, grad_log_sigma]

    beta_start = (np.zeros(design.shape[1]) if initial_beta is None
                  else np.asarray(initial_beta, dtype=float).reshape(-1))
    if len(beta_start) != design.shape[1]:
        raise ValueError("initial_beta must include an intercept and match x")
    starts = [np.r_[beta_start, np.log(s)] for s in (.4, 1.)]
    fits = [minimize(objective, start, jac=True, method="L-BFGS-B",
                     bounds=[(None, None)] * design.shape[1] + [(-4.6, 1.1)],
                     options={"maxiter": 160, "ftol": 1e-9}) for start in starts]
    best = min(fits, key=lambda fit: fit.fun)
    if not np.isfinite(best.fun) or not best.success:
        return None
    return {"loglik": -float(best.fun), "sigma": float(np.exp(best.x[-1])),
            "intercept": float(best.x[0]),
            "coefficients": best.x[1:-1].copy(),
            "iterations": int(best.nit)}


def marginal_glmm_probability(fit, x, offset=None, quadrature_points=25):
    """Predict for new blocks by integrating over their random intercept."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("prediction matrix must be two-dimensional")
    if x.shape[1] != len(fit["coefficients"]):
        raise ValueError("prediction matrix does not match fitted GLMM")
    offset = np.zeros(len(x)) if offset is None else np.asarray(offset, dtype=float)
    nodes, weights = hermgauss(quadrature_points)
    eta = fit["intercept"] + offset + x @ fit["coefficients"]
    values = 1 / (1 + np.exp(-np.clip(
        eta[:, None] + fit["sigma"] * np.sqrt(2.) * nodes[None, :], -35, 35,
    )))
    return values @ (weights / np.sqrt(np.pi))


def glmm_lrt(y, offset, x, blocks):
    null = fit_block_glmm(y, offset, np.empty((len(y), 0)), blocks)
    full = fit_block_glmm(y, offset, x, blocks)
    if null is None or full is None:
        return float("nan"), float("nan"), float("nan")
    statistic = max(0., 2. * (full["loglik"] - null["loglik"]))
    return float(chi2.sf(statistic, x.shape[1])), statistic, null["sigma"]


def _block_sampler(offset, cases):
    """Precompute the exact conditional law for one block."""
    n = len(offset)
    values = np.asarray(offset, float) - np.max(offset)
    table = np.full((n + 1, cases + 1), -np.inf)
    table[:, 0] = 0.
    for i in range(1, n + 1):
        upto = min(i, cases)
        table[i, 1:upto + 1] = np.logaddexp(
            table[i - 1, 1:upto + 1], values[i - 1] + table[i - 1, :upto]
        )
    return values, table, cases


def _weighted_block_draw(sampler, rng):
    """Draw labels exactly, conditional on a block's observed case count."""
    values, table, cases = sampler
    n = len(values)
    if cases == 0:
        return np.zeros(n, dtype=np.int8)
    if cases == n:
        return np.ones(n, dtype=np.int8)
    result = np.zeros(n, dtype=np.int8)
    remaining = cases
    for i in range(n, 0, -1):
        if not remaining:
            break
        probability = np.exp(values[i - 1] + table[i - 1, remaining - 1] - table[i, remaining])
        if rng.random() < probability:
            result[i - 1] = 1
            remaining -= 1
    return result


def conditional_block_permutation_p(y, offset, x, blocks, seed,
                                    initial_draws=199, max_draws=4999):
    """Monte Carlo p for a pathway score conditional on block totals and offset.

    The first stage only screens out large p values.  Small p values receive
    enough draws for BH resolution across roughly 100 source-pathway pairs.
    This is a conditional score test under the GLMM null, not an LRT p value.
    """
    y = np.asarray(y, dtype=np.int8)
    offset = np.asarray(offset, dtype=float)
    x = np.asarray(x, dtype=float).reshape(len(y), -1)
    blocks = np.asarray(blocks)
    if len(np.unique(blocks)) < 2 or initial_draws < 1 or max_draws < initial_draws:
        return float("nan"), 0
    groups = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    samplers = [_block_sampler(offset[idx], int(y[idx].sum())) for idx in groups]
    rng = np.random.default_rng(seed)
    observed = float(np.sum((x.T @ y)**2))
    exceed, draws = 0, 0
    for limit in (initial_draws, max_draws):
        for _ in range(limit - draws):
            sampled = np.zeros(len(y), dtype=np.int8)
            for idx, sampler in zip(groups, samplers):
                sampled[idx] = _weighted_block_draw(sampler, rng)
            statistic = float(np.sum((x.T @ sampled)**2))
            exceed += statistic >= observed - 1e-12
        draws = limit
        if (1 + exceed) / (1 + draws) > .10:
            break
    return (1 + exceed) / (1 + draws), draws
