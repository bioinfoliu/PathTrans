"""Python implementation of pathway-wise source filtering and final gating."""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np

from .elastic_net import ElasticNetFit, fit_elastic_net, fit_elastic_net_offset, fit_intercept_offset
from .metrics import bernoulli_log_loss
from .splits import make_group_folds
from .spatial_screen import (glmm_lrt, conditional_block_permutation_p,
                            fit_block_glmm, marginal_glmm_probability)
from .spatial_gp import SpatialGPBasis, fit_spatial_gp_glmm, spatial_gp_glmm_lrt


@dataclass
class BlockGLMMFit:
    """Elastic-net-selected fixed effects refit with a block random intercept."""
    intercept: float
    coefficients: np.ndarray
    active: np.ndarray
    sigma: float
    alpha: float
    lambda_: float
    lambda_rule: str
    cv_deviance: float
    cv_fallback: bool
    converged: bool = True
    iterations: int = 0
    kkt_violation: float = float("nan")
    objective_value: float = float("nan")

    def predict_probability(self, x, offset=None):
        x = np.asarray(x, dtype=float)
        active_x = x[:, self.active]
        fit = {"intercept": self.intercept,
               "coefficients": self.coefficients[self.active],
               "sigma": self.sigma}
        return marginal_glmm_probability(fit, active_x, offset)


def _refit_block_glmm(glm_fit, x, y, offset, blocks):
    """Use GLM elastic-net coefficients for selection, then fit a block GLMM."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    offset = np.asarray(offset, dtype=float)
    blocks = np.asarray(blocks)
    if len(np.unique(blocks)) < 2:
        raise ValueError("final GLMM requires at least two spatial blocks")
    active = np.abs(glm_fit.coefficients) > 1e-8
    mixed = fit_block_glmm(
        y, offset, x[:, active], blocks,
        initial_beta=np.r_[glm_fit.intercept, glm_fit.coefficients[active]],
    )
    if mixed is None:
        raise RuntimeError("final spatial-block GLMM failed to converge")
    coefficients = np.zeros_like(glm_fit.coefficients)
    coefficients[active] = mixed["coefficients"]
    return BlockGLMMFit(
        intercept=mixed["intercept"], coefficients=coefficients,
        active=active, sigma=mixed["sigma"], alpha=glm_fit.alpha,
        lambda_=glm_fit.lambda_, lambda_rule=glm_fit.lambda_rule,
        cv_deviance=glm_fit.cv_deviance,
        cv_fallback=glm_fit.cv_fallback,
        iterations=mixed["iterations"],
        objective_value=-mixed["loglik"],
    )


@dataclass
class GPGLMMRefit:
    """Regularized GLM fixed effects with a conditional spatial GP fit."""

    spatial_fit: object
    coefficients: np.ndarray
    active: np.ndarray
    alpha: float
    lambda_: float
    lambda_rule: str
    cv_deviance: float
    cv_fallback: bool
    fixed_intercept: float
    kkt_violation: float = float("nan")

    @property
    def intercept(self):
        return self.fixed_intercept + self.spatial_fit.intercept

    @property
    def gp_sd(self):
        return self.spatial_fit.gp_sd

    @property
    def iterations(self):
        return self.spatial_fit.iterations

    @property
    def objective_value(self):
        return -self.spatial_fit.loglik

    def predict_probability(self, x, coords, sections=None, offset=None):
        x = np.asarray(x, dtype=float)
        offset = (np.zeros(len(x)) if offset is None else np.asarray(offset, dtype=float))
        fixed_offset = offset + self.fixed_intercept + x @ self.coefficients
        return self.spatial_fit.predict_probability(
            np.empty((len(x), 0)), coords, sections, fixed_offset,
        )


def _refit_gp_glmm(glm_fit, x, y, offset, coords, sections=None,
                   inducing_per_section=24, lengthscale=None):
    """Fit the spatial GP conditional on the cross-validated GLM fixed effects.

    Re-estimating every selected coefficient without its GLM penalty is unstable
    when the labeled target set is small relative to the number of features.
    """
    x = np.asarray(x, dtype=float)
    active = np.abs(glm_fit.coefficients) > 1e-8
    mixed = fit_spatial_gp_glmm(
        np.empty((len(y), 0)), y, coords, sections,
        offset + glm_fit.intercept + x @ glm_fit.coefficients,
        inducing_per_section=inducing_per_section, lengthscale=lengthscale,
        initial_beta=np.array([0.0]),
    )
    return GPGLMMRefit(mixed, glm_fit.coefficients.copy(), active, glm_fit.alpha,
                       glm_fit.lambda_, glm_fit.lambda_rule,
                       glm_fit.cv_deviance, glm_fit.cv_fallback,
                       fixed_intercept=glm_fit.intercept)


def _gamma_q_integer_shape(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x), for positive integer a."""
    if x <= 0:
        return 1.0
    if a <= 0:
        return float("nan")
    # Integer-shape closed form Q(a,x)=exp(-x) sum_{k=0}^{a-1} x^k/k!.
    if float(a).is_integer() and a <= 500:
        term = 1.0
        total = 1.0
        for k in range(1, int(a)):
            term *= x / k
            total += term
        return min(1.0, max(0.0, math.exp(-x) * total))
    # For x < a+1 use the convergent lower-gamma series; the continued
    # fraction is stable in the complementary region.
    gln = math.lgamma(a)
    tiny = 1e-300
    if x < a + 1:
        ap = a
        term = 1 / a
        total = term
        for _ in range(1, 10000):
            ap += 1
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p = total * math.exp(-x + a * math.log(x) - gln)
        return min(1.0, max(0.0, 1 - p))
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / max(abs(b), tiny) * (1 if b >= 0 else -1)
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-14:
            break
    return min(1.0, max(0.0, math.exp(-x + a * math.log(x) - gln) * h))


def _logistic_glm_with_offset(x, y, offset, max_iter=100, tolerance=1e-8):
    """Unpenalized logistic GLM by IRLS; returns coefficients and log-lik."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    offset = np.asarray(offset, dtype=float)
    design = np.column_stack((np.ones(len(y)), x))
    beta = np.zeros(design.shape[1])
    beta[0] = fit_intercept_offset(y, offset)
    for _ in range(max_iter):
        eta = np.clip(offset + design @ beta, -35, 35)
        p = 1 / (1 + np.exp(-eta))
        w = np.maximum(p * (1 - p), 1e-9)
        score = design.T @ (y - p)
        information = (design.T * w) @ design
        try:
            step = np.linalg.solve(information, score)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(information, score, rcond=1e-10)[0]
        # Step-halving guarantees a non-decreasing likelihood.
        old_ll = float(np.sum(y * -np.logaddexp(0, -eta) + (1-y) * -np.logaddexp(0, eta)))
        scale = 1.0
        while scale > 1e-7:
            candidate = beta + scale * step
            e2 = np.clip(offset + design @ candidate, -35, 35)
            ll = float(np.sum(y * -np.logaddexp(0, -e2) + (1-y) * -np.logaddexp(0, e2)))
            if ll >= old_ll - 1e-10:
                beta = candidate
                break
            scale *= 0.5
        if scale <= 1e-7:
            return None
        if np.linalg.norm(scale * step) < tolerance:
            eta = np.clip(offset + design @ beta, -35, 35)
            ll = float(np.sum(y * -np.logaddexp(0, -eta) + (1-y) * -np.logaddexp(0, eta)))
            return beta, ll
    return None


def _bh_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return q
    order = valid[np.argsort(p[valid])]
    m = len(order)
    adjusted = p[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    q[order] = np.minimum(adjusted, 1.0)
    return q


def _validate_folds(folds, y, groups=None, name="CV"):
    folds = np.asarray(folds).reshape(-1)
    y = np.asarray(y).reshape(-1)
    if len(folds) != len(y) or not np.isfinite(folds.astype(float)).all():
        raise ValueError(f"{name} folds must be finite and aligned with y")
    if groups is not None:
        groups = np.asarray(groups).reshape(-1)
        for group in np.unique(groups):
            if len(np.unique(folds[groups == group])) != 1:
                raise ValueError(f"{name} folds split spatial block {group}")
    unique = np.unique(folds)
    if len(unique) < 3:
        raise ValueError(f"{name} requires at least three folds")
    for fold in unique:
        if len(np.unique(y[folds != fold])) != 2:
            raise ValueError(f"{name} training fold {fold} lacks an outcome class")
    return folds


def _calibrated_oof_score(y, score, folds):
    result = np.full(len(y), np.nan)
    for fold in np.unique(folds):
        train, valid = folds != fold, folds == fold
        intercept = fit_intercept_offset(y[train], score[train])
        z = np.clip(intercept + score[valid], -35, 35)
        result[valid] = 1 / (1 + np.exp(-z))
    return result


def _source_pathway_tests(x, y, feature_groups, source_beta,
                          alpha=0.05, pathway_prefix="HALLMARK_",
                          spatial_blocks=None, screening_mode="glm", seed=1,
                          spatial_coords=None, spatial_sections=None,
                          gp_inducing_per_section=24, gp_lengthscale=None):
    groups = [g for g in dict.fromkeys(feature_groups) if str(g).startswith(pathway_prefix)]
    gp_basis = (SpatialGPBasis.fit(spatial_coords, spatial_sections,
                                  gp_inducing_per_section, gp_lengthscale)
                if screening_mode == "spatial_gp_glmm" and groups else None)
    rows = []
    for source, beta in source_beta.items():
        for group in groups:
            idx = np.flatnonzero(np.asarray(feature_groups, dtype=object) == group)
            score = x[:, idx] @ beta[idx]
            p_value = np.nan
            draws = 0
            if screening_mode == "glm":
                reduced = _logistic_glm_with_offset(np.empty((len(y), 0)), y, score)
                full = _logistic_glm_with_offset(x[:, idx], y, score)
                if reduced is not None and full is not None:
                    lr = max(0.0, 2 * (full[1] - reduced[1]))
                    p_value = _gamma_q_integer_shape(idx.size / 2, lr / 2)
            elif screening_mode == "spatial_glmm":
                p_value, _, _ = glmm_lrt(y, score, x[:, idx], spatial_blocks)
            elif screening_mode == "spatial_gp_glmm":
                if spatial_coords is None:
                    raise ValueError("spatial GP screening requires target coordinates")
                p_value, _, _ = spatial_gp_glmm_lrt(
                    y, score, x[:, idx], spatial_coords, spatial_sections,
                    inducing_per_section=gp_inducing_per_section,
                    lengthscale=gp_lengthscale,
                    basis=gp_basis,
                )
            elif screening_mode == "spatial_glmm_permutation":
                # The conditional law fixes each block's case count. The block
                # intercept (fixed or random) cancels under the reduced GLMM.
                # A stable seed makes resumed runs and cross-fit folds repeatable.
                import hashlib
                key = f"{seed}:{source}:{group}".encode()
                local_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
                p_value, draws = conditional_block_permutation_p(
                    y, score, x[:, idx], spatial_blocks, local_seed,
                )
            else:
                raise ValueError(f"unknown screening mode: {screening_mode}")
            rows.append({"source": source, "group": group, "p": p_value,
                         "permutation_draws": draws,
                         "testable": bool(np.isfinite(p_value))})
    if not rows:
        return []
    q = _bh_adjust([row["p"] for row in rows])
    for row, q_value in zip(rows, q):
        row["q"] = float(q_value) if np.isfinite(q_value) else np.nan
        row["rejected"] = not np.isfinite(q_value) or q_value <= alpha
        row["oof_log_loss"] = float("inf")
    return rows


def _select_sources(x, y, feature_groups, source_beta, folds,
                    alpha=0.05, pathway_prefix="HALLMARK_",
                    spatial_blocks=None, screening_mode="glm", seed=1,
                    spatial_coords=None, spatial_sections=None,
                    gp_inducing_per_section=24, gp_lengthscale=None):
    folds = _validate_folds(folds, y)
    tests = _source_pathway_tests(x, y, feature_groups, source_beta, alpha,
                                  pathway_prefix, spatial_blocks, screening_mode, seed,
                                  spatial_coords, spatial_sections,
                                  gp_inducing_per_section, gp_lengthscale)
    baseline = _calibrated_oof_score(y, np.zeros(len(y)), folds)
    baseline_loss = bernoulli_log_loss(y, baseline)
    for row in tests:
        if row["rejected"]:
            continue
        idx = np.flatnonzero(np.asarray(feature_groups, dtype=object) == row["group"])
        score = x[:, idx] @ source_beta[row["source"]][idx]
        row["oof_log_loss"] = bernoulli_log_loss(y, _calibrated_oof_score(y, score, folds))
    selected = {}
    for group in dict.fromkeys(feature_groups):
        candidates = [row for row in tests if row["group"] == group and not row["rejected"]
                      and np.isfinite(row["oof_log_loss"]) and row["oof_log_loss"] < baseline_loss]
        selected[group] = min(candidates, key=lambda row: row["oof_log_loss"])["source"] if candidates else None
    return selected, tests, baseline_loss


def _source_offset(x, feature_groups, source_beta, selected):
    result = np.zeros(x.shape[0])
    group_array = np.asarray(feature_groups, dtype=object)
    for group, source in selected.items():
        if source is not None:
            idx = np.flatnonzero(group_array == group)
            result += x[:, idx] @ source_beta[source][idx]
    return result


def _candidate(x, y, x_new, feature_groups, source_beta, folds,
               alpha, lambda_rule, pathway_prefix, seed,
               spatial_blocks=None, screening_mode="glm",
               alpha_grid=(0, 0.25, 0.5, 0.75, 1), n_lambdas=40,
               final_model="glm", spatial_coords=None, new_coords=None,
               spatial_sections=None, new_sections=None,
               gp_inducing_per_section=24, gp_lengthscale=None,
               selection_cache=None, selection_key=None):
    cache_key = (screening_mode, selection_key)
    if selection_cache is not None and selection_key is not None and cache_key in selection_cache:
        selected, tests, baseline_loss = selection_cache[cache_key]
    else:
        selected, tests, baseline_loss = _select_sources(
            x, y, feature_groups, source_beta, folds, alpha, pathway_prefix,
            spatial_blocks, screening_mode, seed, spatial_coords, spatial_sections,
            gp_inducing_per_section, gp_lengthscale,
        )
        if selection_cache is not None and selection_key is not None:
            selection_cache[cache_key] = (selected, tests, baseline_loss)
    group_array = np.asarray(feature_groups, dtype=object)
    correction = np.flatnonzero(np.array([
        selected.get(group) is None for group in group_array
    ]))
    train_offset = _source_offset(x, feature_groups, source_beta, selected)
    new_offset = _source_offset(x_new, feature_groups, source_beta, selected)
    glm_fit = fit_elastic_net_offset(
        x[:, correction], y, train_offset, folds,
        alpha_grid=alpha_grid, lambda_rule=lambda_rule, n_lambdas=n_lambdas,
    )
    if final_model == "glm":
        fit = glm_fit
    elif final_model == "glmm":
        if spatial_blocks is None:
            raise ValueError("final GLMM requires target spatial blocks")
        fit = _refit_block_glmm(glm_fit, x[:, correction], y,
                                train_offset, spatial_blocks)
    elif final_model == "gp_glmm":
        if spatial_coords is None or new_coords is None:
            raise ValueError("spatial GP final model requires train and prediction coordinates")
        fit = _refit_gp_glmm(glm_fit, x[:, correction], y,
                            train_offset, spatial_coords, spatial_sections,
                            gp_inducing_per_section, gp_lengthscale)
    else:
        raise ValueError(f"unknown final model: {final_model}")
    probability = (fit.predict_probability(x_new[:, correction], new_coords,
                                           new_sections, new_offset)
                   if final_model == "gp_glmm" else
                   fit.predict_probability(x_new[:, correction], new_offset))
    return {
        "fit": fit,
        "probability": probability,
        "selected_sources": selected,
        "tests": tests,
        "correction_index": correction,
        "intercept_oof_log_loss": baseline_loss,
    }


def fit_source_pathway_filter(
    x_source, y_source, source_domain, source_folds,
    x_target, y_target, target_blocks, target_folds, x_test,
    feature_groups, alpha=0.05, lambda_rule="lambda.1se",
    gate_grid=None, seed=1, pathway_prefix="HALLMARK_",
    alpha_grid=(0, 0.25, 0.5, 0.75, 1), n_lambdas=40,
    screening_mode="glm", final_model="glm",
    target_coords=None, test_coords=None,
    target_sections=None, test_sections=None,
    gp_inducing_per_section=24, gp_lengthscale=None,
    shared_cache=None,
):
    """Fit source pathway models, filter/select per pathway, then final gate."""
    xs, ys = np.asarray(x_source, float), np.asarray(y_source, int).reshape(-1)
    xt, yt = np.asarray(x_target, float), np.asarray(y_target, int).reshape(-1)
    xv = np.asarray(x_test, float)
    domains = np.asarray(source_domain).reshape(-1)
    source_folds = np.asarray(source_folds).reshape(-1)
    target_blocks = np.asarray(target_blocks).reshape(-1)
    target_folds = _validate_folds(target_folds, yt, target_blocks, "Target")
    if target_coords is not None:
        target_coords = np.asarray(target_coords, dtype=float)
        if target_coords.shape != (len(yt), 2) or not np.isfinite(target_coords).all():
            raise ValueError("target coordinates must be a finite n_target by 2 matrix")
    if test_coords is not None:
        test_coords = np.asarray(test_coords, dtype=float)
        if test_coords.shape != (len(xv), 2) or not np.isfinite(test_coords).all():
            raise ValueError("test coordinates must be a finite n_test by 2 matrix")
    if screening_mode == "spatial_gp_glmm" and target_coords is None:
        raise ValueError("GP screening requires target coordinates")
    if final_model == "gp_glmm" and (target_coords is None or test_coords is None):
        raise ValueError("GP final model requires target and test coordinates")
    target_sections = (None if target_sections is None else np.asarray(target_sections).reshape(-1))
    test_sections = (None if test_sections is None else np.asarray(test_sections).reshape(-1))
    if target_sections is not None and len(target_sections) != len(yt):
        raise ValueError("target sections must align with target labels")
    if test_sections is not None and len(test_sections) != len(xv):
        raise ValueError("test sections must align with test features")
    groups = np.asarray(feature_groups, dtype=object).reshape(-1)
    if xs.ndim != 2 or xt.ndim != 2 or xv.ndim != 2:
        raise ValueError("source, target, and test features must be matrices")
    if xs.shape[1] != xt.shape[1] or xv.shape[1] != xt.shape[1] or len(groups) != xt.shape[1]:
        raise ValueError("feature dimensions and feature_groups must align")
    if len(ys) != len(xs) or len(domains) != len(xs) or len(source_folds) != len(xs):
        raise ValueError("source labels/domains/folds must align with source features")
    if len(target_blocks) != len(yt) or not np.isin(ys, [0, 1]).all() or not np.isin(yt, [0, 1]).all():
        raise ValueError("target/source labels must be complete and binary")
    if not all(np.isfinite(z).all() for z in (xs, xt, xv)):
        raise ValueError("features must be finite")

    source_cache = None if shared_cache is None else shared_cache.setdefault("source", {})
    if source_cache is not None and source_cache:
        source_fits, source_beta = source_cache["fits"], source_cache["beta"]
    else:
        source_fits, source_beta = {}, {}
        for source in dict.fromkeys(domains.tolist()):
            take = domains == source
            folds = _validate_folds(source_folds[take], ys[take], name=f"Source {source}")
            fit = fit_elastic_net(xs[take], ys[take], folds, alpha_grid=alpha_grid,
                                  lambda_rule=lambda_rule, n_lambdas=n_lambdas)
            source_fits[source] = fit
            source_beta[source] = fit.coefficients.copy()
        if source_cache is not None:
            source_cache.update(fits=source_fits, beta=source_beta)

    if gate_grid is None:
        gate_grid = np.linspace(0, 1, 51)
    gate_transfer_oof = np.full(len(yt), np.nan)
    gate_target_oof = np.full(len(yt), np.nan)
    gate_selections = {}
    for held in np.unique(target_folds):
        train, valid = target_folds != held, target_folds == held
        inner = make_group_folds(
            target_blocks[train], yt[train],
            seed=seed + int(held) * 1000,
        )
        candidate = _candidate(
            xt[train], yt[train], xt[valid], groups, source_beta, inner,
            alpha, lambda_rule, pathway_prefix, seed,
            target_blocks[train], screening_mode, alpha_grid, n_lambdas,
            final_model,
            spatial_coords=None if target_coords is None else target_coords[train],
            new_coords=None if target_coords is None else target_coords[valid],
            spatial_sections=None if target_sections is None else target_sections[train],
            new_sections=None if target_sections is None else target_sections[valid],
            gp_inducing_per_section=gp_inducing_per_section,
            gp_lengthscale=gp_lengthscale,
            selection_cache=None if shared_cache is None else shared_cache.setdefault("selection", {}),
            selection_key=f"oof_{held}",
        )
        gate_transfer_oof[valid] = candidate["probability"]
        gate_selections[str(held)] = candidate["selected_sources"]
        target_glm = fit_elastic_net(
            xt[train], yt[train], inner, alpha_grid=alpha_grid,
            lambda_rule=lambda_rule, n_lambdas=n_lambdas,
        )
        if final_model == "gp_glmm":
            target_fit = _refit_gp_glmm(
                target_glm, xt[train], yt[train], np.zeros(train.sum()),
                target_coords[train], None if target_sections is None else target_sections[train],
                gp_inducing_per_section, gp_lengthscale,
            )
            gate_target_oof[valid] = target_fit.predict_probability(
                xt[valid], target_coords[valid],
                None if target_sections is None else target_sections[valid],
            )
        else:
            target_fit = (target_glm if final_model == "glm" else _refit_block_glmm(
                target_glm, xt[train], yt[train], np.zeros(train.sum()),
                target_blocks[train],
            ))
            gate_target_oof[valid] = target_fit.predict_probability(xt[valid])
    if not np.isfinite(gate_transfer_oof).all() or not np.isfinite(gate_target_oof).all():
        raise RuntimeError("gate OOF predictions are incomplete")
    gate_losses = [bernoulli_log_loss(yt, (1-w)*gate_target_oof + w*gate_transfer_oof)
                   for w in gate_grid]
    gate_weight = float(gate_grid[int(np.argmin(gate_losses))])

    final = _candidate(
        xt, yt, xv, groups, source_beta, target_folds,
        alpha, lambda_rule, pathway_prefix, seed,
        target_blocks, screening_mode, alpha_grid, n_lambdas, final_model,
        spatial_coords=target_coords, new_coords=test_coords,
        spatial_sections=target_sections, new_sections=test_sections,
        gp_inducing_per_section=gp_inducing_per_section,
        gp_lengthscale=gp_lengthscale,
        selection_cache=None if shared_cache is None else shared_cache.setdefault("selection", {}),
        selection_key="final",
    )
    target_glm = fit_elastic_net(
        xt, yt, target_folds, alpha_grid=alpha_grid,
        lambda_rule=lambda_rule, n_lambdas=n_lambdas,
    )
    if final_model == "gp_glmm":
        target_fit = _refit_gp_glmm(
            target_glm, xt, yt, np.zeros(len(yt)), target_coords, target_sections,
            gp_inducing_per_section, gp_lengthscale,
        )
        target_probability = target_fit.predict_probability(xv, test_coords, test_sections)
    else:
        target_fit = (target_glm if final_model == "glm" else _refit_block_glmm(
            target_glm, xt, yt, np.zeros(len(yt)), target_blocks,
        ))
        target_probability = target_fit.predict_probability(xv)
    probability = (1 - gate_weight) * target_probability + gate_weight * final["probability"]
    return {
        "probability": probability,
        "raw_transfer_probability": final["probability"],
        "target_probability": target_probability,
        "gate_weight": gate_weight,
        "selected_sources": final["selected_sources"],
        "decisions": final["tests"],
        "source_fits": source_fits,
        "source_beta": source_beta,
        "fit": final["fit"],
        "target_fit": target_fit,
        "correction_index": final["correction_index"],
        "gate_transfer_oof": gate_transfer_oof,
        "gate_target_oof": gate_target_oof,
        "gate_selections": gate_selections,
        "intercept_oof_log_loss": final["intercept_oof_log_loss"],
    }
