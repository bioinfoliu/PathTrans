"""Gaussian PathTrans counterpart for a continuous, partially observed target gene.

The pathway screen, source coefficients, correction features, and gate rule are
the same in the nonspatial ablation and GP-LMM candidate. Each variant retunes
its gate from target-training out-of-fold predictions after fitting its own
fixed-effect or coordinate-dependent random-effect model.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .pathway_transfer import _bh_adjust
from .regularized_gp import fit_gaussian_elastic_net
from .spatial_gp import (SpatialGPBasis, fit_linear_baseline, fit_ridge_baseline,
                         fit_spatial_gp_lmm, spatial_gp_lmm_lrt)


def _mse(y, prediction):
    return float(np.mean((np.asarray(y) - np.asarray(prediction)) ** 2))


@dataclass
class GaussianRidgeGPFit:
    fixed: object
    spatial_fit: object

    @property
    def gp_sd(self):
        return self.spatial_fit.gp_sd

    @property
    def ridge_lambda(self):
        return self.fixed.ridge_lambda

    def predict(self, x, coords, sections=None):
        return self.fixed.predict(x) + self.spatial_fit.predict(
            np.empty((len(x), 0)), coords, sections)


def _fit_offset(x, y, offset, folds, coords=None, sections=None, spatial=False,
                inducing_per_section=24, lengthscale=None, n_lambdas=40):
    residual = np.asarray(y, float) - np.asarray(offset, float)
    fixed = fit_gaussian_elastic_net(x, residual, folds, n_lambdas=n_lambdas)
    if spatial:
        gp = fit_spatial_gp_lmm(np.empty((len(y), 0)),
                                residual - fixed.predict(x), coords, sections,
                                inducing_per_section=inducing_per_section,
                                lengthscale=lengthscale)
        return GaussianRidgeGPFit(fixed, gp)
    return fixed


def _predict_offset(fit, x, offset, coords=None, sections=None, spatial=False):
    value = fit.predict(x, coords, sections) if spatial else fit.predict(x)
    return np.asarray(offset, float) + value


def _screen(x, y, groups, source_beta, folds, alpha, pathway_prefix,
            coords, sections, inducing_per_section, lengthscale):
    """Screen source effects with GP-LMM likelihood-ratio tests."""
    groups = np.asarray(groups, dtype=object)
    unique = list(dict.fromkeys(groups.tolist()))
    pathway_groups = [g for g in unique if str(g).startswith(pathway_prefix)]
    rows = []
    n = len(y)
    basis = SpatialGPBasis.fit(coords, sections, inducing_per_section, lengthscale)

    for source, beta in source_beta.items():
        for group in pathway_groups:
            idx = np.flatnonzero(groups == group)
            offset = x[:, idx] @ beta[idx]
            p_value, statistic, null_gp_sd = spatial_gp_lmm_lrt(
                y, offset, x[:, idx], coords, sections,
                inducing_per_section=inducing_per_section,
                lengthscale=lengthscale, basis=basis,
            )
            rows.append({"source": str(source), "group": str(group), "p": p_value,
                         "lrt_statistic": statistic, "null_gp_sd": null_gp_sd})
    q_values = _bh_adjust([row["p"] for row in rows]) if rows else []
    baseline_oof = np.empty(n)
    for fold in np.unique(folds):
        train, held = folds != fold, folds == fold
        baseline_oof[held] = np.mean(y[train])
    baseline_mse = _mse(y, baseline_oof)
    for row, q in zip(rows, q_values):
        row["q"] = float(q) if np.isfinite(q) else float("nan")
        row["rejected"] = not np.isfinite(q) or q <= alpha
        row["oof_mse"] = float("inf")
        if row["rejected"]:
            continue
        idx = np.flatnonzero(groups == row["group"])
        score = x[:, idx] @ source_beta[row["source"]][idx]
        oof = np.empty(n)
        for fold in np.unique(folds):
            train, held = folds != fold, folds == fold
            oof[held] = np.mean(y[train] - score[train]) + score[held]
        row["oof_mse"] = _mse(y, oof)
    selected = {}
    for group in unique:
        candidates = [row for row in rows if row["group"] == group
                      and not row["rejected"] and row["oof_mse"] < baseline_mse]
        selected[group] = min(candidates, key=lambda row: row["oof_mse"])["source"] if candidates else None
    return selected, rows


def _offset(x, groups, source_beta, selected):
    result = np.zeros(len(x))
    groups = np.asarray(groups, dtype=object)
    for group, source in selected.items():
        if source is not None:
            idx = np.flatnonzero(groups == group)
            result += x[:, idx] @ source_beta[source][idx]
    return result


def fit_pathtrans_gaussian(x_source, y_source, source_domain,
                           x_target, y_target, x_test, feature_groups,
                           target_folds, target_coords, test_coords,
                           target_sections=None, test_sections=None,
                           *, spatial=False, alpha=.05,
                           pathway_prefix="HALLMARK_", inducing_per_section=24,
                           lengthscale=None, n_lambdas=40):
    """Source pathway transfer plus an LM or spatial GP-LMM target correction.

    Every target-dependent decision, including the gate, uses target training
    labels only. Cross-fitting uses the supplied whole-spatial-block folds.
    """
    xs, xt, xv = (np.asarray(a, float) for a in (x_source, x_target, x_test))
    ys, yt = np.asarray(y_source, float), np.asarray(y_target, float)
    domains, folds = np.asarray(source_domain).astype(str), np.asarray(target_folds)
    coords, new_coords = np.asarray(target_coords, float), np.asarray(test_coords, float)
    sections = np.zeros(len(yt), dtype=str) if target_sections is None else np.asarray(target_sections).astype(str)
    new_sections = np.zeros(len(xv), dtype=str) if test_sections is None else np.asarray(test_sections).astype(str)
    groups = np.asarray(feature_groups, dtype=object)
    if (xs.ndim != 2 or xt.ndim != 2 or xv.ndim != 2 or
            xs.shape[1] != xt.shape[1] or xt.shape[1] != xv.shape[1] or
            len(groups) != xt.shape[1] or len(ys) != len(xs) or
            len(yt) != len(xt) or len(domains) != len(xs) or
            len(folds) != len(yt) or coords.shape != (len(yt), 2) or
            new_coords.shape != (len(xv), 2) or len(sections) != len(yt) or
            len(new_sections) != len(xv)):
        raise ValueError("source, target, groups, folds, coordinates and sections must align")
    if len(np.unique(folds)) < 3 or not all(np.isfinite(a).all() for a in (xs, xt, xv, ys, yt, coords, new_coords)):
        raise ValueError("three finite target folds and finite inputs are required")
    source_beta = {domain: fit_linear_baseline(xs[domains == domain], ys[domains == domain]).coefficients
                   for domain in dict.fromkeys(domains)}

    def candidate(train, test, inner_folds):
        selected, tests = _screen(xt[train], yt[train], groups, source_beta,
            inner_folds, alpha, pathway_prefix, coords[train], sections[train],
            inducing_per_section, lengthscale)
        correction = np.flatnonzero([selected[group] is None for group in groups])
        train_offset = _offset(xt[train], groups, source_beta, selected)
        test_offset = _offset(xt[test], groups, source_beta, selected)
        fit = _fit_offset(xt[train][:, correction], yt[train], train_offset,
                          inner_folds,
                          coords[train], sections[train], spatial,
                          inducing_per_section, lengthscale, n_lambdas)
        prediction = _predict_offset(fit, xt[test][:, correction], test_offset,
                                     coords[test], sections[test], spatial)
        return prediction, selected, tests, fit

    def subset_folds(train, outer_fold):
        # Reuse whole-block assignments where at least three folds remain.
        remaining = folds[train]
        if len(np.unique(remaining)) < 3:
            raise ValueError(f"outer fold {outer_fold} leaves fewer than three inner spatial folds")
        return remaining

    oof_transfer, oof_target = np.full(len(yt), np.nan), np.full(len(yt), np.nan)
    for fold in np.unique(folds):
        train, held = folds != fold, folds == fold
        oof_transfer[held], _, _, _ = candidate(train, held, subset_folds(train, fold))
        baseline = _fit_offset(xt[train], yt[train], np.zeros(train.sum()),
                               folds[train],
                               coords[train], sections[train], spatial,
                               inducing_per_section, lengthscale, n_lambdas)
        oof_target[held] = _predict_offset(baseline, xt[held], np.zeros(held.sum()),
                                           coords[held], sections[held], spatial)
    gate_grid = np.linspace(0, 1, 21)
    gate_losses = [_mse(yt, (1 - weight) * oof_target + weight * oof_transfer)
                   for weight in gate_grid]
    gate_weight = float(gate_grid[int(np.argmin(gate_losses))])
    selected, tests = _screen(xt, yt, groups, source_beta, folds, alpha,
                              pathway_prefix, coords, sections,
                              inducing_per_section, lengthscale)
    correction = np.flatnonzero([selected[group] is None for group in groups])
    train_offset = _offset(xt, groups, source_beta, selected)
    test_offset = _offset(xv, groups, source_beta, selected)
    transfer_fit = _fit_offset(xt[:, correction], yt, train_offset, folds, coords, sections,
                               spatial, inducing_per_section, lengthscale, n_lambdas)
    transfer_prediction = _predict_offset(transfer_fit, xv[:, correction], test_offset,
                                          new_coords, new_sections, spatial)
    target_fit = _fit_offset(xt, yt, np.zeros(len(yt)), folds, coords, sections, spatial,
                             inducing_per_section, lengthscale, n_lambdas)
    target_prediction = _predict_offset(target_fit, xv, np.zeros(len(xv)),
                                        new_coords, new_sections, spatial)
    return {"prediction": (1 - gate_weight) * target_prediction + gate_weight * transfer_prediction,
            "target_prediction": target_prediction,
            "transfer_prediction": transfer_prediction,
            "gate_target_oof": oof_target,
            "gate_transfer_oof": oof_transfer,
            "gate_weight": gate_weight, "selected_sources": selected,
            "screen_tests": tests, "fit": transfer_fit,
            "oof_mse": min(gate_losses), "target_oof_mse": _mse(yt, oof_target),
            "transfer_ridge_lambda": transfer_fit.ridge_lambda,
            "target_ridge_lambda": target_fit.ridge_lambda}
