"""Binary prediction metrics kept dependency-light for reproducible audits."""

from __future__ import annotations

import numpy as np


def _validated_binary_inputs(y, probability):
    y = np.asarray(y, dtype=float).reshape(-1)
    p = np.asarray(probability, dtype=float).reshape(-1)
    if len(y) != len(p):
        raise ValueError("y and probability must have the same length")
    keep = np.isfinite(y) & np.isfinite(p)
    y, p = y[keep], p[keep]
    if not len(y):
        raise ValueError("no finite observations to evaluate")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y must contain only binary 0/1 labels")
    return y.astype(int), np.clip(p, 1e-8, 1 - 1e-8)


def bernoulli_log_loss(y, probability) -> float:
    """Mean Bernoulli negative log likelihood (smaller is better)."""
    y, p = _validated_binary_inputs(y, probability)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def _calibration_intercept_slope(y, probability):
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    logits = np.log(probability) - np.log1p(-probability)
    design = np.column_stack((np.ones(len(y)), logits))
    beta = np.array([0.0, 1.0])
    for _ in range(100):
        eta = np.clip(design @ beta, -35, 35)
        fitted = 1 / (1 + np.exp(-eta))
        weights = np.maximum(fitted * (1 - fitted), 1e-9)
        information = (design.T * weights) @ design
        score = design.T @ (y - fitted)
        try:
            step = np.linalg.solve(information, score)
        except np.linalg.LinAlgError:
            return float("nan"), float("nan")
        beta += step
        if not np.isfinite(beta).all():
            return float("nan"), float("nan")
        if np.linalg.norm(step) < 1e-8:
            return float(beta[0]), float(beta[1])
    return float("nan"), float("nan")


def binary_metrics(y, probability, threshold: float = 0.5) -> dict[str, float | int]:
    """Return AUROC, AUPRC, calibration, and thresholded binary metrics.

    AUROC and average precision are implemented directly so that these basic
    diagnostics do not depend on sklearn at runtime. Tied scores receive
    average ranks, matching the Mann--Whitney definition of AUROC.
    """
    y, p = _validated_binary_inputs(y, probability)
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one")
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)

    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=float)
    sorted_p = p[order]
    start = 0
    while start < len(p):
        end = start + 1
        while end < len(p) and sorted_p[end] == sorted_p[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    auroc = (
        float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
        if n_pos and n_neg else float("nan")
    )

    descending = np.argsort(-p, kind="mergesort")
    ys = y[descending]
    precision_at = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    auprc = float(precision_at[ys == 1].mean()) if n_pos else float("nan")

    pred = p >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    tn = int(np.sum(~pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    recall = tp / n_pos if n_pos else float("nan")
    specificity = tn / n_neg if n_neg else float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")
    f1_pos = 2 * precision * recall / (precision + recall) if np.isfinite(precision) and precision + recall else 0.0
    neg_precision = tn / (tn + fn) if tn + fn else float("nan")
    f1_neg = 2 * neg_precision * specificity / (neg_precision + specificity) if np.isfinite(neg_precision) and neg_precision + specificity else 0.0
    macro_f1 = float(np.nanmean([f1_pos, f1_neg]))

    # Equal-frequency bins are defined by sorted ranks, as in the existing R
    # benchmark, so ties do not create empty bins.
    n_bins = min(10, max(2, len(y) // 20))
    bin_id = np.minimum(n_bins - 1, (ranks / len(y) * n_bins).astype(int))
    ece = sum(
        np.sum(bin_id == b) / len(y)
        * abs(p[bin_id == b].mean() - y[bin_id == b].mean())
        for b in np.unique(bin_id)
    )
    calibration_intercept, calibration_slope = _calibration_intercept_slope(y, p)
    return {
        "n_test": len(y), "prevalence": float(y.mean()), "threshold": float(threshold),
        "auroc": auroc, "auprc": auprc,
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": bernoulli_log_loss(y, p),
        "precision": float(precision), "recall": float(recall),
        "sensitivity": float(recall), "specificity": float(specificity),
        "macro_f1": macro_f1,
        "balanced_accuracy": float(np.nanmean([recall, specificity])),
        "calibration_intercept": calibration_intercept,
        "calibration_slope": calibration_slope,
        "expected_calibration_error": float(ece),
    }
