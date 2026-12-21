"""Target-training-only convex gate for target, selective, and pooled branches."""

from __future__ import annotations

import numpy as np

from .metrics import bernoulli_log_loss


def fit_three_branch_gate(y, target_oof, selective_oof, pooled_oof, step=0.05,
                          task_type="classification"):
    """Choose simplex weights by spatial-fold out-of-fold loss.

    Inputs must contain one prediction per labeled target spot. The caller is
    responsible for constructing each branch without that spot's label.
    """
    if task_type not in {"classification", "regression"}:
        raise ValueError("task_type must be classification or regression")
    y = np.asarray(y, dtype=int if task_type == "classification" else float).reshape(-1)
    branches = np.column_stack([target_oof, selective_oof, pooled_oof]).astype(float)
    if branches.shape != (len(y), 3) or not np.isfinite(branches).all():
        raise ValueError("three complete finite target-training OOF branches are required")
    if step <= 0 or step > 1 or not np.isclose(1 / step, round(1 / step)):
        raise ValueError("step must divide 1 exactly")
    resolution = int(round(1 / step))
    def loss(prediction):
        if task_type == "classification":
            return bernoulli_log_loss(y, prediction)
        return float(np.mean((y - prediction) ** 2))

    best = None
    for target_units in range(resolution + 1):
        for selective_units in range(resolution - target_units + 1):
            pooled_units = resolution - target_units - selective_units
            weights = np.array([target_units, selective_units, pooled_units], float) / resolution
            candidate_loss = loss(branches @ weights)
            # Deterministic tie-break: prefer the simpler full-pooling branch.
            key = (candidate_loss, -pooled_units, -target_units, -selective_units)
            if best is None or key < best[0]:
                best = (key, weights)
    weights = best[1]
    return {
        "weights": weights,
        "loss_name": "log_loss" if task_type == "classification" else "mse",
        "oof_loss": float(best[0][0]),
        "target_oof_loss": loss(branches[:, 0]),
        "selective_oof_loss": loss(branches[:, 1]),
        "pooled_oof_loss": loss(branches[:, 2]),
        "oof_log_loss": float(best[0][0]),
        "target_oof_log_loss": loss(branches[:, 0]),
        "selective_oof_log_loss": loss(branches[:, 1]),
        "pooled_oof_log_loss": loss(branches[:, 2]),
        "oof_prediction": branches @ weights,
    }
