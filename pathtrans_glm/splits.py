"""Spatial-group-preserving cross-validation utilities."""

from __future__ import annotations

import numpy as np


def make_group_folds(groups, y, n_folds: int = 5, seed: int = 1, attempts: int = 201):
    """Assign whole groups to folds, requiring both classes in every train set.

    The return value has one integer fold id per observation. No spatial group
    is split between folds. This ports the validity constraints of the current
    R helper; exact seeded assignments are not guaranteed to match R's RNG.
    """
    groups = np.asarray(groups).reshape(-1)
    y = np.asarray(y).reshape(-1)
    if len(groups) != len(y) or not len(y):
        raise ValueError("groups and y must be nonempty and have equal length")
    if np.any(~np.isin(y, [0, 1])):
        raise ValueError("y must contain only binary 0/1 labels")
    if any(value is None for value in groups):
        raise ValueError("groups cannot contain missing values")
    levels, inverse = np.unique(groups.astype(str), return_inverse=True)
    n_folds = min(int(n_folds), len(levels))
    if n_folds < 3:
        raise ValueError("at least three spatial groups are required for blocked CV")
    rng = np.random.default_rng(seed)
    for _ in range(attempts):
        assignment = np.tile(np.arange(n_folds), int(np.ceil(len(levels) / n_folds)))[:len(levels)]
        rng.shuffle(assignment)
        foldid = assignment[inverse]
        valid = True
        for fold in range(n_folds):
            train_y = y[foldid != fold]
            if len(np.unique(train_y)) != 2:
                valid = False
                break
        if valid:
            return foldid.astype(int)
    raise ValueError("unable to create valid spatially blocked CV folds")
