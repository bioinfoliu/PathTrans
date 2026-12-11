"""Coordinate-based spatial blocks and leakage-safe target split helpers."""

from __future__ import annotations

import numpy as np


def _kmeans(data, n_clusters, seed, n_init=30, max_iter=300):
    """Small deterministic k-means implementation for 2D spatial coordinates."""
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError("coordinates must be a finite 2D matrix")
    if not 1 <= n_clusters <= len(data):
        raise ValueError("n_clusters must be between 1 and number of coordinates")
    best = None
    best_inertia = np.inf
    for start in range(n_init):
        rng = np.random.default_rng(seed + start)
        centers = [data[rng.integers(len(data))]]
        # k-means++ initialization
        for _ in range(1, n_clusters):
            d2 = np.min(((data[:, None, :] - np.asarray(centers)[None, :, :]) ** 2).sum(axis=2), axis=1)
            if d2.sum() <= 0:
                centers.append(data[rng.integers(len(data))])
            else:
                centers.append(data[rng.choice(len(data), p=d2 / d2.sum())])
        centers = np.asarray(centers, dtype=float)
        labels = np.zeros(len(data), dtype=int)
        for _ in range(max_iter):
            distances = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = distances.argmin(axis=1)
            if np.array_equal(new_labels, labels) and _ > 0:
                break
            labels = new_labels
            for cluster in range(n_clusters):
                members = data[labels == cluster]
                if len(members):
                    centers[cluster] = members.mean(axis=0)
                else:
                    centers[cluster] = data[rng.integers(len(data))]
        inertia = float(((data - centers[labels]) ** 2).sum())
        if inertia < best_inertia:
            best_inertia, best = inertia, labels.copy()
    return best


def assign_spatial_blocks(data, sample_column="sample_id", x_column="coord_x",
                          y_column="coord_y", block_count=0, seed=20260827,
                          n_init=30):
    """Assign within-section coordinate k-means block IDs, never using labels."""
    if sample_column not in data or x_column not in data or y_column not in data:
        raise ValueError("sample and coordinate columns are required")
    result = data.copy()
    result["spatial_block"] = ""
    for sample in result[sample_column].drop_duplicates():
        mask = result[sample_column] == sample
        coords = result.loc[mask, [x_column, y_column]].to_numpy(dtype=float)
        if block_count > 0:
            k = min(int(block_count), len(coords) // 20)
        else:
            k = min(12, max(5, len(coords) // 300))
        if k < 3:
            raise ValueError(f"sample {sample} has too few spots for spatial block CV")
        center = coords.mean(axis=0)
        scale = coords.std(axis=0, ddof=1)
        scale[~np.isfinite(scale) | (scale < 1e-12)] = 1
        standardized = (coords - center) / scale
        labels = _kmeans(standardized, k, seed + sum(map(ord, str(sample))), n_init)
        result.loc[mask, "spatial_block"] = [f"{sample}_{i + 1}" for i in labels]
    return result


def split_target(data, target_fraction, seed, min_class_spatial_blocks=1,
                 test_block_fraction=0.30, min_test_class_count=1):
    """Hold out whole spatial blocks, then sample labeled target-training spots.

    The returned target pool is fully annotated but only ``train`` is meant to
    be exposed to fitting/tuning. ``test`` is returned separately for scoring.
    """
    if not 0 < target_fraction < 1:
        raise ValueError("target_fraction must be in (0, 1)")
    required = {"spatial_block", "y"}
    if not required.issubset(data.columns):
        raise ValueError("data must contain spatial_block and binary y columns")
    if not np.isin(data["y"], [0, 1]).all():
        raise ValueError("y must be complete and binary")
    blocks = data["spatial_block"].drop_duplicates().to_numpy()
    n_test = max(2, int(np.ceil(test_block_fraction * len(blocks))))
    rng = np.random.default_rng(seed)
    for attempt in range(101):
        test_blocks = rng.choice(blocks, n_test, replace=False)
        test_mask = data["spatial_block"].isin(test_blocks)
        test, pool = data.loc[test_mask], data.loc[~test_mask]
        test_counts = test.y.value_counts()
        if (set(test.y.unique()) != {0, 1} or set(pool.y.unique()) != {0, 1}
                or min(test_counts.get(0, 0), test_counts.get(1, 0)) < min_test_class_count):
            continue
        blocks_per_class = pool.groupby("y")["spatial_block"].nunique()
        if len(blocks_per_class) != 2 or (blocks_per_class < min_class_spatial_blocks).any():
            continue
        break
    else:
        raise ValueError("could not create valid class-containing spatial train/test split")

    n_train = min(len(pool), max(60, int(np.floor(target_fraction * len(data)))))
    chosen = []
    class_counts = pool.y.value_counts().sort_index()
    requested = np.minimum(class_counts.to_numpy(), np.maximum(
        30, np.rint(n_train * class_counts.to_numpy() / class_counts.sum()).astype(int)))
    sample_rng = np.random.default_rng(seed + attempt + 1000)
    for label, n_take in zip(class_counts.index, requested):
        class_pool = pool.loc[pool.y == label]
        n_take = int(n_take)
        if min_class_spatial_blocks == 1:
            picked = sample_rng.choice(class_pool.index.to_numpy(), min(n_take, len(class_pool)), replace=False)
        else:
            class_blocks = class_pool.spatial_block.drop_duplicates().to_numpy()
            anchors = sample_rng.choice(class_blocks, min(min_class_spatial_blocks, len(class_blocks)), replace=False)
            anchor_rows = class_pool.loc[class_pool.spatial_block.isin(anchors)]
            mandatory = sample_rng.choice(anchor_rows.index.to_numpy(), len(anchors), replace=False)
            remainder = class_pool.drop(index=mandatory)
            n_more = min(n_take - len(mandatory), len(remainder))
            extras = sample_rng.choice(remainder.index.to_numpy(), n_more, replace=False) if n_more else np.array([], dtype=int)
            picked = np.concatenate([mandatory, extras])
        chosen.extend(picked.tolist())
    train = pool.loc[chosen].copy()
    return {
        "train": train,
        "test": test.copy(),
        "pool": pool.copy(),
        "n_total_blocks": len(blocks),
        "n_test_blocks": len(test_blocks),
        "test_block_ids": ";".join(sorted(map(str, test_blocks))),
        "split_attempt": attempt,
        "split_seed": int(seed + attempt),
        "buffer_applied": False,
        "buffer_distance": 0,
        "min_class_spatial_blocks": min_class_spatial_blocks,
    }
