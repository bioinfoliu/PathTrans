"""Leakage-aware feature scaling, split-specific residual PCA, and grouping."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.utils.extmath import randomized_svd


def add_residual_pcs(source, train, test, residual_features,
                     variance_threshold=0.90, max_components=10):
    """Fit residual-gene PCA on source + labeled target train; project test.

    The number of retained PCs is ``min(K_90%, max_components)``. Only the
    leading ``max_components`` singular values are needed to make that choice;
    a full SVD of the entire residual-gene matrix is prohibitively expensive.
    If 90% variance is not reached by the cap, ``pc_count_90`` is unknown and
    ``pc_count_90_exceeds_cap`` records that fact. Outer-test spots never
    contribute to the center, scale, or PCA loadings.
    """
    residual_features = list(residual_features)
    for name, frame in (("source", source), ("train", train), ("test", test)):
        missing = set(residual_features) - set(frame.columns)
        if missing:
            raise ValueError(f"{name} lacks residual features: {sorted(missing)[:5]}")
    if not residual_features:
        raise ValueError("no residual gene features supplied for PCA")
    fitting = pd.concat([source[residual_features], train[residual_features]],
                        ignore_index=True).to_numpy(dtype=np.float32)
    if fitting.shape[0] < 2 or not np.isfinite(fitting).all():
        raise ValueError("PCA fitting matrix must be finite with at least two observations")
    center = fitting.mean(axis=0)
    spread = fitting.std(axis=0, ddof=1)
    keep = np.isfinite(spread) & (spread >= 1e-8)
    if not keep.any():
        raise ValueError("no variable residual genes for PCA")
    scaled_fit = (fitting[:, keep] - center[keep]) / spread[keep]
    component_limit = min(int(max_components), scaled_fit.shape[0] - 1,
                          scaled_fit.shape[1])
    if component_limit < 1:
        raise ValueError("PCA requires at least two fitted spots and one variable gene")
    if min(scaled_fit.shape) <= 50:
        _, singular, vt = np.linalg.svd(scaled_fit, full_matrices=False)
        singular, vt = singular[:component_limit], vt[:component_limit]
    else:
        _, singular, vt = randomized_svd(
            scaled_fit, n_components=component_limit, n_iter=6, random_state=0,
        )
    variance = singular.astype(float)**2
    total_variance = float(np.einsum("ij,ij->", scaled_fit, scaled_fit,
                                     dtype=np.float64, optimize=True))
    if total_variance <= 0:
        raise ValueError("residual PCA has zero total variance")
    cumulative = np.cumsum(variance) / total_variance
    exceeds_cap = bool(cumulative[-1] < variance_threshold)
    k90 = None if exceeds_cap else int(np.searchsorted(cumulative, variance_threshold, side="left") + 1)
    n_components = component_limit if exceeds_cap else k90
    if n_components < 1:
        raise ValueError("PCA selected zero components")
    rotation = vt[:n_components].T

    def project(frame):
        matrix = frame[residual_features].to_numpy(float)[:, keep]
        values = ((matrix - center[keep]) / spread[keep]) @ rotation
        return pd.DataFrame(values, index=frame.index,
                            columns=[f"rna_residual_pc{i+1}" for i in range(n_components)])

    # The raw residual-gene matrix is only an input to PCA; keep the resulting
    # PCs, not thousands of unused genes, in downstream model-fitting frames.
    outputs = [frame.drop(columns=residual_features).copy() for frame in (source, train, test)]
    for output, original in zip(outputs, (source, train, test)):
        pcs = project(original)
        for column in pcs:
            output[column] = pcs[column]
    return {
        "source": outputs[0], "train": outputs[1], "test": outputs[2],
        "pc_features": [f"rna_residual_pc{i+1}" for i in range(n_components)],
        "pc_count_90": k90,
        "pc_count_90_exceeds_cap": exceeds_cap,
        "pc_variance_explained": float(variance[:n_components].sum() / total_variance),
        "n_residual_genes_used": int(keep.sum()),
    }


def standardize_case(source, train, test, base_features,
                     feature_set_name="multiomics", pathway_names=(),
                     include_interactions=True):
    """Scale base features on target-train only and make pathway interactions."""
    source, train, test = source.copy(), train.copy(), test.copy()
    kept = []
    scaling_parameters = []
    feature_manifest = []
    for feature in base_features:
        # A feature may be measured in the target section but absent from a
        # source section (or vice versa). Do not let target-only scaling keep
        # such a feature: pooled/transfer models require finite values in all
        # three partitions. Record the exclusion in the per-split manifest.
        if not all(np.isfinite(frame[feature].to_numpy(dtype=float)).all()
                   for frame in (source, train, test)):
            scaling_parameters.append({
                "feature": feature, "center": float("nan"),
                "scale": float("nan"), "used": False,
                "reason": "non_finite_in_source_target_train_or_test",
            })
            continue
        center = float(train[feature].mean())
        spread = float(train[feature].std(ddof=1))
        if not np.isfinite(spread) or spread < 1e-8:
            scaling_parameters.append({"feature": feature, "center": center,
                                       "scale": spread, "used": False,
                                       "reason": "constant_or_invalid_in_target_train"})
            continue
        for frame in (source, train, test):
            frame[feature] = (frame[feature] - center) / spread
        kept.append(feature)
        scaling_parameters.append({"feature": feature, "center": center,
                                   "scale": spread, "used": True,
                                   "reason": "z_score_target_train_only"})
        if feature.startswith("rna_"):
            modality = "rna"
        elif feature.startswith("protein_"):
            modality = "protein"
        elif feature.startswith("pathway_protein_"):
            modality = "pathway_protein"
        else:
            modality = "other"
        feature_manifest.append({"feature": feature, "modality": modality,
                                 "feature_type": "measured_base_feature"})
    if feature_set_name == "multiomics" and include_interactions:
        for pathway in pathway_names:
            rna = f"rna_{pathway}"
            protein = f"pathway_protein_{pathway}"
            if rna not in kept or protein not in kept:
                continue
            interaction = f"interaction_{pathway}"
            for frame in (source, train, test):
                frame[interaction] = frame[rna] * frame[protein]
            center = float(train[interaction].mean())
            spread = float(train[interaction].std(ddof=1))
            if np.isfinite(spread) and spread >= 1e-8:
                for frame in (source, train, test):
                    frame[interaction] = (frame[interaction] - center) / spread
                kept.append(interaction)
                scaling_parameters.append({"feature": interaction, "center": center,
                                           "scale": spread, "used": True,
                                           "reason": "z_score_product_of_standardized_rna_and_pathway_protein"})
                feature_manifest.append({"feature": interaction, "modality": "rna_x_protein",
                                         "feature_type": "pathway_interaction",
                                         "formula": f"z(rna_{pathway}) * z(pathway_protein_{pathway})"})
            else:
                scaling_parameters.append({"feature": interaction, "center": center,
                                           "scale": spread, "used": False,
                                           "reason": "constant_or_invalid_interaction_in_target_train"})
    return {"source": source, "train": train, "test": test, "features": kept,
            "scaling_parameters": scaling_parameters,
            "feature_manifest": feature_manifest}


def feature_group_labels(features, pathway_prefix="HALLMARK_"):
    """Map each model feature to the pathway/module used by source selection."""
    labels = []
    for feature in features:
        if feature.startswith(f"rna_{pathway_prefix}"):
            group = feature.removeprefix("rna_")
        elif feature.startswith(f"pathway_protein_{pathway_prefix}"):
            group = feature.removeprefix("pathway_protein_")
        elif feature.startswith(f"interaction_{pathway_prefix}"):
            group = feature.removeprefix("interaction_")
        elif feature.startswith("rna_residual_pc"):
            group = f"residual_{feature.removeprefix('rna_')}"
        elif feature.startswith("protein_"):
            group = f"protein_{feature.removeprefix('protein_')}"
        else:
            group = feature
        labels.append(group)
    return labels
