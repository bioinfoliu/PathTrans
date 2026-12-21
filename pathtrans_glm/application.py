"""Fit PathTrans on user-supplied pathway features and predict target spots."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import feature_group_labels, standardize_case
from .gaussian_transfer import fit_pathtrans_gaussian
from .pathway_transfer import fit_source_pathway_filter
from .spatial import assign_spatial_blocks
from .spatial_gp import fit_spatial_gp_glmm, fit_spatial_gp_lmm
from .regularized_gp import fit_regularized_pooled
from .splits import make_group_folds
from .three_branch_gate import fit_three_branch_gate


def _pooled_oof(source, train, xs, xt, yt, folds, task_type, inducing, n_lambdas):
    output = np.full(len(train), np.nan)
    source_coords = source[["coord_x", "coord_y"]].to_numpy(float)
    target_coords = train[["coord_x", "coord_y"]].to_numpy(float)
    source_sections = source.sample_id.to_numpy(str)
    target_sections = train.sample_id.to_numpy(str)
    ys = source.label.to_numpy(int if task_type == "classification" else float)
    for fold in np.unique(folds):
        fit = folds != fold
        held = ~fit
        x = np.vstack([xs, xt[fit]])
        y = np.concatenate([ys, yt[fit]])
        coords = np.vstack([source_coords, target_coords[fit]])
        sections = np.concatenate([source_sections, target_sections[fit]])
        model = fit_regularized_pooled(x, y, coords, sections,
            binary=task_type == "classification", inducing_per_section=inducing,
            n_lambdas=n_lambdas)
        if task_type == "classification":
            output[held] = model.predict_probability(xt[held], target_coords[held], target_sections[held])
        else:
            output[held] = model.predict(xt[held], target_coords[held], target_sections[held])
    if not np.isfinite(output).all():
        raise RuntimeError("pooled out-of-fold predictions are incomplete")
    return output


def fit_predict(
    features: pd.DataFrame, sources: list[str], target: str,
    *, task_type: str = "classification", seed: int = 20260827,
    inducing_per_section: int = 24, screening_mode: str = "spatial_gp_glmm",
    n_lambdas: int = 40, pathway_prefix: str = "PATH_", include_interactions: bool = True,
) -> dict:
    """Predict *unlabeled* target spots using labeled sources and target spots.

    Inputs must be produced by ``build_pathway_features`` or follow the same
    column convention. The full target's coordinates are used only to define
    geometry-based blocks; its missing labels never enter training or tuning.
    """
    if task_type not in {"classification", "regression"}:
        raise ValueError("task_type must be classification or regression")
    if not sources or len(sources) != len(set(sources)) or target in sources:
        raise ValueError("supply distinct sources and a different target")
    if inducing_per_section < 1 or n_lambdas < 2:
        raise ValueError("inducing_per_section >= 1 and n_lambdas >= 2 are required")
    frame = features.loc[features.sample_id.isin([*sources, target])].copy()
    missing = set([*sources, target]) - set(frame.sample_id)
    if missing:
        raise ValueError(f"unknown section IDs: {sorted(missing)}")
    frame = assign_spatial_blocks(frame, seed=seed)
    source = frame.loc[frame.sample_id.isin(sources)].copy()
    target_frame = frame.loc[frame.sample_id.eq(target)].copy()
    if source.label.isna().any():
        raise ValueError("every source spot needs a label")
    train = target_frame.loc[target_frame.label.notna()].copy()
    predict = target_frame.loc[target_frame.label.isna()].copy()
    if train.empty or predict.empty:
        raise ValueError("target needs both labeled training spots and unlabeled prediction spots")
    if train.spatial_block.nunique() < 5:
        raise ValueError("labeled target spots must span at least five spatial blocks")
    if task_type == "classification":
        for name, section in [(s, source.loc[source.sample_id.eq(s)]) for s in sources] + [(target, train)]:
            if set(section.label.unique()) != {0.0, 1.0}:
                raise ValueError(f"{name} needs binary 0/1 labels with both classes")
    else:
        if len(train) < 5:
            raise ValueError("regression needs at least five labeled target spots")
        if screening_mode != "spatial_gp_glmm":
            raise ValueError("regression currently uses spatial GP screening")

    rna = sorted(c for c in frame if c.startswith(f"rna_{pathway_prefix}"))
    protein = sorted(c for c in frame if c.startswith(f"pathway_protein_{pathway_prefix}"))
    if not rna or not protein:
        raise ValueError("at least one RNA and one matched protein pathway score are required")
    standardized = standardize_case(source, train, predict, rna + protein,
                                    "multiomics", [c.removeprefix("rna_") for c in rna],
                                    include_interactions=include_interactions)
    source, train, predict = (standardized[k] for k in ("source", "train", "test"))
    columns = standardized["features"]
    if not columns:
        raise ValueError("all pathway features were constant or invalid in target training")
    groups = feature_group_labels(columns, pathway_prefix)
    xs, xt, xv = (part[columns].to_numpy(float) for part in (source, train, predict))
    ys = source.label.to_numpy(int if task_type == "classification" else float)
    yt = train.label.to_numpy(int if task_type == "classification" else float)
    coords_s = source[["coord_x", "coord_y"]].to_numpy(float)
    coords_t = train[["coord_x", "coord_y"]].to_numpy(float)
    coords_v = predict[["coord_x", "coord_y"]].to_numpy(float)
    sections_s, sections_t, sections_v = (part.sample_id.to_numpy(str)
                                          for part in (source, train, predict))
    if task_type == "classification":
        source_folds = np.empty(len(source), int)
        for index, section in enumerate(sources):
            mask = source.sample_id.eq(section).to_numpy()
            source_folds[mask] = make_group_folds(
                source.loc[mask, "spatial_block"], ys[mask], seed=seed + 11 + index)
        folds = make_group_folds(train.spatial_block, yt, seed=seed + 23)
        transfer = fit_source_pathway_filter(
            xs, ys, sections_s, source_folds, xt, yt,
            train.spatial_block.to_numpy(), folds, xv, groups,
            alpha=0.05, lambda_rule="lambda.1se", seed=seed + 181,
            pathway_prefix=pathway_prefix, n_lambdas=n_lambdas,
            screening_mode=screening_mode, final_model="gp_glmm",
            target_coords=coords_t, test_coords=coords_v,
            target_sections=sections_t, test_sections=sections_v,
            gp_inducing_per_section=inducing_per_section)
        pooled = fit_regularized_pooled(
            np.vstack([xs, xt]), np.concatenate([ys, yt]),
            np.vstack([coords_s, coords_t]),
            np.concatenate([sections_s, sections_t]),
            binary=True, inducing_per_section=inducing_per_section, n_lambdas=n_lambdas)
        pooled_prediction = pooled.predict_probability(xv, coords_v, sections_v)
        branch_target = transfer["target_probability"]
        branch_selective = transfer["raw_transfer_probability"]
        oof_target = transfer["gate_target_oof"]
        oof_selective = transfer["gate_transfer_oof"]
        selected = transfer["selected_sources"]
        decisions = transfer["decisions"]
    else:
        folds = make_group_folds(train.spatial_block, np.where(yt >= np.median(yt), 1, 0),
                                 seed=seed + 23)
        transfer = fit_pathtrans_gaussian(
            xs, ys, sections_s, xt, yt, xv, groups, folds,
            coords_t, coords_v, sections_t, sections_v,
            spatial=True, pathway_prefix=pathway_prefix,
            inducing_per_section=inducing_per_section, n_lambdas=n_lambdas)
        pooled = fit_regularized_pooled(
            np.vstack([xs, xt]), np.concatenate([ys, yt]),
            np.vstack([coords_s, coords_t]),
            np.concatenate([sections_s, sections_t]),
            binary=False, inducing_per_section=inducing_per_section, n_lambdas=n_lambdas)
        pooled_prediction = pooled.predict(xv, coords_v, sections_v)
        branch_target = transfer["target_prediction"]
        branch_selective = transfer["transfer_prediction"]
        oof_target = transfer["gate_target_oof"]
        oof_selective = transfer["gate_transfer_oof"]
        selected = transfer["selected_sources"]
        decisions = transfer["screen_tests"]

    oof_pooled = _pooled_oof(source, train, xs, xt, yt, folds,
                              task_type, inducing_per_section, n_lambdas)
    gate = fit_three_branch_gate(yt, oof_target, oof_selective, oof_pooled,
                                 task_type=task_type)
    weights = gate["weights"]
    prediction = (weights[0] * branch_target + weights[1] * branch_selective
                  + weights[2] * pooled_prediction)
    if not np.isfinite(prediction).all():
        raise RuntimeError("non-finite target predictions")
    output = predict[["sample_id", "spot_id", "coord_x", "coord_y"]].copy()
    output["prediction"] = prediction
    output["target_only_gp"] = branch_target
    output["selective_transfer_gp"] = branch_selective
    output["pooled_gp"] = pooled_prediction
    selection = pd.DataFrame([{"pathway_id": group, "selected_source": source_id or "none"}
                              for group, source_id in selected.items()])
    return {"predictions": output, "selection": selection,
            "screening_tests": pd.DataFrame(decisions),
            "weights": {k: float(v) for k, v in zip(
                ("target_only_gp", "selective_transfer_gp", "pooled_gp"), weights)},
            "features": columns, "feature_scaling": pd.DataFrame(standardized["scaling_parameters"]),
            "n_source_labeled": len(source), "n_target_labeled": len(train),
            "n_target_predicted": len(predict), "task_type": task_type}
