"""Input validation and pathway-score construction for user-supplied assays."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["sample_id", "spot_id"]
SPOT_COLUMNS = KEY + ["coord_x", "coord_y"]


def _table(path: str | Path, required: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"sample_id": str, "spot_id": str})
    missing = set(required) - set(frame)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError(f"{path}: missing or duplicate (sample_id, spot_id)")
    return frame


def _assay(path: str | Path, spots: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    frame = _table(path, KEY)
    columns = [name for name in frame if name not in KEY]
    if not columns:
        raise ValueError(f"{path}: no measured features")
    left = pd.MultiIndex.from_frame(spots[KEY])
    right = pd.MultiIndex.from_frame(frame[KEY])
    if len(left.difference(right)) or len(right.difference(left)):
        raise ValueError(f"{path}: spot IDs must match spots.csv exactly")
    aligned = spots[KEY].merge(frame, on=KEY, validate="one_to_one", sort=False)
    aligned[columns] = aligned[columns].apply(pd.to_numeric, errors="raise")
    values = aligned[columns].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{path}: counts must be finite and nonnegative")
    return aligned, columns


def read_pathways(path: str | Path) -> dict[str, list[str]]:
    """Read GMT: pathway, description, gene1, gene2, ..."""
    pathways: dict[str, list[str]] = {}
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3 or not parts[0].strip():
            raise ValueError(f"{path}:{line_number}: expected GMT with >=1 gene")
        name = parts[0].strip()
        if name in pathways:
            raise ValueError(f"{path}:{line_number}: duplicate pathway {name}")
        genes = list(dict.fromkeys(x.strip().upper() for x in parts[2:] if x.strip()))
        if not genes:
            raise ValueError(f"{path}:{line_number}: empty gene set")
        pathways[name] = genes
    if not pathways:
        raise ValueError(f"{path}: no pathways")
    return pathways


def build_score_features(scores_file, labels_file, pathways_file):
    """Load two arbitrary omics' precomputed pathway scores.

    Columns are omics1_PATH_<NAME> and omics2_PATH_<NAME>, where NAME
    is the normalized GMT pathway name. Labels are supplied separately.
    Internal column names retain the historical RNA/protein convention.
    """
    scores = _table(scores_file, SPOT_COLUMNS)
    scores = scores[SPOT_COLUMNS + [c for c in scores if c.startswith(
        ("omics1_PATH_", "omics2_PATH_"))]].copy()
    for col in ("coord_x", "coord_y"):
        scores[col] = pd.to_numeric(scores[col], errors="raise")
    if not np.isfinite(scores[["coord_x", "coord_y"]].to_numpy(float)).all():
        raise ValueError("coordinates must be finite")
    first = {c.removeprefix("omics1_") for c in scores if c.startswith("omics1_")}
    second = {c.removeprefix("omics2_") for c in scores if c.startswith("omics2_")}
    if not first or first != second:
        raise ValueError("scores need matching omics1_PATH_* and omics2_PATH_* columns")
    names = {}
    for name in read_pathways(pathways_file):
        slug = "PATH_" + re.sub(r"[^A-Za-z0-9]+", "_", name.upper()).strip("_")
        if slug in names:
            raise ValueError(f"duplicate normalized pathway ID: {slug}")
        names[slug] = name
    if first - names.keys():
        raise ValueError(f"unknown pathway IDs: {sorted(first - names.keys())}")
    rename = {**{f"omics1_{p}": f"rna_{p}" for p in first},
              **{f"omics2_{p}": f"pathway_protein_{p}" for p in first}}
    scores = scores.rename(columns=rename)
    cols = list(rename.values())
    scores[cols] = scores[cols].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(scores[cols].to_numpy(float)).all():
        raise ValueError("pathway scores must be finite")
    labels = _table(labels_file, KEY + ["label"])
    labels["label"] = pd.to_numeric(labels["label"], errors="raise")
    if not np.isfinite(labels.label.to_numpy(float)).all():
        raise ValueError("provided labels must be finite")
    if len(pd.MultiIndex.from_frame(labels[KEY]).difference(
            pd.MultiIndex.from_frame(scores[KEY]))):
        raise ValueError("labels contain unknown spot IDs")
    coverage = pd.DataFrame([
        {"pathway": names[p], "pathway_id": p, "rna_genes_measured": np.nan,
         "protein_genes_measured": np.nan, "protein_markers_measured": np.nan}
        for p in sorted(first)])
    return scores.merge(labels[KEY + ["label"]], on=KEY, how="left",
                        validate="one_to_one", sort=False), coverage


def build_pathway_features(
    spots_file: str | Path, rna_file: str | Path, protein_file: str | Path,
    labels_file: str | Path, pathways_file: str | Path,
    protein_map_file: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build spot-level RNA and protein pathway scores without using labels.

    The label merge happens after score construction. All three assay tables
    must contain identical spot keys; labels may cover only a subset.
    """
    spots = _table(spots_file, SPOT_COLUMNS)
    spots = spots[SPOT_COLUMNS].copy()
    if spots[SPOT_COLUMNS].isna().any().any():
        raise ValueError("spots.csv contains missing coordinates")
    spots[["coord_x", "coord_y"]] = spots[["coord_x", "coord_y"]].apply(
        pd.to_numeric, errors="raise")
    if not np.isfinite(spots[["coord_x", "coord_y"]].to_numpy(float)).all():
        raise ValueError("coordinates must be finite")
    rna, genes = _assay(rna_file, spots)
    protein, markers = _assay(protein_file, spots)
    labels = _table(labels_file, KEY + ["label"])
    if len(pd.MultiIndex.from_frame(labels[KEY]).difference(
            pd.MultiIndex.from_frame(spots[KEY]))):
        raise ValueError("labels.csv contains spots absent from spots.csv")
    labels["label"] = pd.to_numeric(labels["label"], errors="raise")
    if labels.label.isna().any() or not np.isfinite(labels.label.to_numpy(float)).all():
        raise ValueError("all provided labels must be finite")

    pathways = read_pathways(pathways_file)
    if protein_map_file is None:
        marker_gene = {marker: marker.upper() for marker in markers}
    else:
        mapping = pd.read_csv(protein_map_file, dtype=str)
        if not {"marker", "gene"}.issubset(mapping):
            raise ValueError("protein_map.csv needs marker and gene columns")
        if mapping.marker.isna().any() or mapping.gene.isna().any() or mapping.marker.duplicated().any():
            raise ValueError("protein_map.csv has missing or duplicate markers")
        marker_gene = dict(zip(mapping.marker, mapping.gene.str.upper()))
        if set(markers) != set(marker_gene):
            raise ValueError("protein_map.csv must map every protein column exactly once")

    rna_values = rna[genes].to_numpy(float)
    library = rna_values.sum(axis=1)
    if (library <= 0).any():
        raise ValueError("each spot needs a positive RNA library size")
    protein_values = np.log1p(protein[markers].to_numpy(float))
    protein_values -= protein_values.mean(axis=1, keepdims=True)
    gene_columns: dict[str, list[int]] = {}
    marker_columns: dict[str, list[int]] = {}
    for index, gene in enumerate(genes):
        gene_columns.setdefault(gene.upper(), []).append(index)
    for index, marker in enumerate(markers):
        marker_columns.setdefault(marker_gene[marker], []).append(index)
    normalized_gene = {
        gene: np.log1p(10_000 * rna_values[:, indices].sum(axis=1) / library)
        for gene, indices in gene_columns.items()
    }

    result = spots.copy()
    records = []
    used_slugs = set()
    for name, members in pathways.items():
        slug = re.sub(r"[^A-Za-z0-9]+", "_", name.upper()).strip("_")
        if not slug or slug in used_slugs:
            raise ValueError(f"pathway names collide after normalization: {name}")
        used_slugs.add(slug)
        measured_rna = [g for g in members if g in gene_columns]
        if not measured_rna:
            continue
        measured_protein = [g for g in members if g in marker_columns]
        protein_indices = [j for g in measured_protein for j in marker_columns[g]]
        pathway_id = f"PATH_{slug}"
        result[f"rna_{pathway_id}"] = np.column_stack(
            [normalized_gene[g] for g in measured_rna]).mean(axis=1)
        if protein_indices:
            result[f"pathway_protein_{pathway_id}"] = protein_values[:, protein_indices].mean(axis=1)
        records.append({"pathway": name, "pathway_id": pathway_id,
                        "rna_genes_measured": len(measured_rna),
                        "protein_genes_measured": len(measured_protein),
                        "protein_markers_measured": len(protein_indices)})
    coverage = pd.DataFrame(records)
    if coverage.empty:
        raise ValueError("no pathway has measured RNA genes")
    if coverage.protein_markers_measured.sum() == 0:
        raise ValueError("no pathway has a matched protein marker; check protein_map.csv")
    result = result.merge(labels, on=KEY, how="left", validate="one_to_one", sort=False)
    return result, coverage
