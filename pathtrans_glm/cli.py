"""Command-line interface for new source-to-target PathTrans tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .application import fit_predict
from .tool_io import build_pathway_features, build_score_features


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="pathtrans", description="Fit pathway-selective spatial transfer on user data")
    parser.add_argument("--pathways", type=Path, required=True, help="GMT pathway database")
    parser.add_argument("--spots", type=Path, help="Spot IDs, sections, coordinates CSV")
    parser.add_argument("--rna", type=Path, help="RNA counts, genes in columns CSV")
    parser.add_argument("--protein", type=Path, help="Protein counts, markers in columns CSV")
    parser.add_argument("--scores", type=Path, help="Precomputed omics1/omics2 pathway scores and coordinates CSV")
    parser.add_argument("--protein-map", type=Path, help="Optional marker-to-gene CSV")
    parser.add_argument("--labels", type=Path, required=True, help="Known labels CSV; omit target spots to predict")
    parser.add_argument("--sources", required=True, help="Comma-separated source section IDs")
    parser.add_argument("--target", required=True, help="One target section ID")
    parser.add_argument("--task-type", choices=("classification", "regression"),
                        default="classification")
    parser.add_argument("--inducing-points", type=int, default=24)
    parser.add_argument("--screening-mode", choices=("spatial_gp_glmm", "glm"),
                        default="spatial_gp_glmm",
                        help="Classification only; default spatial GP screen")
    parser.add_argument("--n-lambdas", type=int, default=40)
    parser.add_argument("--no-interactions", action="store_true",
                        help="Exclude products of paired pathway scores")
    parser.add_argument("--seed", type=int, default=20260827)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args(argv)
    if args.n_lambdas < 2:
        parser.error("--n-lambdas must be at least 2")
    if args.scores:
        if any((args.spots, args.rna, args.protein, args.protein_map)):
            parser.error("--scores cannot be combined with raw assay inputs")
    elif not all((args.spots, args.rna, args.protein)):
        parser.error("provide --scores or all of --spots, --rna and --protein")
    sources = [x.strip() for x in args.sources.split(",") if x.strip()]
    inputs = {name: getattr(args, name) for name in
              ("pathways", "spots", "rna", "protein", "protein_map", "scores", "labels")}
    for name, path in inputs.items():
        if path is not None and not path.is_file():
            parser.error(f"--{name.replace('_', '-')}: file not found: {path}")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"output directory is not empty: {args.out}")
    if args.scores:
        features, coverage = build_score_features(args.scores, args.labels, args.pathways)
    else:
        features, coverage = build_pathway_features(
            args.spots, args.rna, args.protein, args.labels, args.pathways,
            args.protein_map)
    result = fit_predict(features, sources, args.target,
                         task_type=args.task_type, seed=args.seed,
                         inducing_per_section=args.inducing_points,
                         screening_mode=args.screening_mode,
                         n_lambdas=args.n_lambdas,
                         include_interactions=not args.no_interactions)
    args.out.mkdir(parents=True, exist_ok=True)
    result["predictions"].to_csv(args.out / "predictions.csv", index=False)
    coverage.to_csv(args.out / "pathway_coverage.csv", index=False)
    selection = result["selection"].merge(
        coverage[["pathway", "pathway_id"]], on="pathway_id", how="left")
    selection.to_csv(args.out / "selected_pathways.csv", index=False)
    result["screening_tests"].to_csv(args.out / "screening_tests.csv", index=False)
    result["feature_scaling"].to_csv(args.out / "feature_scaling.csv", index=False)
    features.to_csv(args.out / "pathway_scores.csv.gz", index=False,
                    compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
    manifest = {"sources": sources, "target": args.target, "task_type": args.task_type,
                "seed": args.seed, "inducing_points": args.inducing_points,
                "screening_mode": args.screening_mode, "n_lambdas": args.n_lambdas,
                "include_interactions": not args.no_interactions,
                "n_source_labeled": result["n_source_labeled"],
                "n_target_labeled": result["n_target_labeled"],
                "n_target_predicted": result["n_target_predicted"],
                "pathways_with_rna": len(coverage),
                "pathways_with_protein": (None if args.scores else
                    int((coverage.protein_markers_measured > 0).sum())),
                "input_mode": "precomputed_scores" if args.scores else "rna_protein_counts",
                "weights": result["weights"],
                "inputs": {name: {"file": str(path), "sha256": _hash(path)}
                           for name, path in inputs.items() if path is not None}}
    (args.out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(args.out), "predicted_spots": len(result["predictions"]),
                      "selected_pathways": int(selection.selected_source.ne("none").sum()),
                      "weights": result["weights"]}, indent=2))


if __name__ == "__main__":
    main()
