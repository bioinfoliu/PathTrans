"""Run a masked-label Hallmark example on the bundled score table."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pathtrans import fit_predict
from pathtrans_glm.spatial import assign_spatial_blocks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default="A1_LN")
    parser.add_argument("--target", default="A1_TON")
    parser.add_argument("--max-pathways", type=int, default=3, help="0 uses all pathways")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    sources = args.sources.split(",")
    data = pd.read_csv(Path(__file__).with_name("hallmark50_pathway_scores.csv.gz"))
    data = data.loc[data.sample_id.isin([*sources, args.target])].copy()
    data["label"] = data["y_follicular"]
    paired = sorted(c.removeprefix("rna_") for c in data if c.startswith("rna_HALLMARK_")
                    and "pathway_protein_" + c.removeprefix("rna_") in data)
    if args.max_pathways > 0:
        paired = paired[:args.max_pathways]
    if not paired:
        parser.error("no paired Hallmark pathways")
    keep = {"rna_" + p for p in paired} | {"pathway_protein_" + p for p in paired}
    drop = [c for c in data if c.startswith(("rna_HALLMARK_", "pathway_protein_HALLMARK_"))
            and c not in keep]
    data = data.drop(columns=drop)
    data = assign_spatial_blocks(data, seed=20260827)
    target = data.sample_id.eq(args.target)
    blocks = sorted(data.loc[target, "spatial_block"].unique())
    if len(blocks) < 6:
        parser.error("target needs at least six blocks for this example")
    rng = np.random.default_rng(20260827)
    training_blocks = rng.choice(blocks, size=max(5, len(blocks) // 2), replace=False)
    data.loc[target & ~data.spatial_block.isin(training_blocks), "label"] = np.nan
    result = fit_predict(data, sources, args.target, pathway_prefix="HALLMARK_")
    args.out.mkdir(parents=True)
    result["predictions"].to_csv(args.out / "predictions.csv", index=False)
    result["selection"].to_csv(args.out / "selected_pathways.csv", index=False)
    (args.out / "weights.json").write_text(json.dumps(result["weights"], indent=2) + "\n")


if __name__ == "__main__":
    main()
