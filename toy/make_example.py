"""Generate small, artificial source/target tables for the README command."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(20261211)
spots, rna, protein, labels, regression_labels = [], [], [], [], []
for section, n in (("source_A", 120), ("source_B", 120), ("target", 120)):
    for i in range(n):
        x, y = rng.uniform(0, 1, 2)
        signal = rng.normal() + 0.5 * x - 0.3 * y
        genes = rng.poisson(np.exp(2 + np.array([signal, .5 * signal, -signal,
                                                  .3 * signal, .6 * signal, -.2 * signal])))
        markers = rng.poisson(np.exp(1.5 + np.array([.5 * signal, -signal, .4 * signal])))
        key = {"sample_id": section, "spot_id": f"{section}_{i:03d}"}
        spots.append({**key, "coord_x": x, "coord_y": y})
        rna.append({**key, **dict(zip(("G1", "G2", "G3", "G4", "G5", "G6"), genes))})
        protein.append({**key, **dict(zip(("M1", "M2", "M3"), markers))})
        # Sources are fully labeled. Only 90 target spots have known labels.
        if section != "target" or i < 90:
            labels.append({**key, "label": int(signal + rng.normal(scale=.8) > 0)})
            regression_labels.append({**key, "label": float(signal + rng.normal(scale=.5))})
for name, rows in (("spots", spots), ("rna", rna), ("protein", protein),
                   ("labels", labels), ("labels_regression", regression_labels)):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
(OUT / "pathways.gmt").write_text(
    "Immune signal\ttoy example\tG1\tG2\n"
    "Stress response\ttoy example\tG3\tG4\n"
    "Cell cycle\ttoy example\tG5\tG6\n")
pd.DataFrame({"marker": ["M1", "M2", "M3"], "gene": ["G1", "G3", "G5"]}).to_csv(
    OUT / "protein_map.csv", index=False)
print(f"Wrote example files to {OUT}")
