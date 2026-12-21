import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pathtrans import build_pathway_features, build_score_features
from pathtrans_glm.regularized_gp import fit_gaussian_elastic_net


TOY = Path(__file__).resolve().parents[1] / "examples" / "toy"


class InputTests(unittest.TestCase):
    def test_score_and_count_inputs_agree(self):
        raw, _ = build_pathway_features(
            TOY / "spots.csv", TOY / "rna.csv", TOY / "protein.csv",
            TOY / "labels.csv", TOY / "pathways.gmt", TOY / "protein_map.csv")
        scores, coverage = build_score_features(
            TOY / "scores.csv", TOY / "labels.csv", TOY / "pathways.gmt")
        cols = sorted(c for c in scores if c.startswith(("rna_PATH_", "pathway_protein_PATH_")))
        np.testing.assert_allclose(scores[cols], raw[cols])
        self.assertEqual(len(coverage), 3)
        self.assertEqual(scores.label.isna().sum(), 30)

    def test_unmatched_scores_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            scores = pd.read_csv(TOY / "scores.csv")
            scores = scores.drop(columns=[next(c for c in scores if c.startswith("omics2_"))])
            path = Path(tmp) / "scores.csv"
            scores.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "matching"):
                build_score_features(path, TOY / "labels.csv", TOY / "pathways.gmt")

    def test_unknown_label_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels = pd.read_csv(TOY / "labels.csv")
            labels.loc[0, "spot_id"] = "unknown"
            path = Path(tmp) / "labels.csv"
            labels.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "unknown spot"):
                build_score_features(TOY / "scores.csv", path, TOY / "pathways.gmt")

    def test_gaussian_small_grid(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(30, 3))
        y = x[:, 0] + rng.normal(scale=.1, size=30)
        fit = fit_gaussian_elastic_net(x, y, np.arange(30) % 5, n_lambdas=3)
        self.assertTrue(np.isfinite(fit.predict(x)).all())


if __name__ == "__main__":
    unittest.main()
