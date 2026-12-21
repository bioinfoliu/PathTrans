# PathTrans

PathTrans predicts outcomes in a target spatial section using labeled source sections and paired pathway-level omics features. It supports binary classification and continuous regression. It fits target-only, selective-transfer and pooled spatial GP branches, then combines their predictions using weights learned from spatially blocked target-training out-of-fold predictions.

## Installation

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pathtrans --help
```

Alternatively, create the environment with `conda env create -f environment.yml`, activate `pathtrans`, then run `pip install -e .`.

## Inputs

Provide a GMT pathway database, labeled source section(s), one target section with some labeled spots, and two omics measurements. Source sections must be fully labeled. The target spots without labels are the prediction set. Use the same `sample_id,spot_id` keys in all files. Each section has its own spatial coordinate system.

### Option A: RNA and protein counts

| File | Columns |
| --- | --- |
| `pathways.gmt` | Tab-separated pathway name, description, then gene symbols |
| `spots.csv` | `sample_id,spot_id,coord_x,coord_y` |
| `rna.csv` | `sample_id,spot_id` and one column per gene |
| `protein.csv` | `sample_id,spot_id` and one column per protein marker |
| `protein_map.csv` | Optional `marker,gene` mapping; otherwise marker names are treated as gene symbols |
| `labels.csv` | `sample_id,spot_id,label`; omit unlabeled target spots |

Counts must be finite and nonnegative. Both count tables must contain exactly the spots in `spots.csv`. Classification labels must be 0 or 1, with both classes present in each source and in the labeled target. Regression labels must be finite. The labeled target must span at least five spatial blocks.

```bash
pathtrans \
  --pathways examples/toy/pathways.gmt \
  --spots examples/toy/spots.csv \
  --rna examples/toy/rna.csv \
  --protein examples/toy/protein.csv \
  --protein-map examples/toy/protein_map.csv \
  --labels examples/toy/labels.csv \
  --sources source_A,source_B --target target \
  --inducing-points 4 --n-lambdas 4 --out example_output
```

For regression, use `labels_regression.csv` and add `--task-type regression`. For one source, use `--sources source_A`. The small example uses fewer inducing points and lambda candidates for speed. Omit these overrides for the defaults.

RNA counts are library-size normalized and log transformed. Protein counts are log transformed and centered within each spot across the measured panel. Pathway scores are means over measured members. A marker-to-gene map is required when marker names differ from gene symbols.

### Option B: precomputed scores for any two omics

Use `--scores` instead of the three raw assay files. The score CSV contains `sample_id,spot_id,coord_x,coord_y` and paired columns such as `omics1_PATH_IMMUNE_SIGNAL` and `omics2_PATH_IMMUNE_SIGNAL`. The `PATH_...` identifier is the GMT pathway name uppercased with nonalphanumeric characters replaced by underscores. Scores can be on any finite numeric scale. The same GMT and separate labels file are still required.

```bash
pathtrans --pathways examples/toy/pathways.gmt \
  --scores examples/toy/scores.csv --labels examples/toy/labels.csv \
  --sources source_A,source_B --target target \
  --inducing-points 4 --n-lambdas 4 --out score_output
```

## Python API

```python
from pathtrans import build_score_features, fit_predict

features, coverage = build_score_features("scores.csv", "labels.csv", "pathways.gmt")
result = fit_predict(features, sources=["source_A"], target="target",
                     task_type="regression")
result["predictions"].to_csv("predictions.csv", index=False)
```

For raw counts, call `build_pathway_features(spots_file, rna_file, protein_file, labels_file, pathways_file, protein_map_file=None)`. The returned feature frame can be passed to `fit_predict`. The historical `pathtrans_glm` import remains available.

## Outputs and settings

The new output directory contains `predictions.csv` (ensemble and three branch predictions), `selected_pathways.csv`, `screening_tests.csv`, `pathway_coverage.csv`, `feature_scaling.csv`, `pathway_scores.csv.gz` and `run_manifest.json` with input hashes and weights. Existing nonempty output directories are not overwritten. Classification predictions are probabilities. To evaluate a held-out set, keep its labels out of the input and compare them with predictions afterward.

Defaults use a Matérn-3/2 kernel, up to 24 inducing locations per section, spatial GP screening, and 40 penalty candidates. Fixed effects are fitted with elastic-net regularization before fitting the spatial GP. The binary fit searches mixing values 0, 0.25, 0.5, 0.75 and 1 and uses the one-standard-error lambda rule. The continuous fit uses the same rule, with an additional 0.05 mixing candidate. The continuous lambda grid scales with the training outcome SD. `--screening-mode glm` changes the binary screening model. Large pathway databases can be computationally expensive.

By default, paired pathway scores also generate a product feature after training-only standardization. Use `--no-interactions` to exclude these products, or `include_interactions=False` in `fit_predict`.

## Examples and provenance

`examples/toy/` is synthetic and runs without external data. `examples/hallmark_precomputed/` contains an optional real score table and provenance instructions. See its README for source attribution, license terms and the need to mask held-out labels. Raw study data are available from their original providers.

## Tests

```bash
python -m unittest discover -s tests -v
```

The code is MIT licensed. Third-party datasets and gene sets retain their own licenses. Please cite the accompanying PathTrans manuscript.
