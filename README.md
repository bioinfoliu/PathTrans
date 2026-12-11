# PathTrans

**PathTrans** is a Python tool for pathway-level transfer learning with spatial RNA and protein measurements. Supply your own pathway database, one or more labeled source sections, a target section with some known labels, and two aligned omics count tables. The tool predicts the **unlabeled spots in the target section** and reports which source was selected for each pathway.

PathTrans currently supports binary classification and continuous regression. It fits target-only, selective-transfer, and pooled spatial Gaussian-process (GP) branches. Their nonnegative weights are learned from spatially blocked, out-of-fold predictions on labeled target spots. It does not require a fixed tissue, marker panel, or Hallmark gene set.

## Install

Python 3.10 or newer is required. From this repository's root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pathtrans --help
```

Alternatively, use `conda env create -f environment.yml` followed by `conda activate pathtrans` and `pip install -e .`.

## Input files

All four CSV files use the pair `(sample_id, spot_id)` as a unique key. Every row in `spots.csv` must appear exactly once in **both** omics tables. Only labeled spots appear in `labels.csv`; leave target spots to predict **out** of that file. Source sections must be fully labeled. Use the same gene symbols in the pathway database and RNA table; the optional protein map connects assay marker names to gene symbols.

If each section is stored in a separate file, concatenate its rows into one file per input type and retain the section name in `sample_id`. The RNA and protein files must use the same measured-feature columns across sections; use zero counts for genuinely unmeasured features only when zero has that meaning in your assay.

| File | Required columns | Other columns / meaning |
| --- | --- | --- |
| `pathways.gmt` | tab-delimited `pathway_name`, `description`, `gene1`, ... | One pathway per line. A GMT file from a database, or your own GMT, is accepted. |
| `spots.csv` | `sample_id,spot_id,coord_x,coord_y` | Coordinates are within-section spatial positions. |
| `rna.csv` | `sample_id,spot_id` | One gene-symbol column per measured RNA gene; nonnegative raw counts. |
| `protein.csv` | `sample_id,spot_id` | One protein-marker column per measured protein; nonnegative raw counts. |
| `labels.csv` | `sample_id,spot_id,label` | Complete labels for every source spot and only the known target spots. For classification, use 0 and 1; for regression, use finite numbers. |
| `protein_map.csv` (optional) | `marker,gene` | Map every protein column to a gene symbol, e.g. `CD3_antibody,CD3E`. Without this file, protein column names are treated as gene symbols. |

The sample IDs supplied in `--sources` and `--target` must match `sample_id` values in the files. One source is allowed; multiple sources are separated by commas. At least five spatial blocks must contain labeled target spots, and each classification source and target must contain both classes. If these conditions fail, the tool reports an error instead of returning an unreliable fit.

### Quick example

`examples/toy/` contains **synthetic** tables with two labeled source sections, one partly labeled target section, three pathways, and two omics. To run the small example:

```bash
pathtrans \
  --pathways examples/toy/pathways.gmt \
  --spots examples/toy/spots.csv \
  --rna examples/toy/rna.csv \
  --protein examples/toy/protein.csv \
  --protein-map examples/toy/protein_map.csv \
  --labels examples/toy/labels.csv \
  --sources source_A,source_B \
  --target target \
  --inducing-points 4 --n-lambdas 4 \
  --out example_output
```

The final two tuning options make this tiny example faster; **omit them for a study run**. For a continuous outcome, replace `labels.csv` with `labels_regression.csv` and add `--task-type regression`. To use just one source, set `--sources source_A`.

For your own data, replace the six input paths, source IDs, target ID, and output directory. Example data are not required by the software.

## Output

The output directory contains:

- `predictions.csv`: target spot IDs, coordinates, the PathTrans `prediction`, and predictions from its three GP branches. Classification predictions are probabilities; regression predictions are on the outcome scale.
- `selected_pathways.csv`: one row per usable pathway, with the selected source ID or `none`.
- `screening_tests.csv`: source–pathway screening records.
- `pathway_coverage.csv`: measured RNA genes and protein markers available for each usable pathway.
- `feature_scaling.csv`: target-training-only standardization parameters and excluded constant features.
- `pathway_scores.csv.gz`: scores created from the supplied omics tables, for audit and reuse.
- `run_manifest.json`: task parameters, input SHA-256 hashes, sample counts, and learned branch weights.

An existing nonempty output directory is never overwritten. The CLI predicts unlabeled target spots; it does **not** score an external test set unless you separately provide its labels for evaluation after prediction.

## How the inputs are transformed

RNA counts receive within-spot library-size normalization (`log1p(10,000 × count / library size)`). A pathway's RNA score is the mean of its measured gene values. Protein counts receive `log1p` and are centered across the measured protein panel within each spot. A pathway's protein score is the mean of its matched marker values. Pathways without measured RNA genes are skipped; pathways without matched protein markers contribute RNA only. At least one matched protein pathway is required for a two-omics run.

Pathway scores do not use outcome labels. During model fitting, score standardization and matched RNA–protein interaction features use **labeled target training data only**. Spatial blocks use coordinates, not labels. The target's unlabeled labels are never supplied to fitting or weight selection.

Default settings are a Matérn-3/2 spatial GP, 24 geometry-selected inducing locations per section, spatial GP pathway screening, five elastic-net mixing values (`0,0.25,0.5,0.75,1`), 40 penalty candidates, and the one-standard-error rule. `--screening-mode glm` is an optional faster classification screen and changes the screening model. Large pathway databases can require substantial CPU time because each source–pathway candidate is assessed separately.

## Python API

```python
from pathtrans_glm import build_pathway_features, fit_predict

features, coverage = build_pathway_features(
    spots_file="spots.csv", rna_file="rna.csv", protein_file="protein.csv",
    labels_file="labels.csv", pathways_file="pathways.gmt",
    protein_map_file="protein_map.csv",
)
result = fit_predict(features, sources=["source_A", "source_B"], target="target")
result["predictions"].to_csv("predictions.csv", index=False)
```

`fit_predict` also accepts `task_type="regression"`. To reuse an already computed score table, provide a DataFrame with `sample_id`, `spot_id`, coordinates, a `label` column with missing values for target spots to predict, and `rna_<PREFIX>...` / `pathway_protein_<PREFIX>...` columns. Set `pathway_prefix` accordingly (the default is `PATH_`).

## Example with real pathway scores

`examples/hallmark_precomputed/` contains 50 Hallmark RNA pathway scores and 21 matched protein pathway scores for five publicly available sections, plus IDs, coordinates, and tissue-region labels. It is **example input**, not a dependency or a claim that Hallmark is required. See its README for provenance and license attribution. Raw omics files are omitted because they are much larger and available from their original providers.

## Scope and reproducibility

This repository packages the prediction algorithm and its input/output interface. It does not bundle manuscript experiments, HPC launchers, or other pathway databases. Predictions depend on the supplied labels, assay measurements, pathway membership, and source–target relationship; inspect the selected-pathway and screening outputs rather than treating every selected pathway as a biological discovery.

The code is licensed under MIT. Third-party data and gene sets retain their own licenses. Please cite the PathTrans manuscript when using the method.
