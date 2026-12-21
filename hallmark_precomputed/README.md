# Optional Hallmark score example

This file is an **already computed score table**, not input required by the PathTrans CLI. The CLI's standard workflow begins with user-supplied GMT, RNA counts, protein counts, coordinates, and labels. This example lets Python users inspect a larger five-section dataset or call `fit_predict` on precomputed features.

- Original four-section paired RNA/protein data: [GEO GSE263617](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263617).
- Tonsil S3 and tissue-region annotations: [Zenodo 12654113](https://doi.org/10.5281/zenodo.12654113).
- Hallmark sets: human MSigDB `2025.1.Hs` collection H. [MSigDB license terms](https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp) specify CC BY 4.0 for this release. Credit: Broad Institute, Massachusetts Institute of Technology, and Regents of the University of California.

The compressed file has 20,147 spots and 79 columns: eight ID/coordinate/annotation/label columns, 50 RNA pathway scores, and 21 matched protein pathway scores. Raw matrices and antibody counts are omitted. `manifest.json` records file hashes and section sizes. The binary label `y_follicular` was mapped from public tissue-region annotations.

To use this file in the Python API, rename `y_follicular` to `label`, choose a target section, and set `label` to missing for the target spots you intend to predict. Keep all source labels and some known target labels. Pass `pathway_prefix="HALLMARK_"` to `fit_predict`. The example score table already contains labels for all spots, so **do not select held-out target labels for training or tuning**. Creating a formal evaluation split requires masking held-out target labels before fitting.

An executable demonstration masks half the target spatial blocks using a fixed seed:

```bash
python examples/hallmark_precomputed/run_example.py --out hallmark_example
```

It uses three paired pathways by default to limit runtime. Set `--max-pathways 0` for all paired pathways. This demonstration predicts masked spots and does not report a held-out performance estimate.

The project MIT license covers its code. The original data and MSigDB definitions retain their respective licenses and attribution requirements.
