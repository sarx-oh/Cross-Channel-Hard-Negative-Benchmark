# Complete supplementary reproduction verification — 28 November 2026

## Dataset / provenance

All tests were **rerun** using the single public input `data/100_pairs_human_validated.json` (SHA-256 `410299064633d74ed44bef31f4fc837a29f3408f1ea65c6a1dc43c3b9db2c18b`). The random-state configuration was unchanged: classifiers `42`, bootstrap seed `20261019` with 10,000 pair-cluster resamples. Historical outputs are kept as immutable comparison records, not as separate released datasets.

## Completed and matched experiments

| Experiment | LOPO verified | LOCO verified | Comparison |
|---|---|---|---|
| Main TF-IDF Fusion accuracy | 55.0% | 53.0% | Published values matched |
| Main Authorization→Action paired accuracy | 82.5% | 81.5% | Published values matched |
| Entity-comparison ablation | 67.0% | 69.0% | Historical results identical |
| Lexical-overlap ablation | 82.0% | 83.0% | Historical results identical |
| Polarity ablation | 75.0% | 75.5% | Historical results identical |
| Relation-flag ablation | 81.5% | 80.5% | Historical results identical |
| Reduced seven-feature configuration | 63.5% | 63.5% | Historical results identical |
| Greeting normalization | 80 modified, 0 prediction flips | 80 modified, 0 flips | Historical results identical |
| Email-subject removal | 0 flips | 0 flips | Historical results identical |
| Complete Email replacement | 105 flips | 105 flips | Historical results identical |
| Complete SMS replacement | 102 flips | 101 flips | Historical results identical |
| Relational model false positives | 14 | 16 | Historical results matched |
| Relational model false negatives | 21 | 21 | Historical results matched |
| Brier score, ECE (10 bins), and high-confidence error counts | Matched | Matched | Historical results matched |
| Bootstrap 95% improvement CI (percentage points) | [21.5, 33.5] | [22.5, 34.5] | Historical bootstrap results identical |
| Wilson 95% CI for 90 contextual pairs | Matched | Matched | Recalculated from reviewed-JSON diagnostics |

The 10,000-resample bootstrap also reproduced the original individual-model accuracy confidence intervals and the same **6 LOPO / 8 LOCO** high-confidence error campaign IDs. Underlying stored floating-point probabilities for these errors can differ by up to `8.42e-14` (rounding only); classifications, reported figures, and aggregates were unaffected. Avoid claiming byte-for-byte identity of every raw float in historical diagnostic files.

The controlled seven-feature model is not a truly single-channel experiment; its Email policy selection remains SMS-conditioned. Email/SMS replacement tests measure sensitivity, not accuracy under guaranteed label-preserving changes.

## Output files from validated dataset

- `results/recomputed/lopo_loco_validated.json`
- `results/recomputed/week12_diagnostics_validated.json`
- `results/recomputed/week12_controlled_validated.json`
- `results/recomputed/week12_shortcut_validated.json`
- `results/recomputed/bootstrap_validated.json`

See `docs/REPRODUCIBILITY.md` for command-line reproduction, environment caveats and original-data provenance. No separate original input JSON is required or published.
