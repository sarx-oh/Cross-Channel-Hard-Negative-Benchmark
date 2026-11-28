> **Release status:** The canonical dataset is `data/100_pairs_human_validated.json`. The primary six-model LOPO/LOCO outputs in `results/recomputed/lopo_loco_validated.json` were rerun using that JSON. Older standalone diagnostic and controlled outputs remain in `results/historical/` and preserve their original-input provenance.

# Reported results and archived-file provenance

All displayed accuracies are campaign-level unless explicitly marked pair-level.

| Split | TF-IDF Fusion accuracy | Structured accuracy | Difference | TF-IDF benign FP | Structured benign FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| LOPO | 55.0% | 82.5% | +27.5 pp | 52 | 14 |
| LOCO | 53.0% | 81.5% | +28.5 pp | 54 | 16 |

Pair-cluster bootstrap 95% confidence intervals on the difference: LOPO [+21.5, +33.5] percentage points; LOCO [+22.5, +34.5] percentage points. Resampling was conditional on the inspected synthetic benchmark.

| Split | TF-IDF: contextual both correct | Structured: contextual both correct | Structured: positive probability margin |
| --- | ---: | ---: | ---: |
| LOPO | 12/90 | 65/90 | 83/90 |
| LOCO | 6/90 | 63/90 | 84/90 |

Wilson 95% intervals for both-correct proportions (90-pair denominator): TF-IDF LOPO [7.8%, 21.9%], Structured LOPO [62.2%, 80.4%], TF-IDF LOCO [3.1%, 13.8%], Structured LOCO [59.9%, 78.5%]. These intervals are for individual proportions, not paired differences between models.

High-confidence incorrect-class predictions: 6 LOPO and 8 LOCO (structured), at least 80% confidence in the wrong class.

### Historical outputs (retained unchanged)

**Primary input for any new run:** `data/100_pairs_human_validated.json`. The numbers above are the originally reported results; a full rerun with the validated JSON has now been completed, including all supplementary paper analyses. Recomputed outputs go into `results/recomputed/` with the validated SHA-256.

- `week12_results_original.json`: original Week 12 diagnostic results with the **frozen dataset SHA**.
- `week12_controlled_results_corrected.json`: corrected controlled ablation / greeting test, referencing the frozen dataset SHA.
- `week12_shortcut_rechecked_both.json`: corrected perturbation-probe output, referencing the frozen SHA.
- `W12_Bootstrap_Historical_10000.json`: pair-bootstrap from fixed out-of-fold predictions; 10,000 iterations, seed 20261019.

The controlled script's internal `unary_only` key is a historical identifier. It denotes a **reduced seven-feature** control with SMS-conditioned policy selection, not a true single-channel model.

Verified reproduction of supplementary results: [report](../validation/VERIFIED_SUPPLEMENTARY_RERUN.md).
