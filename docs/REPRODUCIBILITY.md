# Reproducing the paper with the validated JSON

## Input, environment, provenance

The **only released dataset** is `data/100_pairs_human_validated.json` (SHA-256 `410299064633d74ed44bef31f4fc837a29f3408f1ea65c6a1dc43c3b9db2c18b`). No input uses the original JSON. Validation metadata and the version string changed relative to an earlier experimental copy; Email/SMS texts, labels, IDs and grouped model inputs are identical. **No random seed changed.** Classifier `random_state=42`; pair-cluster bootstrap `seed=20261019`.

On November 28, 2026, `week11_all_in_one.py` was run separately on both the original and validated JSON. The full six-model LOPO/LOCO pipeline produced the exact same 2,400 held-out predictions and probabilities, matching 82.5% LOPO and 81.5% LOCO for paired Authorization→Action and 55% and 53% for TF-IDF Fusion. The published original SHA-256 was `d491809d0d41309f8097d4398be12fb07d0154a65ab983a98026eaec4eb5a513`; it is historical provenance **only**. The original JSON and redundant comparison outputs are deliberately excluded from this streamlined public package. The actual validated evaluation run is `results/recomputed/lopo_loco_validated.json`.

Use a Python virtual environment and `python -m pip install -r requirements.txt`. The original environment was not locked; `requirements.txt` declares compatible ranges, not an exact environment snapshot. Observed successful validation-run environment: Python 3.13.5, NumPy 2.3.5, scikit-learn 1.8.0. Run the following commands from the root directory.

## 1. Verify dataset

```bash
python scripts/verify_dataset_inputs.py
```

## 2. Main evaluation: six models, two hold-out strategies

```bash
python scripts/week11_all_in_one.py --dataset data/100_pairs_human_validated.json --output results/recomputed/lopo_loco_new.json
```

Outputs include out-of-fold probabilities, accuracy, confusion matrices, false positives/negatives and pair metrics under LOPO and LOCO. This command is the principal implementation underlying the paper's primary comparison.

## 3. Calibration, false-positive analysis, and matched-pair diagnostics

```bash
python scripts/week12_diagnostics.py --dataset data/100_pairs_human_validated.json --evaluator scripts/week11_all_in_one.py --output results/recomputed/week12_diagnostics_validated.json
```

Produces Brier, ten-bin ECE, high-confidence errors (wrong-class probability at least 0.8), contextual pair correctness and positive margins. The diagnostic script runs the evaluator internally; it is **not** just a transformation of step 2.

## 4. Feature-family ablations and greeting perturbation

```bash
python scripts/week12_controlled_tests_corrected.py --dataset data/100_pairs_human_validated.json --evaluator scripts/week11_all_in_one.py --output results/recomputed/week12_controlled_validated.json
```

The internal `unary_only` label is retained for compatibility but means **reduced seven-feature representation**; policy selection remains SMS-conditioned.

## 5. Shortcut / channel-replacement probes

```bash
python scripts/week12_shortcut_probes_corrected.py --dataset data/100_pairs_human_validated.json --evaluator scripts/week11_all_in_one.py --baseline results/recomputed/week12_controlled_validated.json --output results/recomputed/week12_shortcut_validated.json
```

Do not substitute the diagnostics output as `--baseline`; the shortcut probe requires the controlled-test output with baseline probabilities. Full-channel replacement can change label meaning and is treated as **sensitivity**, not classification accuracy on transformed messages.

## 6. Bootstrap (10,000) and contextual Wilson confidence intervals

```bash
python scripts/paired_intervals_and_errors.py --dataset data/100_pairs_human_validated.json --diagnostics results/recomputed/week12_diagnostics_validated.json --output results/recomputed/bootstrap_validated.json --iterations 10000 --seed 20261019
python scripts/wilson_contextual_ci.py
```

Wilson script selects newly generated diagnostics if present; otherwise it loads the archived original-input diagnostics. These are estimates conditional on this synthetic inspected benchmark, **not** evidence of out-of-dataset generalization.

## Verified status of all paper experiments

All six core model variants and all Week 12 diagnostics, ablations, greeting perturbations, full-channel replacements, 10,000-resample pair bootstrap and Wilson intervals have now been rerun with the single human-validated dataset. Results are available under `results/recomputed/`. Their aggregate metrics match the historical outputs and the paper. See `validation/VERIFIED_SUPPLEMENTARY_RERUN.md`. Small machine-precision differences in historical stored probabilities do not affect metrics.
