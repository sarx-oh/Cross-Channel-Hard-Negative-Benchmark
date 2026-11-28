# Cross-Channel Hard-Negative Benchmark

**A Cross-Channel Hard-Negative Benchmark for Authorization Consistency in Email–SMS Workflows**

This repository accompanies an IEEE-style research manuscript on a **synthetic** Email→SMS authorization-consistency benchmark. It is a research/evaluation corpus, **not** a production phishing detector; a `malicious` label denotes inconsistency with a scenario's fictional authorization, not verified real-world attacker intent.

## Canonical dataset: one JSON

**`data/100_pairs_human_validated.json`** is the **only dataset** in this release. It contains 100 benign–malicious pairs, 200 campaigns, 400 messages, eight workplace categories, 90 identical-SMS contextual pairs and 10 inherited SMS-variant pairs. Its SHA-256 is:

`410299064633d74ed44bef31f4fc837a29f3408f1ea65c6a1dc43c3b9db2c18b`

Validation metadata reflects cumulative semantic review: 47 earlier unchanged pairs plus 53 pairs reviewed in the final round, with eight anonymous reviewers participating across stages. This **does not mean** eight independent reviews per pair or that pooled inter-rater agreement was measured. The original frozen dataset is not distributed; its use in earlier experiments and the independently completed original-versus-validated comparison are documented in `docs/REPRODUCIBILITY.md`.

## Reported results (validated dataset rerun verified)

| Model | LOPO accuracy | LOCO accuracy |
|---|---:|---:|
| TF-IDF Email-only | 60.0% | 55.0% |
| TF-IDF SMS-only | 52.0% | 52.0% |
| TF-IDF Fusion | 55.0% | 53.0% |
| Authorization→Action Email-only | 56.0% | 56.5% |
| Authorization→Action SMS-only | 51.0% | 49.0% |
| **Authorization→Action Paired** | **82.5%** | **81.5%** |

The paired model correctly classified both campaigns of 65/90 contextual pairs under LOPO and 63/90 under LOCO (TF-IDF Fusion: 12/90 and 6/90). Six-model LOPO/LOCO evaluation on the validated JSON was executed and confirmed to match the original-file results and all 2,400 predictions/probabilities exactly. `results/recomputed/lopo_loco_validated.json` is the **actual validated-dataset evaluation output**.

## What each script does

| Script | Reproduces |
|---|---|
| `scripts/week11_all_in_one.py` | **MAIN** evaluation: six TF-IDF / Authorization→Action model configurations, LOPO / LOCO, out-of-fold predictions and primary metrics |
| `scripts/week12_diagnostics.py` | False positives/negatives, calibration (Brier and ECE), contextual pair correctness, probability margins and high-confidence errors |
| `scripts/week12_controlled_tests_corrected.py` | Structured feature-family ablations and greeting normalization |
| `scripts/week12_shortcut_probes_corrected.py` | Cross-channel shortcut and channel-replacement sensitivity probes |
| `scripts/paired_intervals_and_errors.py` | Pair-cluster bootstrap accuracy intervals and confidence/error summaries |
| `scripts/wilson_contextual_ci.py` | Wilson confidence intervals for contextual-pair accuracy |
| `scripts/verify_dataset_inputs.py` | SHA-256, size, balance, and pairing checks on the sole validated JSON |

All scripts are provided, including the principal **all-in-one** code. Ablation/perturbation results in `results/historical/` are **archived outputs of earlier original-dataset runs** (same experimental inputs). Only the main six-model LOPO/LOCO run was independently repeated on validated JSON; the separate ablation and perturbation scripts have **not** all been rerun for this release. Do not represent archived diagnostic files as newly produced by the validated JSON.

## Reproducing the paper

```bash
python -m pip install -r requirements.txt
python scripts/verify_dataset_inputs.py
python scripts/week11_all_in_one.py --dataset data/100_pairs_human_validated.json --output results/recomputed/lopo_loco_my_run.json
```

For the **complete sequence** (calibration, pair analyses, ablations, perturbations, bootstraps and Wilson confidence intervals), see **[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)**. Command examples assume execution from repository root; Windows PowerShell requires `New-Item -ItemType Directory -Force results/recomputed` when creating directories manually.

## Repository materials

- `data/`: canonical human-reviewed 100-pair JSON (one version only).
- `scripts/`: unified evaluator **plus** additional experimental scripts.
- `results/recomputed/`: verified six-model run on the validated JSON; optional new runs go here.
- `results/historical/`: historical ablation, perturbation, calibration and bootstrap source outputs, retained with original provenance.
- `docs/`: dataset datasheet (Word), decision log, results guide and step-by-step reproducibility.
- `validation/`: cumulative human-review summary and 53-pair audit summary (not individual earlier-round forms).
- `paper/`: current manuscript PDF.
- `SHA256SUMS.txt`: hashes of repository files, and `CITATION.cff`: citation metadata.

## Research limitations and licensing

LOCO holds out workplace categories, not necessarily novel authorization mechanisms. Feature engineering used inspected synthetic examples. The *reduced seven-feature* ablation removes explicit comparison features but its Email policy selection is still conditioned on SMS; it is not a pure single-channel control.

## Verified supplementary reproduction (28 November 2026)

All supplementary analyses were rerun with the canonical human-validated JSON and matched the reported results: calibration, false positives, feature ablations (including the reduced seven-feature control), greeting normalization, Email/SMS replacements, 10,000-resample pair-cluster bootstrap and contextual Wilson intervals. See [the verification report](validation/VERIFIED_SUPPLEMENTARY_RERUN.md) and the outputs in `results/recomputed/`. Historic result files are kept only for transparent comparison; the old dataset is not released.
