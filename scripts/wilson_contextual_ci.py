#!/usr/bin/env python3
"""Calculate 95% Wilson score intervals from archived contextual-pair OOF results."""
import json
from pathlib import Path
from math import sqrt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "recomputed" / "week12_diagnostics_validated.json"
if not RESULTS.exists():
    RESULTS = ROOT / "results" / "historical" / "week12_results_original.json"

def wilson(successes, trials, z=1.959963984540054):
    phat = successes / trials
    den = 1 + z*z/trials
    mid = (phat + z*z/(2*trials)) / den
    half = z / den * sqrt(phat*(1-phat)/trials + z*z/(4*trials*trials))
    return (mid - half, mid + half)

def main():
    blob = json.loads(RESULTS.read_text(encoding="utf-8"))
    for split in ("LOPO", "LOCO"):
        for model in ("tfidf_fusion", "action_paired"):
            d = blob["results"][split][model]["pair_diagnostics"]
            n = d["contextual_count"]
            k = d["contextual_both_correct"]
            lower, upper = wilson(k, n)
            print(f"{split:4} {model:12} {k}/{n} ({100*k/n:.1f}%)  Wilson 95% [{100*lower:.1f}%, {100*upper:.1f}%]")

if __name__ == "__main__":
    main()
