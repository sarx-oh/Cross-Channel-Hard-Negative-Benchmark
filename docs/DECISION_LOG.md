# Dataset and experimental decision log — reconstructed summary

This file is a **retrospective consolidation of dataset metadata and supplied experimental artifacts**, not a contemporaneously signed or complete weekly log. 

| Stage | Documented decision or milestone |
| --- | --- |
| Initial development | Manually construct 25 synthetic benign/malicious Email–SMS minimal pairs using organizational scenarios as design references; ChatGPT later assisted refinement and expansion. |
| Contextual redesign | Introduce cases with an identical SMS in benign/malicious counterparts, where Email authorization determines the synthetic label. |
| Expansion | Expand to 100 matched pairs over eight workflow categories, retaining 90 identical-SMS contextual pairs and 10 inherited SMS-variant pairs. |
| Evaluation | Use LOPO (hold out complete pair) and LOCO (hold out entire category), and compare TF-IDF baselines with Authorization-to-Action structured features. |
| Diagnostics | Analyze false positives, calibration, pair consistency, feature ablations, perturbations and confidence errors. |
| Corrected ablation | Interpret the `unary_only` implementation as a reduced seven-feature diagnostic control, **not** as strictly single-channel, because policy extraction can use SMS context. |
| Human review | Cumulative reviewer coverage of all 100 pairs: 47 reviewed in earlier stages and kept unchanged; 53 examined in the final expansion. Eight reviewers participated across stages; no pooled inter-rater agreement estimate is claimed. |
| Release metadata | Publish both the frozen experimental artifact and a human-reviewed metadata copy. Metadata-only changes alter SHA-256 and must not be relabeled as the provenance of older outputs. |

**Outstanding provenance detail:** this repository includes an aggregate summary of the final 53-pair review, but the complete original evidence records for the earlier 47 pairs have not been assembled here. Do not interpret the summary as a comprehensive review-audit archive.
