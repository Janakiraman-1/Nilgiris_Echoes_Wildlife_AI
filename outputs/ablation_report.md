# Nilgiris Echoes — Real Dataset Evaluation & Ablation Report

## Pitch Proof Headline Metrics (Real `nilgiris_dataset` Unseen Splits)

- **Known Taxon Accuracy (`test/manifest.csv`, n=26):** 100.0% (Macro-F1: 1.000)
- **Unknown Detection (`unknown_pool`, Duttaphrynus melanostictus & Macaca radiata):** AUROC = **0.9015**, F1 = **0.9275**
- **ESC-10 Environmental Noise Rejection (`noise_pool` held-out, n=14):** **92.9%**
- **Unsupervised Unknown Clustering (`unknown_pool`):** 5 clusters | Silhouette = `0.6762` | ARI = `0.3503`
- **Validation Temperature Scaling:** `T_audio=0.62`, `T_vision=0.62`

## Ablation Table

| Mode | Blur Stress | Known Acc | Unknown AUROC | Unknown F1 | Noise Rejection |
| --- | --- | ---: | ---: | ---: | ---: |
| audio_only | False | 100.0% | N/A | 1.000 | 92.9% |
| vision_only | False | 100.0% | 0.861 | 0.762 | N/A |
| equal_fusion | False | 100.0% | 0.901 | 0.927 | 92.9% |
| dynamic_fusion | False | 100.0% | 0.901 | 0.927 | 92.9% |
| dynamic_fusion | True | 61.5% | 0.252 | 0.842 | 92.9% |

## 4 Real Golden Demo Scenarios Verification

- **PASS** `scenario_1_known`: expected `Known Species`, got `Known Species` (`Insecta — Phalanta phalantha`, Priority `34.21`)
- **PASS** `scenario_2_noise`: expected `Environmental Noise`, got `Environmental Noise` (`Environmental Noise`, Priority `2.0`)
- **PASS** `scenario_3_unknown`: expected `Unknown Biological Pattern`, got `Unknown Biological Pattern` (`Unknown Biological Pattern`, Priority `97.12`)
- **PASS** `scenario_4_conflict`: expected `Ambiguous / Low-Confidence`, got `Ambiguous / Low-Confidence` (`Review Needed (Aves vs Amphibia)`, Priority `66.6`)
