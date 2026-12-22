# Nilgiris Echoes — Real Dataset Evaluation & Ablation Report

## Pitch Proof Headline Metrics (Real `nilgiris_dataset` Unseen Splits)

- **Known Taxon Accuracy (`test/manifest.csv`, n=14):** 92.9% (Macro-F1: 0.857)
- **Unknown Detection (`unknown_pool`, Duttaphrynus melanostictus & Macaca radiata):** AUROC = **0.8333**, F1 = **0.7368**
- **ESC-10 Environmental Noise Rejection (`noise_pool` held-out, n=8):** **100.0%**
- **Unsupervised Unknown Clustering (`unknown_pool`):** 3 clusters | Silhouette = `0.5745` | ARI = `0.8591`
- **Validation Temperature Scaling:** `T_audio=0.62`, `T_vision=0.62`

## Ablation Table

| Mode | Blur Stress | Known Acc | Unknown AUROC | Unknown F1 | Noise Rejection |
| --- | --- | ---: | ---: | ---: | ---: |
| audio_only | False | 75.0% | N/A | N/A | 100.0% |
| vision_only | False | 100.0% | 0.833 | 0.737 | N/A |
| equal_fusion | False | 92.9% | 0.833 | 0.737 | 100.0% |
| dynamic_fusion | False | 92.9% | 0.833 | 0.737 | 100.0% |
| dynamic_fusion | True | 21.4% | 0.789 | 0.000 | 100.0% |

## 4 Real Golden Demo Scenarios Verification

- **PASS** `scenario_1_known`: expected `Known Species`, got `Known Species` (`Insecta — Phalanta phalantha`, Priority `32.28`)
- **PASS** `scenario_2_noise`: expected `Environmental Noise`, got `Environmental Noise` (`Environmental Noise`, Priority `2.0`)
- **PASS** `scenario_3_unknown`: expected `Unknown Biological Pattern`, got `Unknown Biological Pattern` (`Unknown Biological Pattern`, Priority `88.05`)
- **PASS** `scenario_4_conflict`: expected `Ambiguous / Low-Confidence`, got `Ambiguous / Low-Confidence` (`Review Needed (Aves vs Amphibia)`, Priority `42.0`)
