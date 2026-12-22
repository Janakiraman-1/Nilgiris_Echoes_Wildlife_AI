# Nilgiris Echoes — Real Dataset Evaluation & Ablation Report

## Pitch Proof Headline Metrics (Real `nilgiris_dataset` Unseen Splits)

- **Known Taxon Accuracy (`test/manifest.csv`, n=26):** 92.3% (Macro-F1: 0.836)
- **Unknown Detection (`unknown_pool`, Duttaphrynus melanostictus & Macaca radiata):** AUROC = **0.9394**, F1 = **0.8923**
- **ESC-10 Environmental Noise Rejection (`noise_pool` held-out, n=14):** **92.9%**
- **Unsupervised Unknown Clustering (`unknown_pool`):** 4 clusters | Silhouette = `0.6958` | ARI = `0.6096`
- **Validation Temperature Scaling:** `T_audio=0.62`, `T_vision=0.62`

## Ablation Table

| Mode | Blur Stress | Known Acc | Unknown AUROC | Unknown F1 | Noise Rejection |
| --- | --- | ---: | ---: | ---: | ---: |
| audio_only | False | 87.5% | N/A | 0.957 | 92.9% |
| vision_only | False | 100.0% | 0.856 | 0.737 | N/A |
| equal_fusion | False | 92.3% | 0.939 | 0.892 | 92.9% |
| dynamic_fusion | False | 92.3% | 0.939 | 0.892 | 92.9% |
| dynamic_fusion | True | 53.8% | 0.685 | 0.800 | 92.9% |

## 4 Real Golden Demo Scenarios Verification

- **PASS** `scenario_1_known`: expected `Known Species`, got `Known Species` (`Insecta — Phalanta phalantha`, Priority `32.28`)
- **PASS** `scenario_2_noise`: expected `Environmental Noise`, got `Environmental Noise` (`Environmental Noise`, Priority `2.0`)
- **PASS** `scenario_3_unknown`: expected `Unknown Biological Pattern`, got `Unknown Biological Pattern` (`Unknown Biological Pattern`, Priority `88.79`)
- **PASS** `scenario_4_conflict`: expected `Ambiguous / Low-Confidence`, got `Ambiguous / Low-Confidence` (`Review Needed (Aves vs Amphibia)`, Priority `63.78`)
