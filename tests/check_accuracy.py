import json
from src.evaluate_ablation import run_ablation_and_verify
from src.ghost_population import run_ghost_population_pipeline
from src.footprint_model import train_footprint_model

# 1. Main Mission (Camera-Trap Vision + Bioacoustic Audio + Open-Set Fusion)
main_metrics = run_ablation_and_verify(force_train=False)
print("\n=== 1. MAIN MISSION ACCURACY ===")
print(json.dumps(main_metrics["headline_metrics"], indent=2))
for row in main_metrics["ablation_table"]:
    print(
        f"  {row['mode']:14s} | blur={str(row['blur_stress']):5s} | "
        f"known_acc={row['known_accuracy']} | unknown_f1={row['unknown_f1']} | "
        f"unknown_auroc={row['unknown_auroc']} | noise_rej={row['noise_rejection_rate']}"
    )

# 2. 12th-Hour Bonus Mission (The Ghost Population — CAL GroupKFold)
bonus_metrics = run_ghost_population_pipeline()
print("\n=== 2. BONUS MISSION (GHOST POPULATION) ===")
print(json.dumps(bonus_metrics["cal_validation_metrics"], indent=2))

# 3. Wildlife Footprint / Track Recognition (5 Nilgiri Track Guilds)
fp_metrics = train_footprint_model()
print("\n=== 3. FOOTPRINT / TRACK RECOGNITION ===")
print(json.dumps(fp_metrics, indent=2))