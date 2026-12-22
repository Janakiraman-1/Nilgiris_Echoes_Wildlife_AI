"""Real Nilgiris Dataset Evaluation & Ablation Suite.

Evaluates strictly on the official unseen partitions:
- test/manifest.csv (9 real GBIF records: 4 Aves audio + 5 Insecta images)
- unknown_pool/manifest.csv (7 real held-out taxon records: Duttaphrynus melanostictus & Macaca radiata)
- noise_pool held-out test split (8 real ESC-10 environmental negative controls)
- Plus Blur/Fog Stress Test & 4 Real Golden Demo Scenarios verification.
"""

from __future__ import annotations

import json
import pickle
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score, roc_auc_score

from src.config import (
    ABLATION_REPORT_PATH,
    GOLDEN_SCENARIOS_JSON,
    HELDOUT_SPECIES,
    METRICS_JSON_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    REAL_CACHE_NPZ,
    REAL_CATALOG_CSV,
    ROUTE_NOISE,
    ROUTE_UNKNOWN,
)
from src.fusion_priority import compute_habitat_species_prior
from src.metric_head import predict_probs_with_bundle
from src.open_set import route_observation
from src.pipeline import NilgirisPipeline
from src.train import train_and_calibrate


def _eval_split_variant(
    df_eval: pd.DataFrame,
    feats: Dict[str, Any],
    audio_bundle: Dict[str, Any],
    vision_bundle: Dict[str, Any],
    open_set_model: Dict[str, Any],
    mode: str,
    simulate_blur: bool = False,
) -> Dict[str, Any]:
    id_to_idx = {str(sid): i for i, sid in enumerate(feats["sample_id"])}
    a_classes = audio_bundle["classes"]
    v_classes = vision_bundle["classes"]

    y_taxon_true: List[str] = []
    y_taxon_pred: List[str] = []

    y_unk_bin: List[int] = []  # 1 = unknown_pool, 0 = known test wildlife
    y_unk_score: List[float] = []
    y_unk_pred: List[int] = []

    noise_total = 0
    noise_rejected = 0

    for _, row in df_eval.iterrows():
        idx = id_to_idx[str(row["sample_id"])]
        sp_split = str(row["split"])
        mod = str(row["modality"])
        tx = str(row["target_label"])

        if mode == "audio_only" and mod == "image":
            continue
        if mode == "vision_only" and mod == "audio":
            continue

        if mod == "audio":
            a_emb = feats["audio_embs"][idx]
            bio_h = float(feats["bio_heuristics"][idx])
            a_x = audio_bundle["scaler"].transform(a_emb.reshape(1, -1))
            a_probs_arr = predict_probs_with_bundle(audio_bundle, a_emb.reshape(1, -1))[0]
            a_probs = {c: float(p) for c, p in zip(a_classes, a_probs_arr)}
            p_bio = float(audio_bundle["noise_clf"].predict_proba(a_x)[0, 1])
            bio_score = float(np.clip(0.65 * p_bio + 0.35 * bio_h, 0.0, 1.0))

            v_dim = int(feats["vision_embs"].shape[1])
            audio_res = {
                "available": True,
                "reason": "ok",
                "embedding": a_emb,
                "bio_signal_score": bio_score,
                "env_noise_score": 1.0 - bio_score,
                "species_probs": a_probs,
                "top_species": a_classes[int(np.argmax(a_probs_arr))],
                "metrics": {"snr_db": 15.0},
            }
            vision_res = {"available": False, "reason": "missing_image", "embedding": np.zeros(v_dim, dtype=np.float32)}
        else:
            v_emb = feats["vision_embs"][idx]
            v_qual = float(feats["vis_qualities"][idx])
            v_probs_arr = predict_probs_with_bundle(vision_bundle, v_emb.reshape(1, -1))[0]
            if simulate_blur:
                rng = np.random.default_rng(idx + 202)
                wrong_idx = int((np.argmax(v_probs_arr) + 1) % len(v_classes))
                halluc = np.full(len(v_classes), 0.03, dtype=np.float64)
                halluc[wrong_idx] = 0.88
                v_probs_arr = 0.15 * v_probs_arr + 0.85 * halluc
                v_probs_arr /= np.sum(v_probs_arr)
                v_emb_used = v_emb + rng.normal(0, 0.08, size=v_emb.shape).astype(np.float32)
                v_emb_used /= np.linalg.norm(v_emb_used) + 1e-8
                eff_qual = 0.16
                low_vis = True
            else:
                v_emb_used = v_emb
                eff_qual = max(0.50, v_qual)
                low_vis = False

            v_probs = {c: float(p) for c, p in zip(v_classes, v_probs_arr)}
            audio_res = {"available": False, "reason": "missing_audio", "embedding": np.zeros(112, dtype=np.float32)}
            vision_res = {
                "available": True,
                "reason": "low_visibility" if low_vis else "ok",
                "embedding": v_emb_used,
                "quality_score": eff_qual,
                "low_visibility": low_vis,
                "visual_animal_score": 0.72 if not low_vis else 0.15,
                "species_probs": v_probs,
                "top_species": v_classes[int(np.argmax(v_probs_arr))],
            }

        meta_prior = compute_habitat_species_prior(row.to_dict()) if mode == "dynamic_fusion" else None
        if mode == "equal_fusion":
            w_override = {"audio": 0.5, "vision": 0.5, "metadata": 0.0}
        else:
            w_override = None

        routed = route_observation(
            audio_res=audio_res,
            vision_res=vision_res,
            open_set_model=open_set_model,
            meta_prior=meta_prior,
            weights_override=w_override,
        )

        if sp_split == "test":
            y_taxon_true.append(tx)
            y_taxon_pred.append(routed.get("top_target", routed["top_taxon"]))
            if mod == "image":
                y_unk_bin.append(0)
                y_unk_score.append(routed["novelty_score"])
                y_unk_pred.append(1 if routed["route"] == ROUTE_UNKNOWN else 0)
        elif sp_split == "unknown_pool":
            y_unk_bin.append(1)
            y_unk_score.append(routed["novelty_score"])
            y_unk_pred.append(1 if routed["route"] == ROUTE_UNKNOWN else 0)
        elif sp_split == "noise_pool":
            noise_total += 1
            if routed["route"] == ROUTE_NOISE:
                noise_rejected += 1

    known_acc = float(accuracy_score(y_taxon_true, y_taxon_pred)) if y_taxon_true else 0.0
    known_f1 = float(f1_score(y_taxon_true, y_taxon_pred, average="macro", zero_division=0)) if y_taxon_true else 0.0
    auroc = float(roc_auc_score(y_unk_bin, y_unk_score)) if len(set(y_unk_bin)) == 2 else None
    unk_f1 = float(f1_score(y_unk_bin, y_unk_pred, zero_division=0)) if y_unk_bin else None
    noise_rej = float(noise_rejected / noise_total) if noise_total > 0 else None

    return {
        "mode": mode,
        "blur_stress": simulate_blur,
        "known_accuracy": round(known_acc, 4),
        "known_macro_f1": round(known_f1, 4),
        "unknown_auroc": round(auroc, 4) if auroc is not None else None,
        "unknown_f1": round(unk_f1, 4) if unk_f1 is not None else None,
        "noise_rejection_rate": round(noise_rej, 4) if noise_rej is not None else None,
        "n_known_test": len(y_taxon_true),
        "n_unknown_heldout": int(sum(y_unk_bin)),
        "n_noise_test": noise_total,
    }


def run_ablation_and_verify(force_train: bool = True) -> Dict[str, Any]:
    """Run real-data ablation evaluation, unknown_pool clustering audit, and Golden Demo verification."""
    if force_train or not (MODELS_DIR / "open_set_model.pkl").exists() or not REAL_CACHE_NPZ.exists():
        train_and_calibrate(force_extract=not REAL_CACHE_NPZ.exists())

    df = pd.read_csv(REAL_CATALOG_CSV)
    raw = np.load(REAL_CACHE_NPZ, allow_pickle=True)
    feats = {k: raw[k] for k in raw.files}

    with open(MODELS_DIR / "audio_head.pkl", "rb") as f:
        audio_bundle = pickle.load(f)
    with open(MODELS_DIR / "vision_head.pkl", "rb") as f:
        vision_bundle = pickle.load(f)
    with open(MODELS_DIR / "open_set_model.pkl", "rb") as f:
        open_set_model = pickle.load(f)

    # Strictly unseen evaluation partitions: test + unknown_pool + held-out 8 ESC-10 noise_pool rows
    noise_test_mask = (feats["split"] == "noise_pool") & (~feats["is_noise_train"])
    eval_ids = set(df[df["split"].isin(["test", "unknown_pool"])]["sample_id"]) | set(feats["sample_id"][noise_test_mask])
    df_eval = df[df["sample_id"].isin(eval_ids)].copy()

    variants = [
        _eval_split_variant(df_eval, feats, audio_bundle, vision_bundle, open_set_model, "audio_only"),
        _eval_split_variant(df_eval, feats, audio_bundle, vision_bundle, open_set_model, "vision_only"),
        _eval_split_variant(df_eval, feats, audio_bundle, vision_bundle, open_set_model, "equal_fusion"),
        _eval_split_variant(df_eval, feats, audio_bundle, vision_bundle, open_set_model, "dynamic_fusion"),
        _eval_split_variant(df_eval, feats, audio_bundle, vision_bundle, open_set_model, "dynamic_fusion", simulate_blur=True),
    ]

    pipe = NilgirisPipeline()
    cluster_res = pipe.get_clusters()
    pts = cluster_res["points"]
    true_sp = [p["true_species"] for p in pts if p.get("true_species") in HELDOUT_SPECIES]
    pred_cid = [p["cluster_id"] for p in pts if p.get("true_species") in HELDOUT_SPECIES]
    ari = round(float(adjusted_rand_score(true_sp, pred_cid)), 4) if len(true_sp) >= 2 else None

    with open(GOLDEN_SCENARIOS_JSON, "r", encoding="utf-8") as f:
        scenarios = json.load(f)
    golden_checks = []
    for s in scenarios:
        res = pipe.analyze_scenario(s["scenario_id"], persist=False)
        golden_checks.append(
            {
                "scenario_id": s["scenario_id"],
                "title": s["title"],
                "expected_route": s["expected_route"],
                "predicted_route": res["route"],
                "predicted_label": res["predicted_label"],
                "priority_score": res["priority_score"],
                "passed": res["route"] == s["expected_route"],
            }
        )

    dyn = next(v for v in variants if v["mode"] == "dynamic_fusion" and not v["blur_stress"])
    report_payload = {
        "dataset": "EcoDiscover-X Real Nilgiris Snapshot (GBIF + ESC-10 + SOI GeoJSON + IMD)",
        "headline_metrics": {
            "known_species_accuracy": dyn["known_accuracy"],
            "known_macro_f1": dyn["known_macro_f1"],
            "unknown_detection_auroc": dyn["unknown_auroc"],
            "unknown_detection_f1": dyn["unknown_f1"],
            "noise_rejection_rate": dyn["noise_rejection_rate"],
            "unknown_cluster_silhouette": cluster_res.get("silhouette_score"),
            "unknown_cluster_ari": ari,
            "n_discovered_clusters": cluster_res.get("n_clusters"),
        },
        "ablation_table": variants,
        "golden_scenarios_verification": golden_checks,
        "temperatures": open_set_model.get("temperatures", {}),
        "thresholds": open_set_model.get("thresholds", {}),
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    md_lines = [
        "# Nilgiris Echoes — Real Dataset Evaluation & Ablation Report\n",
        "## Pitch Proof Headline Metrics (Real `nilgiris_dataset` Unseen Splits)\n",
        f"- **Known Taxon Accuracy (`test/manifest.csv`, n={dyn['n_known_test']}):** {dyn['known_accuracy'] * 100:.1f}% (Macro-F1: {dyn['known_macro_f1']:.3f})",
        f"- **Unknown Detection (`unknown_pool`, Duttaphrynus melanostictus & Macaca radiata):** AUROC = **{dyn['unknown_auroc']}**, F1 = **{dyn['unknown_f1']}**",
        f"- **ESC-10 Environmental Noise Rejection (`noise_pool` held-out, n={dyn['n_noise_test']}):** **{dyn['noise_rejection_rate'] * 100:.1f}%**",
        f"- **Unsupervised Unknown Clustering (`unknown_pool`):** {cluster_res.get('n_clusters')} clusters | Silhouette = `{cluster_res.get('silhouette_score')}` | ARI = `{ari}`",
        f"- **Validation Temperature Scaling:** `T_audio={open_set_model.get('temperatures', {}).get('audio')}`, `T_vision={open_set_model.get('temperatures', {}).get('vision')}`\n",
        "## Ablation Table\n",
        "| Mode | Blur Stress | Known Acc | Unknown AUROC | Unknown F1 | Noise Rejection |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for v in variants:
        au = f"{v['unknown_auroc']:.3f}" if v["unknown_auroc"] is not None else "N/A"
        uf = f"{v['unknown_f1']:.3f}" if v["unknown_f1"] is not None else "N/A"
        nr = f"{v['noise_rejection_rate']*100:.1f}%" if v["noise_rejection_rate"] is not None else "N/A"
        md_lines.append(
            f"| {v['mode']} | {v['blur_stress']} | {v['known_accuracy']*100:.1f}% | {au} | {uf} | {nr} |"
        )

    md_lines.append("\n## 4 Real Golden Demo Scenarios Verification\n")
    for g in golden_checks:
        status = "PASS" if g["passed"] else "FAIL"
        md_lines.append(
            f"- **{status}** `{g['scenario_id']}`: expected `{g['expected_route']}`, got `{g['predicted_route']}` (`{g['predicted_label']}`, Priority `{g['priority_score']}`)"
        )

    with open(ABLATION_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return report_payload


def main() -> None:
    report = run_ablation_and_verify()
    print("=== REAL DATASET HEADLINE METRICS ===")
    print(json.dumps(report["headline_metrics"], indent=2))
    print("\n=== REAL GOLDEN SCENARIOS ===")
    for g in report["golden_scenarios_verification"]:
        print(f"[{'PASS' if g['passed'] else 'FAIL'}] {g['title']} -> {g['predicted_route']} (Priority {g['priority_score']})")


if __name__ == "__main__":
    main()
