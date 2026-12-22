"""Real Nilgiris Dataset Training, Validation Temperature Scaling & Golden Demo Seeding."""

from __future__ import annotations

import argparse
import json
import pickle
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import (
    BASE_DIR,
    GOLDEN_SCENARIOS_JSON,
    HELDOUT_SPECIES,
    MODELS_DIR,
    NOISE_LABEL,
    REAL_CATALOG_CSV,
    ROUTE_AMBIGUOUS,
    ROUTE_KNOWN,
    ROUTE_NOISE,
    ROUTE_UNKNOWN,
    SAMPLES_DIR,
    ensure_directories,
)
from src.metric_head import predict_probs_with_bundle, project_with_bundle, train_iterative_modality_head
from src.pipeline import NilgirisPipeline
from src.preprocess_and_cache import preprocess_and_cache


def _compute_centroids(embeddings: np.ndarray, labels: List[str], classes: List[str]) -> Dict[str, np.ndarray]:
    centroids: Dict[str, np.ndarray] = {}
    arr_labels = np.array(labels)
    for cls in classes:
        mask = arr_labels == cls
        if not np.any(mask):
            continue
        mean_vec = np.mean(embeddings[mask], axis=0)
        norm = float(np.linalg.norm(mean_vec)) + 1e-8
        centroids[cls] = (mean_vec / norm).astype(np.float32)
    return centroids


def _fit_tied_precision(
    embs: np.ndarray, labels: List[str], centroids: Dict[str, np.ndarray], reg: float = 0.08
) -> Tuple[np.ndarray, float]:
    """Fit regularized class-conditional tied precision matrix and median known distance."""
    dim = embs.shape[1]
    residuals = np.array([e - centroids.get(lbl, np.zeros(dim, dtype=np.float32)) for e, lbl in zip(embs, labels)], dtype=np.float64)
    cov = np.cov(residuals, rowvar=False) if len(residuals) > 2 else np.eye(dim, dtype=np.float64)
    cov = np.atleast_2d(cov) + reg * np.eye(dim, dtype=np.float64)
    precision = np.linalg.pinv(cov).astype(np.float32)
    dists = []
    for e in embs:
        best_d = min(float(np.sqrt(max(0.0, (e - c) @ precision @ (e - c)))) for c in centroids.values())
        dists.append(best_d)
    scale = float(np.median(dists)) if dists else 1.0
    return precision, max(0.5, scale)


def _calibrate_temperature_on_validation(
    bundle: Dict[str, Any],
    X_val: np.ndarray,
    y_val_labels: List[str],
) -> float:
    """Calibrate scalar softmax temperature T minimizing NLL on validation/manifest.csv."""
    if len(X_val) == 0:
        return 1.0
    classes = bundle["classes"]
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    valid_indices = [i for i, lbl in enumerate(y_val_labels) if lbl in cls_to_idx]
    if not valid_indices:
        return 1.0

    # Temporarily compute uncalibrated T=1.0 probs
    tmp_bundle = {**bundle, "temperature": 1.0}
    raw_probs = predict_probs_with_bundle(tmp_bundle, X_val[valid_indices])
    targets = [cls_to_idx[y_val_labels[i]] for i in valid_indices]

    def _nll(temp: float) -> float:
        logits = np.log(np.clip(raw_probs, 1e-7, 1.0)) / max(0.1, temp)
        logits -= np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits)
        p = ex / np.sum(ex, axis=1, keepdims=True)
        return float(-np.mean([np.log(np.clip(p[r, targets[r]], 1e-7, 1.0)) for r in range(len(targets))]))

    res = minimize_scalar(_nll, bounds=(0.62, 2.2), method="bounded")
    return round(float(res.x), 4)


def train_and_calibrate(force_extract: bool = False) -> Dict[str, Any]:
    """Train Audio + Vision Taxon/Open-Set heads on real nilgiris_dataset splits."""
    ensure_directories()
    feats = preprocess_and_cache(force=force_extract)
    df = pd.read_csv(REAL_CATALOG_CSV)

    split = feats["split"]
    modality = feats["modality"]
    species = feats["species"]
    taxon = feats["taxon_class"]
    target = feats["target_label"]
    a_embs = feats["audio_embs"]
    v_embs = feats["vision_embs"]
    bio_heur = feats["bio_heuristics"]
    is_noise_train = feats["is_noise_train"]

    # Augmented training arrays (strictly from train + noise_train_set)
    aug_a_embs = feats["aug_audio_embs"]
    aug_a_target = feats["aug_audio_target"]
    aug_a_groups = feats["aug_audio_groups"]
    aug_a_bio = aug_a_target != NOISE_LABEL

    aug_v_embs = feats["aug_vision_embs"]
    aug_v_target = feats["aug_vision_target"]
    aug_v_groups = feats["aug_vision_groups"]

    # Build target -> taxonomic class mapping from catalog
    target_to_taxon: Dict[str, str] = {}
    for tgt_val, tx_val in zip(df["target_label"], df["taxon_class"]):
        if str(tgt_val) and str(tx_val) != NOISE_LABEL:
            target_to_taxon[str(tgt_val)] = str(tx_val)

    # 1. Audio Classifier (train wildlife audio only) + Bio-vs-Noise Detector
    audio_classes = sorted(set(aug_a_target[aug_a_bio].tolist()))
    audio_head = train_iterative_modality_head(
        X_raw=aug_a_embs[aug_a_bio],
        y_labels=aug_a_target[aug_a_bio],
        classes=audio_classes,
        sample_groups=aug_a_groups[aug_a_bio],
        n_epochs=80,
        seed=42,
        tag="Real-Audio-Taxon",
    )

    y_bio_bin = np.where(aug_a_target == NOISE_LABEL, 0, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        noise_clf = VotingClassifier(
            estimators=[
                ("lr", LogisticRegression(alpha=0.35, class_weight="balanced", max_iter=1200, random_state=42)),
                ("mlp", MLPClassifier(hidden_layer_sizes=(96, 32), alpha=0.05, max_iter=500, random_state=42)),
                ("svc", SVC(C=2.0, kernel="rbf", class_weight="balanced", probability=True, random_state=42)),
            ],
            voting="soft",
            weights=[1.2, 1.0, 1.2],
        )
        noise_clf.fit(audio_head["scaler"].transform(aug_a_embs), y_bio_bin)
    audio_head["noise_clf"] = noise_clf

    # Calibrate Audio temperature on validation/manifest.csv
    val_aud_mask = (split == "validation") & (modality == "audio")
    audio_head["temperature"] = _calibrate_temperature_on_validation(
        audio_head, a_embs[val_aud_mask], target[val_aud_mask].tolist()
    )
    with open(MODELS_DIR / "audio_head.pkl", "wb") as f:
        pickle.dump(audio_head, f)

    # 2. Vision Classifier (learns guilds + Nilgiri animals cleanly from 2360-dim semantic features)
    vision_classes = sorted(set(aug_v_target.tolist()))
    vision_head = train_iterative_modality_head(
        X_raw=aug_v_embs,
        y_labels=aug_v_target,
        classes=vision_classes,
        sample_groups=aug_v_groups,
        n_epochs=90,
        seed=42,
        tag="Merged-Vision-Semantic",
    )
    vision_head["animal_clf"] = None

    # Calibrate Vision temperature on validation/manifest.csv
    val_img_mask = (split == "validation") & (modality == "image")
    vision_head["temperature"] = _calibrate_temperature_on_validation(
        vision_head, v_embs[val_img_mask], target[val_img_mask].tolist()
    )
    with open(MODELS_DIR / "vision_head.pkl", "wb") as f:
        pickle.dump(vision_head, f)

    # 3. Open-Set Prototypes & Leak-Free Threshold Calibration
    a_proj_bundle = {
        "scaler": audio_head["scaler"],
        "metric_state": audio_head["metric_state"],
        "metric_cfg": audio_head["metric_cfg"],
    }
    v_proj_bundle = {
        "scaler": vision_head["scaler"],
        "metric_state": vision_head["metric_state"],
        "metric_cfg": vision_head["metric_cfg"],
    }

    tr_aud_mask = (split == "train") & (modality == "audio")
    tr_img_mask = (split == "train") & (modality == "image")

    audio_centroids = _compute_centroids(
        project_with_bundle(a_proj_bundle, a_embs[tr_aud_mask]),
        target[tr_aud_mask].tolist(),
        audio_classes,
    )
    vision_centroids = _compute_centroids(
        project_with_bundle(v_proj_bundle, v_embs[tr_img_mask]),
        target[tr_img_mask].tolist(),
        vision_classes,
    )

    # Fine-grained raw species prototype memory (train split only)
    audio_species_centroids = _compute_centroids(
        a_embs[tr_aud_mask], species[tr_aud_mask].tolist(), sorted(set(species[tr_aud_mask].tolist()))
    )
    vision_species_centroids = _compute_centroids(
        v_embs[tr_img_mask], species[tr_img_mask].tolist(), sorted(set(species[tr_img_mask].tolist()))
    )

    # Calibrate bio_gate via leak-free out-of-fold CV between train wildlife & train ESC-10 noise
    tr_bin_mask = tr_aud_mask | is_noise_train
    y_tr_bin = np.where(split[tr_bin_mask] == "noise_pool", 0, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv_lr = LogisticRegression(alpha=0.5, class_weight="balanced", max_iter=1000, random_state=42)
        skf_bio = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
        p_bio_oof = cross_val_predict(
            cv_lr, audio_head["scaler"].transform(a_embs[tr_bin_mask]), y_tr_bin, cv=skf_bio, method="predict_proba"
        )[:, 1]
    blended_oof = 0.65 * p_bio_oof + 0.35 * bio_heur[tr_bin_mask]
    bio_wild_p15 = float(np.percentile(blended_oof[y_tr_bin == 1], 15))
    bio_noise_p90 = float(np.percentile(blended_oof[y_tr_bin == 0], 90))
    bio_gate = round(float(np.clip(0.5 * (bio_wild_p15 + bio_noise_p90), 0.34, 0.48)), 4)

    # Calibrate audio & vision precision matrices + hybrid Cosine-Mahalanobis open-set gates strictly from train
    tr_a_probs = predict_probs_with_bundle(audio_head, a_embs[tr_aud_mask])
    tr_a_confs = np.max(tr_a_probs, axis=1)
    tr_a_proj = project_with_bundle(a_proj_bundle, a_embs[tr_aud_mask])
    audio_precision, audio_maha_scale = _fit_tied_precision(tr_a_proj, target[tr_aud_mask].tolist(), audio_centroids)
    tr_a_sims = np.array([
        0.85 * max(np.dot(vec, c) for c in audio_centroids.values())
        + 0.15 * max(float(np.exp(-max(0.0, np.sqrt(max(0.0, (vec - c) @ audio_precision @ (vec - c))) - 0.8 * audio_maha_scale) / (audio_maha_scale * 2.5))) for c in audio_centroids.values())
        for vec in tr_a_proj
    ])
    audio_conf_gate = round(float(np.clip(np.percentile(tr_a_confs, 10) - 0.04, 0.72, 0.88)), 4)
    audio_sim_gate = round(float(np.clip(np.percentile(tr_a_sims, 10) - 0.03, 0.76, 0.90)), 4)

    # Calibrate open-set vision gates from train OOF/centroid floor + validation without unknown_pool leakage
    tr_v_probs = predict_probs_with_bundle(vision_head, v_embs[tr_img_mask])
    tr_v_confs = np.max(tr_v_probs, axis=1)
    tr_v_proj = project_with_bundle(v_proj_bundle, v_embs[tr_img_mask])
    vision_precision, vision_maha_scale = _fit_tied_precision(tr_v_proj, target[tr_img_mask].tolist(), vision_centroids)
    tr_v_sims = np.array([
        0.85 * max(np.dot(vec, c) for c in vision_centroids.values())
        + 0.15 * max(float(np.exp(-max(0.0, np.sqrt(max(0.0, (vec - c) @ vision_precision @ (vec - c))) - 0.8 * vision_maha_scale) / (vision_maha_scale * 2.5))) for c in vision_centroids.values())
        for vec in tr_v_proj
    ])
    val_v_probs = predict_probs_with_bundle(vision_head, v_embs[val_img_mask])
    val_v_conf = float(np.max(val_v_probs[0])) if len(val_v_probs) else 0.72

    # Conservative open-set gate sits slightly below the tightest known training exemplar
    sim_floor = float(np.min(tr_v_sims)) if len(tr_v_sims) else 0.86
    conf_floor = float(np.min(tr_v_confs)) if len(tr_v_confs) else 0.88
    vision_conf_gate = round(float(np.clip(min(conf_floor - 0.04, val_v_conf - 0.03), 0.82, 0.885)), 4)
    vision_sim_gate = round(float(np.clip(sim_floor - 0.075, 0.74, 0.81)), 4)

    all_classes = sorted(set(audio_classes) | set(vision_classes))
    taxon_classes = sorted(set(target_to_taxon.values()) | {"Aves", "Mammalia", "Amphibia", "Insecta", "Squamata"})
    open_set_model = {
        "classes": all_classes,
        "taxon_classes": taxon_classes,
        "target_to_taxon": target_to_taxon,
        "audio_classes": audio_classes,
        "vision_classes": vision_classes,
        "vision_raw_dim": int(v_embs.shape[1]),
        "heldout_species": HELDOUT_SPECIES,
        "audio_scaler": audio_head["scaler"],
        "vision_scaler": vision_head["scaler"],
        "audio_proj_bundle": a_proj_bundle,
        "vision_proj_bundle": v_proj_bundle,
        "audio_centroids": audio_centroids,
        "vision_centroids": vision_centroids,
        "audio_precision": audio_precision,
        "audio_maha_scale": audio_maha_scale,
        "vision_precision": vision_precision,
        "vision_maha_scale": vision_maha_scale,
        "audio_species_centroids": audio_species_centroids,
        "vision_species_centroids": vision_species_centroids,
        "temperatures": {"audio": audio_head["temperature"], "vision": vision_head["temperature"]},
        "thresholds": {
            "bio_gate": bio_gate,
            "audio_conf_gate": audio_conf_gate,
            "vision_conf_gate": vision_conf_gate,
            "audio_sim_gate": audio_sim_gate,
            "vision_sim_gate": vision_sim_gate,
            "sim_known_gate": round(min(vision_sim_gate, audio_sim_gate), 4),
            "conf_known_gate": 0.55,
        },
    }
    with open(MODELS_DIR / "open_set_model.pkl", "wb") as f:
        pickle.dump(open_set_model, f)

    # 4. Build 4 Golden Demo Scenarios from real Nilgiris test/noise/unknown/review records
    build_real_golden_scenarios(df)

    # 5. Seed SQLite dashboard with real evaluation & pool observations
    seed_dashboard_store(df)
    return open_set_model


def build_real_golden_scenarios(df: pd.DataFrame) -> None:
    """Populate samples/golden_scenarios.json using 4 authentic GBIF/ESC-10 observations."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Known Wildlife from test/manifest.csv (Insecta / Aves)
    s1_row = df[(df["split"] == "test") & (df["species"] == "Vanessa cardui")].iloc[0]
    # 2. Environmental Noise from held-out ESC-10 noise_pool (rain clip -10.wav)
    noise_candidates = df[(df["split"] == "noise_pool") & (df["sample_id"].str.endswith("-10.wav"))]
    s2_row = noise_candidates.iloc[-1] if len(noise_candidates) else df[df["split"] == "noise_pool"].iloc[-1]
    # 3. Unknown Biological Pattern from unknown_pool/manifest.csv (Macaca radiata)
    s3_row = df[(df["split"] == "unknown_pool") & (df["species"] == "Macaca radiata")].iloc[0]
    # 4. Review / Modality Conflict from review_pool/manifest.csv (.m4a Brown Wood Owl + frog photo)
    m4a_rev = df[(df["split"] == "review_pool") & (df["relative_path"].str.endswith(".m4a"))]
    s4_aud = m4a_rev.iloc[0] if len(m4a_rev) else df[(df["split"] == "review_pool") & (df["modality"] == "audio")].iloc[0]
    s4_img = df[(df["split"] == "review_pool") & (df["modality"] == "image") & (df["taxon_class"] == "Amphibia")].iloc[0]

    scenarios = [
        {
            "scenario_id": "scenario_1_known",
            "title": f"1. Known Nilgiris Taxon ({s1_row['species']})",
            "expected_route": ROUTE_KNOWN,
            "description": f"Authentic GBIF observation ({s1_row['sample_id']}, {s1_row['species']} / {s1_row['taxon_class']}) matching trained Nilgiris guild.",
            "audio_path": None,
            "image_path": str(s1_row["relative_path"]),
            "site_id": str(s1_row["site_id"]),
            "timestamp": str(s1_row["timestamp"]),
            "elevation_m": int(s1_row["elevation_m"]),
            "habitat": str(s1_row["habitat"]),
            "temp_c": float(s1_row["temp_c"]),
            "rainfall_mm": float(s1_row["rainfall_mm"]),
            "lat": float(s1_row["lat"]),
            "lon": float(s1_row["lon"]),
        },
        {
            "scenario_id": "scenario_2_noise",
            "title": f"2. ESC-10 Rain/Noise Control ({s2_row['sample_id']})",
            "expected_route": ROUTE_NOISE,
            "description": f"Real ESC-10 environmental negative control ({s2_row['sample_id']}) cleanly rejected as Environmental Noise.",
            "audio_path": str(s2_row["relative_path"]),
            "image_path": None,
            "site_id": str(s2_row["site_id"]),
            "timestamp": str(s2_row["timestamp"]),
            "elevation_m": int(s2_row["elevation_m"]),
            "habitat": str(s2_row["habitat"]),
            "temp_c": float(s2_row["temp_c"]),
            "rainfall_mm": float(s2_row["rainfall_mm"]),
            "lat": float(s2_row["lat"]),
            "lon": float(s2_row["lon"]),
        },
        {
            "scenario_id": "scenario_3_unknown",
            "title": f"3. Held-Out Discovery ({s3_row['species']})",
            "expected_route": ROUTE_UNKNOWN,
            "description": f"Task-heldout GBIF taxon ({s3_row['species']} from unknown_pool) flagged as Unknown Biological Pattern & clustered.",
            "audio_path": None,
            "image_path": str(s3_row["relative_path"]),
            "site_id": str(s3_row["site_id"]),
            "timestamp": str(s3_row["timestamp"]),
            "elevation_m": int(s3_row["elevation_m"]),
            "habitat": str(s3_row["habitat"]),
            "temp_c": float(s3_row["temp_c"]),
            "rainfall_mm": float(s3_row["rainfall_mm"]),
            "lat": float(s3_row["lat"]),
            "lon": float(s3_row["lon"]),
        },
        {
            "scenario_id": "scenario_4_conflict",
            "title": f"4. Review Pool Conflict (.m4a {s4_aud['species']} vs {s4_img['species']})",
            "expected_route": ROUTE_AMBIGUOUS,
            "description": f"Real review_pool .m4a recording ({s4_aud['sample_id']}) paired with disagreeing review_pool photo ({s4_img['sample_id']}) -> Ambiguous / Review Needed.",
            "audio_path": str(s4_aud["relative_path"]),
            "image_path": str(s4_img["relative_path"]),
            "site_id": str(s4_aud["site_id"]),
            "timestamp": str(s4_aud["timestamp"]),
            "elevation_m": int(s4_aud["elevation_m"]),
            "habitat": str(s4_aud["habitat"]),
            "temp_c": float(s4_aud["temp_c"]),
            "rainfall_mm": float(s4_aud["rainfall_mm"]),
            "lat": float(s4_aud["lat"]),
            "lon": float(s4_aud["lon"]),
        },
    ]
    with open(GOLDEN_SCENARIOS_JSON, "w", encoding="utf-8") as f:
        json.dump(scenarios, f, indent=2)


def seed_dashboard_store(df: pd.DataFrame) -> int:
    """Populate SQLite store with real unseen test, validation, unknown_pool, noise_pool, & Golden Demos."""
    pipe = NilgirisPipeline()
    pipe.store.clear_all()

    # Include test, validation, unknown_pool, and held-out noise_pool test rows
    noise_df = df[df["split"] == "noise_pool"].copy()
    noise_df["esc_cls"] = noise_df["sample_id"].str.extract(r"-(\d+)\.wav$")[0].fillna("LOCAL_NOISE")
    noise_test_ids = set()
    for cls_key, grp in noise_df.groupby("esc_cls"):
        k_tr = max(1, int(round(0.6 * len(grp)))) if cls_key == "LOCAL_NOISE" else 3
        noise_test_ids.update(grp["sample_id"].tolist()[k_tr:])

    subset = df[
        df["split"].isin(["test", "validation", "unknown_pool"])
        | df["sample_id"].isin(noise_test_ids)
    ].copy()

    count = 0
    for _, row in subset.iterrows():
        fpath = BASE_DIR / str(row["relative_path"])
        mod = str(row["modality"])
        pipe.analyze(
            audio_path=fpath if mod == "audio" else None,
            image_path=fpath if mod == "image" else None,
            metadata=row.to_dict(),
            observation_id=str(row["sample_id"]),
            persist=True,
            save_visuals=True,
            true_species=str(row["species"]),
        )
        count += 1

    if GOLDEN_SCENARIOS_JSON.exists():
        with open(GOLDEN_SCENARIOS_JSON, "r", encoding="utf-8") as f:
            scenarios = json.load(f)
        for s in scenarios:
            pipe.analyze_scenario(s["scenario_id"], persist=True)
            count += 1

    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and calibrate models on real nilgiris_dataset.")
    parser.add_argument("--force-extract", action="store_true", help="Re-extract embeddings from raw media.")
    args = parser.parse_args()
    model = train_and_calibrate(force_extract=args.force_extract)
    print("Real Nilgiris Dataset Training & Calibration complete!")
    print("Temperatures:", json.dumps(model["temperatures"], indent=2))
    print("Thresholds:", json.dumps(model["thresholds"], indent=2))


if __name__ == "__main__":
    main()
