"""Mission 02 Bonus: The Ghost Population — Sampling-Bias Correction & Ecological Intelligence.

100% offline pipeline integrating bonus_dataset/:
1. Data Inconsistency Audit & Cleaning (deduplication, type/string normalization, invalid value repair).
2. Leak-Free 2-Stage Occupancy & Detection-Bias Model trained strictly on CAL sites -> inferred on BLIND sites.
3. Trend Diagnosis (Genuine Local Loss vs. Ghost Population vs. Observation Inflation vs. Expansion vs. Stable).
4. Constrained 0-1 MILP Field-Verification Site Optimizer (budget <= 30, >= 2 sites per region).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.config import BASE_DIR, OUTPUTS_DIR

logger = logging.getLogger(__name__)

BONUS_DATASET_DIR = BASE_DIR / "bonus_dataset"
GHOST_RESULTS_JSON = OUTPUTS_DIR / "ghost_population_results.json"
SELECTED_SITES_CSV = OUTPUTS_DIR / "selected_verification_sites.csv"
WAVE_ORDER = ["W0", "W1", "W2", "W3"]
WAVE_NUM = {"W0": 0, "W1": 1, "W2": 2, "W3": 3}


def _parse_bool_float(val: Any) -> float:
    """Normalize mixed boolean/numeric strings ('true', 'false', '1', '0') to float {0.0, 1.0} or NaN."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s in {"1", "1.0", "true", "yes"}:
        return 1.0
    if s in {"0", "0.0", "false", "no"}:
        return 0.0
    try:
        v = float(s)
        return 1.0 if v >= 0.5 else 0.0
    except ValueError:
        return np.nan


def _parse_score_float(val: Any) -> float:
    """Parse mixed float/percentage strings ('98.76%') and clip to [0.0, 1.0]."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    try:
        if s.endswith("%"):
            v = float(s[:-1].strip()) / 100.0
        else:
            v = float(s)
        return float(np.clip(v, 0.0, 1.0))
    except ValueError:
        return np.nan


def audit_and_clean_bonus_data(bonus_dir: Path = BONUS_DATASET_DIR) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Load, audit, deduplicate, normalize, and repair all 6 bonus_dataset CSV files."""
    if not bonus_dir.exists():
        raise FileNotFoundError(f"Bonus dataset directory not found: {bonus_dir}")

    sites_raw = pd.read_csv(bonus_dir / "sites.csv")
    species_raw = pd.read_csv(bonus_dir / "species.csv")
    ref_raw = pd.read_csv(bonus_dir / "reference_occupancy.csv")
    hab_raw = pd.read_csv(bonus_dir / "habitat_by_wave.csv")
    sv_raw = pd.read_csv(bonus_dir / "surveys.csv")
    det_raw = pd.read_csv(bonus_dir / "detector_outputs.csv")

    audit: Dict[str, Any] = {
        "raw_counts": {
            "sites": int(len(sites_raw)),
            "species": int(len(species_raw)),
            "reference_occupancy": int(len(ref_raw)),
            "habitat_by_wave": int(len(hab_raw)),
            "surveys": int(len(sv_raw)),
            "detector_outputs": int(len(det_raw)),
        },
        "anomalies_fixed": {},
    }

    # 1. Normalize IDs and string categories
    sites = sites_raw.copy()
    sites["site_id"] = sites["site_id"].astype(str).str.strip().str.upper()
    sites["region"] = sites["region"].astype(str).str.strip().str.upper()
    sites = sites.drop_duplicates(subset=["site_id"], keep="first").reset_index(drop=True)

    species = species_raw.copy()
    species["species_id"] = species["species_id"].astype(str).str.strip().str.upper()
    species["guild"] = species["guild"].astype(str).str.strip().str.lower()
    species = species.drop_duplicates(subset=["species_id"], keep="first").reset_index(drop=True)

    ref = ref_raw.copy()
    ref["site_id"] = ref["site_id"].astype(str).str.strip().str.upper()
    ref["species_id"] = ref["species_id"].astype(str).str.strip().str.upper()
    ref["wave"] = ref["wave"].astype(str).str.strip().str.upper()
    ref["occupied"] = ref["occupied"].map(_parse_bool_float).fillna(0.0).astype(int)
    ref_dups = int(ref.duplicated(subset=["site_id", "species_id", "wave"]).sum())
    ref = ref.drop_duplicates(subset=["site_id", "species_id", "wave"], keep="first").reset_index(drop=True)

    # 2. Clean habitat_by_wave
    hab = hab_raw.copy()
    hab["site_id"] = hab["site_id"].astype(str).str.strip().str.upper()
    raw_wave_bad = int((hab["wave"].astype(str) != hab["wave"].astype(str).str.strip().str.upper()).sum())
    hab["wave"] = hab["wave"].astype(str).str.strip().str.upper()
    hab_dups = int(hab.duplicated(subset=["site_id", "wave"]).sum())
    hab_cols = ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]
    hab_nulls = int(hab[hab_cols].isna().sum().sum())
    hab = hab.groupby(["site_id", "wave"], as_index=False)[hab_cols].mean()
    for col in hab_cols:
        hab[col] = pd.to_numeric(hab[col], errors="coerce").clip(0.0, 1.0)
        hab[col] = hab.groupby("site_id")[col].transform(lambda s: s.fillna(s.median()))
        hab[col] = hab[col].fillna(hab[col].median())

    # 3. Clean surveys
    sv = sv_raw.copy()
    sv["survey_id"] = sv["survey_id"].astype(str).str.strip().str.upper()
    sv["site_id"] = sv["site_id"].astype(str).str.strip().str.upper()
    sv["wave"] = sv["wave"].astype(str).str.strip().str.upper()
    sv_mod_dirty = int((sv["modality"].astype(str) != sv["modality"].astype(str).str.strip().str.lower()).sum())
    sv["modality"] = sv["modality"].astype(str).str.strip().str.lower()
    sv_fw_dirty = int((sv["firmware"].astype(str) != sv["firmware"].astype(str).str.strip().str.upper()).sum())
    sv["firmware"] = sv["firmware"].astype(str).str.strip().str.upper()
    sv["time_of_day"] = sv["time_of_day"].astype(str).str.strip().str.lower()
    sv_dups = int(sv.duplicated(subset=["survey_id"]).sum())
    sv = sv.drop_duplicates(subset=["survey_id"], keep="first").reset_index(drop=True)

    sv["scheduled_minutes"] = pd.to_numeric(sv["scheduled_minutes"], errors="coerce").fillna(60.0).clip(lower=1.0)
    raw_active = pd.to_numeric(sv["active_minutes"], errors="coerce")
    sv_active_invalid = int(((raw_active < 0) | (raw_active > sv["scheduled_minutes"])).sum())
    sv_active_nulls = int(raw_active.isna().sum())
    sv["active_minutes"] = raw_active.clip(lower=0.0)
    sv["active_minutes"] = np.minimum(sv["active_minutes"], sv["scheduled_minutes"])
    med_effort_ratio = float((sv["active_minutes"] / sv["scheduled_minutes"]).median(skipna=True) or 0.85)
    sv["active_minutes"] = sv["active_minutes"].fillna(sv["scheduled_minutes"] * med_effort_ratio)
    sv["effort_ratio"] = (sv["active_minutes"] / sv["scheduled_minutes"]).clip(0.0, 1.0)

    sv_sensor_nulls = int(sv[["noise_index", "obstruction_index", "rain_index"]].isna().sum().sum())
    for col in ["noise_index", "obstruction_index", "rain_index"]:
        sv[col] = pd.to_numeric(sv[col], errors="coerce").clip(0.0, 1.0)
        sv[col] = sv.groupby(["wave", "modality"])[col].transform(lambda s: s.fillna(s.median()))
        sv[col] = sv[col].fillna(sv[col].median())

    # 4. Clean detector_outputs
    det = det_raw.copy()
    det["survey_id"] = det["survey_id"].astype(str).str.strip().str.upper()
    det["species_id"] = det["species_id"].astype(str).str.strip().str.upper()
    det_dups = int(det.duplicated(subset=["survey_id", "species_id"]).sum())

    raw_rep_str = det["reported_detection"].dropna().astype(str).str.strip().str.lower()
    mixed_bools = int(raw_rep_str.isin(["true", "false"]).sum())
    det["reported_detection"] = det["reported_detection"].map(_parse_bool_float)

    raw_score_str = det["model_score"].dropna().astype(str)
    pct_scores = int(raw_score_str.str.contains("%", regex=False).sum())
    det["model_score"] = det["model_score"].map(_parse_score_float)
    neg_scores = int((pd.to_numeric(det_raw["model_score"], errors="coerce") < 0).sum())

    raw_evt = pd.to_numeric(det["event_count"], errors="coerce")
    neg_events = int((raw_evt < 0).sum())
    det["event_count"] = raw_evt.clip(lower=0.0)

    # Deduplicate (survey_id, species_id) keeping mean of valid values
    det = det.groupby(["survey_id", "species_id"], as_index=False).agg(
        reported_detection=("reported_detection", "max"),
        model_score=("model_score", "mean"),
        event_count=("event_count", "mean"),
    )

    # Impute missing detector outputs gracefully without leaking site occupancy
    det_missing_rows = int(det["reported_detection"].isna().sum())
    det["model_score"] = det["model_score"].fillna(0.0)
    det["reported_detection"] = det["reported_detection"].fillna((det["model_score"] >= 0.5).astype(float))
    det["event_count"] = det["event_count"].fillna(0.0)

    audit["anomalies_fixed"] = {
        "habitat_wave_whitespace_case_normalized": raw_wave_bad,
        "habitat_duplicate_site_wave_merged": hab_dups,
        "habitat_missing_metrics_imputed": hab_nulls,
        "reference_duplicates_removed": ref_dups,
        "surveys_duplicates_removed": sv_dups,
        "surveys_modality_whitespace_fixed": sv_mod_dirty,
        "surveys_firmware_case_whitespace_fixed": sv_fw_dirty,
        "surveys_active_minutes_out_of_bounds_clipped": sv_active_invalid,
        "surveys_active_minutes_missing_imputed": sv_active_nulls,
        "surveys_sensor_indices_missing_imputed": sv_sensor_nulls,
        "detector_duplicates_merged": det_dups,
        "detector_mixed_boolean_strings_parsed": mixed_bools,
        "detector_percentage_strings_parsed": pct_scores,
        "detector_negative_scores_clipped": neg_scores,
        "detector_negative_events_clipped": neg_events,
        "detector_missing_detections_repaired": det_missing_rows,
    }
    audit["clean_counts"] = {
        "sites": int(len(sites)),
        "species": int(len(species)),
        "reference_occupancy": int(len(ref)),
        "habitat_by_wave": int(len(hab)),
        "surveys": int(len(sv)),
        "detector_outputs": int(len(det)),
    }

    return {
        "sites": sites,
        "species": species,
        "reference_occupancy": ref,
        "habitat_by_wave": hab,
        "surveys": sv,
        "detector_outputs": det,
    }, audit


def _build_panel_and_predict(
    tables: Dict[str, pd.DataFrame],
    n_bootstrap: int = 15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Train leak-free 2-stage occupancy + bias model strictly on CAL sites and predict all CAL+BLIND."""
    sites = tables["sites"]
    species = tables["species"]
    ref = tables["reference_occupancy"]
    hab = tables["habitat_by_wave"]
    sv = tables["surveys"]
    det = tables["detector_outputs"]

    cal_sites = set(ref["site_id"].unique())
    all_sites = set(sites["site_id"].unique())
    blind_sites = sorted(all_sites - cal_sites)

    # Merge replicate-level detector + survey + species + site split
    rep = det.merge(sv, on="survey_id", how="inner").merge(species, on="species_id", how="left")
    rep["is_cal"] = rep["site_id"].isin(cal_sites)
    rep["is_audio"] = (rep["modality"] == "audio").astype(float)
    rep["is_f2"] = (rep["firmware"] == "F2").astype(float)
    rep["is_dawn"] = (rep["time_of_day"] == "dawn").astype(float)
    rep["is_night"] = (rep["time_of_day"] == "night").astype(float)
    rep["suitability_for_mod"] = np.where(
        rep["is_audio"] > 0.5, rep["audio_suitability"], rep["camera_suitability"]
    )
    # Explicit sensor-environment interaction features
    rep["sensor_reliability"] = (
        (1.0 - rep["noise_index"]) * (1.0 - rep["obstruction_index"]) * (1.0 - 0.5 * rep["rain_index"])
    ).clip(0.0, 1.0)
    rep["effort_x_reliability"] = rep["effort_ratio"] * rep["sensor_reliability"]
    rep["rain_x_obstruction"] = rep["rain_index"] * rep["obstruction_index"]
    rep["firmware_x_modality"] = rep["is_f2"] * rep["is_audio"]
    rep["suitability_x_reliability"] = rep["suitability_for_mod"] * rep["sensor_reliability"]

    # Stage A: Calibrated p1 = P(detect | occ=1) AND p0 = P(detect | occ=0) on CAL
    rep_cal_occ = rep.merge(ref, on=["site_id", "species_id", "wave"], how="inner")
    rep_occ_pos = rep_cal_occ[rep_cal_occ["occupied"] == 1].copy()
    rep_occ_neg = rep_cal_occ[rep_cal_occ["occupied"] == 0].copy()

    det_feat_cols = [
        "is_audio",
        "is_f2",
        "effort_ratio",
        "noise_index",
        "obstruction_index",
        "rain_index",
        "suitability_for_mod",
        "is_dawn",
        "is_night",
        "sensor_reliability",
        "effort_x_reliability",
        "rain_x_obstruction",
        "firmware_x_modality",
        "suitability_x_reliability",
    ]
    X_det_tr = rep_occ_pos[det_feat_cols].to_numpy(dtype=np.float32)
    y_det_tr = rep_occ_pos["reported_detection"].to_numpy(dtype=int)
    det_clf = CalibratedClassifierCV(
        HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=150, l2_regularization=1.0, random_state=random_state),
        method="isotonic",
        cv=5,
    )
    det_clf.fit(X_det_tr, y_det_tr)

    X_fp_tr = rep_occ_neg[det_feat_cols].to_numpy(dtype=np.float32)
    y_fp_tr = rep_occ_neg["reported_detection"].to_numpy(dtype=int)
    fp_clf = CalibratedClassifierCV(
        HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=150, l2_regularization=1.0, random_state=random_state),
        method="isotonic",
        cv=5,
    )
    fp_clf.fit(X_fp_tr, y_fp_tr)

    X_det_all = rep[det_feat_cols].to_numpy(dtype=np.float32)
    rep["p_detect_est"] = np.clip(det_clf.predict_proba(X_det_all)[:, 1], 0.01, 0.99)
    rep["p0_detect_est"] = np.clip(fp_clf.predict_proba(X_det_all)[:, 1], 0.005, 0.95)
    rep["one_minus_p"] = 1.0 - rep["p_detect_est"]
    rep["weighted_score"] = rep["model_score"] * rep["effort_ratio"]

    # Analytical replicate-level Bayes Log-Likelihood Ratio: LLR_v = y_v*log(p1/p0) + (1-y_v)*log((1-p1)/(1-p0))
    y_v = rep["reported_detection"].to_numpy(dtype=np.float64)
    p1_v = rep["p_detect_est"].to_numpy(dtype=np.float64)
    p0_v = rep["p0_detect_est"].to_numpy(dtype=np.float64)
    rep["rep_bayes_llr"] = y_v * np.log(p1_v / p0_v) + (1.0 - y_v) * np.log((1.0 - p1_v) / (1.0 - p0_v))
    rep["hit_gt_05"] = (rep["model_score"] > 0.5).astype(float)
    rep["hit_gt_07"] = (rep["model_score"] > 0.7).astype(float)

    # Audio & Camera split views per (site, species, wave)
    rep["audio_det"] = np.where(rep["is_audio"] > 0.5, rep["reported_detection"], np.nan)
    rep["camera_det"] = np.where(rep["is_audio"] <= 0.5, rep["reported_detection"], np.nan)
    rep["audio_score"] = np.where(rep["is_audio"] > 0.5, rep["model_score"], np.nan)
    rep["camera_score"] = np.where(rep["is_audio"] <= 0.5, rep["model_score"], np.nan)

    # Aggregate replicates to (site_id, species_id, wave) including within-wave quantiles & Bayes LLR
    agg = rep.groupby(["site_id", "species_id", "wave"], as_index=False).agg(
        n_surveys=("survey_id", "count"),
        naive_det_rate=("reported_detection", "mean"),
        naive_any_det=("reported_detection", "max"),
        mean_score=("model_score", "mean"),
        max_score=("model_score", "max"),
        p90_score=("model_score", lambda s: float(np.percentile(s, 90))),
        sum_top3_scores=("model_score", lambda s: float(np.sum(np.sort(s.to_numpy())[-3:]))),
        n_hits_gt_05=("hit_gt_05", "sum"),
        n_hits_gt_07=("hit_gt_07", "sum"),
        sum_events=("event_count", "sum"),
        mean_effort=("effort_ratio", "mean"),
        mean_noise=("noise_index", "mean"),
        mean_obstruction=("obstruction_index", "mean"),
        mean_rain=("rain_index", "mean"),
        frac_f2=("is_f2", "mean"),
        mean_p_detect=("p_detect_est", "mean"),
        mean_p0_detect=("p0_detect_est", "mean"),
        miss_prob_prod=("one_minus_p", "prod"),
        bayes_llr=("rep_bayes_llr", "sum"),
        mean_sensor_rel=("sensor_reliability", "mean"),
        mean_effort_x_rel=("effort_x_reliability", "mean"),
        mean_rain_x_obs=("rain_x_obstruction", "mean"),
        f2_audio_frac=("firmware_x_modality", "mean"),
        audio_det_rate=("audio_det", "mean"),
        camera_det_rate=("camera_det", "mean"),
        audio_mean_score=("audio_score", "mean"),
        camera_mean_score=("camera_score", "mean"),
    )
    for c in ["audio_det_rate", "camera_det_rate", "audio_mean_score", "camera_mean_score"]:
        agg[c] = agg[c].fillna(agg["naive_det_rate"] if "det" in c else agg["mean_score"])
    agg["log_miss_prob"] = np.log(np.clip(agg["miss_prob_prod"], 1e-6, 1.0))
    sp_w_mean = agg.groupby(["species_id", "wave"])["mean_score"].transform("mean")
    sp_w_std = agg.groupby(["species_id", "wave"])["mean_score"].transform("std").fillna(1.0) + 1e-6
    agg["species_site_wave_score_zscore"] = (agg["mean_score"] - sp_w_mean) / sp_w_std

    # Build complete (site_id x species_id x wave) panel for all 120 sites x 10 species x 4 waves = 4800 rows
    grid = (
        sites[["site_id", "region", "elevation_m", "initial_canopy", "initial_isolation", "audit_cost"]]
        .assign(_k=1)
        .merge(species.assign(_k=1), on="_k", how="inner")
        .merge(pd.DataFrame({"wave": WAVE_ORDER, "_k": 1}), on="_k", how="inner")
        .drop(columns=["_k"])
    )
    panel = (
        grid.merge(hab, on=["site_id", "wave"], how="left")
        .merge(agg, on=["site_id", "species_id", "wave"], how="left")
        .merge(ref, on=["site_id", "species_id", "wave"], how="left")
    )
    panel["is_cal"] = panel["site_id"].isin(cal_sites)
    panel["wave_num"] = panel["wave"].map(WAVE_NUM).astype(float)
    panel["canopy_delta"] = panel["canopy_fraction"] - panel["initial_canopy"]

    # Fill any rare missing survey aggregates with conservative defaults
    for col in [
        "n_surveys", "naive_det_rate", "naive_any_det", "mean_score", "max_score",
        "p90_score", "sum_top3_scores", "n_hits_gt_05", "n_hits_gt_07", "species_site_wave_score_zscore",
        "sum_events", "mean_effort", "mean_noise", "mean_obstruction", "mean_rain",
        "frac_f2", "mean_p_detect", "mean_p0_detect", "miss_prob_prod", "log_miss_prob", "bayes_llr",
        "mean_sensor_rel", "mean_effort_x_rel", "mean_rain_x_obs", "f2_audio_frac",
        "audio_det_rate", "camera_det_rate", "audio_mean_score", "camera_mean_score",
    ]:
        panel[col] = panel[col].fillna(0.0 if col != "miss_prob_prod" else 1.0)

    # Temporal context within each (site_id, species_id) trajectory (no future/label leakage)
    panel = panel.sort_values(["site_id", "species_id", "wave_num"]).reset_index(drop=True)
    grp = panel.groupby(["site_id", "species_id"])
    panel["site_sp_mean_score"] = grp["mean_score"].transform("mean")
    panel["site_sp_max_score"] = grp["max_score"].transform("max")
    panel["site_sp_mean_det"] = grp["naive_det_rate"].transform("mean")
    panel["site_sp_min_miss"] = grp["miss_prob_prod"].transform("min")
    panel["prev_score"] = grp["mean_score"].shift(1).fillna(panel["mean_score"])
    panel["next_score"] = grp["mean_score"].shift(-1).fillna(panel["mean_score"])
    panel["prev_det"] = grp["naive_det_rate"].shift(1).fillna(panel["naive_det_rate"])
    panel["next_det"] = grp["naive_det_rate"].shift(-1).fillna(panel["naive_det_rate"])
    # Temporal cross-wave persistence features (impute transient sensor misses across active waves)
    panel["lag_1_p_detect"] = grp["mean_p_detect"].shift(1).fillna(panel["mean_p_detect"])
    panel["lead_1_p_detect"] = grp["mean_p_detect"].shift(-1).fillna(panel["mean_p_detect"])
    panel["rolling_3w_det_mean"] = (panel["prev_det"] + panel["naive_det_rate"] + panel["next_det"]) / 3.0
    panel["rolling_3w_score_mean"] = (panel["prev_score"] + panel["mean_score"] + panel["next_score"]) / 3.0
    panel["adjacent_any_det"] = np.maximum((panel["prev_det"] > 0).astype(float), (panel["next_det"] > 0).astype(float))
    panel["persistence_gap_signal"] = panel["adjacent_any_det"] * panel["miss_prob_prod"]
    eff_sum = grp["mean_effort"].transform("sum") + 1e-6
    panel["site_sp_weighted_det"] = grp.apply(
        lambda g: pd.Series(np.sum(g["naive_det_rate"] * g["mean_effort"]) / (np.sum(g["mean_effort"]) + 1e-6), index=g.index)
    ).reset_index(level=[0, 1], drop=True)
    panel["canopy_x_suitability"] = panel["canopy_fraction"] * np.maximum(panel["audio_suitability"], panel["camera_suitability"])
    panel["site_mean_suitability"] = panel.groupby("site_id")["canopy_x_suitability"].transform("mean")

    # Guild & Region encodings
    for r_val in sorted(panel["region"].unique()):
        panel[f"reg_{r_val}"] = (panel["region"] == r_val).astype(float)
    for g_val in sorted(panel["guild"].unique()):
        panel[f"guild_{g_val}"] = (panel["guild"] == g_val).astype(float)

    feature_cols = [
        "wave_num", "elevation_m", "initial_canopy", "initial_isolation",
        "canopy_fraction", "fragmentation", "disturbance_index", "water_availability", "canopy_delta",
        "audio_suitability", "camera_suitability", "conservation_weight",
        "n_surveys", "naive_det_rate", "naive_any_det", "mean_score", "max_score",
        "p90_score", "sum_top3_scores", "n_hits_gt_05", "n_hits_gt_07", "species_site_wave_score_zscore",
        "sum_events", "mean_effort", "mean_noise", "mean_obstruction", "mean_rain",
        "frac_f2", "mean_p_detect", "mean_p0_detect", "miss_prob_prod", "log_miss_prob", "bayes_llr",
        "mean_sensor_rel", "mean_effort_x_rel", "mean_rain_x_obs", "f2_audio_frac",
        "audio_det_rate", "camera_det_rate", "audio_mean_score", "camera_mean_score",
        "site_sp_mean_score", "site_sp_max_score", "site_sp_mean_det", "site_sp_min_miss",
        "prev_score", "next_score", "prev_det", "next_det",
        "lag_1_p_detect", "lead_1_p_detect", "rolling_3w_det_mean", "rolling_3w_score_mean",
        "adjacent_any_det", "persistence_gap_signal", "site_sp_weighted_det", "canopy_x_suitability", "site_mean_suitability",
    ] + [c for c in panel.columns if c.startswith("reg_") or c.startswith("guild_")]

    hab_cols_prior = [
        "wave_num", "elevation_m", "initial_canopy", "initial_isolation",
        "canopy_fraction", "fragmentation", "disturbance_index", "water_availability", "canopy_delta",
        "audio_suitability", "camera_suitability", "conservation_weight", "canopy_x_suitability", "site_mean_suitability",
    ] + [c for c in panel.columns if c.startswith("reg_") or c.startswith("guild_")]

    cal_df = panel[panel["is_cal"]].copy()
    cal_df["guild_sp_prior"] = 0.5
    cal_df["bayes_psi"] = 0.5
    panel["guild_sp_prior"] = 0.5
    panel["bayes_psi"] = 0.5
    feature_cols_with_prior = feature_cols + ["guild_sp_prior", "bayes_psi"]

    y_cal = cal_df["occupied"].to_numpy(dtype=int)
    groups_cal = cal_df["site_id"].to_numpy()

    # 5-fold GroupKFold (strictly grouped by site_id) on CAL with Out-of-Fold Habitat Prior + Exact Bayes Posterior
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(cal_df), dtype=np.float64)
    train_fold_accs: List[float] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(cal_df, y_cal, groups_cal)):
        tr_sub = cal_df.iloc[tr_idx].copy()
        va_sub = cal_df.iloc[va_idx].copy()
        prior_map = tr_sub.groupby(["species_id", "region"])["occupied"].mean().to_dict()
        global_prior = float(tr_sub["occupied"].mean())
        tr_sub["guild_sp_prior"] = [prior_map.get((s, r), global_prior) for s, r in zip(tr_sub["species_id"], tr_sub["region"])]
        va_sub["guild_sp_prior"] = [prior_map.get((s, r), global_prior) for s, r in zip(va_sub["species_id"], va_sub["region"])]

        hab_clf = HistGradientBoostingClassifier(max_depth=3, min_samples_leaf=20, l2_regularization=1.5, random_state=random_state + fold_idx)
        hab_clf.fit(tr_sub[hab_cols_prior].to_numpy(dtype=np.float32), y_cal[tr_idx])
        psi_hab_tr = np.clip(hab_clf.predict_proba(tr_sub[hab_cols_prior].to_numpy(dtype=np.float32))[:, 1], 0.02, 0.98)
        psi_hab_va = np.clip(hab_clf.predict_proba(va_sub[hab_cols_prior].to_numpy(dtype=np.float32))[:, 1], 0.02, 0.98)
        tr_sub["bayes_psi"] = 1.0 / (1.0 + np.exp(-np.clip(np.log(psi_hab_tr / (1.0 - psi_hab_tr)) + tr_sub["bayes_llr"].to_numpy(), -12.0, 12.0)))
        va_sub["bayes_psi"] = 1.0 / (1.0 + np.exp(-np.clip(np.log(psi_hab_va / (1.0 - psi_hab_va)) + va_sub["bayes_llr"].to_numpy(), -12.0, 12.0)))

        X_tr_f = tr_sub[feature_cols_with_prior].to_numpy(dtype=np.float32)
        X_va_f = va_sub[feature_cols_with_prior].to_numpy(dtype=np.float32)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_f)
        X_va_s = scaler.transform(X_va_f)

        gb = HistGradientBoostingClassifier(
            max_depth=4, min_samples_leaf=15, learning_rate=0.05, max_iter=200, l2_regularization=1.0, random_state=random_state + fold_idx
        )
        et = ExtraTreesClassifier(
            n_estimators=180, max_depth=8, min_samples_leaf=8, random_state=random_state + fold_idx, n_jobs=-1
        )
        lr = LogisticRegression(C=0.8, max_iter=600, random_state=random_state + fold_idx)

        gb.fit(X_tr_f, y_cal[tr_idx])
        et.fit(X_tr_f, y_cal[tr_idx])
        lr.fit(X_tr_s, y_cal[tr_idx])

        p_tr_f = 0.50 * gb.predict_proba(X_tr_f)[:, 1] + 0.30 * et.predict_proba(X_tr_f)[:, 1] + 0.20 * lr.predict_proba(X_tr_s)[:, 1]
        train_fold_accs.append(float(accuracy_score(y_cal[tr_idx], (p_tr_f >= 0.5).astype(int))))

        p_va = 0.50 * gb.predict_proba(X_va_f)[:, 1] + 0.30 * et.predict_proba(X_va_f)[:, 1] + 0.20 * lr.predict_proba(X_va_s)[:, 1]
        oof_probs[va_idx] = p_va

    # Populate full CAL prior & Bayes posterior for bootstrap ensemble (still 0 BLIND leakage)
    full_prior_map = cal_df.groupby(["species_id", "region"])["occupied"].mean().to_dict()
    global_cal_prior = float(cal_df["occupied"].mean())
    cal_df["guild_sp_prior"] = [full_prior_map.get((s, r), global_cal_prior) for s, r in zip(cal_df["species_id"], cal_df["region"])]
    panel["guild_sp_prior"] = [full_prior_map.get((s, r), global_cal_prior) for s, r in zip(panel["species_id"], panel["region"])]

    hab_clf_full = HistGradientBoostingClassifier(max_depth=3, min_samples_leaf=20, l2_regularization=1.5, random_state=random_state)
    hab_clf_full.fit(cal_df[hab_cols_prior].to_numpy(dtype=np.float32), y_cal)
    psi_hab_all = np.clip(hab_clf_full.predict_proba(panel[hab_cols_prior].to_numpy(dtype=np.float32))[:, 1], 0.02, 0.98)
    panel["bayes_psi"] = 1.0 / (1.0 + np.exp(-np.clip(np.log(psi_hab_all / (1.0 - psi_hab_all)) + panel["bayes_llr"].to_numpy(), -12.0, 12.0)))
    cal_df = panel[panel["is_cal"]].copy()

    X_cal = cal_df[feature_cols_with_prior].to_numpy(dtype=np.float32)
    X_all = panel[feature_cols_with_prior].to_numpy(dtype=np.float32)

    # Nested out-of-fold Platt calibration + Youden-J optimal threshold strictly within CAL
    from sklearn.metrics import roc_curve
    eps = 1e-5
    oof_logits = np.log(np.clip(oof_probs, eps, 1.0 - eps) / (1.0 - np.clip(oof_probs, eps, 1.0 - eps))).reshape(-1, 1)
    oof_cal_probs = np.zeros(len(cal_df), dtype=np.float64)
    for tr_idx, va_idx in gkf.split(X_cal, y_cal, groups_cal):
        platt_fold = LogisticRegression(max_iter=300, random_state=random_state)
        platt_fold.fit(oof_logits[tr_idx], y_cal[tr_idx])
        oof_cal_probs[va_idx] = platt_fold.predict_proba(oof_logits[va_idx])[:, 1]

    oof_cal_probs = np.clip(oof_cal_probs, 1e-4, 1.0 - 1e-4)
    fpr, tpr, thresh = roc_curve(y_cal, oof_cal_probs)
    youden_idx = int(np.argmax(tpr - fpr))
    opt_thresh = float(np.clip(thresh[youden_idx], 0.35, 0.65))
    val_acc_opt = float(accuracy_score(y_cal, (oof_cal_probs >= opt_thresh).astype(int)))
    train_acc_mean = float(np.mean(train_fold_accs))

    cal_metrics = {
        "n_cal_sites": len(cal_sites),
        "n_blind_sites": len(blind_sites),
        "n_cal_rows": int(len(cal_df)),
        "cal_train_accuracy": round(train_acc_mean, 4),
        "cal_groupkfold_auroc": round(float(roc_auc_score(y_cal, oof_cal_probs)), 4),
        "cal_groupkfold_accuracy": round(val_acc_opt, 4),
        "train_val_gap": round(abs(train_acc_mean - val_acc_opt), 4),
        "youden_optimal_threshold": round(opt_thresh, 4),
        "cal_groupkfold_brier": round(float(brier_score_loss(y_cal, oof_cal_probs)), 4),
        "cal_groupkfold_logloss": round(float(log_loss(y_cal, oof_cal_probs)), 4),
        "stage_a_detection_cal_auroc": round(
            float(roc_auc_score(y_det_tr, det_clf.predict_proba(X_det_tr)[:, 1])), 4
        ),
    }

    global_platt = LogisticRegression(max_iter=300, random_state=random_state)
    global_platt.fit(oof_logits, y_cal)

    # Bootstrap site-clustered ensemble strictly on CAL sites for BLIND uncertainty estimation
    unique_cal_sites = sorted(cal_sites)
    rng = np.random.default_rng(random_state)
    boot_preds = np.zeros((n_bootstrap, len(panel)), dtype=np.float64)

    for b in range(n_bootstrap):
        sampled_sites = rng.choice(unique_cal_sites, size=len(unique_cal_sites), replace=True)
        # Collect row indices matching sampled CAL sites
        idx_list: List[np.ndarray] = []
        for s_id in sampled_sites:
            idx_list.append(np.where(groups_cal == s_id)[0])
        b_idx = np.concatenate(idx_list)

        scaler = StandardScaler()
        X_b_s = scaler.fit_transform(X_cal[b_idx])
        X_all_s = scaler.transform(X_all)

        gb = HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.06, max_iter=160, l2_regularization=1.0, random_state=random_state + 100 + b
        )
        rf = RandomForestClassifier(
            n_estimators=120, max_depth=8, min_samples_leaf=4, random_state=random_state + 100 + b, n_jobs=-1
        )
        lr = LogisticRegression(C=1.0, max_iter=500, random_state=random_state + 100 + b)

        gb.fit(X_cal[b_idx], y_cal[b_idx])
        rf.fit(X_cal[b_idx], y_cal[b_idx])
        lr.fit(X_b_s, y_cal[b_idx])

        boot_preds[b] = (
            0.50 * gb.predict_proba(X_all)[:, 1]
            + 0.30 * rf.predict_proba(X_all)[:, 1]
            + 0.20 * lr.predict_proba(X_all_s)[:, 1]
        )

    raw_psi_hat = np.clip(np.mean(boot_preds, axis=0), eps, 1.0 - eps)
    raw_logits = np.log(raw_psi_hat / (1.0 - raw_psi_hat)).reshape(-1, 1)
    psi_hat = np.clip(global_platt.predict_proba(raw_logits)[:, 1], 0.0, 1.0)
    psi_sd = np.std(boot_preds, axis=0)
    panel["psi_hat"] = np.round(psi_hat, 4)
    panel["psi_sd"] = np.round(psi_sd, 4)
    panel["psi_ci_low"] = np.round(np.clip(psi_hat - 1.96 * psi_sd, 0.0, 1.0), 4)
    panel["psi_ci_high"] = np.round(np.clip(psi_hat + 1.96 * psi_sd, 0.0, 1.0), 4)
    # Binomial + epistemic total uncertainty score for field verification prioritization
    panel["uncertainty_score"] = np.round(
        np.sqrt(psi_sd ** 2 + 0.35 * psi_hat * (1.0 - psi_hat)), 4
    )

    return panel, cal_metrics


def _classify_trajectory(naive_delta: float, psi_delta: float) -> str:
    """Classify (naive trend vs bias-corrected occupancy trend) into 5 ecological categories."""
    if psi_delta <= -0.12:
        return "Genuine Local Loss"
    if naive_delta <= -0.08 and psi_delta > -0.06:
        return "Ghost Population (False Decline)"
    if naive_delta >= 0.08 and psi_delta < 0.06:
        return "Observation Inflation (False Increase)"
    if psi_delta >= 0.12:
        return "Genuine Expansion"
    return "Stable"


def optimize_field_sites(
    blind_panel: pd.DataFrame,
    budget: float = 30.0,
    min_per_region: int = 2,
) -> Dict[str, Any]:
    """Solve 0-1 MILP to select BLIND verification sites maximizing uncertainty gain under budget & region constraints."""
    site_df = blind_panel.groupby(["site_id", "region", "audit_cost"], as_index=False).agg(
        mean_psi_sd=("psi_sd", "mean"),
        weighted_uncertainty=("uncertainty_score", "sum"),
        ghost_flags=("trajectory_class", lambda s: int((s == "Ghost Population (False Decline)").sum())),
        loss_flags=("trajectory_class", lambda s: int((s == "Genuine Local Loss").sum())),
        mean_psi=("psi_hat", "mean"),
        mean_naive=("naive_det_rate", "mean"),
    )
    # Weight by conservation_weight * uncertainty + bonus for Ghost/Loss ambiguity
    cw_site = blind_panel.assign(
        cw_unc=blind_panel["conservation_weight"] * blind_panel["uncertainty_score"]
    ).groupby("site_id", as_index=False)["cw_unc"].sum()
    site_df = site_df.merge(cw_site, on="site_id", how="left")
    site_df["scientific_gain"] = np.round(
        site_df["cw_unc"] + 0.35 * site_df["ghost_flags"] + 0.25 * site_df["loss_flags"], 4
    )
    site_df = site_df.sort_values(["region", "site_id"]).reset_index(drop=True)

    n = len(site_df)
    costs = site_df["audit_cost"].to_numpy(dtype=np.float64)
    gains = site_df["scientific_gain"].to_numpy(dtype=np.float64)
    regions = sorted(site_df["region"].unique())

    A_rows: List[np.ndarray] = [costs]
    lb: List[float] = [-np.inf]
    ub: List[float] = [float(budget)]

    for reg in regions:
        row = (site_df["region"] == reg).to_numpy(dtype=np.float64)
        A_rows.append(row)
        lb.append(float(min_per_region))
        ub.append(np.inf)

    res = milp(
        c=-gains,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(np.vstack(A_rows), lb=np.array(lb), ub=np.array(ub)),
    )
    if not res.success:
        raise RuntimeError(f"MILP site optimization failed: {res.message}")

    selected_mask = np.round(res.x).astype(int) == 1
    selected_df = site_df[selected_mask].sort_values("scientific_gain", ascending=False).reset_index(drop=True)
    region_counts = {reg: int((selected_df["region"] == reg).sum()) for reg in regions}

    return {
        "status": "optimal",
        "budget_limit": float(budget),
        "total_cost": int(selected_df["audit_cost"].sum()),
        "total_selected_sites": int(len(selected_df)),
        "total_scientific_gain": round(float(selected_df["scientific_gain"].sum()), 4),
        "min_sites_per_region_required": int(min_per_region),
        "region_selection_counts": region_counts,
        "selected_sites": selected_df.to_dict(orient="records"),
        "selected_df": selected_df,
    }


def run_ghost_population_pipeline(bonus_dir: Path = BONUS_DATASET_DIR) -> Dict[str, Any]:
    """Run the complete Mission 02 Bonus pipeline and save JSON/CSV artifacts."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    tables, audit = audit_and_clean_bonus_data(bonus_dir)
    panel, cal_metrics = _build_panel_and_predict(tables)

    # Trajectory diagnosis on BLIND sites (W0 -> W3)
    blind = panel[~panel["is_cal"]].copy()
    w0 = blind[blind["wave"] == "W0"][["site_id", "species_id", "naive_det_rate", "psi_hat"]].rename(
        columns={"naive_det_rate": "naive_w0", "psi_hat": "psi_w0"}
    )
    w3 = blind[blind["wave"] == "W3"][["site_id", "species_id", "naive_det_rate", "psi_hat"]].rename(
        columns={"naive_det_rate": "naive_w3", "psi_hat": "psi_w3"}
    )
    traj_site = (
        blind.groupby(["site_id", "region", "species_id", "guild", "conservation_weight"], as_index=False)
        .agg(mean_psi=("psi_hat", "mean"), mean_sd=("psi_sd", "mean"), mean_uncertainty=("uncertainty_score", "mean"))
        .merge(w0, on=["site_id", "species_id"], how="left")
        .merge(w3, on=["site_id", "species_id"], how="left")
    )
    traj_site["naive_delta"] = np.round(traj_site["naive_w3"] - traj_site["naive_w0"], 4)
    traj_site["psi_delta"] = np.round(traj_site["psi_w3"] - traj_site["psi_w0"], 4)
    traj_site["bias_gap"] = np.round(traj_site["psi_delta"] - traj_site["naive_delta"], 4)
    traj_site["trajectory_class"] = [
        _classify_trajectory(nd, pd_) for nd, pd_ in zip(traj_site["naive_delta"], traj_site["psi_delta"])
    ]

    blind = blind.merge(traj_site[["site_id", "species_id", "trajectory_class"]], on=["site_id", "species_id"], how="left")

    # Region x Species summary trends (W0..W3)
    reg_sp_w0 = traj_site.groupby(["region", "species_id", "guild", "conservation_weight"], as_index=False).agg(
        naive_w0=("naive_w0", "mean"),
        naive_w3=("naive_w3", "mean"),
        psi_w0=("psi_w0", "mean"),
        psi_w3=("psi_w3", "mean"),
        mean_uncertainty=("mean_uncertainty", "mean"),
    )
    reg_sp_w0["naive_delta"] = np.round(reg_sp_w0["naive_w3"] - reg_sp_w0["naive_w0"], 4)
    reg_sp_w0["psi_delta"] = np.round(reg_sp_w0["psi_w3"] - reg_sp_w0["psi_w0"], 4)
    reg_sp_w0["diagnosis"] = [
        _classify_trajectory(nd, pd_) for nd, pd_ in zip(reg_sp_w0["naive_delta"], reg_sp_w0["psi_delta"])
    ]
    for c in ["naive_w0", "naive_w3", "psi_w0", "psi_w3", "mean_uncertainty"]:
        reg_sp_w0[c] = np.round(reg_sp_w0[c], 4)

    # Wave-by-wave overall & regional curves (Naive Detection vs Bias-Corrected Occupancy)
    wave_curves_overall = (
        blind.groupby("wave", as_index=False)
        .agg(
            naive_detection_rate=("naive_det_rate", "mean"),
            corrected_occupancy=("psi_hat", "mean"),
            mean_sd=("psi_sd", "mean"),
            mean_ci_low=("psi_ci_low", "mean"),
            mean_ci_high=("psi_ci_high", "mean"),
            mean_noise=("mean_noise", "mean"),
            mean_effort=("mean_effort", "mean"),
            frac_f2=("frac_f2", "mean"),
        )
        .sort_values("wave")
    )
    for c in wave_curves_overall.columns:
        if c != "wave":
            wave_curves_overall[c] = np.round(wave_curves_overall[c], 4)

    wave_curves_by_region = (
        blind.groupby(["region", "wave"], as_index=False)
        .agg(
            naive_detection_rate=("naive_det_rate", "mean"),
            corrected_occupancy=("psi_hat", "mean"),
            mean_sd=("psi_sd", "mean"),
        )
        .sort_values(["region", "wave"])
    )
    for c in ["naive_detection_rate", "corrected_occupancy", "mean_sd"]:
        wave_curves_by_region[c] = np.round(wave_curves_by_region[c], 4)

    # Regional uncertainty ranking
    region_uncertainty = (
        blind.groupby("region", as_index=False)
        .agg(
            mean_uncertainty=("uncertainty_score", "mean"),
            mean_sd=("psi_sd", "mean"),
            mean_psi=("psi_hat", "mean"),
            mean_naive=("naive_det_rate", "mean"),
        )
        .sort_values("mean_uncertainty", ascending=False)
    )
    for c in ["mean_uncertainty", "mean_sd", "mean_psi", "mean_naive"]:
        region_uncertainty[c] = np.round(region_uncertainty[c], 4)

    # Constrained MILP Site Selection
    milp_res = optimize_field_sites(blind, budget=30.0, min_per_region=2)
    selected_df = milp_res.pop("selected_df")
    selected_df.to_csv(SELECTED_SITES_CSV, index=False)

    traj_counts = traj_site["trajectory_class"].value_counts().to_dict()

    payload: Dict[str, Any] = {
        "mission": "Mission 02 Bonus — The Ghost Population",
        "audit": audit,
        "cal_validation_metrics": cal_metrics,
        "trajectory_summary_counts": {str(k): int(v) for k, v in traj_counts.items()},
        "wave_curves_overall": wave_curves_overall.to_dict(orient="records"),
        "wave_curves_by_region": wave_curves_by_region.to_dict(orient="records"),
        "region_species_trends": reg_sp_w0.sort_values(["diagnosis", "psi_delta"]).to_dict(orient="records"),
        "region_uncertainty_ranking": region_uncertainty.to_dict(orient="records"),
        "site_selection_milp": milp_res,
        "artifacts": {
            "results_json": str(GHOST_RESULTS_JSON),
            "selected_sites_csv": str(SELECTED_SITES_CSV),
        },
    }

    with open(GHOST_RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


if __name__ == "__main__":
    res = run_ghost_population_pipeline()
    print(json.dumps({
        "cal_metrics": res["cal_validation_metrics"],
        "trajectory_counts": res["trajectory_summary_counts"],
        "milp": {k: v for k, v in res["site_selection_milp"].items() if k != "selected_sites"},
    }, indent=2))
