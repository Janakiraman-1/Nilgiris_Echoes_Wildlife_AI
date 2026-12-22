"""Preprocess and cache embeddings for merged Nilgiris dataset splits.

Combines:
1. Official `nilgiris_dataset` splits (GBIF + ESC-10 environmental controls, excluding
   Axis axis from training so Spotted Deer stays strictly held out).
2. `dataset/{Elephant,Gaur,Peacock,Sambar_Deer,Tiger,Wild_Boar}` real images using a
   stratified 80/20 Train/Test split per species.
3. `dataset/{Leopard,Spotted_Deer}` strictly assigned to `unknown_pool` (unseen during training).

Extracts 2360-dim vision features ([1280 EfficientNet + 1000 ImageNet probs + 80 YOLO COCO])
and 96-dim SciPy bioacoustic embeddings, cached to `models/real_extracted_features.npz`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd

from src.audio_model import extract_acoustic_features, load_wav_audio
from src.config import (
    BASE_DIR,
    DATASET_DIR,
    KNOWN_SPECIES,
    MODELS_DIR,
    MONITORING_SITES,
    NOISE_LABEL,
    REAL_AUDIO_MANIFEST,
    REAL_CACHE_NPZ,
    REAL_CATALOG_CSV,
    REAL_DATASET_DIR,
    REAL_ECO_METADATA_CSV,
    REAL_IMAGE_MANIFEST,
    REAL_SPLITS_DIR,
    REAL_TAXONOMY_CSV,
    ensure_directories,
)
from src.vision_model import VisionAnalyzer

SPLITS_ORDER = ["train", "validation", "test", "unknown_pool", "noise_pool", "review_pool"]
HELDOUT_LOCAL_FOLDERS = ["Leopard", "Spotted_Deer"]
KNOWN_LOCAL_SPECIES_TAXON: Dict[str, str] = {
    "Elephant": "Mammalia",
    "Gaur": "Mammalia",
    "Peacock": "Aves",
    "Sambar_Deer": "Mammalia",
    "Tiger": "Mammalia",
    "Wild_Boar": "Mammalia",
}
LOCAL_SCIENTIFIC_NAMES: Dict[str, str] = {
    "Elephant": "Elephas maximus",
    "Gaur": "Bos gaurus",
    "Peacock": "Pavo cristatus",
    "Sambar_Deer": "Rusa unicolor",
    "Tiger": "Panthera tigris",
    "Wild_Boar": "Sus scrofa",
    "Leopard": "Panthera pardus",
    "Spotted_Deer": "Axis axis",
}


def build_real_catalog() -> pd.DataFrame:
    """Join official nilgiris_dataset manifests with dataset/ species 80/20 & held-out splits."""
    ensure_directories()
    if not REAL_SPLITS_DIR.exists():
        raise FileNotFoundError(f"Real dataset splits not found at {REAL_SPLITS_DIR}")

    am = pd.read_csv(REAL_AUDIO_MANIFEST)
    im = pd.read_csv(REAL_IMAGE_MANIFEST)
    media_meta = pd.concat([am, im], ignore_index=True).drop_duplicates("media_id").set_index("media_id")

    eco_counts: Dict[str, int] = {}
    mean_rain_mm = 12.5
    if REAL_ECO_METADATA_CSV.exists():
        eco = pd.read_csv(REAL_ECO_METADATA_CSV, low_memory=False)
        occ = eco[eco["record_type"] == "occurrence"]
        eco_counts = occ["canonical_species"].dropna().value_counts().to_dict()
        daily_rain = eco.loc[eco["metric"] == "daily_gridded_rainfall", "value"].dropna()
        if len(daily_rain) > 0:
            mean_rain_mm = float(np.median(daily_rain))

    tax_map: Dict[str, Dict[str, str]] = {}
    if REAL_TAXONOMY_CSV.exists():
        tax = pd.read_csv(REAL_TAXONOMY_CSV)
        for _, r in tax.iterrows():
            sp = str(r.get("canonical_species") or "")
            if sp and sp not in tax_map:
                tax_map[sp] = {
                    "accepted_scientific_name": str(r.get("accepted_scientific_name") or sp),
                    "taxon_key": str(r.get("taxon_key") or ""),
                }

    site_keys = list(MONITORING_SITES.keys())
    rows: List[Dict[str, Any]] = []

    for split_name in SPLITS_ORDER:
        mpath = REAL_SPLITS_DIR / split_name / "manifest.csv"
        if not mpath.exists():
            continue
        sdf = pd.read_csv(mpath)
        for _idx, r in sdf.iterrows():
            mid = str(r["media_id"])
            rel = str(r["relative_path"]).replace("\\", "/")
            full_path = REAL_DATASET_DIR / rel
            if not full_path.exists():
                continue

            m_info = media_meta.loc[mid] if mid in media_meta.index else {}
            q_status = str(m_info.get("quality_status", "readable")) if hasattr(m_info, "get") else "readable"
            if q_status == "decode_failed_review":
                continue

            sp_raw = r.get("species")
            species = NOISE_LABEL if (split_name == "noise_pool" or pd.isna(sp_raw) or str(sp_raw).strip() == "") else str(sp_raw).strip()

            # Ensure Axis axis (Spotted Deer) stays strictly held out in unknown_pool (never in train)
            if species == "Axis axis":
                continue

            taxon_class = (
                "Noise"
                if split_name == "noise_pool"
                else str(m_info.get("class") if hasattr(m_info, "get") and pd.notna(m_info.get("class")) else "Unknown")
            )
            mod = str(r["modality"])

            # Map Nilgiris GBIF Sus scrofa photo into unified Known class Wild_Boar
            if mod == "image" and species == "Sus scrofa":
                species = "Wild_Boar"
                taxon_class = "Mammalia"
                target_label = "Wild_Boar"
            elif split_name == "noise_pool":
                target_label = NOISE_LABEL
            elif split_name == "unknown_pool":
                target_label = species
            else:
                target_label = taxon_class

            event_date = str(m_info.get("event_date") if hasattr(m_info, "get") and pd.notna(m_info.get("event_date")) else "2026-04-08T08:00:00")
            cap_type = str(m_info.get("capture_type") if hasattr(m_info, "get") and pd.notna(m_info.get("capture_type")) else "")
            q_flags = str(m_info.get("quality_flags") if hasattr(m_info, "get") and pd.notna(m_info.get("quality_flags")) else "")

            sid = site_keys[(hash(mid) & 0x7FFFFFFF) % len(site_keys)]
            site_info = MONITORING_SITES[sid]

            rows.append(
                {
                    "sample_id": mid,
                    "split": split_name,
                    "modality": mod,
                    "species": species,
                    "taxon_class": taxon_class,
                    "target_label": target_label,
                    "relative_path": f"nilgiris_dataset/{rel}",
                    "component_group": str(r.get("component_group", "")),
                    "reason": str(r.get("reason", "")),
                    "capture_type": cap_type,
                    "quality_status": q_status,
                    "quality_flags": q_flags,
                    "nilgiris_occurrence_count": int(eco_counts.get(species, 0)),
                    "accepted_scientific_name": tax_map.get(species, {}).get("accepted_scientific_name", species),
                    "site_id": sid,
                    "site_name": site_info["name"],
                    "habitat": site_info["habitat"],
                    "elevation_m": int(site_info["elevation_m"]),
                    "lat": float(site_info["lat"]),
                    "lon": float(site_info["lon"]),
                    "timestamp": event_date,
                    "rainfall_mm": round(mean_rain_mm, 1),
                    "temp_c": round(25.0 - 0.005 * site_info["elevation_m"], 1),
                }
            )

    # Merge dataset/{Elephant,Gaur,Peacock,Sambar_Deer,Tiger,Wild_Boar} images & .wav clips
    img_exts = {".jpg", ".jpeg", ".png", ".webp"}
    for sp in KNOWN_SPECIES:
        sp_dir = DATASET_DIR / sp
        if not sp_dir.exists():
            continue
        cls_name = KNOWN_LOCAL_SPECIES_TAXON.get(sp, "Mammalia")

        # Images: stratified 80/20 Train/Test split
        img_paths = sorted([p for p in sp_dir.iterdir() if p.is_file() and p.suffix.lower() in img_exts])
        if img_paths:
            n_imgs = len(img_paths)
            if n_imgs == 1:
                n_train = 1
            else:
                n_train = max(1, int(round(0.8 * n_imgs)))
                if n_train == n_imgs:
                    n_train = n_imgs - 1

            for idx, p in enumerate(img_paths):
                sp_split = "train" if idx < n_train else "test"
                sample_id = f"LOCAL-{sp}-{p.stem}"
                sid = site_keys[(hash(sample_id) & 0x7FFFFFFF) % len(site_keys)]
                site_info = MONITORING_SITES[sid]
                rows.append(
                    {
                        "sample_id": sample_id,
                        "split": sp_split,
                        "modality": "image",
                        "species": sp,
                        "taxon_class": cls_name,
                        "target_label": sp,
                        "relative_path": f"dataset/{sp}/{p.name}",
                        "component_group": sample_id,
                        "reason": "local curated dataset image (80/20 stratified split)",
                        "capture_type": "camera_trap_wildlife_photo",
                        "quality_status": "readable",
                        "quality_flags": "",
                        "nilgiris_occurrence_count": int(eco_counts.get(sp, 25)),
                        "accepted_scientific_name": LOCAL_SCIENTIFIC_NAMES.get(sp, sp),
                        "site_id": sid,
                        "site_name": site_info["name"],
                        "habitat": site_info["habitat"],
                        "elevation_m": int(site_info["elevation_m"]),
                        "lat": float(site_info["lat"]),
                        "lon": float(site_info["lon"]),
                        "timestamp": "2026-06-15T07:15:00",
                        "rainfall_mm": round(mean_rain_mm, 1),
                        "temp_c": round(25.0 - 0.005 * site_info["elevation_m"], 1),
                    }
                )

        # Bioacoustic .wav clips: species-level Train / Validation / Test split
        wav_paths = sorted([p for p in sp_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav"])
        if wav_paths:
            n_wavs = len(wav_paths)
            if n_wavs >= 4:
                n_aud_tr = max(2, int(round(0.75 * n_wavs)))
                n_aud_val = 1
                if n_aud_tr + n_aud_val >= n_wavs:
                    n_aud_tr = n_wavs - 2
            elif n_wavs >= 2:
                n_aud_tr, n_aud_val = n_wavs - 1, 0
            else:
                n_aud_tr, n_aud_val = 1, 0

            for idx, p in enumerate(wav_paths):
                if idx < n_aud_tr:
                    sp_split = "train"
                elif idx < n_aud_tr + n_aud_val:
                    sp_split = "validation"
                else:
                    sp_split = "test"
                sample_id = f"LOCAL-AUD-{sp}-{p.stem}"
                sid = site_keys[(hash(sample_id) & 0x7FFFFFFF) % len(site_keys)]
                site_info = MONITORING_SITES[sid]
                rows.append(
                    {
                        "sample_id": sample_id,
                        "split": sp_split,
                        "modality": "audio",
                        "species": sp,
                        "taxon_class": cls_name,
                        "target_label": sp,
                        "relative_path": f"dataset/{sp}/{p.name}",
                        "component_group": sample_id,
                        "reason": "local species bioacoustic clip (train/val/test split)",
                        "capture_type": "bioacoustic_wav",
                        "quality_status": "readable",
                        "quality_flags": "",
                        "nilgiris_occurrence_count": int(eco_counts.get(sp, 25)),
                        "accepted_scientific_name": LOCAL_SCIENTIFIC_NAMES.get(sp, sp),
                        "site_id": sid,
                        "site_name": site_info["name"],
                        "habitat": site_info["habitat"],
                        "elevation_m": int(site_info["elevation_m"]),
                        "lat": float(site_info["lat"]),
                        "lon": float(site_info["lon"]),
                        "timestamp": "2026-06-15T07:15:00",
                        "rainfall_mm": round(mean_rain_mm, 1),
                        "temp_c": round(25.0 - 0.005 * site_info["elevation_m"], 1),
                    }
                )

    # Strictly hold out dataset/{Leopard,Spotted_Deer} images & .wav clips inside unknown_pool (never in train)
    for sp in HELDOUT_LOCAL_FOLDERS:
        sp_dir = DATASET_DIR / sp
        if not sp_dir.exists():
            continue
        media_paths = sorted([p for p in sp_dir.iterdir() if p.is_file() and (p.suffix.lower() in img_exts or p.suffix.lower() == ".wav")])
        for p in media_paths:
            mod_type = "audio" if p.suffix.lower() == ".wav" else "image"
            sample_id = f"HELDOUT-{sp}-AUD-{p.stem}" if mod_type == "audio" else f"HELDOUT-{sp}-{p.stem}"
            sid = site_keys[(hash(sample_id) & 0x7FFFFFFF) % len(site_keys)]
            site_info = MONITORING_SITES[sid]
            rows.append(
                {
                    "sample_id": sample_id,
                    "split": "unknown_pool",
                    "modality": mod_type,
                    "species": sp,
                    "taxon_class": "Mammalia",
                    "target_label": sp,
                    "relative_path": f"dataset/{sp}/{p.name}",
                    "component_group": sample_id,
                    "reason": "strictly held-out unseen species (unknown_pool)",
                    "capture_type": "bioacoustic_wav" if mod_type == "audio" else "camera_trap_wildlife_photo",
                    "quality_status": "readable",
                    "quality_flags": "",
                    "nilgiris_occurrence_count": int(eco_counts.get(sp, 0)),
                    "accepted_scientific_name": LOCAL_SCIENTIFIC_NAMES.get(sp, sp),
                    "site_id": sid,
                    "site_name": site_info["name"],
                    "habitat": site_info["habitat"],
                    "elevation_m": int(site_info["elevation_m"]),
                    "lat": float(site_info["lat"]),
                    "lon": float(site_info["lon"]),
                    "timestamp": "2026-06-18T18:20:00",
                    "rainfall_mm": round(mean_rain_mm, 1),
                    "temp_c": round(25.0 - 0.005 * site_info["elevation_m"], 1),
                }
            )

    # Include dataset/Noise/*.wav inside noise_pool alongside ESC-10 environmental noise controls
    noise_dir = DATASET_DIR / NOISE_LABEL
    if noise_dir.exists():
        for p in sorted([x for x in noise_dir.iterdir() if x.is_file() and x.suffix.lower() == ".wav"]):
            sample_id = f"LOCAL-NOISE-{p.stem}"
            sid = site_keys[(hash(sample_id) & 0x7FFFFFFF) % len(site_keys)]
            site_info = MONITORING_SITES[sid]
            rows.append(
                {
                    "sample_id": sample_id,
                    "split": "noise_pool",
                    "modality": "audio",
                    "species": NOISE_LABEL,
                    "taxon_class": "Noise",
                    "target_label": NOISE_LABEL,
                    "relative_path": f"dataset/{NOISE_LABEL}/{p.name}",
                    "component_group": sample_id,
                    "reason": "local environmental noise control (rain/wind/motor)",
                    "capture_type": "external_environmental_noise",
                    "quality_status": "readable",
                    "quality_flags": "",
                    "nilgiris_occurrence_count": 0,
                    "accepted_scientific_name": NOISE_LABEL,
                    "site_id": sid,
                    "site_name": site_info["name"],
                    "habitat": site_info["habitat"],
                    "elevation_m": int(site_info["elevation_m"]),
                    "lat": float(site_info["lat"]),
                    "lon": float(site_info["lon"]),
                    "timestamp": "2026-06-18T18:00:00",
                    "rainfall_mm": round(mean_rain_mm, 1),
                    "temp_c": round(25.0 - 0.005 * site_info["elevation_m"], 1),
                }
            )

    df = pd.DataFrame(rows)
    REAL_CATALOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(REAL_CATALOG_CSV, index=False)
    return df


def preprocess_and_cache(force: bool = True) -> Dict[str, Any]:
    """Extract and cache audio/vision features + train-only augmentations for merged Nilgiris splits."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if REAL_CACHE_NPZ.exists() and REAL_CATALOG_CSV.exists() and not force:
        raw = np.load(REAL_CACHE_NPZ, allow_pickle=True)
        return {k: raw[k] for k in raw.files}

    df = build_real_catalog()
    vision = VisionAnalyzer()
    rng = np.random.default_rng(42)

    # Reuse already-extracted 2360-dim vision embeddings & augmentations if matching dim is cached
    prev_vis: Dict[str, tuple[np.ndarray, float]] = {}
    prev_aug_vis: Dict[str, List[tuple[np.ndarray, str, str, str]]] = {}
    if REAL_CACHE_NPZ.exists():
        try:
            old = np.load(REAL_CACHE_NPZ, allow_pickle=True)
            if int(old["vision_embs"].shape[1]) == int(vision.emb_dim):
                for idx_o, mod_o in enumerate(old["modality"]):
                    if str(mod_o) == "image":
                        prev_vis[str(old["sample_id"][idx_o])] = (old["vision_embs"][idx_o], float(old["vis_qualities"][idx_o]))
                for idx_a, grp_o in enumerate(old["aug_vision_groups"]):
                    prev_aug_vis.setdefault(str(grp_o), []).append(
                        (
                            old["aug_vision_embs"][idx_a],
                            str(old["aug_vision_species"][idx_a]),
                            str(old["aug_vision_taxon"][idx_a]),
                            str(old["aug_vision_target"][idx_a]),
                        )
                    )
        except Exception:
            prev_vis.clear()
            prev_aug_vis.clear()

    n = len(df)
    a_embs = np.zeros((n, 112), dtype=np.float32)
    v_embs = np.zeros((n, vision.emb_dim), dtype=np.float32)
    bio_heur = np.zeros(n, dtype=np.float32)
    vis_qual = np.zeros(n, dtype=np.float32)

    aug_a_embs: List[np.ndarray] = []
    aug_a_species: List[str] = []
    aug_a_taxon: List[str] = []
    aug_a_target: List[str] = []
    aug_a_groups: List[str] = []

    aug_v_embs: List[np.ndarray] = []
    aug_v_species: List[str] = []
    aug_v_taxon: List[str] = []
    aug_v_target: List[str] = []
    aug_v_groups: List[str] = []

    noise_df = df[df["split"] == "noise_pool"].copy()
    noise_df["esc_cls"] = noise_df["sample_id"].str.extract(r"-(\d+)\.wav$")[0].fillna("LOCAL_NOISE")
    noise_train_set = set()
    for cls_key, grp in noise_df.groupby("esc_cls"):
        k_tr = max(1, int(round(0.6 * len(grp)))) if cls_key == "LOCAL_NOISE" else 3
        noise_train_set.update(grp.index.tolist()[:k_tr])

    for i, row in df.iterrows():
        fpath = BASE_DIR / str(row["relative_path"])
        mod = str(row["modality"])
        sp = str(row["species"])
        tx = str(row["taxon_class"])
        tgt = str(row["target_label"])
        split_name = str(row["split"])
        sid = str(row["sample_id"])

        if mod == "audio":
            wave, sr = load_wav_audio(fpath)
            emb, metrics = extract_acoustic_features(wave, sr)
            a_embs[i] = emb
            bio_heur[i] = float(metrics["heuristic_bio_score"])

            if split_name == "train" or i in noise_train_set:
                aug_a_embs.append(emb)
                aug_a_species.append(sp)
                aug_a_taxon.append(tx)
                aug_a_target.append(tgt)
                aug_a_groups.append(sid)

                for shift_s, noise_sd in [(0.15, 0.015), (0.35, 0.025), (0.55, 0.01)]:
                    w_aug = np.roll(wave, int(shift_s * sr)) + rng.normal(0.0, noise_sd, len(wave)).astype(np.float32)
                    e_aug, _ = extract_acoustic_features(w_aug.astype(np.float32), sr)
                    aug_a_embs.append(e_aug)
                    aug_a_species.append(sp)
                    aug_a_taxon.append(tx)
                    aug_a_target.append(tgt)
                    aug_a_groups.append(sid)

        elif mod == "image":
            if sid in prev_vis:
                emb, q_val = prev_vis[sid]
                v_embs[i] = emb
                vis_qual[i] = q_val
                if split_name == "train" and sid in prev_aug_vis:
                    for e_a, sp_a, tx_a, tg_a in prev_aug_vis[sid]:
                        aug_v_embs.append(e_a)
                        aug_v_species.append(sp_a)
                        aug_v_taxon.append(tx_a)
                        aug_v_target.append(tg_a)
                        aug_v_groups.append(sid)
                    continue

            v_res = vision.analyze(fpath, save_gradcam=False)
            emb = np.asarray(v_res["embedding"], dtype=np.float32)
            v_embs[i] = emb
            vis_qual[i] = float(v_res["quality_score"])

            if split_name == "train":
                aug_v_embs.append(emb)
                aug_v_species.append(sp)
                aug_v_taxon.append(tx)
                aug_v_target.append(tgt)
                aug_v_groups.append(sid)

                bgr = cv2.imread(str(fpath))
                if bgr is not None and bgr.size > 0:
                    h, w = bgr.shape[:2]
                    aug_views = [
                        cv2.flip(bgr, 1),
                        bgr[int(h * 0.08) : int(h * 0.92), int(w * 0.08) : int(w * 0.92)],
                        bgr[int(h * 0.04) : int(h * 0.96), int(w * 0.12) : int(w * 0.96)],
                        cv2.convertScaleAbs(bgr, alpha=1.12, beta=8),
                        cv2.convertScaleAbs(bgr, alpha=0.88, beta=-6),
                    ]
                    for aug_bgr in aug_views:
                        if aug_bgr.size == 0:
                            continue
                        e_aug, _ = vision._extract_embedding(aug_bgr)
                        aug_v_embs.append(e_aug)
                        aug_v_species.append(sp)
                        aug_v_taxon.append(tx)
                        aug_v_target.append(tgt)
                        aug_v_groups.append(sid)

    payload = {
        "sample_id": df["sample_id"].to_numpy(),
        "split": df["split"].to_numpy(),
        "modality": df["modality"].to_numpy(),
        "species": df["species"].to_numpy(),
        "taxon_class": df["taxon_class"].to_numpy(),
        "target_label": df["target_label"].to_numpy(),
        "is_noise_train": np.array([i in noise_train_set for i in range(n)], dtype=bool),
        "audio_embs": a_embs,
        "vision_embs": v_embs,
        "bio_heuristics": bio_heur,
        "vis_qualities": vis_qual,
        "aug_audio_embs": np.vstack(aug_a_embs).astype(np.float32),
        "aug_audio_species": np.array(aug_a_species),
        "aug_audio_taxon": np.array(aug_a_taxon),
        "aug_audio_target": np.array(aug_a_target),
        "aug_audio_groups": np.array(aug_a_groups),
        "aug_vision_embs": np.vstack(aug_v_embs).astype(np.float32),
        "aug_vision_species": np.array(aug_v_species),
        "aug_vision_taxon": np.array(aug_v_taxon),
        "aug_vision_target": np.array(aug_v_target),
        "aug_vision_groups": np.array(aug_v_groups),
    }
    np.savez_compressed(REAL_CACHE_NPZ, **payload)
    print(f"Preprocessed & cached {n} merged Nilgiris records (vision_dim={vision.emb_dim}) -> {REAL_CACHE_NPZ}")
    print(f"Catalog saved -> {REAL_CATALOG_CSV}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess and cache merged Nilgiris splits.")
    parser.add_argument("--no-force", action="store_true", help="Reuse cached npz if present.")
    args = parser.parse_args()
    preprocess_and_cache(force=not args.no_force)


if __name__ == "__main__":
    main()
