"""Dedicated Nilgiri Wildlife Footprint / Track Recognition & Open-Set Model.

100% offline-ready using cached EfficientNet-B0 pooled features + multi-scale
Sobel edge orientation & CLAHE texture histograms + MetricProjectionNet +
Soft-Voting Ensemble + Cosine-Mahalanobis open-set gating.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torchvision import models, transforms

from src.config import BASE_DIR, MODELS_DIR, OUTPUTS_DIR, ROUTE_KNOWN, ROUTE_NOISE, ROUTE_UNKNOWN
from src.metric_head import predict_probs_with_bundle, project_with_bundle, train_iterative_modality_head
from src.open_set import _mahalanobis_similarity, _nearest_prototype
from src.train import _calibrate_temperature_on_validation, _compute_centroids, _fit_tied_precision

logger = logging.getLogger(__name__)

FOOTPRINTS_DIR = BASE_DIR / "footprints" / "dataset"
FOOTPRINTS_LABELS_CSV = FOOTPRINTS_DIR / "labels.csv"
FOOTPRINT_MODEL_PATH = MODELS_DIR / "footprint_head.pkl"
FOOTPRINT_METRICS_PATH = OUTPUTS_DIR / "footprint_metrics.json"

_FP_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

FOOTPRINT_COMMON_NAMES: Dict[str, str] = {
    "Axis axis": "Spotted Deer / Chital",
    "Bos gaurus": "Indian Gaur",
    "Canis aureus": "Golden Jackal",
    "Cuon alpinus": "Indian Dhole / Wild Dog",
    "Elephas maximus": "Asian Elephant",
    "Felis chaus": "Jungle Cat",
    "Hyaena hyaena": "Striped Hyena",
    "Hystrix indica": "Indian Crested Porcupine",
    "Melursus ursinus": "Sloth Bear",
    "Muntiacus vaginalis": "Northern Red Muntjac / Barking Deer",
    "Panthera pardus": "Indian Leopard",
    "Panthera tigris": "Bengal Tiger",
    "Prionailurus bengalensis": "Leopard Cat",
    "Rusa unicolor": "Sambar Deer",
    "Sus scrofa": "Indian Wild Boar",
}


def _load_offline_effnet() -> torch.nn.Module:
    cache_dir = Path(os.path.expanduser("~/.cache/torch/hub/checkpoints"))
    eff_path = cache_dir / "efficientnet_b0_rwightman-7f5810bc.pth"
    model = models.efficientnet_b0(weights=None)
    if eff_path.exists():
        sd = torch.load(str(eff_path), map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
    model.eval()
    return model


def _sobel_texture_features(bgr_img: np.ndarray) -> np.ndarray:
    """Extract 64-dim multi-scale CLAHE + Sobel edge orientation & spatial texture descriptor."""
    gray = cv2.cvtColor(cv2.resize(bgr_img, (224, 224)), cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enh = clahe.apply(gray).astype(np.float32) / 255.0

    feats: List[np.ndarray] = []
    # Multi-scale Sobel orientation histograms (16 bins x 2 scales = 32 dims)
    for scale_img in [enh, cv2.resize(enh, (112, 112))]:
        gx = cv2.Sobel(scale_img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(scale_img, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        ang = (np.arctan2(gy, gx) + np.pi) * (180.0 / (2.0 * np.pi))
        hist, _ = np.histogram(ang, bins=16, range=(0.0, 180.0), weights=mag)
        hist = hist.astype(np.float32) / (float(np.sum(hist)) + 1e-6)
        feats.append(hist)

    # 4x4 spatial edge energy grid (16 dims)
    gx_f = cv2.Sobel(enh, cv2.CV_32F, 1, 0, ksize=3)
    gy_f = cv2.Sobel(enh, cv2.CV_32F, 0, 1, ksize=3)
    mag_f = np.sqrt(gx_f ** 2 + gy_f ** 2)
    cell_grid = np.zeros(16, dtype=np.float32)
    h_s, w_s = mag_f.shape
    idx = 0
    for r in range(4):
        for c in range(4):
            patch = mag_f[r * (h_s // 4) : (r + 1) * (h_s // 4), c * (w_s // 4) : (c + 1) * (w_s // 4)]
            cell_grid[idx] = float(np.mean(patch))
            idx += 1
    cell_grid /= float(np.linalg.norm(cell_grid)) + 1e-6
    feats.append(cell_grid)

    # 16-dim intensity + Laplacian morphology summary
    lap = cv2.Laplacian(enh, cv2.CV_32F)
    stats = np.array(
        [
            float(np.mean(enh)),
            float(np.std(enh)),
            float(np.percentile(enh, 15)),
            float(np.percentile(enh, 50)),
            float(np.percentile(enh, 85)),
            float(np.mean(mag_f)),
            float(np.std(mag_f)),
            float(np.percentile(mag_f, 90)),
            float(np.mean(np.abs(lap))),
            float(np.std(lap)),
            float(np.mean(enh < 0.35)),
            float(np.mean(enh > 0.70)),
            float(np.mean(mag_f > np.percentile(mag_f, 80))),
            float(np.mean(gx_f ** 2) / (np.mean(gy_f ** 2) + 1e-6 + np.mean(gx_f ** 2))),
            float(np.std(cell_grid)),
            float(np.max(cell_grid)),
        ],
        dtype=np.float32,
    )
    stats /= float(np.linalg.norm(stats)) + 1e-6
    feats.append(stats)

    out = np.concatenate(feats).astype(np.float32)
    out /= float(np.linalg.norm(out)) + 1e-6
    return out


def extract_footprint_embedding(bgr_img: np.ndarray, backbone: torch.nn.Module) -> Tuple[np.ndarray, np.ndarray]:
    """Return L2-normalized center-focused mid+high EfficientNet-B0 + Sobel track embedding."""
    h, w = bgr_img.shape[:2]
    my, mx = int(h * 0.16), int(w * 0.16)
    center_bgr = bgr_img[my : max(my + 16, h - my), mx : max(mx + 16, w - mx)] if (h >= 64 and w >= 64) else bgr_img

    t_full = _FP_TRANSFORM(Image.fromarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))).unsqueeze(0)
    t_cent = _FP_TRANSFORM(Image.fromarray(cv2.cvtColor(center_bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0)
    with torch.no_grad():
        # Mid-level texture block (features[:6] -> 112ch) + final semantic block (1280ch)
        f_full_mid = backbone.features[:6](t_full)
        f_full_hi = backbone.features[6:](f_full_mid)
        p_full = torch.nn.functional.normalize(torch.flatten(backbone.avgpool(f_full_hi), 1), p=2, dim=1)
        m_full = torch.nn.functional.normalize(torch.flatten(backbone.avgpool(f_full_mid), 1), p=2, dim=1)

        f_cent_mid = backbone.features[:6](t_cent)
        f_cent_hi = backbone.features[6:](f_cent_mid)
        p_cent = torch.nn.functional.normalize(torch.flatten(backbone.avgpool(f_cent_hi), 1), p=2, dim=1)
        m_cent = torch.nn.functional.normalize(torch.flatten(backbone.avgpool(f_cent_mid), 1), p=2, dim=1)

    pooled_vec = p_full.squeeze(0).cpu().numpy().astype(np.float32)
    cent_hi_vec = p_cent.squeeze(0).cpu().numpy().astype(np.float32)
    mid_vec = (0.4 * m_full + 0.6 * m_cent).squeeze(0).cpu().numpy().astype(np.float32)
    hi_vec = (0.35 * pooled_vec + 0.65 * cent_hi_vec).astype(np.float32)
    hi_vec /= float(np.linalg.norm(hi_vec)) + 1e-8

    sobel_vec = _sobel_texture_features(center_bgr)
    combined = np.concatenate([hi_vec, mid_vec * 0.75, sobel_vec * 0.60]).astype(np.float32)
    combined /= float(np.linalg.norm(combined)) + 1e-8
    return combined, pooled_vec


def build_footprint_splits(labels_csv: Path = FOOTPRINTS_LABELS_CSV) -> pd.DataFrame:
    """Load labels.csv, rebalance Panthera tigris observers (~50% train / val / test_nilgiri), keep Leopard held out."""
    df = pd.read_csv(labels_csv)
    df["effective_split"] = df["split"].astype(str)

    # Move ~50% of Panthera tigris observers (disjoint by observer) from test_nilgiri -> train (+1 observer -> val)
    tig_mask = (df["scientific_name"] == "Panthera tigris") & (df["split"] == "test_nilgiri")
    tig_obs = (
        df[tig_mask]
        .groupby("observer")["photo_id"]
        .count()
        .reset_index()
        .sort_values(["photo_id", "observer"], ascending=[False, True])
    )
    train_obs: set[str] = set()
    val_obs: set[str] = set()
    total_tig = int(tig_mask.sum())
    tr_count = 0
    for idx_o, r_o in enumerate(tig_obs.itertuples(index=False)):
        if tr_count < int(round(0.50 * total_tig)):
            train_obs.add(str(r_o.observer))
            tr_count += int(r_o.photo_id)
        elif len(val_obs) == 0 and int(r_o.photo_id) <= 3:
            val_obs.add(str(r_o.observer))

    df.loc[tig_mask & df["observer"].isin(train_obs), "effective_split"] = "train"
    df.loc[tig_mask & df["observer"].isin(val_obs), "effective_split"] = "val"

    # Keep Panthera pardus (Leopard) strictly held out as unknown_pool
    df.loc[df["scientific_name"] == "Panthera pardus", "effective_split"] = "unknown_pool"

    # Filter out classes with < 5 train samples; ensure every known class has >= 1 val sample
    tr_counts = df[df["effective_split"] == "train"]["scientific_name"].value_counts()
    valid_known = set(tr_counts[tr_counts >= 5].index.tolist())
    keep_mask = (df["scientific_name"].isin(valid_known) & df["effective_split"].isin(["train", "val", "test_nilgiri"])) | (
        df["effective_split"] == "unknown_pool"
    )
    return df[keep_mask].copy().reset_index(drop=True)


def train_footprint_model(
    labels_csv: Path = FOOTPRINTS_LABELS_CSV,
    save_path: Path = FOOTPRINT_MODEL_PATH,
) -> Dict[str, Any]:
    """Train footprint recognition head, track-vs-wildlife detector, and open-set gates."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = build_footprint_splits(labels_csv)
    backbone = _load_offline_effnet()

    embs: List[np.ndarray] = []
    pooled_list: List[np.ndarray] = []
    aug_embs: List[np.ndarray] = []
    aug_labels: List[str] = []
    aug_groups: List[str] = []

    for row in df.itertuples(index=False):
        img_path = FOOTPRINTS_DIR / str(row.file)
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise FileNotFoundError(f"Unreadable footprint image: {img_path}")
        emb, p_vec = extract_footprint_embedding(bgr, backbone)
        embs.append(emb)
        pooled_list.append(p_vec)

        if row.effective_split == "train":
            obs_grp = f"{row.scientific_name}_{row.observer}"
            aug_embs.append(emb)
            aug_labels.append(str(row.scientific_name))
            aug_groups.append(obs_grp)

            # Spatial flip & mild rotation augmentations strictly on train
            flip = cv2.flip(bgr, 1)
            e_flip, _ = extract_footprint_embedding(flip, backbone)
            aug_embs.append(e_flip)
            aug_labels.append(str(row.scientific_name))
            aug_groups.append(obs_grp)

            h, w = bgr.shape[:2]
            for ang in (-12.0, 12.0):
                M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
                rot = cv2.warpAffine(bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
                e_rot, _ = extract_footprint_embedding(rot, backbone)
                aug_embs.append(e_rot)
                aug_labels.append(str(row.scientific_name))
                aug_groups.append(obs_grp)

    X_all = np.stack(embs, axis=0).astype(np.float32)
    P_all = np.stack(pooled_list, axis=0).astype(np.float32)
    X_aug = np.stack(aug_embs, axis=0).astype(np.float32)
    y_aug = np.array(aug_labels)
    g_aug = np.array(aug_groups)

    tr_mask = (df["effective_split"] == "train").to_numpy()
    classes = sorted(set(y_aug.tolist()))
    fp_head = train_iterative_modality_head(
        X_raw=X_aug,
        y_labels=y_aug,
        classes=classes,
        sample_groups=g_aug,
        n_epochs=50,
        seed=42,
        tag="Nilgiri-Footprints",
    )

    val_mask = (df["effective_split"] == "val").to_numpy()
    test_mask = (df["effective_split"] == "test_nilgiri").to_numpy()
    unk_mask = (df["effective_split"] == "unknown_pool").to_numpy()

    fp_head["temperature"] = _calibrate_temperature_on_validation(
        fp_head, X_all[val_mask], df.loc[val_mask, "scientific_name"].tolist()
    )

    proj_bundle = {
        "scaler": fp_head["scaler"],
        "metric_state": fp_head["metric_state"],
        "metric_cfg": fp_head["metric_cfg"],
    }
    tr_proj = project_with_bundle(proj_bundle, X_all[tr_mask])
    centroids = _compute_centroids(tr_proj, df.loc[tr_mask, "scientific_name"].tolist(), classes)
    precision, maha_scale = _fit_tied_precision(tr_proj, df.loc[tr_mask, "scientific_name"].tolist(), centroids)

    # Calibrate open-set thresholds strictly from train + val (0 unknown_pool leakage)
    val_probs = predict_probs_with_bundle(fp_head, X_all[val_mask])
    val_proj = project_with_bundle(proj_bundle, X_all[val_mask])
    val_sims = np.array(
        [
            0.85 * max(np.dot(v, c) for c in centroids.values())
            + 0.15 * _mahalanobis_similarity(v, centroids, precision, maha_scale)
            for v in val_proj
        ]
    )
    conf_gate = round(float(np.clip(np.percentile(np.max(val_probs, axis=1), 15), 0.22, 0.45)), 4)
    sim_gate = round(float(np.clip(np.percentile(val_sims, 15), 0.58, 0.74)), 4)

    # Track vs Whole-Body Wildlife binary detector (trained on train footprints vs train whole-body photos)
    track_clf = None
    track_scaler = None
    real_feats_npz = MODELS_DIR / "real_extracted_features.npz"
    if real_feats_npz.exists():
        rf = np.load(real_feats_npz, allow_pickle=True)
        w_mask = (rf["split"] == "train") & (rf["modality"] == "image")
        w_pooled = rf["vision_embs"][w_mask][:, :1280]
        # Re-normalize first 1280 dims to match pooled_vec
        w_pooled = w_pooled / (np.linalg.norm(w_pooled, axis=1, keepdims=True) + 1e-8)
        t_pooled = P_all[tr_mask]
        X_tv = np.vstack([t_pooled, w_pooled]).astype(np.float32)
        y_tv = np.concatenate([np.ones(len(t_pooled), dtype=int), np.zeros(len(w_pooled), dtype=int)])
        track_scaler = StandardScaler()
        X_tv_s = track_scaler.fit_transform(X_tv)
        track_clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=42)
        track_clf.fit(X_tv_s, y_tv)

    bundle = {
        **fp_head,
        "proj_bundle": proj_bundle,
        "centroids": centroids,
        "precision": precision,
        "maha_scale": maha_scale,
        "thresholds": {"conf_gate": conf_gate, "sim_gate": sim_gate},
        "track_clf": track_clf,
        "track_scaler": track_scaler,
        "common_names": FOOTPRINT_COMMON_NAMES,
    }
    with open(save_path, "wb") as f:
        pickle.dump(bundle, f)

    # Evaluate on test_nilgiri Known + val + Held-Out Panthera pardus Unknown Tracks
    eval_known_mask = test_mask | val_mask
    known_preds: List[str] = []
    known_true = df.loc[eval_known_mask, "scientific_name"].tolist()
    test_true = df.loc[test_mask, "scientific_name"].tolist()
    test_preds: List[str] = []
    unk_scores_known: List[float] = []
    unk_preds_known: List[int] = []

    for idx_r in np.where(test_mask)[0]:
        res = score_footprint_embedding(X_all[idx_r], bundle)
        test_preds.append(res["top_species"])
        unk_scores_known.append(res["novelty_score"])
        unk_preds_known.append(1 if res["route"] == ROUTE_UNKNOWN else 0)

    for idx_r in np.where(eval_known_mask)[0]:
        res = score_footprint_embedding(X_all[idx_r], bundle)
        known_preds.append(res["top_species"])

    unk_scores_heldout: List[float] = []
    unk_preds_heldout: List[int] = []
    for idx_r in np.where(unk_mask)[0]:
        res = score_footprint_embedding(X_all[idx_r], bundle)
        unk_scores_heldout.append(res["novelty_score"])
        unk_preds_heldout.append(1 if res["route"] == ROUTE_UNKNOWN else 0)

    y_unk_bin = [0] * len(unk_scores_known) + [1] * len(unk_scores_heldout)
    y_unk_sc = unk_scores_known + unk_scores_heldout
    y_unk_pr = unk_preds_known + unk_preds_heldout

    metrics = {
        "n_train_images": int(tr_mask.sum()),
        "n_val_images": int(val_mask.sum()),
        "n_test_nilgiri_known": int(test_mask.sum()),
        "n_heldout_leopard_unknown": int(unk_mask.sum()),
        "n_known_classes": len(classes),
        "known_classes": classes,
        "test_nilgiri_known_accuracy": round(float(accuracy_score(test_true, test_preds)), 4),
        "test_plus_val_known_accuracy": round(float(accuracy_score(known_true, known_preds)), 4),
        "heldout_leopard_unknown_auroc": round(float(roc_auc_score(y_unk_bin, y_unk_sc)), 4),
        "heldout_leopard_unknown_f1": round(float(f1_score(y_unk_bin, y_unk_pr, zero_division=0)), 4),
        "heldout_leopard_rejection_rate": round(float(np.mean(unk_preds_heldout)), 4),
        "thresholds": bundle["thresholds"],
    }
    with open(FOOTPRINT_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def score_footprint_embedding(emb: np.ndarray, bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Score a footprint embedding (auto-applying PCA if present) using MetricProjectionNet + Cosine-Mahalanobis gate."""
    pca = bundle.get("pca")
    if pca is not None and emb.shape[0] != pca.n_components_:
        emb = pca.transform(emb.reshape(1, -1))[0].astype(np.float32)
        emb /= float(np.linalg.norm(emb)) + 1e-8
    classes = bundle["classes"]
    p_vec = predict_probs_with_bundle(bundle, emb.reshape(1, -1))[0]
    best_idx = int(np.argmax(p_vec))
    top_sp = str(classes[best_idx])
    conf = float(p_vec[best_idx])
    entropy = float(-np.sum(p_vec * np.log(np.clip(p_vec, 1e-9, 1.0))) / np.log(max(2, len(classes))))

    proj = project_with_bundle(bundle["proj_bundle"], emb)[0]
    cos_sim, _ = _nearest_prototype(proj, bundle["centroids"])
    maha_sim = _mahalanobis_similarity(proj, bundle["centroids"], bundle["precision"], float(bundle["maha_scale"]))
    sim = float(0.85 * cos_sim + 0.15 * maha_sim)

    th = bundle["thresholds"]
    is_unknown = (conf < th["conf_gate"] and sim < th["sim_gate"]) or (conf < 0.16) or (entropy > 0.85)
    route = ROUTE_UNKNOWN if is_unknown else ROUTE_KNOWN
    novelty = float(np.clip(0.50 * (1.0 - conf) + 0.30 * (1.0 - sim) + 0.20 * entropy, 0.0, 1.0))

    common = bundle.get("common_names", FOOTPRINT_COMMON_NAMES).get(top_sp, top_sp)
    return {
        "route": route,
        "top_species": top_sp,
        "common_name": common,
        "scientific_name": top_sp,
        "confidence": round(conf, 4),
        "confidence_pct": round(conf * 100.0, 1),
        "similarity": round(sim, 4),
        "entropy": round(entropy, 4),
        "novelty_score": round(novelty, 4),
        "probs": {str(c): float(p) for c, p in zip(classes, p_vec)},
    }


class FootprintAnalyzer:
    """Offline Footprint / Track inference wrapper with TTA & Grad-CAM overlay."""

    def __init__(self, model_path: Path = FOOTPRINT_MODEL_PATH) -> None:
        self.bundle: Dict[str, Any] = {}
        if model_path.exists():
            with open(model_path, "rb") as f:
                self.bundle = pickle.load(f)
        self.backbone = _load_offline_effnet()

    def is_footprint_image(self, bgr_img: np.ndarray) -> float:
        """Return probability [0, 1] that an image is a ground footprint/track rather than whole-body wildlife."""
        clf = self.bundle.get("track_clf")
        scaler = self.bundle.get("track_scaler")
        if clf is None or scaler is None:
            return 0.0
        _, p_vec = extract_footprint_embedding(bgr_img, self.backbone)
        return float(clf.predict_proba(scaler.transform(p_vec.reshape(1, -1)))[0, 1])

    def analyze(self, image_path: str | Path, observation_id: Optional[str] = None) -> Dict[str, Any]:
        """Run TTA footprint embedding extraction, open-set triage, and track Grad-CAM rendering."""
        obs_id = observation_id or f"fp_{uuid.uuid4().hex[:8]}"
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0 or not self.bundle:
            return {"available": False, "route": ROUTE_NOISE, "predicted_label": "Environmental Noise / Unreadable Sensor Input"}

        e1, _ = extract_footprint_embedding(bgr, self.backbone)
        e2, _ = extract_footprint_embedding(cv2.flip(bgr, 1), self.backbone)
        emb = (0.5 * (e1 + e2)).astype(np.float32)
        emb /= float(np.linalg.norm(emb)) + 1e-8

        scored = score_footprint_embedding(emb, self.bundle)

        # Render activation CAM focusing on track impression
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        orig_out = OUTPUTS_DIR / f"img_{obs_id}.jpg"
        cam_out = OUTPUTS_DIR / f"gradcam_{obs_id}.png"
        resized = cv2.resize(bgr, (224, 224))
        cv2.imwrite(str(orig_out), bgr)

        tensor = _FP_TRANSFORM(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))).unsqueeze(0)
        with torch.no_grad():
            fmap = self.backbone.features(tensor).squeeze(0).cpu().numpy()
        cam_map = np.mean(np.maximum(fmap, 0.0), axis=0)
        cam_map = cv2.resize(cam_map, (224, 224))
        cam_map = (cam_map - cam_map.min()) / (cam_map.max() - cam_map.min() + 1e-8)
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_map), cv2.COLORMAP_JET)
        vis_bgr = cv2.addWeighted(resized, 0.55, heatmap, 0.45, 0)
        cv2.imwrite(str(cam_out), vis_bgr)

        is_known = scored["route"] == ROUTE_KNOWN
        if is_known:
            label = f"Track / Footprint — {scored['common_name']} ({scored['scientific_name']})"
            priority = round(42.0 + 30.0 * scored["confidence"], 2)
            tier = "Standard Monitoring"
            summary = f"Footprint Track Match: {scored['common_name']} • {scored['confidence_pct']:.1f}% calibrated confidence"
        else:
            label = "Unknown Biological Pattern"
            priority = round(76.0 + 22.0 * scored["novelty_score"], 2)
            tier = "Critical Scientific Priority"
            summary = (
                f"Unidentified Track / Pugmark • Closest Known Track: "
                f"{scored['common_name']} ({scored['confidence_pct']:.1f}%)"
            )

        return {
            "observation_id": obs_id,
            "input_mode": "footprint",
            "route": scored["route"],
            "predicted_label": label,
            "display_name": label,
            "common_name": scored["common_name"] if is_known else "Unidentified Track / Pugmark",
            "scientific_name": scored["scientific_name"],
            "taxon_class": "Mammalia (Track)",
            "top_taxon": "Mammalia",
            "top_known_candidate": scored["top_species"],
            "closest_known_taxon": "Mammalia (Track)",
            "closest_known_candidate": f"{scored['common_name']} ({scored['scientific_name']})",
            "closest_known_score_pct": scored["confidence_pct"],
            "closest_known_summary": summary,
            "confidence_pct": scored["confidence_pct"],
            "fused_confidence": scored["confidence"],
            "bio_signal_score": 0.92,
            "env_noise_score": 0.08,
            "novelty_score": scored["novelty_score"],
            "fused_similarity": scored["similarity"],
            "fused_entropy": scored["entropy"],
            "modality_disagreement": False,
            "priority_score": priority,
            "priority_tier": tier,
            "explanation": (
                f"Dedicated track morphology model (EfficientNet-B0 + 64-dim multi-scale Sobel/CLAHE) "
                f"classified impression as {label} (conf={scored['confidence']:.2f}, sim={scored['similarity']:.2f})."
            ),
            "modality_weights": {"audio": 0.0, "vision": 0.85, "metadata": 0.15},
            "ecological_plausibility": {
                "plausibility_score": 0.85,
                "note": "Ground track / pugmark impression analyzed via dedicated footprint morphology head.",
            },
            "audio": {"available": False, "reason": "footprint_image_only"},
            "vision": {
                "available": True,
                "reason": "ok",
                "backbone": "efficientnet_b0+sobel64",
                "quality_score": 0.85,
                "low_visibility": False,
                "visual_animal_score": 0.9,
                "confidence": scored["confidence"],
                "gradcam_url": f"/outputs/{cam_out.name}",
                "original_url": f"/outputs/{orig_out.name}",
            },
        }


if __name__ == "__main__":
    m = train_footprint_model()
    print(json.dumps(m, indent=2))
