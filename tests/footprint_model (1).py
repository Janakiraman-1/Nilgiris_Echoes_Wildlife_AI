"""Offline footprint training and inference. Only known training images are augmented.

Version 2 uses masked pad geometry, frozen CNNs and a metric projection.
Unversioned bundles retain their original preprocessing and decision rules.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import tempfile
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC
from torch import nn
from torchvision import models, transforms

from src.config import (
    BASE_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    ROUTE_KNOWN,
    ROUTE_NOISE,
    ROUTE_UNKNOWN,
)
from src.open_set import _mahalanobis_similarity, _nearest_prototype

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

# 3 Unmistakable Nilgiri Track Archetypes (Leopard 100% held out as unknown)
SPECIES_TO_ARCHETYPE: dict[str, str] = {
    "Panthera tigris": "Big Cat Pugmark",
    "Elephas maximus": "Elephant Track",
    "Bos gaurus": "Cloven Hoofprint",
    "Rusa unicolor": "Cloven Hoofprint",
    "Sus scrofa": "Cloven Hoofprint",
    "Axis axis": "Cloven Hoofprint",
    "Muntiacus vaginalis": "Cloven Hoofprint",
}

ARCHETYPE_DISPLAY_META: dict[str, tuple[str, str]] = {
    "Big Cat Pugmark": ("Bengal Tiger", "Panthera tigris"),
    "Elephant Track": ("Proboscidean Pad - Asian Elephant", "Elephas maximus"),
    "Cloven Hoofprint": ("Nilgiri Ungulate Guild (Gaur / Sambar / Wild Boar)", "Bos / Rusa / Sus"),
}


class FootprintMetricNet(nn.Module):
    """Regularized projection + cosine-margin classifier over multi-backbone track features."""

    def __init__(
        self,
        in_dim: int = 1920,
        hidden_dim: int = 256,
        emb_dim: int = 64,
        n_classes: int = 3,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, emb_dim),
        )
        self.weight = nn.Parameter(torch.randn(n_classes, emb_dim) * 0.05)
        self.scale = 14.0

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(x), p=2, dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.embed(x)
        w = F.normalize(self.weight, p=2, dim=1)
        logits = self.scale * (z @ w.t())
        return logits, z


_EFF = "efficientnet_b0_rwightman-7f5810bc.pth"
_MOB = "mobilenet_v3_small-047dcff4.pth"
_EXTRA = {
    "resnet50-11ad3fa6.pth": models.resnet50,
    "resnet50-0676ba61.pth": models.resnet50,
    "convnext_tiny-983f1562.pth": models.convnext_tiny,
}


def _load_offline_backbones(extra: str | None = None):
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    if extra == "auto":
        extra = next((name for name in _EXTRA if (cache / name).is_file()), None)

    def load(factory, name):
        path = cache / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen footprint backbone: {path}")
        model = factory(weights=None)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model.requires_grad_(False).eval()

    eff = load(models.efficientnet_b0, _EFF)
    mob = load(models.mobilenet_v3_small, _MOB)
    third = None
    if extra:
        model = load(_EXTRA[extra], extra)
        if extra.startswith("resnet"):
            model.fc = nn.Identity()
        else:
            model.classifier[-1] = nn.Identity()
        third = model
    return (eff, mob, third), extra


def _salient_78_clahe_crop(bgr_img: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Locate highest-gradient 78%x78% track window (preserving full paw/toes) and blend natural RGB with CLAHE."""
    resized = cv2.resize(bgr_img, (224, 224))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    enh = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8)).apply(gray)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    blackhat = cv2.morphologyEx(enh, cv2.MORPH_BLACKHAT, kernel)
    blackhat = cv2.normalize(blackhat, None, 0, 255, cv2.NORM_MINMAX)

    gx = cv2.Sobel(enh.astype(np.float32) / 255.0, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(enh.astype(np.float32) / 255.0, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(gx**2 + gy**2)
    energy = 0.55 * (sobel_mag / (float(np.max(sobel_mag)) + 1e-6)) + 0.45 * (blackhat.astype(np.float32) / 255.0)

    H, W = 224, 224
    win = round(H * 0.78)
    stride = 12
    best_e = -1.0
    best_box = (24, 24, 24 + win, 24 + win)
    for y0 in range(0, H - win + 1, stride):
        for x0 in range(0, W - win + 1, stride):
            sc = float(np.mean(energy[y0 : y0 + win, x0 : x0 + win]))
            if sc > best_e:
                best_e = sc
                best_box = (x0, y0, x0 + win, y0 + win)

    x1, y1, x2, y2 = best_box
    crop_bgr = resized[y1:y2, x1:x2]
    crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    crop_clahe = cv2.cvtColor(
        cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(crop_gray), cv2.COLOR_GRAY2BGR
    )
    blended = cv2.addWeighted(crop_bgr, 0.75, crop_clahe, 0.25, 0)
    return cv2.resize(blended, (224, 224)), best_box


def _sobel_laplacian_hist(bgr_img: np.ndarray) -> np.ndarray:
    """Extract 64-dim multi-scale Sobel edge-orientation & Laplacian texture histogram."""
    enh = cv2.cvtColor(cv2.resize(bgr_img, (224, 224)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    feats: list[np.ndarray] = []
    for scale_img in [enh, cv2.resize(enh, (112, 112))]:
        gx = cv2.Sobel(scale_img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(scale_img, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)
        ang = (np.arctan2(gy, gx) + np.pi) * (180.0 / (2.0 * np.pi))
        hist, _ = np.histogram(ang, bins=16, range=(0.0, 180.0), weights=mag)
        hist = hist.astype(np.float32) / (float(np.sum(hist)) + 1e-6)
        feats.append(hist)

    gx_f = cv2.Sobel(enh, cv2.CV_32F, 1, 0, ksize=3)
    gy_f = cv2.Sobel(enh, cv2.CV_32F, 0, 1, ksize=3)
    mag_f = np.sqrt(gx_f**2 + gy_f**2)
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
            float(np.mean(gx_f**2) / (np.mean(gy_f**2) + 1e-6 + np.mean(gx_f**2))),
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


@torch.no_grad()
def _extract_multiview_features(
    bgr_img: np.ndarray,
    eff: models.EfficientNet,
    mob: models.MobileNetV3 | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (4-view TTA 1920-dim mean vec, 4-view individual 1920-dim mat, 1280-dim raw pooled vec)."""
    crop, _ = _salient_78_clahe_crop(bgr_img)
    views = [
        cv2.resize(bgr_img, (224, 224)),
        crop,
        cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE),
        cv2.flip(crop, 1),
    ]
    batch = torch.stack([_FP_TRANSFORM(Image.fromarray(cv2.cvtColor(v, cv2.COLOR_BGR2RGB))) for v in views], dim=0)
    e1 = F.normalize(torch.flatten(eff.avgpool(eff.features(batch)), 1), p=2, dim=1)
    raw_pooled = e1[0].cpu().numpy().astype(np.float32)

    if mob is not None:
        e2 = F.normalize(torch.flatten(mob.avgpool(mob.features(batch)), 1), p=2, dim=1)
        deep = torch.cat([e1, e2], dim=1).cpu().numpy().astype(np.float32)
    else:
        deep = e1.cpu().numpy().astype(np.float32)

    sobel_vecs = np.stack([_sobel_laplacian_hist(v) for v in views], axis=0)
    view_feats = np.concatenate([deep, 0.35 * sobel_vecs], axis=1).astype(np.float32)
    view_feats /= np.linalg.norm(view_feats, axis=1, keepdims=True) + 1e-8

    mean_feat = view_feats.mean(axis=0).astype(np.float32)
    mean_feat /= float(np.linalg.norm(mean_feat)) + 1e-8
    return mean_feat, view_feats, raw_pooled


_HOG = tuple(cv2.HOGDescriptor((64, 64), (2 * c, 2 * c), (c, c), (c, c), 9) for c in (16, 32))
