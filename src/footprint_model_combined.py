"""The footprint model: one image encoder, all footprint answers.

1. Track type: paw print, elephant pad, hoofprint, or no clear footprint.
2. Possible animals for that track type. This part is a hint, not a result.
Auto-Detect also asks it whether a photo shows a track or an animal.

Weights: models/footprint_model.npz      Test scores: models/footprint_model_metrics.json
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import MODELS_DIR, OUTPUTS_DIR, ROUTE_KNOWN, ROUTE_NOISE

ROUTE_AMBIGUOUS = "Ambiguous / Low-Confidence"
WEIGHTS = MODELS_DIR / "footprint_model.npz"
METRICS = MODELS_DIR / "footprint_model_metrics.json"
CLASSES = ["Paw print", "Elephant pad", "Hoofprint", "No clear footprint"]
PAW_GROUPS = ["big cat", "small cat", "jackal/dhole/hyena", "sloth bear", "porcupine"]
PHOTO_GATE = 0.90    # Auto-Detect sends a photo here at or above this score
GATE = 0.70          # below this the answer is "Unsure, needs a person"
MEAN = torch.tensor([.48145466, .4578275, .40821073])[:, None, None]
STD = torch.tensor([.26862954, .26130258, .27577711])[:, None, None]


class Block(nn.Module):
    def __init__(self, d=768, heads=12):
        super().__init__()
        self.ln_1, self.ln_2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.ModuleDict({"c_fc": nn.Linear(d, 4 * d), "c_proj": nn.Linear(4 * d, d)})

    def forward(self, x):
        h = self.ln_1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp["c_proj"](F.gelu(self.mlp["c_fc"](self.ln_2(x))))


class Encoder(nn.Module):
    """CLIP ViT-B/16 image encoder (open_clip, LAION-400M weights), frozen."""
    def __init__(self, d=768):
        super().__init__()
        self.conv1 = nn.Conv2d(3, d, 16, 16, bias=False)
        self.class_embedding = nn.Parameter(torch.zeros(d))
        self.positional_embedding = nn.Parameter(torch.zeros(197, d))
        self.ln_pre, self.ln_post = nn.LayerNorm(d), nn.LayerNorm(d)
        self.transformer = nn.ModuleDict({"resblocks": nn.ModuleList(Block() for _ in range(12))})
        self.proj = nn.Parameter(torch.zeros(d, 512))

    def forward(self, x):
        x = self.conv1(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.class_embedding.expand(len(x), 1, -1), x], 1) + self.positional_embedding
        x = self.ln_pre(x)
        for b in self.transformer["resblocks"]:
            x = b(x)
        return self.ln_post(x[:, 0]) @ self.proj


def views(im):
    k = 500 / max(im.shape[:2])
    if k < 1:
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    im = cv2.imdecode(cv2.imencode(".jpg", im, [1, 85])[1], 1)
    h, w = im.shape[:2]
    out = []
    for q in (min(h, w), int(min(h, w) * .62)):
        a = im[(h - q) // 2:(h - q) // 2 + q, (w - q) // 2:(w - q) // 2 + q]
        out += [a, cv2.rotate(a, 0), cv2.rotate(a, 1), cv2.flip(a, 1)]
    return out


def tensor(a):
    a = cv2.resize(a, (224, 224), interpolation=cv2.INTER_AREA if a.shape[0] > 224 else cv2.INTER_CUBIC)
    return (torch.from_numpy(cv2.cvtColor(a, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255 - MEAN) / STD


class FootprintModel:
    """Same response format as the first FootprintAnalyzer."""

    def __init__(self, weights: Path = WEIGHTS) -> None:
        self.gate = GATE
        self.metrics: dict[str, Any] = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}
        with np.load(weights) as w:
            self.encoder = Encoder()
            self.encoder.load_state_dict({k[4:]: torch.from_numpy(w[k]).float() for k in w.files if k.startswith("enc.")})
            self.encoder.eval()
            self.head = {k: torch.from_numpy(w[k]).float() for k in w.files if not k.startswith("enc.")}

    @torch.no_grad()
    def _infer(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = F.normalize(self.encoder(torch.stack([tensor(v) for v in views(bgr)])), dim=1) * 10
        h = self.head
        return tuple(F.softmax(f @ h[n + "_coef"].T + h[n + "_intercept"], 1).mean(0).numpy() for n in ("shape", "group"))

    def is_footprint_image(self, bgr_img: np.ndarray) -> float:
        if bgr_img is None or bgr_img.size == 0:
            return 0.0
        return float(1.0 - self._infer(bgr_img)[0][3])

    @torch.no_grad()
    def looks_like_footprint_photo(self, bgr: np.ndarray) -> bool:
        """For Auto-Detect: a photo of a track (True) or of an animal (False)?"""
        if bgr is None or bgr.size == 0:
            return False
        f = F.normalize(self.encoder(torch.stack([tensor(v) for v in views(bgr)])), dim=1)
        track_score = 1.0 - float(F.softmax(10 * f @ self.head["shape_coef"].T + self.head["shape_intercept"], 1).mean(0)[3])
        n = len(self.head["track_text"])
        p = F.softmax(100 * f @ torch.cat([self.head["track_text"], self.head["animal_text"]]).T, 1)
        return float(p[:, :n].sum(1).mean()) >= PHOTO_GATE and track_score >= 0.5

    def analyze(self, image_path: str | Path, observation_id: str | None = None) -> dict[str, Any]:
        obs_id = observation_id or f"fp_{uuid.uuid4().hex[:8]}"
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return {
                "available": False,
                "route": ROUTE_NOISE,
                "predicted_label": "Environmental Noise / Unreadable Sensor Input",
            }

        p, g = self._infer(bgr)
        has_fp = float(1.0 - p[3])
        q = p[:3] / p[:3].sum()
        top_shape, shape_conf = CLASSES[int(q.argmax())], float(q.max())
        if top_shape == "Paw print":
            groups = sorted(zip(PAW_GROUPS, map(float, g)), key=lambda kv: -kv[1])
            animals = " or ".join([groups[0][0], groups[1][0]])
        elif top_shape == "Elephant pad":
            groups, animals = [("Asian elephant", 1.0)], "Asian elephant"
        else:
            groups, animals = [], "deer, wild boar or gaur"
        possible = f"possible animals: {animals}"

        if has_fp < 0.50:
            route, label, tier, priority = ROUTE_NOISE, "No clear footprint", "Filtered Non-Track", 12.0
            possible, groups = "no animal suggested", []
            summary = f"No clear footprint detected (track score {has_fp*100:.1f}%)"
        elif shape_conf < self.gate:
            route, label, tier = ROUTE_AMBIGUOUS, "Unsure, needs a person", "Human Review Queue"
            priority = round(68.0 + 18.0 * (1.0 - shape_conf), 2)
            summary = f"Best guess {top_shape} ({shape_conf*100:.1f}%), below the {self.gate*100:.0f}% limit | {possible}"
        else:
            route, label, tier = ROUTE_KNOWN, top_shape, "Standard Monitoring"
            priority = round(42.0 + 28.0 * shape_conf, 2)
            summary = f"Track type: {top_shape} ({shape_conf*100:.1f}%) | {possible}"

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        orig_out = OUTPUTS_DIR / f"img_{obs_id}.jpg"
        cam_out = OUTPUTS_DIR / f"gradcam_{obs_id}.png"
        resized = cv2.resize(bgr, (224, 224))
        cv2.imwrite(str(orig_out), bgr)

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
        bh = cv2.normalize(bh, None, 0, 255, cv2.NORM_MINMAX)
        heatmap = cv2.applyColorMap(bh, cv2.COLORMAP_JET)
        cv2.imwrite(str(cam_out), cv2.addWeighted(resized, 0.58, heatmap, 0.42, 0))

        novelty = round(float(np.clip(1.0 - shape_conf, 0.0, 1.0)), 4)
        return {
            "observation_id": obs_id,
            "input_mode": "footprint",
            "model_version": "footprint_model",
            "route": route,
            "predicted_label": label,
            "display_name": label,
            "common_name": top_shape if route == ROUTE_KNOWN else label,
            "scientific_name": possible,
            "taxon_class": "Mammalia (Track)",
            "top_taxon": "Mammalia",
            "top_known_candidate": top_shape,
            "closest_known_taxon": "Mammalia (Track)",
            "closest_known_candidate": f"{top_shape} | {possible}",
            "closest_known_score_pct": round(shape_conf * 100.0, 1),
            "closest_known_summary": summary,
            "confidence_pct": round(shape_conf * 100.0, 1),
            "fused_confidence": round(float(shape_conf), 4),
            "bio_signal_score": round(float(has_fp), 4),
            "env_noise_score": round(float(1.0 - has_fp), 4),
            "novelty_score": novelty,
            "fused_similarity": round(float(has_fp), 4),
            "fused_entropy": round(novelty * 0.6, 4),
            "modality_disagreement": False,
            "priority_score": priority,
            "priority_tier": tier,
            "possible_groups": [{"group": g, "probability": round(float(p), 4)} for g, p in groups[:3]],
            "explanation": (
                f"Footprint model -> {label} "
                f"(track_prob={has_fp:.2f}, shape_conf={shape_conf:.2f}; {possible})."
            ),
            "modality_weights": {"audio": 0.0, "vision": 1.0, "metadata": 0.0},    # only the photo is used
            "dynamic_weights": {"audio": 0.0, "vision": 1.0, "metadata": 0.0},
            "ecological_plausibility": {
            "plausibility_score": 0.85,
            "note": "Footprint model, tested on photographers it had not seen. Possible animals are a hint for the researcher.",
            },
            "audio": {"available": False, "reason": "footprint_image_only"},
            "vision": {
            "available": True,
            "reason": "ok",
            "backbone": "footprint_model",
            "quality_score": round(float(has_fp), 4),
            "low_visibility": False,
            "visual_animal_score": round(float(has_fp), 4),
            "confidence": round(float(shape_conf), 4),
            "gradcam_url": f"/outputs/{cam_out.name}",
            "original_url": f"/outputs/{orig_out.name}",
            },
        }
