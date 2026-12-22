"""Vision feature extraction, YOLO detection, blur/obstruction check, and Grad-CAM.

Janra's deliverable: uses local ./yolov8n.pt + cached torchvision EfficientNet-B0
(with MobileNetV3-Small fallback) + OpenCV quality metrics + pytorch-grad-cam.
100% offline-ready with zero weight downloads.
"""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

try:
    _IMAGENET_CATEGORIES: List[str] = list(models.EfficientNet_B0_Weights.IMAGENET1K_V1.meta.get("categories", []))
except Exception:
    _IMAGENET_CATEGORIES = []

from src.config import OUTPUTS_DIR, YOLO_WEIGHTS_PATH
from src.metric_head import predict_probs_with_bundle

logger = logging.getLogger(__name__)

# ImageNet normalization
_IMG_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

# COCO animal class IDs in YOLOv8n (bird=14, cat=15, dog=16, horse=17, sheep=18, cow=19, elephant=20, bear=21, zebra=22, giraffe=23)
_COCO_ANIMAL_IDS = set(range(14, 24))


class _CamWrapper(nn.Module):
    """Differentiable wrapper combining frozen feature backbone + linear head for Grad-CAM."""

    def __init__(self, features_mod: nn.Module, avgpool: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.features = features_mod
        self.avgpool = avgpool
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        pooled = self.avgpool(feat)
        flat = torch.flatten(pooled, 1)
        flat = torch.nn.functional.normalize(flat, p=2, dim=1)
        return self.head(flat)


def assess_image_quality(bgr_img: np.ndarray) -> Dict[str, Any]:
    """Evaluate OpenCV blur, fog/contrast, brightness, and obstruction quality."""
    # Ignore bottom 10% OSD timestamp bar when assessing scene clarity
    h = bgr_img.shape[0]
    scene = bgr_img[: max(1, int(h * 0.88)), :] if h >= 60 else bgr_img
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast_std = float(np.std(gray))
    mean_bright = float(np.mean(gray))
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.mean(edges > 0))

    # Fog/haze indicator: washed out gray mid-high brightness + compressed dynamic range
    p95 = float(np.percentile(gray, 95))
    p05 = float(np.percentile(gray, 5))
    dynamic_range = p95 - p05

    blur_norm = float(np.clip(lap_var / 220.0, 0.0, 1.0))
    contrast_norm = float(np.clip(contrast_std / 36.0, 0.0, 1.0))
    range_norm = float(np.clip(dynamic_range / 120.0, 0.0, 1.0))
    edge_norm = float(np.clip(edge_density / 0.04, 0.0, 1.0))
    bright_penalty = 1.0 if 25.0 <= mean_bright <= 215.0 else 0.55

    quality_score = float(
        np.clip(
            (0.40 * blur_norm + 0.28 * contrast_norm + 0.20 * range_norm + 0.12 * edge_norm)
            * bright_penalty,
            0.0,
            1.0,
        )
    )
    low_visibility = bool(
        quality_score < 0.42
        or lap_var < 25.0
        or (contrast_std < 12.0 and dynamic_range < 42.0)
    )

    return {
        "quality_score": round(quality_score, 4),
        "low_visibility": low_visibility,
        "blur_laplacian": round(lap_var, 2),
        "contrast_std": round(contrast_std, 2),
        "dynamic_range": round(dynamic_range, 2),
        "mean_brightness": round(mean_bright, 2),
        "edge_density": round(edge_density, 4),
    }


class VisionAnalyzer:
    """Offline Vision Backbone + YOLOv8n Detector + Grad-CAM + Species Head."""

    def __init__(self, model_bundle: Optional[Dict[str, Any]] = None) -> None:
        self.bundle = model_bundle or {}
        self.device = torch.device("cpu")
        self.backbone_name = "efficientnet_b0"
        self.backbone, self.raw_backbone_dim = self._load_cached_backbone()
        self.imagenet_dim = 1000
        self.yolo_dim = 80
        self.emb_dim = self.raw_backbone_dim + self.imagenet_dim + self.yolo_dim
        self._last_imagenet_top: Tuple[str, float] = ("", 0.0)
        self.yolo = self._load_local_yolo()
        self._cam_model: Optional[_CamWrapper] = None
        self._init_cam_wrapper()

    def _load_cached_backbone(self) -> Tuple[nn.Module, int]:
        """Load cached EfficientNet-B0 or MobileNetV3-Small weights strictly offline."""
        cache_dir = Path(os.path.expanduser("~/.cache/torch/hub/checkpoints"))
        eff_path = cache_dir / "efficientnet_b0_rwightman-7f5810bc.pth"
        mob_path = cache_dir / "mobilenet_v3_small-047dcff4.pth"

        if eff_path.exists():
            try:
                model = models.efficientnet_b0(weights=None)
                sd = torch.load(str(eff_path), map_location="cpu", weights_only=True)
                model.load_state_dict(sd)
                model.eval()
                self.backbone_name = "efficientnet_b0"
                return model, 1280
            except Exception as exc:
                logger.warning("Failed loading cached efficientnet_b0: %s", exc)

        if mob_path.exists():
            try:
                model = models.mobilenet_v3_small(weights=None)
                sd = torch.load(str(mob_path), map_location="cpu", weights_only=True)
                model.load_state_dict(sd)
                model.eval()
                self.backbone_name = "mobilenet_v3_small"
                return model, 576
            except Exception as exc:
                logger.warning("Failed loading cached mobilenet_v3_small: %s", exc)

        # Fallback uninitialized architecture if cache missing (never downloads!)
        model = models.efficientnet_b0(weights=None)
        model.eval()
        self.backbone_name = "efficientnet_b0_uninit"
        return model, 1280

    def _load_local_yolo(self) -> Any:
        """Load local ./yolov8n.pt if present."""
        if not YOLO_WEIGHTS_PATH.exists():
            return None
        try:
            from ultralytics import YOLO

            return YOLO(str(YOLO_WEIGHTS_PATH))
        except Exception as exc:
            logger.warning("Could not load local YOLO weights: %s", exc)
            return None

    def _init_cam_wrapper(self) -> None:
        """Build lightweight differentiable head from trained prototypes/weights for Grad-CAM."""
        classes = self.bundle.get("classes", [])
        species_clf = self.bundle.get("cam_linear_clf") or self.bundle.get("species_clf")
        n_out = max(2, len(classes))
        head = nn.Linear(self.raw_backbone_dim, n_out, bias=True)

        if species_clf is not None and hasattr(species_clf, "coef_"):
            coef = np.asarray(species_clf.coef_, dtype=np.float32)
            intercept = np.asarray(species_clf.intercept_, dtype=np.float32)
            scaler = self.bundle.get("scaler")
            if scaler is not None and hasattr(scaler, "scale_") and hasattr(scaler, "mean_"):
                scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_).astype(np.float32)
                mean = scaler.mean_.astype(np.float32)
                w_eff = coef / scale[None, :]
                b_eff = intercept - np.sum((coef * mean[None, :]) / scale[None, :], axis=1)
            else:
                w_eff = coef
                b_eff = intercept

            if w_eff.shape[1] >= self.raw_backbone_dim and w_eff.shape[0] == n_out:
                w_backbone = w_eff[:, : self.raw_backbone_dim]
                with torch.no_grad():
                    head.weight.copy_(torch.from_numpy(w_backbone))
                    head.bias.copy_(torch.from_numpy(b_eff))
        else:
            # Deterministic energy focus proxy for Grad-CAM before training
            with torch.no_grad():
                head.weight.fill_(0.05)
                head.bias.zero_()

        self._cam_model = _CamWrapper(self.backbone.features, self.backbone.avgpool, head)
        self._cam_model.eval()

    def _detect_box_and_coco_probs(
        self, bgr_img: np.ndarray
    ) -> Tuple[Optional[List[int]], float, str, np.ndarray]:
        """Run local YOLOv8n detection returning best animal crop + 80-dim COCO class probabilities."""
        coco_probs = np.zeros(self.yolo_dim, dtype=np.float32)
        if self.yolo is None:
            return None, 0.0, "", coco_probs
        try:
            results = self.yolo.predict(source=bgr_img, conf=0.15, verbose=False)
            if not results or results[0].boxes is None or len(results[0].boxes) == 0:
                return None, 0.0, "", coco_probs
            boxes = results[0].boxes
            best_conf = 0.0
            best_box: Optional[List[int]] = None
            best_label = ""
            names = results[0].names or {}
            for xyxy, conf, cls_id in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()):
                cid = int(cls_id)
                cval = float(conf)
                if 0 <= cid < self.yolo_dim:
                    coco_probs[cid] = max(coco_probs[cid], cval)
                # Prefer COCO animal classes when selecting crop region
                bonus = 0.25 if cid in _COCO_ANIMAL_IDS else 0.0
                if cval + bonus > best_conf and cval >= 0.20:
                    best_conf = cval + bonus
                    best_box = [int(v) for v in xyxy]
                    best_label = str(names.get(cid, cid))
            return best_box, min(1.0, best_conf), best_label, coco_probs
        except Exception as exc:
            logger.debug("YOLO detection fallback: %s", exc)
            return None, 0.0, "", coco_probs

    def _detect_animal_box(self, bgr_img: np.ndarray) -> Tuple[Optional[List[int]], float, str]:
        """Run local YOLOv8n detection to check for animal/object crop."""
        box, conf, lbl, _ = self._detect_box_and_coco_probs(bgr_img)
        return box, conf, lbl

    def _extract_embedding(
        self, bgr_img: np.ndarray, coco_probs: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, torch.Tensor]:
        """Extract L2-normalized [1280 pooled_emb + 1000 ImageNet probs + 80 YOLO COCO probs] semantic vector."""
        if coco_probs is None:
            _, _, _, coco_probs = self._detect_box_and_coco_probs(bgr_img)

        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = _IMG_TRANSFORM(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feats = self.backbone.features(tensor)
            pooled = self.backbone.avgpool(feats)
            flat = torch.flatten(pooled, 1)
            pooled_norm = torch.nn.functional.normalize(flat, p=2, dim=1)
            logits_1k = self.backbone.classifier(flat)
            inet_probs = torch.softmax(logits_1k, dim=1)

        pooled_vec = pooled_norm.squeeze(0).cpu().numpy().astype(np.float32)
        inet_vec = inet_probs.squeeze(0).cpu().numpy().astype(np.float32)
        coco_vec = np.asarray(coco_probs, dtype=np.float32).reshape(self.yolo_dim)

        if inet_vec.size > 0:
            top_inet_idx = int(np.argmax(inet_vec))
            top_inet_prob = float(inet_vec[top_inet_idx])
            top_inet_label = (
                _IMAGENET_CATEGORIES[top_inet_idx]
                if top_inet_idx < len(_IMAGENET_CATEGORIES)
                else f"imagenet_{top_inet_idx}"
            )
            self._last_imagenet_top = (top_inet_label, top_inet_prob)
        else:
            self._last_imagenet_top = ("", 0.0)

        combined = np.concatenate([pooled_vec, inet_vec, coco_vec]).astype(np.float32)
        combined /= float(np.linalg.norm(combined)) + 1e-8
        return combined, tensor

    def _render_gradcam(
        self,
        bgr_img: np.ndarray,
        tensor: torch.Tensor,
        target_idx: int,
        out_path: Path,
        yolo_box: Optional[List[int]] = None,
    ) -> Path:
        """Compute Grad-CAM heatmap overlay and save PNG."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        resized = cv2.resize(bgr_img, (224, 224))
        rgb_float = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        grayscale_cam: Optional[np.ndarray] = None
        if self._cam_model is not None:
            try:
                from pytorch_grad_cam import GradCAM
                from pytorch_grad_cam.utils.image import show_cam_on_image
                from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

                target_layers = [self._cam_model.features[-1]]
                with GradCAM(model=self._cam_model, target_layers=target_layers) as cam:
                    targets = [ClassifierOutputTarget(int(target_idx))]
                    grayscale_cam = cam(input_tensor=tensor, targets=targets)[0]
                vis = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)
                vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
            except Exception as exc:
                logger.warning("pytorch-grad-cam fallback to activation CAM: %s", exc)
                grayscale_cam = None

        if grayscale_cam is None:
            # Activation-energy fallback CAM
            with torch.no_grad():
                fmap = self.backbone.features(tensor).squeeze(0).cpu().numpy()
            cam_map = np.mean(np.maximum(fmap, 0.0), axis=0)
            cam_map = cv2.resize(cam_map, (224, 224))
            cam_map = (cam_map - cam_map.min()) / (cam_map.max() - cam_map.min() + 1e-8)
            heatmap = cv2.applyColorMap(np.uint8(255 * cam_map), cv2.COLORMAP_JET)
            vis_bgr = cv2.addWeighted(resized, 0.55, heatmap, 0.45, 0)

        if yolo_box is not None:
            h, w = bgr_img.shape[:2]
            x1 = int(yolo_box[0] * 224.0 / max(1, w))
            y1 = int(yolo_box[1] * 224.0 / max(1, h))
            x2 = int(yolo_box[2] * 224.0 / max(1, w))
            y2 = int(yolo_box[3] * 224.0 / max(1, h))
            cv2.rectangle(vis_bgr, (x1, y1), (x2, y2), (90, 240, 160), 2)

        cv2.imwrite(str(out_path), vis_bgr)
        return out_path

    def analyze(
        self,
        image_path: Optional[str | Path],
        observation_id: Optional[str] = None,
        save_gradcam: bool = True,
    ) -> Dict[str, Any]:
        """Analyze a camera-trap image and return embedding, quality, probabilities, and Grad-CAM."""
        obs_id = observation_id or uuid.uuid4().hex[:10]
        if not image_path or not Path(image_path).exists():
            return {
                "available": False,
                "reason": "missing_image",
                "embedding": np.zeros(self.emb_dim, dtype=np.float32),
                "quality_score": 0.0,
                "low_visibility": True,
                "visual_animal_score": 0.0,
                "species_probs": {},
                "top_species": None,
                "confidence": 0.0,
                "entropy": 1.0,
                "yolo_detection": None,
                "quality_metrics": {},
                "gradcam_path": None,
                "gradcam_url": None,
                "original_url": None,
            }

        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return {
                "available": False,
                "reason": "corrupt_image",
                "embedding": np.zeros(self.emb_dim, dtype=np.float32),
                "quality_score": 0.0,
                "low_visibility": True,
                "visual_animal_score": 0.0,
                "species_probs": {},
                "top_species": None,
                "confidence": 0.0,
                "entropy": 1.0,
                "yolo_detection": None,
                "imagenet_top_label": "",
                "imagenet_top_prob": 0.0,
                "yolo_raw_conf": 0.0,
                "quality_metrics": {},
                "gradcam_path": None,
                "gradcam_url": None,
                "original_url": None,
            }
        if bgr.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        elif bgr.dtype != np.uint8:
            bgr = np.clip(bgr, 0, 255).astype(np.uint8)

        q_metrics = assess_image_quality(bgr)
        yolo_box, yolo_conf, yolo_label, coco_probs = self._detect_box_and_coco_probs(bgr)

        # Save resized clean preview copy to outputs for UI rendering
        orig_out = OUTPUTS_DIR / f"img_{obs_id}.jpg"
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(orig_out), bgr)

        # Crop slightly around YOLO animal box if high-confidence, otherwise full image
        target_bgr = bgr
        if yolo_box is not None and yolo_conf >= 0.45:
            x1, y1, x2, y2 = yolo_box
            h, w = bgr.shape[:2]
            pad_x = int(0.12 * (x2 - x1))
            pad_y = int(0.12 * (y2 - y1))
            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
            if (cx2 - cx1) > 24 and (cy2 - cy1) > 24:
                target_bgr = bgr[cy1:cy2, cx1:cx2]

        emb_orig, tensor = self._extract_embedding(target_bgr, coco_probs=coco_probs)
        orig_inet_top = self._last_imagenet_top

        # 3-view deterministic Test-Time Augmentation (original + horizontal flip + 82% center crop)
        h_t, w_t = target_bgr.shape[:2]
        tta_vecs = [emb_orig]
        try:
            flip_bgr = cv2.flip(target_bgr, 1)
            emb_flip, _ = self._extract_embedding(flip_bgr, coco_probs=coco_probs)
            tta_vecs.append(emb_flip)
            if h_t >= 48 and w_t >= 48:
                my, mx = int(h_t * 0.09), int(w_t * 0.09)
                crop_bgr = target_bgr[my : h_t - my, mx : w_t - mx]
                if crop_bgr.size > 0:
                    emb_crop, _ = self._extract_embedding(crop_bgr, coco_probs=coco_probs)
                    tta_vecs.append(emb_crop)
        except Exception as exc:
            logger.debug("Vision TTA view fallback: %s", exc)

        self._last_imagenet_top = orig_inet_top
        emb = np.mean(np.stack(tta_vecs, axis=0), axis=0).astype(np.float32)
        emb /= float(np.linalg.norm(emb)) + 1e-8

        # Predict species & animal-vs-empty salience from trained vision head
        probs: Dict[str, float] = {}
        top_species: Optional[str] = None
        confidence = 0.0
        entropy = 1.0
        best_idx = 0
        if yolo_conf > 0.15:
            visual_animal_score = float(np.clip(0.60 * q_metrics["quality_score"] + 0.40 * yolo_conf, 0.0, 1.0))
        elif not q_metrics["low_visibility"]:
            visual_animal_score = float(np.clip(0.65 * q_metrics["quality_score"] + 0.25, 0.0, 1.0))
        else:
            visual_animal_score = float(np.clip(0.55 * q_metrics["quality_score"], 0.0, 1.0))

        if self.bundle:
            scaler = self.bundle.get("scaler")
            x = emb.reshape(1, -1)
            x_scaled = scaler.transform(x) if scaler is not None else x

            animal_clf = self.bundle.get("animal_clf")
            if animal_clf is not None:
                p_animal = float(animal_clf.predict_proba(x_scaled)[0, 1])
                visual_animal_score = float(np.clip(0.75 * p_animal + 0.25 * max(yolo_conf, q_metrics["quality_score"] * 0.6), 0.0, 1.0))

            species_clf = self.bundle.get("species_clf")
            classes = self.bundle.get("classes", [])
            if (species_clf is not None or self.bundle.get("metric_state")) and len(classes) > 0:
                p_vec = predict_probs_with_bundle(self.bundle, emb.reshape(1, -1))[0]
                probs = {str(c): float(p) for c, p in zip(classes, p_vec)}
                best_idx = int(np.argmax(p_vec))
                top_species = str(classes[best_idx])
                confidence = float(p_vec[best_idx])
                entropy = float(-np.sum(p_vec * np.log(p_vec)) / np.log(max(2, len(classes))))

        gradcam_path = None
        gradcam_url = None
        if save_gradcam:
            cam_file = OUTPUTS_DIR / f"gradcam_{obs_id}.png"
            self._render_gradcam(target_bgr, tensor, target_idx=best_idx, out_path=cam_file, yolo_box=yolo_box if target_bgr is bgr else None)
            gradcam_path = str(cam_file)
            gradcam_url = f"/outputs/{cam_file.name}"

        return {
            "available": True,
            "reason": "low_visibility" if q_metrics["low_visibility"] else "ok",
            "backbone": self.backbone_name,
            "embedding": emb,
            "quality_score": q_metrics["quality_score"],
            "low_visibility": q_metrics["low_visibility"],
            "visual_animal_score": round(visual_animal_score, 4),
            "species_probs": probs,
            "top_species": top_species,
            "confidence": round(confidence, 4),
            "entropy": round(entropy, 4),
            "yolo_detection": {
                "detected": yolo_box is not None,
                "label": yolo_label,
                "confidence": round(yolo_conf, 4),
                "box": yolo_box,
            },
            "imagenet_top_label": self._last_imagenet_top[0],
            "imagenet_top_prob": round(float(self._last_imagenet_top[1]), 4),
            "yolo_raw_conf": round(float(np.max(coco_probs)), 4) if coco_probs.size else 0.0,
            "quality_metrics": q_metrics,
            "gradcam_path": gradcam_path,
            "gradcam_url": gradcam_url,
            "original_url": f"/outputs/{orig_out.name}",
        }
