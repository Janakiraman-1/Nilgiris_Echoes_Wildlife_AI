"""Unified end-to-end multimodal inference pipeline for Nilgiris Echoes."""

from __future__ import annotations

import json
import pickle
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from src.audio_model import AudioAnalyzer
from src.config import (
    BASE_DIR,
    GOLDEN_SCENARIOS_JSON,
    MODELS_DIR,
    MONITORING_SITES,
    OUTPUTS_DIR,
)
from src.fusion_priority import (
    ObservationStore,
    compute_habitat_species_prior,
    compute_priority_score,
    evaluate_ecological_plausibility,
)
from src.open_set import cluster_unknown_observations, route_observation
from src.vision_model import VisionAnalyzer


class NilgirisPipeline:
    """Orchestrates Audio + Vision + Open-Set Routing + Ecological Fusion + SQLite Storage."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.audio_bundle: Dict[str, Any] = {}
        self.vision_bundle: Dict[str, Any] = {}
        self.open_set_model: Dict[str, Any] = {}
        self._load_models()
        self.audio_analyzer = AudioAnalyzer(self.audio_bundle)
        self.vision_analyzer = VisionAnalyzer(self.vision_bundle)
        self.store = ObservationStore()

    def _load_models(self) -> None:
        audio_pkl = self.models_dir / "audio_head.pkl"
        vision_pkl = self.models_dir / "vision_head.pkl"
        openset_pkl = self.models_dir / "open_set_model.pkl"

        if audio_pkl.exists():
            with open(audio_pkl, "rb") as f:
                self.audio_bundle = pickle.load(f)
        if vision_pkl.exists():
            with open(vision_pkl, "rb") as f:
                self.vision_bundle = pickle.load(f)
        if openset_pkl.exists():
            with open(openset_pkl, "rb") as f:
                self.open_set_model = pickle.load(f)

    def reload_models(self) -> None:
        """Reload trained model bundles from disk."""
        self._load_models()
        self.audio_analyzer = AudioAnalyzer(self.audio_bundle)
        self.vision_analyzer = VisionAnalyzer(self.vision_bundle)

    def _normalize_metadata(self, metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        meta = dict(metadata or {})
        site_id = str(meta.get("site_id") or "MUD_01")
        site_defaults = MONITORING_SITES.get(site_id, MONITORING_SITES["MUD_01"])
        return {
            "site_id": site_id,
            "site_name": meta.get("site_name") or site_defaults["name"],
            "habitat": meta.get("habitat") or site_defaults["habitat"],
            "elevation_m": float(meta.get("elevation_m") if meta.get("elevation_m") is not None else site_defaults["elevation_m"]),
            "temp_c": float(meta.get("temp_c") if meta.get("temp_c") is not None else 20.5),
            "rainfall_mm": float(meta.get("rainfall_mm") if meta.get("rainfall_mm") is not None else 2.0),
            "timestamp": str(meta.get("timestamp") or "2026-12-20T06:30:00"),
            "lat": float(meta.get("lat") if meta.get("lat") is not None else site_defaults["lat"]),
            "lon": float(meta.get("lon") if meta.get("lon") is not None else site_defaults["lon"]),
        }

    def analyze(
        self,
        audio_path: Optional[str | Path] = None,
        image_path: Optional[str | Path] = None,
        metadata: Optional[Dict[str, Any]] = None,
        observation_id: Optional[str] = None,
        persist: bool = True,
        save_visuals: bool = True,
        true_species: Optional[str] = None,
        fog_mode: bool = False,
    ) -> Dict[str, Any]:
        """Run full multimodal analysis on an observation."""
        obs_id = observation_id or f"obs_{uuid.uuid4().hex[:8]}"
        meta = self._normalize_metadata(metadata)

        effective_image = image_path
        if fog_mode and image_path and Path(image_path).exists():
            bgr = cv2.imread(str(image_path))
            if bgr is not None and bgr.size > 0:
                blurred = cv2.GaussianBlur(bgr, (29, 29), sigmaX=11.0)
                fog = np.full_like(blurred, 185, dtype=np.uint8)
                fogged = cv2.addWeighted(blurred, 0.38, fog, 0.62, 0)
                fog_dir = OUTPUTS_DIR / "uploads"
                fog_dir.mkdir(parents=True, exist_ok=True)
                fog_path = fog_dir / f"fog_{obs_id}.jpg"
                cv2.imwrite(str(fog_path), fogged)
                effective_image = fog_path

        audio_res = self.audio_analyzer.analyze(
            audio_path, observation_id=obs_id, save_spectrogram=save_visuals
        )
        vision_res = self.vision_analyzer.analyze(
            effective_image, observation_id=obs_id, save_gradcam=save_visuals
        )
        meta_prior = compute_habitat_species_prior(meta)

        routed = route_observation(
            audio_res=audio_res,
            vision_res=vision_res,
            open_set_model=self.open_set_model,
            meta_prior=meta_prior,
        )

        eco = evaluate_ecological_plausibility(
            route=routed["route"],
            candidate_species=routed["top_known_candidate"],
            metadata=meta,
        )

        priority = compute_priority_score(
            route=routed["route"],
            novelty_score=routed["novelty_score"],
            bio_signal_score=routed["bio_signal_score"],
            env_noise_score=routed["env_noise_score"],
            plausibility_score=eco["plausibility_score"],
            modality_disagreement=routed["modality_disagreement"],
            visual_animal_score=routed.get("visual_animal_score", 0.0),
            audio_available=bool(audio_res.get("available")),
        )

        # Clean JSON-serializable response
        audio_clean = {k: v for k, v in audio_res.items() if k != "embedding"}
        vision_clean = {k: v for k, v in vision_res.items() if k != "embedding"}
        fused_emb = routed.pop("fused_embedding")

        result: Dict[str, Any] = {
            "observation_id": obs_id,
            "metadata": meta,
            "true_species": true_species,
            "fog_mode": fog_mode,
            **routed,
            "ecological_plausibility": eco,
            **priority,
            "audio": audio_clean,
            "vision": vision_clean,
        }

        if persist:
            store_record = dict(result)
            store_record["fused_embedding"] = fused_emb
            self.store.upsert_observation(store_record)

        return result

    def analyze_scenario(self, scenario_id: str, persist: bool = True, fog_mode: bool = False) -> Dict[str, Any]:
        """Run one of the pre-cached Golden Demo Scenarios by ID."""
        if not GOLDEN_SCENARIOS_JSON.exists():
            raise FileNotFoundError(f"Golden scenarios not found: {GOLDEN_SCENARIOS_JSON}")
        with open(GOLDEN_SCENARIOS_JSON, "r", encoding="utf-8") as f:
            scenarios = json.load(f)
        match = next((s for s in scenarios if s["scenario_id"] == scenario_id), None)
        if match is None:
            raise KeyError(f"Unknown scenario_id: {scenario_id}")

        audio_p = BASE_DIR / match["audio_path"] if match.get("audio_path") else None
        image_p = BASE_DIR / match["image_path"] if match.get("image_path") else None
        obs_id = f"demo_{scenario_id}" + ("_fog" if fog_mode else "")
        res = self.analyze(
            audio_path=audio_p,
            image_path=image_p,
            metadata=match,
            observation_id=obs_id,
            persist=persist,
            save_visuals=True,
            fog_mode=fog_mode,
        )
        res["scenario_title"] = match["title"]
        res["scenario_description"] = match["description"]
        res["expected_route"] = match["expected_route"]
        return res

    def get_clusters(self) -> Dict[str, Any]:
        """Compute 2D coordinates and clusters across stored Unknown Biological Patterns."""
        unknowns = self.store.list_unknown_with_embeddings()
        return cluster_unknown_observations(unknowns)

    def get_priorities(self, route_filter: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        return self.store.list_priorities(route_filter=route_filter, limit=limit)

    def get_timeline(self) -> Dict[str, Any]:
        return self.store.list_timeline_and_sites()
