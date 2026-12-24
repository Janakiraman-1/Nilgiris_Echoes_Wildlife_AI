"""FastAPI server for Nilgiris Echoes Wildlife AI (Mission 02 — Beyond the Canopy).

Exposes /analyze, /clusters, /priorities, /timeline, /metrics, /scenarios, /health,
and serves frontend/ directly at / on port 8000 (CORS enabled, single-server demo).
"""

from __future__ import annotations
from src.semantic_discovery import predict_zero_shot_candidate

import json
import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.config import (
    BASE_DIR,
    DATASET_DIR,
    FRONTEND_DIR,
    GOLDEN_SCENARIOS_JSON,
    METADATA_CSV,
    METRICS_JSON_PATH,
    MODELS_DIR,
    MONITORING_SITES,
    OUTPUTS_DIR,
    REAL_CATALOG_CSV,
    REAL_DATASET_DIR,
    REAL_GEOJSON_PATH,
    ROUTE_NOISE,
    ROUTE_UNKNOWN,
    ensure_directories,
)
import os
from src.footprint_model import FOOTPRINT_METRICS_PATH, FootprintAnalyzer
from src.footprint_model_combined import FootprintModel
from src.pipeline import NilgirisPipeline
from src.taxonomy_lookup import enrich_analysis_response as _base_enrich_analysis_response
from src.train import seed_dashboard_store, train_and_calibrate

import cv2
import pandas as pd

logger = logging.getLogger(__name__)

_PIPELINE: Optional[NilgirisPipeline] = None
_FOOTPRINT_ANALYZER: Optional[FootprintAnalyzer] = None


def get_footprint_analyzer() -> FootprintAnalyzer:
    """Lazy-init singleton FootprintAnalyzer."""
    global _FOOTPRINT_ANALYZER
    if _FOOTPRINT_ANALYZER is None:
        _FOOTPRINT_ANALYZER = FootprintModel()
    return _FOOTPRINT_ANALYZER


def enrich_analysis_response(result: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
    """Format model predictions and attach a zero-shot ImageNet/YOLO semantic fallback on unknowns."""
    res = _base_enrich_analysis_response(result, **kwargs)
    if res.get("route") == ROUTE_UNKNOWN:
        vision = res.get("vision") or {}
        if vision.get("available"):
            inet_label = str(vision.get("imagenet_top_label") or "").strip()
            inet_prob = float(vision.get("imagenet_top_prob") or 0.0)
            yolo_det = vision.get("yolo_detection") or {}
            yolo_label = str(yolo_det.get("label") or "").strip()
            yolo_prob = float(vision.get("yolo_raw_conf") or yolo_det.get("confidence") or 0.0)

            sem_label, sem_prob = "", 0.0
            if inet_label and inet_prob > 0.25:
                sem_label = inet_label.replace("_", " ").title()
                sem_prob = inet_prob
            elif yolo_label and yolo_prob > 0.25:
                sem_label = yolo_label.replace("_", " ").title()
                sem_prob = yolo_prob

            if sem_label:
                guild = str(res.get("closest_known_taxon") or res.get("top_taxon") or "Wildlife")
                res["zero_shot_semantic_label"] = sem_label
                res["zero_shot_semantic_prob"] = round(sem_prob, 4)
                res["closest_known_summary"] = (
                    f"Closest Nilgiri Guild: {guild} • "
                    f"Zero-Shot Semantic Candidate: {sem_label} ({round(sem_prob * 100.0):.0f}%)"
                )
    if res.get("route") != "Known Species":
        try:
            v_emb = None
            a_emb = None
            if isinstance(res.get("vision"), dict) and res["vision"].get("available"):
                orig_url = res["vision"].get("original_url", "")
                if orig_url:
                    img_p = Path("outputs") / Path(orig_url).name
                    if img_p.exists() and hasattr(analyzer, "vision_extractor"):
                        v_emb, _ = analyzer.vision_extractor.extract(str(img_p))
            if isinstance(res.get("audio"), dict) and res["audio"].get("available"):
                aud_url = res["audio"].get("audio_url", "") or res["audio"].get("original_url", "")
                if aud_url:
                    aud_p = Path("outputs") / Path(aud_url).name
                    if aud_p.exists() and hasattr(analyzer, "audio_extractor"):
                        a_emb, _ = analyzer.audio_extractor.extract(str(aud_p))
            zs_name, zs_sim = predict_zero_shot_candidate(v_vec=v_emb, a_vec=a_emb)
            if zs_name and zs_sim > 0.25:
                res["zero_shot_candidate"] = zs_name
                res["zero_shot_similarity"] = round(zs_sim, 4)
                res["closest_known_candidate"] = zs_name
                res["closest_known_summary"] = f"Zero-Shot Trait Prediction: {zs_name} ({zs_sim*100:.1f}% trait match)"
        except Exception as e:
            res["zero_shot_error"] = str(e)
    return res


def _unreadable_sensor_response(
    obs_id: str,
    metadata: Dict[str, Any],
    reason: str = "Sensor file could not be decoded (malformed, zero-byte, or unsupported format).",
) -> Dict[str, Any]:
    """Graceful fallback payload when uploaded media is corrupt, zero-byte, or unreadable."""
    site_id = str(metadata.get("site_id") or "MUD_01")
    site_info = MONITORING_SITES.get(site_id, MONITORING_SITES["MUD_01"])
    return {
        "observation_id": obs_id,
        "route": ROUTE_NOISE,
        "predicted_label": "Environmental Noise / Unreadable Sensor Input",
        "display_name": "Environmental Noise / Unreadable Sensor Input",
        "common_name": "Unreadable Sensor Input",
        "scientific_name": "Environmental Noise",
        "taxon_class": "Environmental",
        "top_taxon": "Environmental",
        "top_known_candidate": "Environmental Noise",
        "closest_known_taxon": "Environmental",
        "closest_known_candidate": "Environmental Noise",
        "closest_known_score_pct": 100.0,
        "confidence_pct": 100.0,
        "fused_confidence": 0.0,
        "bio_signal_score": 0.0,
        "env_noise_score": 1.0,
        "novelty_score": 0.0,
        "fused_similarity": 0.0,
        "fused_entropy": 1.0,
        "modality_disagreement": False,
        "priority_score": 0.0,
        "priority_tier": "Low / Archive",
        "closest_known_summary": "Unreadable or unsupported sensor input safely quarantined as Environmental Noise",
        "explanation": reason,
        "modality_weights": {"audio": 0.0, "vision": 0.0, "habitat": 1.0},
        "ecological_plausibility": {
            "plausibility_score": 0.5,
            "note": reason,
        },
        "metadata": {
            "site_id": site_id,
            "site_name": site_info["name"],
            "habitat": metadata.get("habitat") or site_info["habitat"],
            "elevation_m": metadata.get("elevation_m") if metadata.get("elevation_m") is not None else site_info["elevation_m"],
            "temp_c": metadata.get("temp_c") if metadata.get("temp_c") is not None else 20.5,
            "rainfall_mm": metadata.get("rainfall_mm") if metadata.get("rainfall_mm") is not None else 2.0,
            "timestamp": metadata.get("timestamp") or "2026-12-20T06:30:00",
            "lat": metadata.get("lat") if metadata.get("lat") is not None else site_info["lat"],
            "lon": metadata.get("lon") if metadata.get("lon") is not None else site_info["lon"],
        },
        "audio": {"available": False, "reason": "unreadable_or_missing"},
        "vision": {"available": False, "reason": "unreadable_or_missing"},
    }


def get_pipeline() -> NilgirisPipeline:
    """Lazy-init singleton pipeline, auto-training if models are missing."""
    global _PIPELINE
    if _PIPELINE is None:
        ensure_directories()
        if not (MODELS_DIR / "open_set_model.pkl").exists():
            train_and_calibrate(force_extract=True)
        _PIPELINE = NilgirisPipeline()
    return _PIPELINE


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_pipeline()
    yield


app = FastAPI(
    title="Nilgiris Echoes — Mission 02 Biodiversity Discovery API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ensure_directories()
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount("/dataset", StaticFiles(directory=str(DATASET_DIR)), name="dataset")
if (REAL_DATASET_DIR / "data").exists():
    app.mount("/nilgiris_data", StaticFiles(directory=str(REAL_DATASET_DIR / "data")), name="nilgiris_data")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_dashboard() -> FileResponse:
    """Serve the interactive single-page dashboard."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard frontend/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/health")
def health() -> Dict[str, Any]:
    pipe = get_pipeline()
    timeline = pipe.get_timeline()
    return {
        "status": "ok",
        "models_loaded": bool(pipe.open_set_model),
        "vision_backbone": pipe.vision_analyzer.backbone_name,
        "observations_count": timeline["total_observations"],
        "thresholds": pipe.open_set_model.get("thresholds", {}),
    }


@app.get("/sites")
def list_sites() -> Dict[str, Any]:
    return {"sites": MONITORING_SITES}


@app.get("/geojson")
def get_nilgiris_geojson() -> Any:
    """Serve the official Survey of India Nilgiris district GeoJSON boundary."""
    if REAL_GEOJSON_PATH.exists():
        with open(REAL_GEOJSON_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"type": "FeatureCollection", "features": []}


@app.get("/scenarios")
def list_scenarios() -> Any:
    if not GOLDEN_SCENARIOS_JSON.exists():
        return []
    with open(GOLDEN_SCENARIOS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/analyze")
async def analyze_observation(
    scenario_id: Optional[str] = Form(default=None),
    audio_file: Optional[UploadFile] = File(default=None),
    image_file: Optional[UploadFile] = File(default=None),
    site_id: Optional[str] = Form(default="MUD_01"),
    timestamp: Optional[str] = Form(default=None),
    elevation_m: Optional[float] = Form(default=None),
    habitat: Optional[str] = Form(default=None),
    temp_c: Optional[float] = Form(default=None),
    rainfall_mm: Optional[float] = Form(default=None),
    lat: Optional[float] = Form(default=None),
    lon: Optional[float] = Form(default=None),
    fog_mode: bool = Form(default=False),
    persist: bool = Form(default=True),
    input_mode: str = Form(default="auto"),
) -> JSONResponse:
    """Analyze multimodal wildlife sighting (Golden Scenario OR uploaded files + metadata)."""
    pipe = get_pipeline()
    try:
        if scenario_id:
            result = pipe.analyze_scenario(scenario_id, persist=persist, fog_mode=fog_mode)
            return JSONResponse(content=enrich_analysis_response(result))

        if audio_file is None and image_file is None:
            raise HTTPException(
                status_code=400,
                detail="Provide scenario_id or at least one file (audio_file or image_file).",
            )

        obs_id = f"live_{uuid.uuid4().hex[:8]}"
        upload_dir = OUTPUTS_DIR / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)

        saved_audio: Optional[Path] = None
        if audio_file is not None and audio_file.filename:
            suffix = Path(audio_file.filename).suffix or ".wav"
            saved_audio = upload_dir / f"{obs_id}{suffix}"
            with open(saved_audio, "wb") as out_f:
                shutil.copyfileobj(audio_file.file, out_f)

        saved_image: Optional[Path] = None
        if image_file is not None and image_file.filename:
            suffix = Path(image_file.filename).suffix or ".jpg"
            saved_image = upload_dir / f"{obs_id}{suffix}"
            with open(saved_image, "wb") as out_f:
                shutil.copyfileobj(image_file.file, out_f)

        metadata = {
            "site_id": site_id or "MUD_01",
            "timestamp": timestamp,
            "elevation_m": elevation_m,
            "habitat": habitat,
            "temp_c": temp_c,
            "rainfall_mm": rainfall_mm,
            "lat": lat,
            "lon": lon,
        }
        mode_norm = (input_mode or "auto").strip().lower()
        if mode_norm == "auto" and saved_image is not None and saved_audio is None:
            if get_footprint_analyzer().looks_like_footprint_photo(cv2.imread(str(saved_image), cv2.IMREAD_COLOR)):
                mode_norm = "footprint"

        if mode_norm == "footprint" and saved_image is not None and saved_audio is None:
            fp_res = get_footprint_analyzer().analyze(saved_image, observation_id=obs_id)
            if not fp_res.get("vision", {}).get("available"):
                return JSONResponse(
                    status_code=200,
                    content=_unreadable_sensor_response(
                        obs_id,
                        metadata,
                        reason="Uploaded footprint image was zero-byte, malformed, or unreadable.",
                    ),
                )
            fp_res["metadata"] = pipe._normalize_metadata(metadata)
            return JSONResponse(content=fp_res)

        result = pipe.analyze(
            audio_path=saved_audio,
            image_path=saved_image,
            metadata=metadata,
            observation_id=obs_id,
            persist=persist,
            save_visuals=True,
            fog_mode=fog_mode,
        )
        if not result.get("audio", {}).get("available") and not result.get("vision", {}).get("available"):
            return JSONResponse(
                status_code=200,
                content=_unreadable_sensor_response(
                    obs_id,
                    metadata,
                    reason="Uploaded sensor file was zero-byte, malformed, or in an unsupported format.",
                ),
            )

        if mode_norm == "auto" and saved_image is not None and saved_audio is None:
            vis_info = result.get("vision") or {}
            yolo_raw = float(vis_info.get("yolo_raw_conf") or 0.0)
            yolo_det = bool((vis_info.get("yolo_detection") or {}).get("detected"))
            vis_conf = float(vis_info.get("confidence") or 0.0)
            inet_prob = float(vis_info.get("imagenet_top_prob") or 0.0)
            if (not yolo_det or yolo_raw < 0.25) and vis_conf < 0.55 and inet_prob < 0.22:
                bgr_chk = cv2.imread(str(saved_image), cv2.IMREAD_COLOR)
                if bgr_chk is not None and bgr_chk.size > 0:
                    fp_analyzer = get_footprint_analyzer()
                    if fp_analyzer.is_footprint_image(bgr_chk) >= 0.92:
                        fp_res = fp_analyzer.analyze(saved_image, observation_id=obs_id)
                        if fp_res.get("route") == "Known Species" and float(fp_res.get("fused_confidence") or 0.0) >= 0.72:
                            fp_res["metadata"] = result.get("metadata", pipe._normalize_metadata(metadata))
                            return JSONResponse(content=fp_res)

        return JSONResponse(content=enrich_analysis_response(result))
    except HTTPException:
        raise
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Analysis failed safely: %s", exc)
        fallback_meta = {
            "site_id": site_id or "MUD_01",
            "timestamp": timestamp,
            "elevation_m": elevation_m,
            "habitat": habitat,
            "temp_c": temp_c,
            "rainfall_mm": rainfall_mm,
            "lat": lat,
            "lon": lon,
        }
        return JSONResponse(
            status_code=200,
            content=_unreadable_sensor_response(
                f"live_err_{uuid.uuid4().hex[:8]}",
                fallback_meta,
                reason=f"Unreadable or unsupported sensor input: {exc}",
            ),
        )


@app.get("/clusters")
def get_clusters() -> Dict[str, Any]:
    pipe = get_pipeline()
    return pipe.get_clusters()


@app.get("/priorities")
def get_priorities(
    route: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> Dict[str, Any]:
    pipe = get_pipeline()
    items = pipe.get_priorities(route_filter=route, limit=limit)
    enriched = [enrich_analysis_response(it) for it in items]
    return {"count": len(enriched), "items": enriched}


@app.get("/timeline")
def get_timeline() -> Dict[str, Any]:
    pipe = get_pipeline()
    return pipe.get_timeline()


@app.get("/metrics")
def get_metrics() -> Dict[str, Any]:
    if METRICS_JSON_PATH.exists():
        with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "pending", "message": "Run python -m src.evaluate_ablation to compute metrics."}


@app.get("/bonus/ghost-population")
def get_ghost_population() -> Dict[str, Any]:
    """Serve Mission 02 12th-Hour Bonus ('The Ghost Population') audit, curves, trends & MILP plan."""
    from src.ghost_population import GHOST_RESULTS_JSON, run_ghost_population_pipeline

    if GHOST_RESULTS_JSON.exists():
        with open(GHOST_RESULTS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return run_ghost_population_pipeline()


@app.get("/footprints/metrics")
def get_footprint_metrics() -> Dict[str, Any]:
    """Serve footprint/track recognition evaluation metrics."""
    v2_metrics = Path("models/footprint_model_metrics.json")
    if os.getenv("FOOTPRINT_MODEL_VERSION", "v2").lower() != "v1" and v2_metrics.exists():
        merged = json.loads(FOOTPRINT_METRICS_PATH.read_text(encoding="utf-8")) if FOOTPRINT_METRICS_PATH.exists() else {}
        merged.update(json.loads(v2_metrics.read_text(encoding="utf-8")))
        merged["active_footprint_version"] = "footprint_model"
        return JSONResponse(content=merged)
    if FOOTPRINT_METRICS_PATH.exists():
        with open(FOOTPRINT_METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "pending", "message": "Run python -m src.footprint_model to compute metrics."}


@app.post("/reset_demo")
def reset_demo() -> Dict[str, Any]:
    get_pipeline()
    catalog_path = REAL_CATALOG_CSV if REAL_CATALOG_CSV.exists() else METADATA_CSV
    if catalog_path.exists():
        df = pd.read_csv(catalog_path)
        n = seed_dashboard_store(df)
        return {"status": "reset", "seeded_observations": n}
    return {"status": "no_metadata"}
