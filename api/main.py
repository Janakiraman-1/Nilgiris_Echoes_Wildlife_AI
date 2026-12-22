"""FastAPI server for Nilgiris Echoes Wildlife AI (Mission 02 — Beyond the Canopy).

Exposes /analyze, /clusters, /priorities, /timeline, /metrics, /scenarios, /health,
and serves frontend/ directly at / on port 8000 (CORS enabled, single-server demo).
"""

from __future__ import annotations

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
    ensure_directories,
)
from src.pipeline import NilgirisPipeline
from src.taxonomy_lookup import enrich_analysis_response
from src.train import seed_dashboard_store, train_and_calibrate

import pandas as pd

logger = logging.getLogger(__name__)

_PIPELINE: Optional[NilgirisPipeline] = None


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
        result = pipe.analyze(
            audio_path=saved_audio,
            image_path=saved_image,
            metadata=metadata,
            observation_id=obs_id,
            persist=persist,
            save_visuals=True,
            fog_mode=fog_mode,
        )
        return JSONResponse(content=enrich_analysis_response(result))
    except HTTPException:
        raise
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Analysis failed safely: %s", exc)
        raise HTTPException(status_code=500, detail=f"Inference pipeline error: {exc}") from exc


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


@app.post("/reset_demo")
def reset_demo() -> Dict[str, Any]:
    get_pipeline()
    catalog_path = REAL_CATALOG_CSV if REAL_CATALOG_CSV.exists() else METADATA_CSV
    if catalog_path.exists():
        df = pd.read_csv(catalog_path)
        n = seed_dashboard_store(df)
        return {"status": "reset", "seeded_observations": n}
    return {"status": "no_metadata"}
