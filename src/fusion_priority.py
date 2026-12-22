"""Ecological plausibility verification, Scientific Priority Engine, and SQLite store.

Inba's deliverable:
- Ecological plausibility checks (habitat, elevation, time of day, rainfall, temperature)
- Scientific Investigation Priority Score (Novelty + Bio-Signal - Noise + anomaly weights)
- Thread-safe SQLite observation store for /priorities, /clusters, and /timeline
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

from src.config import (
    DB_PATH,
    ECOLOGICAL_PRIORS,
    KNOWN_SPECIES,
    REAL_ECO_METADATA_CSV,
    REAL_TAXONOMY_CSV,
    ROUTE_AMBIGUOUS,
    ROUTE_KNOWN,
    ROUTE_NOISE,
    ROUTE_UNKNOWN,
)

_REAL_OCC_COUNTS: Optional[Dict[str, int]] = None
_REAL_TAXON_INFO: Optional[Dict[str, str]] = None


def _get_real_eco_context() -> tuple[Dict[str, int], Dict[str, str]]:
    """Lazy-load NCF/GBIF Nilgiris district occurrence counts and taxonomy."""
    global _REAL_OCC_COUNTS, _REAL_TAXON_INFO
    if _REAL_OCC_COUNTS is not None and _REAL_TAXON_INFO is not None:
        return _REAL_OCC_COUNTS, _REAL_TAXON_INFO

    occ_counts: Dict[str, int] = {}
    taxon_info: Dict[str, str] = {}
    try:
        import pandas as pd

        if REAL_ECO_METADATA_CSV.exists():
            eco = pd.read_csv(REAL_ECO_METADATA_CSV, usecols=["record_type", "canonical_species", "class"], low_memory=False)
            occ = eco[eco["record_type"] == "occurrence"]
            occ_counts = occ["canonical_species"].dropna().value_counts().to_dict()
            for cls_name, cnt in occ["class"].dropna().value_counts().items():
                occ_counts[f"CLASS::{cls_name}"] = int(cnt)
        if REAL_TAXONOMY_CSV.exists():
            tax = pd.read_csv(REAL_TAXONOMY_CSV, usecols=["canonical_species", "accepted_scientific_name"])
            for _, r in tax.iterrows():
                sp = str(r.get("canonical_species") or "")
                if sp and sp not in taxon_info:
                    taxon_info[sp] = str(r.get("accepted_scientific_name") or sp)
    except Exception:
        pass
    _REAL_OCC_COUNTS = occ_counts
    _REAL_TAXON_INFO = taxon_info
    return occ_counts, taxon_info


def compute_habitat_species_prior(metadata: Dict[str, Any]) -> Dict[str, float]:
    """Produce soft ecological suitability probabilities across KNOWN_SPECIES."""
    elevation = float(metadata.get("elevation_m", 1000))
    habitat = str(metadata.get("habitat", "Moist Deciduous"))
    rainfall = float(metadata.get("rainfall_mm", 2.0))
    ts = str(metadata.get("timestamp", ""))
    hour = 6
    if ts:
        try:
            hour = datetime.fromisoformat(ts.replace("Z", "+00:00")).hour
        except Exception:
            hour = 6

    scores: Dict[str, float] = {}
    for sp in KNOWN_SPECIES:
        prior = ECOLOGICAL_PRIORS[sp]
        s = 0.25
        if habitat in prior["habitats"]:
            s += 0.35
        lo_e, hi_e = prior["elev_range"]
        if lo_e <= elevation <= hi_e:
            s += 0.25
        elif (lo_e - 300) <= elevation <= (hi_e + 300):
            s += 0.10
        if any(h0 <= hour <= h1 for h0, h1 in prior["active_hours"]):
            s += 0.15
        if rainfall > prior["max_rain_mm"]:
            s *= 0.75
        scores[sp] = s

    total = sum(scores.values()) + 1e-8
    return {k: v / total for k, v in scores.items()}


def evaluate_ecological_plausibility(
    route: str,
    candidate_species: Optional[str],
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Check whether the observation matches Nilgiris ecological priors."""
    elevation = float(metadata.get("elevation_m", 1000))
    habitat = str(metadata.get("habitat", "Moist Deciduous"))
    rainfall = float(metadata.get("rainfall_mm", 2.0))
    temp_c = float(metadata.get("temp_c", 20.0))
    ts = str(metadata.get("timestamp", ""))
    hour = 6
    if ts:
        try:
            hour = datetime.fromisoformat(ts.replace("Z", "+00:00")).hour
        except Exception:
            hour = 6

    if route == ROUTE_NOISE:
        return {
            "plausibility_score": 0.90,
            "status": "Plausible Weather/Noise",
            "reasons": [
                f"Acoustic/visual profile consistent with ambient environment ({habitat}, {rainfall:.1f}mm rain)."
            ],
        }

    if route == ROUTE_UNKNOWN:
        reasons = [
            f"Unclassified biological signal detected at {elevation:.0f}m in {habitat} ({hour:02d}:00h)."
        ]
        if elevation >= 1700:
            reasons.append("High-altitude Shola/Montane zone — elevated endemism discovery likelihood.")
        return {
            "plausibility_score": 0.78,
            "status": "Novel Ecological Event",
            "reasons": reasons,
        }

    if not candidate_species or candidate_species not in ECOLOGICAL_PRIORS:
        occ_counts, tax_info = _get_real_eco_context()
        sp_occ = occ_counts.get(candidate_species or "", 0)
        cls_occ = occ_counts.get(f"CLASS::{candidate_species}", 0)
        sci_name = tax_info.get(candidate_species or "", candidate_species or "Unknown taxon")
        if sp_occ > 0 or cls_occ > 0:
            n_rec = sp_occ if sp_occ > 0 else cls_occ
            return {
                "plausibility_score": 0.84,
                "status": "GBIF/NCF Corroborated",
                "reasons": [
                    f"{sci_name} supported by {n_rec} institutional NCF/GBIF occurrence records in Nilgiris ecological_metadata.csv.",
                    f"Habitat context: {habitat} ({elevation:.0f}m), IMD rain {rainfall:.1f}mm.",
                ],
            }
        # Taxa present in GBIF pilot without NCF occurrence rows remain plausible (README: absence of occurrence != absence)
        return {
            "plausibility_score": 0.72,
            "status": "Nilgiris Pilot Taxon",
            "reasons": [
                f"{sci_name} observed in Nilgiris GBIF snapshot at {habitat} ({elevation:.0f}m); rare/undersampled in NCF occurrence table."
            ],
        }

    prior = ECOLOGICAL_PRIORS[candidate_species]
    checks = []
    score = 0.0

    if habitat in prior["habitats"]:
        score += 0.35
        checks.append(f"Habitat '{habitat}' matches {candidate_species} range.")
    else:
        checks.append(f"Habitat '{habitat}' is atypical for {candidate_species}.")

    lo_e, hi_e = prior["elev_range"]
    if lo_e <= elevation <= hi_e:
        score += 0.30
        checks.append(f"Elevation {elevation:.0f}m within normal band ({lo_e}-{hi_e}m).")
    else:
        checks.append(f"Elevation {elevation:.0f}m outside typical band ({lo_e}-{hi_e}m).")

    if any(h0 <= hour <= h1 for h0, h1 in prior["active_hours"]):
        score += 0.20
        checks.append(f"Active hour ({hour:02d}:00) aligns with {candidate_species} behavior.")
    else:
        checks.append(f"Unusual activity hour ({hour:02d}:00) for {candidate_species}.")

    t_lo, t_hi = prior["temp_range"]
    if t_lo <= temp_c <= t_hi and rainfall <= prior["max_rain_mm"]:
        score += 0.15
    else:
        checks.append(f"Weather ({temp_c:.1f}C, {rainfall:.1f}mm rain) slightly outside comfort envelope.")

    score = float(np.clip(score, 0.0, 1.0))
    if score >= 0.70:
        status = "Plausible"
    elif score >= 0.45:
        status = "Unusual"
    else:
        status = "Ecological Conflict"

    return {
        "plausibility_score": round(score, 4),
        "status": status,
        "reasons": checks,
    }


def compute_priority_score(
    route: str,
    novelty_score: float,
    bio_signal_score: float,
    env_noise_score: float,
    plausibility_score: float,
    modality_disagreement: bool = False,
    visual_animal_score: float = 0.0,
    audio_available: bool = True,
) -> Dict[str, Any]:
    """Compute Scientific Investigation Priority Score (0-100) from Novelty + Bio-Signal - Noise."""
    effective_bio = max(bio_signal_score, visual_animal_score * 0.85) if not audio_available else bio_signal_score
    effective_noise = env_noise_score if audio_available else 0.0
    base_raw = (0.55 * novelty_score) + (0.45 * effective_bio) - (0.35 * effective_noise)
    eco_anomaly_bonus = 0.15 * (1.0 - plausibility_score)

    if route == ROUTE_UNKNOWN:
        route_bonus = 0.36
    elif route == ROUTE_AMBIGUOUS:
        route_bonus = 0.22 + (0.08 if modality_disagreement else 0.0)
    elif route == ROUTE_KNOWN:
        route_bonus = 0.04
    else:
        # Environmental Noise
        route_bonus = -0.20

    raw_total = base_raw + eco_anomaly_bonus + route_bonus
    score_100 = float(np.clip(raw_total * 100.0, 2.0, 99.5))

    if score_100 >= 75.0:
        tier = "CRITICAL — Immediate Field Dispatch"
    elif score_100 >= 55.0:
        tier = "HIGH — Expert Review Queue"
    elif score_100 >= 25.0:
        tier = "ROUTINE — Automated Biodiversity Log"
    else:
        tier = "LOW — Filtered Noise"

    return {
        "priority_score": round(score_100, 2),
        "priority_tier": tier,
        "components": {
            "novelty_term": round(0.55 * novelty_score * 100.0, 1),
            "bio_signal_term": round(0.45 * bio_signal_score * 100.0, 1),
            "noise_penalty": round(-0.35 * env_noise_score * 100.0, 1),
            "ecological_anomaly_bonus": round(eco_anomaly_bonus * 100.0, 1),
            "route_bonus": round(route_bonus * 100.0, 1),
        },
    }


class ObservationStore:
    """SQLite persistence layer for analyzed wildlife observations."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    observation_id TEXT PRIMARY KEY,
                    timestamp TEXT,
                    site_id TEXT,
                    site_name TEXT,
                    habitat TEXT,
                    elevation_m REAL,
                    temp_c REAL,
                    rainfall_mm REAL,
                    lat REAL,
                    lon REAL,
                    route TEXT,
                    predicted_label TEXT,
                    top_known_candidate TEXT,
                    fused_confidence REAL,
                    novelty_score REAL,
                    bio_signal_score REAL,
                    env_noise_score REAL,
                    plausibility_score REAL,
                    plausibility_status TEXT,
                    priority_score REAL,
                    priority_tier TEXT,
                    low_visibility INTEGER,
                    spectrogram_url TEXT,
                    gradcam_url TEXT,
                    original_url TEXT,
                    true_species TEXT,
                    embedding_json TEXT,
                    payload_json TEXT,
                    created_at TEXT
                )
                """
            )

    def clear_all(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM observations")

    def upsert_observation(self, record: Dict[str, Any]) -> None:
        emb = record.get("fused_embedding")
        emb_list = np.asarray(emb, dtype=np.float32).tolist() if emb is not None else []
        payload = {k: v for k, v in record.items() if k != "fused_embedding"}
        meta = record.get("metadata", {})

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO observations (
                    observation_id, timestamp, site_id, site_name, habitat,
                    elevation_m, temp_c, rainfall_mm, lat, lon,
                    route, predicted_label, top_known_candidate,
                    fused_confidence, novelty_score, bio_signal_score, env_noise_score,
                    plausibility_score, plausibility_status, priority_score, priority_tier,
                    low_visibility, spectrogram_url, gradcam_url, original_url,
                    true_species, embedding_json, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["observation_id"],
                    meta.get("timestamp", ""),
                    meta.get("site_id", "MUD_01"),
                    meta.get("site_name", "Mudumalai Core"),
                    meta.get("habitat", "Moist Deciduous"),
                    float(meta.get("elevation_m", 920)),
                    float(meta.get("temp_c", 20.0)),
                    float(meta.get("rainfall_mm", 0.0)),
                    float(meta.get("lat", 11.5821)),
                    float(meta.get("lon", 76.5356)),
                    record["route"],
                    record["predicted_label"],
                    record.get("top_known_candidate"),
                    float(record.get("fused_confidence", 0.0)),
                    float(record.get("novelty_score", 0.0)),
                    float(record.get("bio_signal_score", 0.0)),
                    float(record.get("env_noise_score", 0.0)),
                    float(record.get("ecological_plausibility", {}).get("plausibility_score", 0.5)),
                    record.get("ecological_plausibility", {}).get("status", ""),
                    float(record.get("priority_score", 0.0)),
                    record.get("priority_tier", ""),
                    1 if record.get("vision", {}).get("low_visibility") else 0,
                    record.get("audio", {}).get("spectrogram_url"),
                    record.get("vision", {}).get("gradcam_url"),
                    record.get("vision", {}).get("original_url"),
                    record.get("true_species"),
                    json.dumps(emb_list),
                    json.dumps(payload),
                    datetime.now().isoformat(),
                ),
            )

    def list_priorities(self, route_filter: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        query = "SELECT payload_json FROM observations"
        params: List[Any] = []
        if route_filter and route_filter != "ALL":
            query += " WHERE route = ?"
            params.append(route_filter)
        query += " ORDER BY priority_score DESC LIMIT ?"
        params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def list_unknown_with_embeddings(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT observation_id, site_id, habitat, timestamp, priority_score,
                       bio_signal_score, novelty_score, spectrogram_url, gradcam_url,
                       true_species, embedding_json
                FROM observations
                WHERE route = ?
                ORDER BY priority_score DESC
                """,
                (ROUTE_UNKNOWN,),
            ).fetchall()
        results = []
        for r in rows:
            results.append(
                {
                    "observation_id": r["observation_id"],
                    "site_id": r["site_id"],
                    "habitat": r["habitat"],
                    "timestamp": r["timestamp"],
                    "priority_score": r["priority_score"],
                    "bio_signal_score": r["bio_signal_score"],
                    "novelty_score": r["novelty_score"],
                    "spectrogram_url": r["spectrogram_url"],
                    "gradcam_url": r["gradcam_url"],
                    "true_species": r["true_species"],
                    "embedding": json.loads(r["embedding_json"] or "[]"),
                }
            )
        return results

    def list_timeline_and_sites(self) -> Dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT observation_id, timestamp, site_id, site_name, habitat,
                       elevation_m, lat, lon, route, predicted_label,
                       priority_score, bio_signal_score
                FROM observations
                ORDER BY timestamp ASC
                """
            ).fetchall()

        records = [dict(r) for r in rows]
        route_counts = {
            ROUTE_KNOWN: 0,
            ROUTE_UNKNOWN: 0,
            ROUTE_NOISE: 0,
            ROUTE_AMBIGUOUS: 0,
        }
        site_stats: Dict[str, Dict[str, Any]] = {}
        hourly_buckets: Dict[str, Dict[str, int]] = {}

        for rec in records:
            r_name = rec["route"]
            route_counts[r_name] = route_counts.get(r_name, 0) + 1

            sid = rec["site_id"]
            if sid not in site_stats:
                site_stats[sid] = {
                    "site_id": sid,
                    "site_name": rec["site_name"],
                    "habitat": rec["habitat"],
                    "elevation_m": rec["elevation_m"],
                    "lat": rec["lat"],
                    "lon": rec["lon"],
                    "total_observations": 0,
                    "unknown_count": 0,
                    "known_count": 0,
                    "noise_count": 0,
                    "ambiguous_count": 0,
                    "max_priority": 0.0,
                }
            st = site_stats[sid]
            st["total_observations"] += 1
            st["max_priority"] = max(st["max_priority"], float(rec["priority_score"]))
            if r_name == ROUTE_UNKNOWN:
                st["unknown_count"] += 1
            elif r_name == ROUTE_KNOWN:
                st["known_count"] += 1
            elif r_name == ROUTE_NOISE:
                st["noise_count"] += 1
            elif r_name == ROUTE_AMBIGUOUS:
                st["ambiguous_count"] += 1

            # Group timeline by 3-hour window or date-hour
            ts = str(rec["timestamp"])
            bucket = ts[:13] + ":00" if len(ts) >= 13 else "unknown"
            if bucket not in hourly_buckets:
                hourly_buckets[bucket] = {
                    ROUTE_KNOWN: 0,
                    ROUTE_UNKNOWN: 0,
                    ROUTE_NOISE: 0,
                    ROUTE_AMBIGUOUS: 0,
                }
            hourly_buckets[bucket][r_name] = hourly_buckets[bucket].get(r_name, 0) + 1

        timeline = [
            {"bucket": b, **counts} for b, counts in sorted(hourly_buckets.items())
        ]
        return {
            "total_observations": len(records),
            "route_counts": route_counts,
            "sites": list(site_stats.values()),
            "timeline": timeline,
            "recent": records[-25:][::-1],
        }
