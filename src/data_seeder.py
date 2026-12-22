"""Synthetic & demo dataset seeder for Nilgiris Echoes Wildlife AI.

Populates dataset/<Species>/, dataset/Noise/, data/metadata.csv, and pre-caches
the 4 Golden Demo Scenarios in samples/ when invoked with --generate-mock-data
(or automatically if dataset folders are empty).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import butter, lfilter

from src.config import (
    AUDIO_DURATION_SEC,
    AUDIO_SAMPLE_RATE,
    DATASET_DIR,
    ECOLOGICAL_PRIORS,
    GOLDEN_SCENARIOS_JSON,
    HELDOUT_SPECIES,
    KNOWN_SPECIES,
    METADATA_CSV,
    MONITORING_SITES,
    NOISE_LABEL,
    ROUTE_AMBIGUOUS,
    ROUTE_KNOWN,
    ROUTE_NOISE,
    ROUTE_UNKNOWN,
    SAMPLES_DIR,
    ensure_directories,
)


def _butter_band(low: float, high: float, sr: int, x: np.ndarray) -> np.ndarray:
    nyq = 0.5 * sr
    b, a = butter(3, [max(0.002, low / nyq), min(0.98, high / nyq)], btype="band")
    return lfilter(b, a, x)


def synthesize_audio_clip(
    label: str,
    rng: np.random.Generator,
    duration: float = AUDIO_DURATION_SEC,
    sr: int = AUDIO_SAMPLE_RATE,
    noise_level: float = 0.04,
) -> np.ndarray:
    """Synthesize realistic species vocalizations or environmental noise (.wav float32)."""
    n = int(duration * sr)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    sig = np.zeros(n, dtype=np.float32)

    if label == "Elephant":
        # Low-frequency infrasound rumble + resonant trumpet call
        f0 = rng.uniform(82.0, 108.0)
        rumble = (
            0.55 * np.sin(2 * np.pi * f0 * t)
            + 0.35 * np.sin(2 * np.pi * 2.0 * f0 * t)
            + 0.2 * np.sin(2 * np.pi * 3.0 * f0 * t)
        )
        env_r = np.exp(-((t - 0.85) ** 2) / 0.14)
        f_tr = rng.uniform(290.0, 360.0) * (1.0 + 0.18 * np.sin(2 * np.pi * 1.4 * t))
        phase = np.cumsum(2 * np.pi * f_tr / sr)
        trumpet = sum((0.7 ** k) * np.sin((k + 1) * phase) for k in range(5))
        env_t = np.exp(-((t - 2.05) ** 2) / 0.09)
        sig = 0.7 * rumble * env_r + 0.85 * trumpet * env_t

    elif label == "Gaur":
        # Deep resonant bellows + nasal snorts
        f0 = rng.uniform(135.0, 175.0)
        for center in [0.7, 1.85]:
            env = np.exp(-((t - center) ** 2) / 0.08)
            call = (
                0.7 * np.sin(2 * np.pi * f0 * t)
                + 0.45 * np.sin(2 * np.pi * (2.0 * f0) * t)
                + 0.25 * np.sin(2 * np.pi * (3.0 * f0) * t)
                + 0.18 * np.sin(2 * np.pi * (4.0 * f0) * t)
            )
            sig += call * env
        snort = _butter_band(350, 900, sr, rng.normal(0, 1, n)) * np.exp(-((t - 2.5) ** 2) / 0.015)
        sig += 0.35 * snort

    elif label == "Peacock":
        # High-pitched sweeping multi-harmonic "may-awe" cries
        for center in [0.75, 2.05]:
            local = t - center
            env = np.exp(-(local ** 2) / 0.065)
            f_inst = rng.uniform(1250.0, 1550.0) * (1.15 - 0.28 * np.tanh(3.5 * local))
            phase = np.cumsum(2 * np.pi * f_inst / sr)
            harm = (
                0.8 * np.sin(phase)
                + 0.55 * np.sin(2.0 * phase)
                + 0.32 * np.sin(3.0 * phase)
                + 0.16 * np.sin(4.0 * phase)
            )
            sig += harm * env

    elif label == "Sambar_Deer":
        # Crisp percussive alarm bell barks (3-4 short bursts)
        f0 = rng.uniform(720.0, 920.0)
        for center in rng.uniform([0.45, 1.15, 1.85, 2.45], [0.58, 1.28, 1.98, 2.58]):
            mask = t >= center
            dt = np.maximum(0.0, t - center)
            env = np.where(mask, np.exp(-dt / 0.07) * (1.0 - np.exp(-dt / 0.008)), 0.0)
            bark = (
                0.85 * np.sin(2 * np.pi * f0 * t)
                + 0.45 * np.sin(2 * np.pi * 2.02 * f0 * t)
                + 0.2 * np.sin(2 * np.pi * 3.05 * f0 * t)
            )
            sig += bark * env

    elif label == "Tiger":
        # Rough low-frequency roar with amplitude modulation
        f0 = rng.uniform(108.0, 138.0)
        rough = 0.65 + 0.35 * np.sin(2 * np.pi * 22.0 * t)
        for center in [0.95, 2.15]:
            env = np.exp(-((t - center) ** 2) / 0.15)
            f_sweep = f0 * (1.08 - 0.16 * (t - center))
            phase = np.cumsum(2 * np.pi * np.maximum(60.0, f_sweep) / sr)
            roar = (
                0.75 * np.sin(phase)
                + 0.55 * np.sin(2.0 * phase)
                + 0.38 * np.sin(3.0 * phase)
                + 0.22 * np.sin(1.5 * phase)
            )
            sig += roar * rough * env

    elif label == "Wild_Boar":
        # Rapid staccato mid-low grunts
        f0 = rng.uniform(225.0, 290.0)
        centers = np.linspace(0.4, 2.55, 7) + rng.uniform(-0.04, 0.04, size=7)
        for c in centers:
            env = np.exp(-((t - c) ** 2) / 0.006)
            grunt = (
                0.7 * np.sin(2 * np.pi * f0 * t)
                + 0.5 * np.sin(2 * np.pi * 2.0 * f0 * t)
                + 0.3 * np.sin(2 * np.pi * 3.0 * f0 * t)
            )
            sig += grunt * env

    elif label == "Leopard":
        # Held-out unknown #1: unmistakable sawing rasp (alternating inhale/exhale strokes)
        f0 = rng.uniform(410.0, 520.0)
        for idx, c in enumerate([0.45, 0.95, 1.45, 1.95, 2.45]):
            env = np.exp(-((t - c) ** 2) / 0.022)
            pitch = f0 * (1.18 if idx % 2 == 0 else 0.84)
            am = 0.6 + 0.4 * np.sin(2 * np.pi * 36.0 * t)
            saw = (
                0.75 * np.sin(2 * np.pi * pitch * t)
                + 0.55 * np.sin(2 * np.pi * 2.0 * pitch * t)
                + 0.35 * np.sin(2 * np.pi * 3.0 * pitch * t)
            )
            sig += saw * am * env

    elif label == "Spotted_Deer":
        # Held-out unknown #2: sharp high-pitched twin-chirp alarm whistle
        f0 = rng.uniform(1850.0, 2250.0)
        for c in [0.55, 0.82, 1.65, 1.92]:
            env = np.exp(-((t - c) ** 2) / 0.009)
            chirp = (
                0.85 * np.sin(2 * np.pi * f0 * t)
                + 0.4 * np.sin(2 * np.pi * 2.0 * f0 * t)
                + 0.2 * np.sin(2 * np.pi * 0.5 * f0 * t)
            )
            sig += chirp * env

    else:
        # Environmental Noise variants (wind, rain, vehicle drone, broadband hiss)
        subtype = int(rng.integers(0, 4))
        white = rng.normal(0.0, 1.0, n).astype(np.float32)
        if subtype == 0:
            # Wind gust: broadband low-mid noise with slow swell
            pink = _butter_band(60, 1400, sr, white)
            swell = 0.55 + 0.45 * np.sin(2 * np.pi * 0.35 * t + rng.uniform(0, 3))
            sig = pink * swell
        elif subtype == 1:
            # Heavy rain: broadband high-flatness spectrum
            sig = _butter_band(400, 7200, sr, white)
        elif subtype == 2:
            # Stationary canopy drizzle + wind
            sig = 0.5 * _butter_band(150, 6500, sr, white) + 0.2 * white
        else:
            # Distant road/diesel drone + static
            sig = 0.55 * _butter_band(70, 500, sr, white) + 0.45 * _butter_band(1800, 6800, sr, white)
        noise_level = 0.0

    if noise_level > 0:
        bg = _butter_band(80, 6500, sr, rng.normal(0.0, 1.0, n).astype(np.float32))
        bg = bg / (np.max(np.abs(bg)) + 1e-6)
        sig = sig + noise_level * bg

    peak = float(np.max(np.abs(sig)))
    if peak > 1e-6:
        sig = 0.82 * sig / peak
    return sig.astype(np.float32)


def _draw_forest_backdrop(
    width: int, height: int, rng: np.random.Generator, is_night: bool, rainfall_mm: float
) -> np.ndarray:
    """Create a procedural forest camera-trap background."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    if is_night:
        # Monochrome / cool infrared camera-trap night palette
        base_top = np.array([28, 34, 30], dtype=np.float32)
        base_bot = np.array([48, 56, 50], dtype=np.float32)
    else:
        base_top = np.array([34, 62, 38], dtype=np.float32)
        base_bot = np.array([54, 78, 46], dtype=np.float32)

    alpha = np.linspace(0.0, 1.0, height)[:, None, None]
    grad = (1.0 - alpha) * base_top + alpha * base_bot
    img[:] = np.clip(grad + rng.normal(0, 5, (height, width, 3)), 0, 255).astype(np.uint8)

    # Forest tree trunks & foliage silhouettes
    for _ in range(rng.integers(5, 9)):
        tx = int(rng.integers(0, width))
        tw = int(rng.integers(6, 16))
        color = (20, 28, 22) if is_night else (24, 42, 24)
        cv2.rectangle(img, (tx, 0), (tx + tw, height), color, -1)

    for _ in range(18):
        lx = int(rng.integers(0, width))
        ly = int(rng.integers(0, int(height * 0.65)))
        lr = int(rng.integers(12, 32))
        col = (36, 48, 38) if is_night else (int(rng.integers(25, 55)), int(rng.integers(65, 110)), int(rng.integers(25, 50)))
        cv2.circle(img, (lx, ly), lr, col, -1)

    if rainfall_mm > 12.0:
        for _ in range(70):
            rx = int(rng.integers(0, width))
            ry = int(rng.integers(0, height))
            cv2.line(img, (rx, ry), (rx - 4, ry + 14), (165, 178, 175), 1)

    return img


def synthesize_camera_trap_image(
    label: str,
    rng: np.random.Generator,
    is_night: bool = False,
    rainfall_mm: float = 2.0,
    blur_fog: bool = False,
    width: int = 320,
    height: int = 240,
) -> np.ndarray:
    """Synthesize a distinctive camera-trap image for each species or empty noise frame."""
    img = _draw_forest_backdrop(width, height, rng, is_night=is_night, rainfall_mm=rainfall_mm)

    if label != NOISE_LABEL:
        cx = int(rng.integers(int(width * 0.36), int(width * 0.64)))
        cy = int(rng.integers(int(height * 0.50), int(height * 0.70)))
        scale = float(rng.uniform(0.85, 1.15))
        flip = -1 if rng.random() < 0.5 else 1

        if label == "Elephant":
            body_col = (98, 98, 102)
            cv2.ellipse(img, (cx, cy), (int(62 * scale), int(42 * scale)), 0, 0, 360, body_col, -1)
            cv2.circle(img, (cx + flip * int(46 * scale), cy - int(16 * scale)), int(26 * scale), body_col, -1)
            # Trunk & ivory tusks
            tx = cx + flip * int(64 * scale)
            cv2.line(img, (tx, cy - int(8 * scale)), (tx + flip * int(10 * scale), cy + int(34 * scale)), body_col, 9)
            cv2.line(img, (tx - flip * 4, cy - int(2 * scale)), (tx + flip * int(22 * scale), cy + int(10 * scale)), (235, 235, 225), 4)
            # Legs
            for dx in [-36, -12, 16, 36]:
                cv2.rectangle(img, (cx + dx - 7, cy + 20), (cx + dx + 7, cy + 58), (85, 85, 88), -1)

        elif label == "Gaur":
            body_col = (40, 36, 42)
            cv2.ellipse(img, (cx, cy), (int(60 * scale), int(38 * scale)), 0, 0, 360, body_col, -1)
            # Muscular shoulder hump + white stockings
            cv2.circle(img, (cx + flip * int(25 * scale), cy - int(18 * scale)), int(24 * scale), (52, 46, 52), -1)
            hx = cx + flip * int(52 * scale)
            cv2.circle(img, (hx, cy - int(12 * scale)), int(18 * scale), body_col, -1)
            cv2.ellipse(img, (hx, cy - int(30 * scale)), (16, 10), 0, 180, 360, (210, 208, 195), 4)
            for dx in [-34, -12, 16, 36]:
                cv2.rectangle(img, (cx + dx - 6, cy + 16), (cx + dx + 6, cy + 36), body_col, -1)
                cv2.rectangle(img, (cx + dx - 6, cy + 36), (cx + dx + 6, cy + 55), (228, 228, 220), -1)

        elif label == "Peacock":
            # Iridescent blue neck + emerald-gold fan tail
            fan_cx = cx - flip * int(18 * scale)
            cv2.ellipse(img, (fan_cx, cy - int(10 * scale)), (int(58 * scale), int(46 * scale)), 0, 180, 360, (35, 130, 58), -1)
            for ang in np.linspace(195, 345, 9):
                ex = int(fan_cx + 42 * scale * np.cos(np.deg2rad(ang)))
                ey = int(cy - 10 * scale + 34 * scale * np.sin(np.deg2rad(ang)))
                cv2.circle(img, (ex, ey), 5, (190, 150, 30), -1)
                cv2.circle(img, (ex, ey), 2, (200, 60, 30), -1)
            # Royal blue body & neck (BGR)
            cv2.ellipse(img, (cx + flip * int(15 * scale), cy + int(8 * scale)), (24, 16), 0, 0, 360, (175, 78, 20), -1)
            cv2.line(img, (cx + flip * 28, cy + 4), (cx + flip * 36, cy - 28), (195, 92, 24), 7)
            cv2.circle(img, (cx + flip * 36, cy - 30), 8, (205, 100, 26), -1)

        elif label == "Sambar_Deer":
            coat = (58, 76, 108)  # dark brown (BGR)
            cv2.ellipse(img, (cx, cy), (int(46 * scale), int(25 * scale)), 0, 0, 360, coat, -1)
            hx = cx + flip * int(40 * scale)
            cv2.line(img, (cx + flip * 24, cy - 8), (hx, cy - 34), coat, 9)
            cv2.circle(img, (hx, cy - 36), 13, coat, -1)
            # Tall branching antlers
            cv2.line(img, (hx, cy - 46), (hx - flip * 10, cy - 72), (175, 170, 155), 3)
            cv2.line(img, (hx, cy - 46), (hx + flip * 12, cy - 70), (175, 170, 155), 3)
            for dx in [-26, -8, 12, 26]:
                cv2.line(img, (cx + dx, cy + 12), (cx + dx, cy + 52), coat, 5)

        elif label == "Tiger":
            coat = (38, 132, 224)  # bright orange (BGR)
            cv2.ellipse(img, (cx, cy), (int(54 * scale), int(26 * scale)), 0, 0, 360, coat, -1)
            for sx in range(-38, 42, 11):
                cv2.line(img, (cx + sx, cy - 20), (cx + sx + 3, cy + 20), (22, 22, 26), 4)
            hx = cx + flip * int(48 * scale)
            cv2.circle(img, (hx, cy - 12), int(18 * scale), coat, -1)
            cv2.circle(img, (hx + flip * 5, cy - 10), 6, (230, 230, 230), -1)
            for dx in [-30, -10, 14, 32]:
                cv2.line(img, (cx + dx, cy + 14), (cx + dx, cy + 48), coat, 7)

        elif label == "Wild_Boar":
            coat = (52, 54, 62)
            cv2.ellipse(img, (cx, cy + 8), (int(42 * scale), int(24 * scale)), 0, 0, 360, coat, -1)
            cv2.circle(img, (cx + flip * int(34 * scale), cy + 6), int(17 * scale), (62, 64, 72), -1)
            # Tusks + dorsal bristles
            cv2.line(img, (cx + flip * 45, cy + 10), (cx + flip * 56, cy), (230, 228, 218), 3)
            for dx in [-22, -6, 10, 24]:
                cv2.line(img, (cx + dx, cy + 20), (cx + dx, cy + 44), (45, 45, 50), 5)

        elif label == "Leopard":
            # Held-out unknown #1: golden tawny coat with dark rosette rings
            coat = (66, 165, 212)
            cv2.ellipse(img, (cx, cy), (int(48 * scale), int(22 * scale)), 0, 0, 360, coat, -1)
            for rx in range(-32, 34, 14):
                for ry in [-10, 6]:
                    cv2.circle(img, (cx + rx, cy + ry), 5, (30, 32, 36), 2)
            hx = cx + flip * int(44 * scale)
            cv2.circle(img, (hx, cy - 10), int(15 * scale), coat, -1)
            cv2.line(img, (cx - flip * 44, cy), (cx - flip * 75, cy - 16), coat, 6)
            for dx in [-26, -8, 12, 28]:
                cv2.line(img, (cx + dx, cy + 12), (cx + dx, cy + 46), coat, 6)

        elif label == "Spotted_Deer":
            # Held-out unknown #2: rufous-chestnut coat with crisp white spots
            coat = (54, 108, 178)
            cv2.ellipse(img, (cx, cy), (int(42 * scale), int(22 * scale)), 0, 0, 360, coat, -1)
            for sx in range(-28, 30, 11):
                for sy in [-9, 2, 11]:
                    cv2.circle(img, (cx + sx + (sy % 5), cy + sy), 3, (238, 242, 244), -1)
            hx = cx + flip * int(38 * scale)
            cv2.line(img, (cx + flip * 22, cy - 6), (hx, cy - 30), coat, 7)
            cv2.circle(img, (hx, cy - 32), 11, coat, -1)
            for dx in [-24, -6, 12, 24]:
                cv2.line(img, (cx + dx, cy + 12), (cx + dx, cy + 48), coat, 4)

    if is_night:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # Subtle camera-trap OSD timestamp bar at bottom (applied before fog/blur)
    cv2.rectangle(img, (0, height - 18), (width, height), (12, 16, 14), -1)
    cv2.putText(
        img,
        "NILGIRI-CAM-TRAP",
        (8, height - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (170, 210, 185),
        1,
    )

    if blur_fog:
        img = cv2.GaussianBlur(img, (29, 29), sigmaX=11.0)
        fog = np.full_like(img, 185, dtype=np.uint8)
        img = cv2.addWeighted(img, 0.42, fog, 0.58, 0)

    return img


def _save_wav(path: Path, wave: np.ndarray, sr: int = AUDIO_SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(wave * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(str(path), sr, pcm)


def _pick_site_for_species(label: str, rng: np.random.Generator) -> Tuple[str, Dict, int]:
    """Pick an ecologically consistent site + hour for regular samples."""
    site_ids = list(MONITORING_SITES.keys())
    if label in ECOLOGICAL_PRIORS:
        prior = ECOLOGICAL_PRIORS[label]
        valid = [
            sid
            for sid in site_ids
            if MONITORING_SITES[sid]["habitat"] in prior["habitats"]
            and prior["elev_range"][0] <= MONITORING_SITES[sid]["elevation_m"] <= prior["elev_range"][1]
        ]
        sid = rng.choice(valid) if valid else rng.choice(site_ids)
        h_lo, h_hi = prior["active_hours"][int(rng.integers(0, len(prior["active_hours"])))]
        hour = int(rng.integers(h_lo, max(h_lo + 1, h_hi))) % 24
    else:
        sid = str(rng.choice(site_ids))
        hour = int(rng.integers(0, 24))
    return str(sid), MONITORING_SITES[str(sid)], hour


def generate_mock_dataset(force: bool = False) -> pd.DataFrame:
    """Populate dataset/ folders, data/metadata.csv, and 4 Golden Demo Scenarios."""
    ensure_directories()

    existing_wavs = list(DATASET_DIR.glob("*/*.wav"))
    if existing_wavs and METADATA_CSV.exists() and GOLDEN_SCENARIOS_JSON.exists() and not force:
        return pd.read_csv(METADATA_CSV)

    rng = np.random.default_rng(42)
    rows: List[Dict] = []
    base_dt = datetime(2026, 12, 18, 5, 0, 0)

    counts = {sp: 12 for sp in KNOWN_SPECIES + HELDOUT_SPECIES}
    counts[NOISE_LABEL] = 16

    sample_counter = 0
    for label, n_samples in counts.items():
        is_known = label in KNOWN_SPECIES
        if label == NOISE_LABEL:
            true_cat = ROUTE_NOISE
        elif is_known:
            true_cat = ROUTE_KNOWN
        else:
            true_cat = ROUTE_UNKNOWN

        for i in range(n_samples):
            sample_counter += 1
            sample_id = f"{label.lower()}_{i + 1:02d}"

            if label in HELDOUT_SPECIES:
                split = "heldout_unknown"
            elif label == NOISE_LABEL:
                split = "train" if i < 10 else "test"
            else:
                split = "train" if i < 8 else "test"

            sid, site_info, hour = _pick_site_for_species(label, rng)
            dt = base_dt + timedelta(hours=int(rng.integers(0, 48)))
            dt = dt.replace(hour=hour, minute=int(rng.integers(0, 60)))
            is_night = hour < 6 or hour >= 19
            rain = float(round(rng.uniform(18.0, 42.0) if label == NOISE_LABEL and i % 2 == 1 else rng.uniform(0.0, 9.5), 1))
            temp = float(round(27.0 - 0.0055 * site_info["elevation_m"] + rng.uniform(-2.0, 2.5), 1))

            audio_file = DATASET_DIR / label / f"{sample_id}.wav"
            image_file = DATASET_DIR / label / f"{sample_id}.jpg"

            wave = synthesize_audio_clip(label, rng, noise_level=float(rng.uniform(0.02, 0.07)))
            img = synthesize_camera_trap_image(label, rng, is_night=is_night, rainfall_mm=rain, blur_fog=False)

            _save_wav(audio_file, wave)
            cv2.imwrite(str(image_file), img)

            rows.append(
                {
                    "sample_id": sample_id,
                    "species": label,
                    "true_category": true_cat,
                    "split": split,
                    "is_known": bool(is_known),
                    "image_path": str(image_file.relative_to(DATASET_DIR.parent)).replace("\\", "/"),
                    "audio_path": str(audio_file.relative_to(DATASET_DIR.parent)).replace("\\", "/"),
                    "site_id": sid,
                    "site_name": site_info["name"],
                    "timestamp": dt.isoformat(),
                    "elevation_m": int(site_info["elevation_m"] + rng.integers(-40, 40)),
                    "habitat": site_info["habitat"],
                    "temp_c": temp,
                    "rainfall_mm": rain,
                    "lat": site_info["lat"],
                    "lon": site_info["lon"],
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(METADATA_CSV, index=False)

    # Pre-cache the 4 Golden Demo Scenarios in samples/
    _create_golden_scenarios(rng)
    return df


def _create_golden_scenarios(rng: np.random.Generator) -> None:
    """Create deterministic files for the 4 Golden Demo Scenarios in samples/."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = []

    # 1. Known Species (Baseline): Elephant at Mudumalai Core, dawn
    s1_audio = SAMPLES_DIR / "scenario1_known_elephant.wav"
    s1_img = SAMPLES_DIR / "scenario1_known_elephant.jpg"
    _save_wav(s1_audio, synthesize_audio_clip("Elephant", rng, noise_level=0.025))
    cv2.imwrite(str(s1_img), synthesize_camera_trap_image("Elephant", rng, is_night=False, rainfall_mm=1.2))
    scenarios.append(
        {
            "scenario_id": "scenario_1_known",
            "title": "1. Known Species (Baseline)",
            "expected_route": ROUTE_KNOWN,
            "description": "High-confidence Elephant acoustic + visual match passing Nilgiris ecological plausibility at Mudumalai Core.",
            "audio_path": "samples/scenario1_known_elephant.wav",
            "image_path": "samples/scenario1_known_elephant.jpg",
            "site_id": "MUD_01",
            "timestamp": "2026-12-20T06:20:00",
            "elevation_m": 920,
            "habitat": "Moist Deciduous",
            "temp_c": 21.4,
            "rainfall_mm": 1.2,
            "lat": 11.5821,
            "lon": 76.5356,
        }
    )

    # 2. Environmental Noise (Resilience): Heavy wind & rain at Mukurthi Shola
    s2_audio = SAMPLES_DIR / "scenario2_env_noise.wav"
    s2_img = SAMPLES_DIR / "scenario2_env_noise.jpg"
    _save_wav(s2_audio, synthesize_audio_clip(NOISE_LABEL, rng, noise_level=0.0))
    cv2.imwrite(str(s2_img), synthesize_camera_trap_image(NOISE_LABEL, rng, is_night=True, rainfall_mm=34.0))
    scenarios.append(
        {
            "scenario_id": "scenario_2_noise",
            "title": "2. Environmental Noise (Resilience)",
            "expected_route": ROUTE_NOISE,
            "description": "Wind gusts and heavy monsoon rain cleanly rejected as Environmental Noise instead of misclassifying as wildlife.",
            "audio_path": "samples/scenario2_env_noise.wav",
            "image_path": "samples/scenario2_env_noise.jpg",
            "site_id": "MUK_03",
            "timestamp": "2026-12-20T02:15:00",
            "elevation_m": 2150,
            "habitat": "Shola Grassland",
            "temp_c": 11.2,
            "rainfall_mm": 34.0,
            "lat": 11.3512,
            "lon": 76.5234,
        }
    )

    # 3. Unknown Species Discovery (Winning Moment): Held-out Leopard sawing call + night trap
    s3_audio = SAMPLES_DIR / "scenario3_unknown_discovery.wav"
    s3_img = SAMPLES_DIR / "scenario3_unknown_discovery.jpg"
    _save_wav(s3_audio, synthesize_audio_clip("Leopard", rng, noise_level=0.02))
    cv2.imwrite(str(s3_img), synthesize_camera_trap_image("Leopard", rng, is_night=False, rainfall_mm=0.5))
    scenarios.append(
        {
            "scenario_id": "scenario_3_unknown",
            "title": "3. Unknown Species Discovery (Winning Moment)",
            "expected_route": ROUTE_UNKNOWN,
            "description": "Deliberately held-out bio-pattern (Leopard) flagged as Unknown Biological Pattern, clustered on 2D map, and ranked #1 in Priority Queue.",
            "audio_path": "samples/scenario3_unknown_discovery.wav",
            "image_path": "samples/scenario3_unknown_discovery.jpg",
            "site_id": "NAD_06",
            "timestamp": "2026-12-20T21:40:00",
            "elevation_m": 1890,
            "habitat": "Evergreen Shola",
            "temp_c": 14.0,
            "rainfall_mm": 0.5,
            "lat": 11.4823,
            "lon": 76.5489,
        }
    )

    # 4. Modality Conflict / Missing Data (Uncertainty): Blurry foggy Peacock image + Tiger audio
    s4_audio = SAMPLES_DIR / "scenario4_conflict_audio.wav"
    s4_img = SAMPLES_DIR / "scenario4_conflict_blur.jpg"
    _save_wav(s4_audio, synthesize_audio_clip("Tiger", rng, noise_level=0.04))
    cv2.imwrite(str(s4_img), synthesize_camera_trap_image("Peacock", rng, is_night=False, rainfall_mm=24.0, blur_fog=True))
    scenarios.append(
        {
            "scenario_id": "scenario_4_conflict",
            "title": "4. Modality Conflict / Low Visibility",
            "expected_route": ROUTE_AMBIGUOUS,
            "description": "Foggy/blurred camera frame disagreeing with bioacoustic call—resolved via dynamic weight renormalization and flagged Ambiguous / Review Needed.",
            "audio_path": "samples/scenario4_conflict_audio.wav",
            "image_path": "samples/scenario4_conflict_blur.jpg",
            "site_id": "COO_04",
            "timestamp": "2026-12-20T17:45:00",
            "elevation_m": 1780,
            "habitat": "Montane Forest",
            "temp_c": 15.8,
            "rainfall_mm": 24.0,
            "lat": 11.3450,
            "lon": 76.7959,
        }
    )

    with open(GOLDEN_SCENARIOS_JSON, "w", encoding="utf-8") as f:
        json.dump(scenarios, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed synthetic Nilgiris dataset and Golden Scenarios.")
    parser.add_argument("--generate-mock-data", action="store_true", help="Force regenerate mock dataset.")
    args = parser.parse_args()
    df = generate_mock_dataset(force=args.generate_mock_data)
    print(f"Seeded {len(df)} dataset rows -> {METADATA_CSV}")
    print(f"Golden scenarios cached -> {GOLDEN_SCENARIOS_JSON}")


if __name__ == "__main__":
    main()
