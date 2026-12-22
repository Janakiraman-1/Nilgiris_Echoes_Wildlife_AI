"""Central configuration, paths, Nilgiris ecological priors, and constants."""

from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATASET_DIR: Path = BASE_DIR / "dataset"
DATA_DIR: Path = BASE_DIR / "data"
METADATA_CSV: Path = DATA_DIR / "metadata.csv"
SAMPLES_DIR: Path = BASE_DIR / "samples"
MODELS_DIR: Path = BASE_DIR / "models"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
FRONTEND_DIR: Path = BASE_DIR / "frontend"
API_DIR: Path = BASE_DIR / "api"
TESTS_DIR: Path = BASE_DIR / "tests"

DB_PATH: Path = OUTPUTS_DIR / "nilgiris_echoes.db"
YOLO_WEIGHTS_PATH: Path = BASE_DIR / "yolov8n.pt"
GOLDEN_SCENARIOS_JSON: Path = SAMPLES_DIR / "golden_scenarios.json"
METRICS_JSON_PATH: Path = OUTPUTS_DIR / "metrics.json"
ABLATION_REPORT_PATH: Path = OUTPUTS_DIR / "ablation_report.md"

# Official real Nilgiris dataset archive paths
REAL_DATASET_DIR: Path = BASE_DIR / "nilgiris_dataset"
REAL_SPLITS_DIR: Path = REAL_DATASET_DIR / "data" / "splits"
REAL_MANIFESTS_DIR: Path = REAL_DATASET_DIR / "data" / "manifests"
REAL_AUDIO_MANIFEST: Path = REAL_MANIFESTS_DIR / "audio_manifest.csv"
REAL_IMAGE_MANIFEST: Path = REAL_MANIFESTS_DIR / "image_manifest.csv"
REAL_ECO_METADATA_CSV: Path = REAL_DATASET_DIR / "data" / "processed" / "metadata" / "ecological_metadata.csv"
REAL_TAXONOMY_CSV: Path = REAL_DATASET_DIR / "data" / "processed" / "metadata" / "species_taxonomy.csv"
REAL_GEOJSON_PATH: Path = REAL_DATASET_DIR / "data" / "processed" / "metadata" / "nilgiris_district.geojson"
REAL_SPLIT_SUMMARY_JSON: Path = REAL_DATASET_DIR / "data" / "reports" / "split_summary.json"
REAL_CACHE_NPZ: Path = MODELS_DIR / "real_extracted_features.npz"
REAL_CATALOG_CSV: Path = DATA_DIR / "real_dataset_catalog.csv"

# Taxonomic guild classes & open-set defaults (dynamically extended from train/manifest.csv)
TAXON_CLASSES: List[str] = ["Aves", "Mammalia", "Amphibia", "Insecta", "Squamata"]
KNOWN_SPECIES: List[str] = [
    "Elephant",
    "Gaur",
    "Peacock",
    "Sambar_Deer",
    "Tiger",
    "Wild_Boar",
]
HELDOUT_SPECIES: List[str] = [
    "Duttaphrynus melanostictus",
    "Macaca radiata",
    "Leopard",
    "Spotted_Deer",
]
NOISE_LABEL: str = "Noise"
ALL_SPECIES: List[str] = KNOWN_SPECIES + HELDOUT_SPECIES
ALL_DATASET_DIRS: List[str] = ALL_SPECIES + [NOISE_LABEL]

# 4-Way Open-Set Decision Categories (Official Mission 02 Brief)
ROUTE_KNOWN: str = "Known Species"
ROUTE_UNKNOWN: str = "Unknown Biological Pattern"
ROUTE_NOISE: str = "Environmental Noise"
ROUTE_AMBIGUOUS: str = "Ambiguous / Low-Confidence"

ROUTE_CATEGORIES: List[str] = [
    ROUTE_KNOWN,
    ROUTE_UNKNOWN,
    ROUTE_NOISE,
    ROUTE_AMBIGUOUS,
]

# Audio DSP settings
AUDIO_SAMPLE_RATE: int = 16000
AUDIO_DURATION_SEC: float = 3.0

# Nilgiris Biosphere Reserve monitoring stations (real geographic bounding zone)
MONITORING_SITES: Dict[str, Dict] = {
    "MUD_01": {
        "name": "Mudumalai Core",
        "lat": 11.5821,
        "lon": 76.5356,
        "elevation_m": 920,
        "habitat": "Moist Deciduous",
    },
    "MOY_02": {
        "name": "Moyar Gorge",
        "lat": 11.5478,
        "lon": 76.7412,
        "elevation_m": 580,
        "habitat": "Dry Thorn Scrub",
    },
    "MUK_03": {
        "name": "Mukurthi Shola",
        "lat": 11.3512,
        "lon": 76.5234,
        "elevation_m": 2150,
        "habitat": "Shola Grassland",
    },
    "COO_04": {
        "name": "Coonoor Ridge",
        "lat": 11.3450,
        "lon": 76.7959,
        "elevation_m": 1780,
        "habitat": "Montane Forest",
    },
    "MAS_05": {
        "name": "Masinagudi Corridor",
        "lat": 11.5715,
        "lon": 76.6458,
        "elevation_m": 980,
        "habitat": "Dry Deciduous",
    },
    "NAD_06": {
        "name": "Naduvattam Sanctuary",
        "lat": 11.4823,
        "lon": 76.5489,
        "elevation_m": 1890,
        "habitat": "Evergreen Shola",
    },
}

# Nilgiris ecological plausibility priors per species
ECOLOGICAL_PRIORS: Dict[str, Dict] = {
    "Elephant": {
        "elev_range": (450, 1750),
        "habitats": {"Moist Deciduous", "Dry Deciduous", "Dry Thorn Scrub", "Montane Forest"},
        "active_hours": [(4, 10), (16, 23), (0, 3)],
        "max_rain_mm": 45.0,
        "temp_range": (12.0, 34.0),
    },
    "Gaur": {
        "elev_range": (600, 2250),
        "habitats": {"Moist Deciduous", "Shola Grassland", "Evergreen Shola", "Montane Forest"},
        "active_hours": [(5, 10), (16, 21)],
        "max_rain_mm": 40.0,
        "temp_range": (8.0, 30.0),
    },
    "Peacock": {
        "elev_range": (350, 1450),
        "habitats": {"Dry Deciduous", "Dry Thorn Scrub", "Moist Deciduous"},
        "active_hours": [(5, 11), (15, 19)],
        "max_rain_mm": 22.0,
        "temp_range": (16.0, 36.0),
    },
    "Sambar_Deer": {
        "elev_range": (500, 2300),
        "habitats": {"Moist Deciduous", "Shola Grassland", "Evergreen Shola", "Montane Forest", "Dry Deciduous"},
        "active_hours": [(0, 7), (17, 24)],
        "max_rain_mm": 40.0,
        "temp_range": (7.0, 30.0),
    },
    "Tiger": {
        "elev_range": (450, 2100),
        "habitats": {"Moist Deciduous", "Evergreen Shola", "Dry Deciduous", "Shola Grassland"},
        "active_hours": [(0, 8), (17, 24)],
        "max_rain_mm": 35.0,
        "temp_range": (9.0, 32.0),
    },
    "Wild_Boar": {
        "elev_range": (350, 2200),
        "habitats": {"Moist Deciduous", "Dry Deciduous", "Dry Thorn Scrub", "Montane Forest", "Shola Grassland"},
        "active_hours": [(4, 10), (17, 23), (0, 3)],
        "max_rain_mm": 45.0,
        "temp_range": (9.0, 35.0),
    },
    "Leopard": {
        "elev_range": (400, 2250),
        "habitats": {"Dry Deciduous", "Moist Deciduous", "Montane Forest", "Dry Thorn Scrub", "Evergreen Shola"},
        "active_hours": [(0, 7), (18, 24)],
        "max_rain_mm": 35.0,
        "temp_range": (9.0, 34.0),
    },
    "Spotted_Deer": {
        "elev_range": (350, 1400),
        "habitats": {"Dry Deciduous", "Moist Deciduous", "Dry Thorn Scrub"},
        "active_hours": [(5, 11), (15, 20)],
        "max_rain_mm": 30.0,
        "temp_range": (15.0, 35.0),
    },
}


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for path in (
        DATASET_DIR,
        DATA_DIR,
        SAMPLES_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        FRONTEND_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
    for folder in ALL_DATASET_DIRS:
        (DATASET_DIR / folder).mkdir(parents=True, exist_ok=True)
