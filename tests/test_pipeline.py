"""Automated unit & integration test suite for real Nilgiris dataset pipeline."""

from __future__ import annotations

import json
import unittest

import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from src.audio_model import load_wav_audio
from src.config import (
    BASE_DIR,
    GOLDEN_SCENARIOS_JSON,
    HELDOUT_SPECIES,
    METRICS_JSON_PATH,
    MODELS_DIR,
    REAL_CATALOG_CSV,
    REAL_DATASET_DIR,
    ROUTE_AMBIGUOUS,
    ROUTE_KNOWN,
    ROUTE_NOISE,
    ROUTE_UNKNOWN,
)
from src.pipeline import NilgirisPipeline


class TestMission02Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipe = NilgirisPipeline()
        cls.client = TestClient(app)

    def test_01_real_dataset_catalog_and_splits(self) -> None:
        self.assertTrue(REAL_CATALOG_CSV.exists(), "data/real_dataset_catalog.csv should exist")
        df = pd.read_csv(REAL_CATALOG_CSV)
        self.assertGreaterEqual(len(df), 100)
        for sp in ["train", "validation", "test", "unknown_pool", "noise_pool", "review_pool"]:
            self.assertTrue((df["split"] == sp).any(), f"Missing split {sp}")
        heldout_rows = df[df["species"].isin(HELDOUT_SPECIES)]
        self.assertTrue((heldout_rows["split"] == "unknown_pool").all())

    def test_02_m4a_decoder_and_trained_artifacts(self) -> None:
        for fname in ["audio_head.pkl", "vision_head.pkl", "open_set_model.pkl"]:
            self.assertTrue((MODELS_DIR / fname).exists(), f"Missing {fname}")
        m4a_files = list((REAL_DATASET_DIR / "data" / "raw" / "audio").glob("*.m4a"))
        self.assertGreater(len(m4a_files), 0)
        wave, sr = load_wav_audio(m4a_files[0])
        self.assertEqual(sr, 16000)
        self.assertGreater(len(wave), 8000)

    def test_03_all_four_real_golden_scenarios(self) -> None:
        with open(GOLDEN_SCENARIOS_JSON, "r", encoding="utf-8") as f:
            scenarios = json.load(f)
        self.assertEqual(len(scenarios), 4)

        results_by_id = {}
        for s in scenarios:
            res = self.pipe.analyze_scenario(s["scenario_id"], persist=False)
            results_by_id[s["scenario_id"]] = res
            self.assertEqual(
                res["route"],
                s["expected_route"],
                f"Scenario {s['scenario_id']} routed to {res['route']} ({res['decision_reason']})",
            )

        self.assertGreater(
            results_by_id["scenario_3_unknown"]["priority_score"],
            results_by_id["scenario_1_known"]["priority_score"],
        )
        self.assertGreater(
            results_by_id["scenario_1_known"]["priority_score"],
            results_by_id["scenario_2_noise"]["priority_score"],
        )

    def test_04_single_modality_dynamic_weight_renormalization(self) -> None:
        with open(GOLDEN_SCENARIOS_JSON, "r", encoding="utf-8") as f:
            scenarios = json.load(f)
        s2 = scenarios[1]  # audio-only ESC-10 noise
        res_a = self.pipe.analyze(
            audio_path=BASE_DIR / s2["audio_path"],
            image_path=None,
            metadata=s2,
            observation_id="test_audio_only",
            persist=False,
        )
        self.assertEqual(res_a["dynamic_weights"]["vision"], 0.0)
        self.assertAlmostEqual(
            res_a["dynamic_weights"]["audio"] + res_a["dynamic_weights"]["metadata"],
            1.0,
            places=3,
        )
        self.assertEqual(res_a["route"], ROUTE_NOISE)

        s1 = scenarios[0]  # image-only GBIF observation
        res_v = self.pipe.analyze(
            audio_path=None,
            image_path=BASE_DIR / s1["image_path"],
            metadata=s1,
            observation_id="test_vision_only",
            persist=False,
        )
        self.assertEqual(res_v["dynamic_weights"]["audio"], 0.0)
        self.assertAlmostEqual(
            res_v["dynamic_weights"]["vision"] + res_v["dynamic_weights"]["metadata"],
            1.0,
            places=3,
        )
        self.assertEqual(res_v["route"], ROUTE_KNOWN)

    def test_05_fastapi_endpoints_and_geojson(self) -> None:
        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn("Nilgiris Echoes", r_home.text)

        r_geo = self.client.get("/geojson")
        self.assertEqual(r_geo.status_code, 200)
        self.assertGreaterEqual(len(r_geo.json().get("features", [])), 1)

        r_clusters = self.client.get("/clusters")
        self.assertEqual(r_clusters.status_code, 200)
        c_data = r_clusters.json()
        self.assertGreaterEqual(len(c_data["points"]), 2)
        self.assertGreaterEqual(c_data["n_clusters"], 1)

        r_prio = self.client.get("/priorities")
        self.assertEqual(r_prio.status_code, 200)
        items = r_prio.json()["items"]
        self.assertGreater(len(items), 10)
        scores = [x["priority_score"] for x in items]
        self.assertEqual(scores, sorted(scores, reverse=True))

        r_time = self.client.get("/timeline")
        self.assertEqual(r_time.status_code, 200)
        self.assertGreaterEqual(len(r_time.json()["sites"]), 1)

        # Scenario 4 pairs real review_pool .m4a + image
        r_ana = self.client.post("/analyze", data={"scenario_id": "scenario_4_conflict", "persist": "false"})
        self.assertEqual(r_ana.status_code, 200)
        j_ana = r_ana.json()
        self.assertEqual(j_ana["route"], ROUTE_AMBIGUOUS)
        self.assertTrue(j_ana["audio"]["spectrogram_url"])
        self.assertTrue(j_ana["vision"]["gradcam_url"])

        # Fog mode drops vision weight on Scenario 1
        r_fog = self.client.post(
            "/analyze",
            data={"scenario_id": "scenario_1_known", "fog_mode": "true", "persist": "false"},
        )
        self.assertEqual(r_fog.status_code, 200)
        j_fog = r_fog.json()
        self.assertTrue(j_fog["fog_mode"])
        self.assertTrue(j_fog["vision"]["low_visibility"])

        if METRICS_JSON_PATH.exists():
            r_m = self.client.get("/metrics")
            self.assertEqual(r_m.status_code, 200)
            self.assertIn("headline_metrics", r_m.json())

    def test_06_taxonomy_common_names_and_live_flagship_uploads(self) -> None:
        # 1. Known scenario includes Common Name (Scientific Name) & confidence_pct
        r_known = self.client.post("/analyze", data={"scenario_id": "scenario_1_known", "persist": "false"})
        self.assertEqual(r_known.status_code, 200)
        jk = r_known.json()
        self.assertEqual(jk["route"], ROUTE_KNOWN)
        self.assertIn("(", jk["predicted_label"])
        self.assertIn(")", jk["predicted_label"])
        self.assertTrue(jk["common_name"])
        self.assertTrue(jk["scientific_name"])
        self.assertGreater(jk["confidence_pct"], 85.0)

        # 2. Unknown & Ambiguous scenarios surface Closest Known Taxon candidate + confidence %
        for sid, exp_route in [("scenario_3_unknown", ROUTE_UNKNOWN), ("scenario_4_conflict", ROUTE_AMBIGUOUS)]:
            r_u = self.client.post("/analyze", data={"scenario_id": sid, "persist": "false"})
            self.assertEqual(r_u.status_code, 200)
            ju = r_u.json()
            self.assertEqual(ju["route"], exp_route)
            if exp_route == ROUTE_UNKNOWN and ju.get("zero_shot_semantic_label"):
                self.assertIn("Closest Nilgiri Guild:", ju["closest_known_summary"])
                self.assertIn("Zero-Shot Semantic Candidate:", ju["closest_known_summary"])
            else:
                self.assertIn("Closest Known Taxon:", ju["closest_known_summary"])
            self.assertGreater(ju["closest_known_score_pct"], 0.0)

        # Malformed / zero-byte upload gracefully returns Environmental Noise instead of HTTP 500
        r_empty = self.client.post(
            "/analyze",
            files={"image_file": ("empty.jpg", b"", "image/jpeg")},
            data={"persist": "false"},
        )
        self.assertEqual(r_empty.status_code, 200)
        self.assertEqual(r_empty.json()["predicted_label"], "Environmental Noise / Unreadable Sensor Input")

        # 3. Live uploads using anonymized filenames (zero filename rules; verifies pure 2360-dim semantic learning)
        # Tests unseen 20% test images for Elephant, Gaur, Sambar_Deer, Tiger, Wild_Boar, plus Peacock
        test_cases = [
            (BASE_DIR / "dataset" / "image" / "Elephant" / "elephant_02.jpg", "anon_sample_0.jpg", "Mammalia", "Asian Elephant", "Elephas maximus"),
            (BASE_DIR / "dataset" / "image" / "Tiger" / "tiger_02.jpg", "anon_sample_1.jpg", "Mammalia", "Bengal Tiger", "Panthera tigris"),
            (BASE_DIR / "dataset" / "image" / "Gaur" / "gaur_02.jpg", "anon_sample_2.jpg", "Mammalia", "Indian Gaur", "Bos gaurus"),
            (BASE_DIR / "dataset" / "image" / "Peacock" / "peacock_01.jpg", "anon_sample_3.jpg", "Aves", "Indian Peafowl", "Pavo cristatus"),
            (BASE_DIR / "dataset" / "image" / "Sambar_Deer" / "sambar_deer_04.jpg", "anon_sample_4.jpg", "Mammalia", "Sambar Deer", "Rusa unicolor"),
            (BASE_DIR / "dataset" / "image" / "Wild_Boar" / "wild_boar_02.jpg", "anon_sample_5.jpg", "Mammalia", "Indian Wild Boar", "Sus scrofa"),
        ]
        for img_path, up_name, exp_taxon, exp_common, exp_sci in test_cases:
            with open(img_path, "rb") as f:
                resp = self.client.post(
                    "/analyze",
                    data={"site_id": "MUD_01", "persist": "false"},
                    files={"image_file": (up_name, f, "image/jpeg")},
                )
            self.assertEqual(resp.status_code, 200, up_name)
            data = resp.json()
            self.assertEqual(data["route"], ROUTE_KNOWN, f"{img_path.name}: {data}")
            self.assertEqual(data["taxon_class"], exp_taxon)
            self.assertEqual(data["common_name"], exp_common)
            self.assertEqual(data["scientific_name"], exp_sci)
            self.assertIn(exp_taxon, data["predicted_label"])
            self.assertIn(f"{exp_common} ({exp_sci})", data["predicted_label"])
            self.assertGreaterEqual(data["confidence_pct"], 85.0)

        # Verify paired Peacock photo + Aves audio preserves Indian Peafowl (never collapses to Jungle Babbler)
        peacock_img = BASE_DIR / "dataset" / "image" / "Peacock" / "peacock_01.jpg"
        peacock_wav = BASE_DIR / "dataset" / "audio" / "Peacock" / "peacock_01.wav"
        with open(peacock_img, "rb") as fi, open(peacock_wav, "rb") as fa:
            rp_multi = self.client.post(
                "/analyze",
                data={"site_id": "MUD_01", "persist": "false"},
                files={"image_file": ("field_bird.jpg", fi, "image/jpeg"), "audio_file": ("field_bird.wav", fa, "audio/wav")},
            )
        self.assertEqual(rp_multi.status_code, 200)
        jm = rp_multi.json()
        self.assertEqual(jm["route"], ROUTE_KNOWN)
        self.assertEqual(jm["common_name"], "Indian Peafowl")
        self.assertEqual(jm["scientific_name"], "Pavo cristatus")
        self.assertIn("Indian Peafowl (Pavo cristatus)", jm["predicted_label"])

        # 4. Held-out unseen species (Leopard, Spotted_Deer, Macaca radiata) stay Unknown Biological Pattern
        heldout_cases = [
            BASE_DIR / "dataset" / "image" / "Leopard" / "leopard_01.jpg",
            BASE_DIR / "dataset" / "image" / "Spotted_Deer" / "spotted_deer_01.jpg",
            REAL_DATASET_DIR / "data" / "raw" / "images" / "GBIF-5063661368-0.jpeg",
        ]
        for i, h_img in enumerate(heldout_cases):
            with open(h_img, "rb") as f:
                r_unk_live = self.client.post(
                    "/analyze",
                    data={"site_id": "MUK_03", "persist": "false"},
                    files={"image_file": (f"field_cam_{i}.jpg", f, "image/jpeg")},
                )
            self.assertEqual(r_unk_live.status_code, 200)
            ju_live = r_unk_live.json()
            self.assertEqual(ju_live["route"], ROUTE_UNKNOWN, f"{h_img.name}: {ju_live}")
            if ju_live.get("zero_shot_semantic_label"):
                self.assertIn("Closest Nilgiri Guild:", ju_live["closest_known_summary"])
                self.assertIn("Zero-Shot Semantic Candidate:", ju_live["closest_known_summary"])
            else:
                self.assertIn("Closest Known Taxon:", ju_live["closest_known_summary"])

    def test_07_ghost_population_bonus_and_milp_constraints(self) -> None:
        from src.ghost_population import GHOST_RESULTS_JSON, SELECTED_SITES_CSV

        self.assertTrue(GHOST_RESULTS_JSON.exists(), "Run python -m src.ghost_population first.")
        self.assertTrue(SELECTED_SITES_CSV.exists())

        r_bonus = self.client.get("/bonus/ghost-population")
        self.assertEqual(r_bonus.status_code, 200)
        jb = r_bonus.json()

        cm = jb["cal_validation_metrics"]
        self.assertEqual(cm["n_cal_sites"], 60)
        self.assertEqual(cm["n_blind_sites"], 60)
        self.assertGreater(cm["cal_groupkfold_auroc"], 0.85)

        milp = jb["site_selection_milp"]
        self.assertEqual(milp["status"], "optimal")
        self.assertLessEqual(milp["total_cost"], 30)
        for reg, cnt in milp["region_selection_counts"].items():
            self.assertGreaterEqual(cnt, 2, f"Region {reg} selected < 2 sites")

        # Verify selected sites are strictly from BLIND (none in CAL reference_occupancy)
        ref_sites = set(pd.read_csv(BASE_DIR / "bonus_dataset" / "reference_occupancy.csv")["site_id"].astype(str).str.strip().str.upper())
        sel_sites = {s["site_id"] for s in milp["selected_sites"]}
        self.assertEqual(len(ref_sites & sel_sites), 0, "MILP selected a CAL site instead of BLIND!")

        # Verify dashboard HTML includes the Ghost Population (Bonus) tab
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn("view-ghost", r_home.text)
        self.assertIn("Ghost Population (Bonus)", r_home.text)

    def test_08_footprint_track_recognition_and_heldout_leopard(self) -> None:
        from src.footprint_model import FOOTPRINTS_DIR, FOOTPRINT_METRICS_PATH, FOOTPRINT_MODEL_PATH

        self.assertTrue(FOOTPRINT_MODEL_PATH.exists(), "Run python -m src.footprint_model first.")
        self.assertTrue(FOOTPRINT_METRICS_PATH.exists())
        r_fm = self.client.get("/footprints/metrics")
        self.assertEqual(r_fm.status_code, 200)
        fm = r_fm.json()
        self.assertIn("Big Cat Pugmark", fm["known_classes"])
        self.assertNotIn("Panthera pardus", fm["known_classes"])
        self.assertGreaterEqual(fm["heldout_leopard_rejection_rate"], 0.70)

        # Known track upload (Elephant or Tiger) with explicit footprint mode
        ele_imgs = sorted((FOOTPRINTS_DIR / "train" / "Elephas_maximus").glob("*.jpeg"))
        self.assertTrue(len(ele_imgs) > 0)
        with open(ele_imgs[0], "rb") as f:
            r_ele = self.client.post(
                "/analyze",
                data={"site_id": "MUD_01", "input_mode": "footprint", "persist": "false"},
                files={"image_file": ("track_01.jpg", f, "image/jpeg")},
            )
        self.assertEqual(r_ele.status_code, 200)
        je = r_ele.json()
        self.assertEqual(je["input_mode"], "footprint")
        self.assertEqual(je["route"], ROUTE_KNOWN)
        self.assertIn("Elephant Track", je["predicted_label"])

        # Held-out Leopard track routes cleanly to Unknown Biological Pattern
        leop_imgs = sorted((FOOTPRINTS_DIR / "test_nilgiri" / "Panthera_pardus").glob("*.jpeg"))
        self.assertTrue(len(leop_imgs) > 0)
        with open(leop_imgs[0], "rb") as f:
            r_lp = self.client.post(
                "/analyze",
                data={"site_id": "MUK_03", "input_mode": "footprint", "persist": "false"},
                files={"image_file": ("track_02.jpg", f, "image/jpeg")},
            )
        self.assertEqual(r_lp.status_code, 200)
        jl = r_lp.json()
        self.assertEqual(jl["input_mode"], "footprint")
        self.assertEqual(jl["route"], ROUTE_UNKNOWN)
        self.assertIn("Unidentified Track / Pugmark", jl["closest_known_summary"])

        # Verify Input Mode selector exists in Detect Wildlife UI
        r_home = self.client.get("/")
        self.assertIn("inputModeSelect", r_home.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
