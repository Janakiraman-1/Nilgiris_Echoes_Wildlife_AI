from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize
from torchvision import models

from src.config import MODELS_DIR

SEMANTIC_HEAD_PATH = MODELS_DIR / "semantic_trait_head.pkl"

# Unseen regional Nilgiri candidates (NEVER in train) mapped to their ImageNet-1k semantic anchors + Taxon Class
# Dimensions: [Mammalia, Aves, Amphibia, Reptilia, Insecta, Felid/Carnivore, Cervid/Ungulate, Primate, Rodent/SmallMammal, Bird, Herp/Insect]
CANDIDATE_PROFILES: dict[str, tuple[str, list[float], list[str]]] = {
    "Panthera_pardus":      ("Indian Leopard (Panthera pardus)",          [1,0,0,0,0, 1.0,0.0,0.0,0.0, 0,0], ["leopard", "snow leopard", "jaguar", "cheetah", "tiger", "cougar", "lynx"]),
    "Axis_axis":            ("Spotted Deer / Chital (Axis axis)",         [1,0,0,0,0, 0.0,1.0,0.0,0.0, 0,0], ["impala", "gazelle", "hartebeest", "ibex", "bighorn", "ox", "water buffalo"]),
    "Macaca_radiata":       ("Bonnet Macaque (Macaca radiata)",           [1,0,0,0,0, 0.0,0.0,1.0,0.0, 0,0], ["macaque", "langur", "baboon", "gibbon", "colobus", "patas", "guenon"]),
    "Semnopithecus_johnii": ("Nilgiri Langur (Semnopithecus johnii)",     [1,0,0,0,0, 0.0,0.0,1.0,0.0, 0,0], ["langur", "colobus", "gibbon", "howler monkey", "siamang"]),
    "Cuon_alpinus":         ("Asiatic Wild Dog / Dhole (Cuon alpinus)",   [1,0,0,0,0, 0.8,0.0,0.0,0.0, 0,0], ["dhole", "red wolf", "coyote", "dingo", "timber wolf", "red fox"]),
    "Melursus_ursinus":     ("Sloth Bear (Melursus ursinus)",             [1,0,0,0,0, 0.7,0.0,0.0,0.0, 0,0], ["sloth bear", "American black bear", "brown bear", "ice bear"]),
    "Ratufa_macroura":      ("Grizzled Giant Squirrel (Ratufa spp.)",     [1,0,0,0,0, 0.0,0.0,0.0,1.0, 0,0], ["fox squirrel", "marmot", "beaver", "mongoose", "weasel"]),
    "Ocyceros_griseus":     ("Malabar Grey Hornbill (Ocyceros griseus)",  [0,1,0,0,0, 0.0,0.0,0.0,0.0, 1,0], ["hornbill", "toucan", "coucal", "jacamar", "bee eater", "kingfisher"]),
    "Raorchestes_spp":      ("Nilgiri Bush Frog (Raorchestes spp.)",      [0,0,1,0,0, 0.0,0.0,0.0,0.0, 0,1], ["tree frog", "tailed frog", "bullfrog", "common newt", "spotted salamander"]),
    "Calotes_spp":          ("Nilgiri Forest Lizard (Calotes / Monilesaurus)", [0,0,0,1,0, 0.0,0.0,0.0,0.0, 0,1], ["agama", "frilled lizard", "alligator lizard", "green lizard", "chameleon"]),
    "Lepidoptera_spp":      ("Nilgiri Endemic Butterfly / Moth",          [0,0,0,0,1, 0.0,0.0,0.0,0.0, 0,1], ["monarch", "admiral", "ringlet", "lycaenid", "sulphur butterfly", "cabbage butterfly"]),
}

TAXON_ORDER = ["Mammalia", "Aves", "Amphibia", "Squamata", "Insecta"]


def _species_target_vector(sp: str, taxon: str, inet_vec: np.ndarray, inet_cats: list[str]) -> np.ndarray:
    t_oh = [1.0 if taxon == t else 0.0 for t in TAXON_ORDER]
    s = sp.lower()
    felid = 1.0 if ("tiger" in s or "panthera" in s or "cat" in s) else 0.0
    ungulate = 1.0 if any(k in s for k in ["deer", "gaur", "elephant", "boar", "muntjac", "bos", "rusa", "sus"]) else 0.0
    primate = 1.0 if any(k in s for k in ["macaque", "langur", "macaca", "semnopithecus"]) else 0.0
    rodent = 1.0 if any(k in s for k in ["ratufa", "squirrel", "mongoose", "herpestes"]) else 0.0
    bird = 1.0 if taxon == "Aves" else 0.0
    herp_ins = 1.0 if taxon in {"Amphibia", "Squamata", "Insecta"} else 0.0
    # Top-5 active ImageNet semantic concepts normalized
    top_idx = np.argsort(inet_vec)[::-1][:10]
    sem = np.zeros(len(inet_cats), dtype=np.float32)
    sem[top_idx] = np.maximum(inet_vec[top_idx], 0.0)
    sem = sem / (np.linalg.norm(sem) + 1e-8)
    return np.concatenate([np.array(t_oh + [felid, ungulate, primate, rodent, bird, herp_ins], dtype=np.float32), 1.4 * sem])


def train_semantic_trait_head(save_path: Path = SEMANTIC_HEAD_PATH) -> dict[str, Any]:
    """Train Ridge Zero-Shot Semantic Regressor strictly on KNOWN train species."""
    inet_cats = list(models.EfficientNet_B0_Weights.DEFAULT.meta["categories"])
    cat_to_idx = {c.lower(): i for i, c in enumerate(inet_cats)}

    cache = MODELS_DIR / "real_extracted_features.npz"
    with np.load(cache, allow_pickle=True) as rf:
        splits = rf["split"]
        species = rf["species"]
        taxons = rf["taxon_class"]
        modalities = rf["modality"]
        v_embs = rf["vision_embs"]
        a_embs = rf["audio_embs"]

    # Train strictly on split == "train" (which has 0 Leopard, 0 Spotted_Deer, 0 Macaca radiata)
    v_mask = (splits == "train") & (modalities == "image")
    Xv = normalize(v_embs[v_mask])
    Yv = np.stack([
        _species_target_vector(str(sp), str(tx), v_embs[idx, 1280:2280], inet_cats)
        for idx, sp, tx in zip(np.flatnonzero(v_mask), species[v_mask], taxons[v_mask])
    ])
    reg_v = Ridge(alpha=5.0, random_state=42).fit(Xv, Yv)

    a_mask = (splits == "train") & (modalities == "audio")
    Xa = normalize(a_embs[a_mask])
    Ya = np.stack([
        _species_target_vector(str(sp), str(tx), np.zeros(len(inet_cats), dtype=np.float32), inet_cats)
        for sp, tx in zip(species[a_mask], taxons[a_mask])
    ])
    reg_a = Ridge(alpha=5.0, random_state=42).fit(Xa, Ya)

    cand_keys = list(CANDIDATE_PROFILES.keys())
    cand_names = [CANDIDATE_PROFILES[k][0] for k in cand_keys]
    cand_rows = []
    for k in cand_keys:
        _, traits, words = CANDIDATE_PROFILES[k]
        sem = np.zeros(len(inet_cats), dtype=np.float32)
        for w in words:
            if w.lower() in cat_to_idx:
                sem[cat_to_idx[w.lower()]] = 1.0
        sem = sem / (np.linalg.norm(sem) + 1e-8)
        cand_rows.append(np.concatenate([np.array(traits, dtype=np.float32), 1.4 * sem]))
    cand_mat = normalize(np.stack(cand_rows))

    bundle = {
        "reg_v": reg_v,
        "reg_a": reg_a,
        "cand_names": cand_names,
        "cand_mat": cand_mat,
    }
    with open(save_path, "wb") as f:
        pickle.dump(bundle, f)
    return bundle


def predict_zero_shot_candidate(
    v_vec: np.ndarray | None = None,
    a_vec: np.ndarray | None = None,
    bundle: dict[str, Any] | None = None,
) -> tuple[str, float]:
    if bundle is None:
        if not SEMANTIC_HEAD_PATH.exists():
            bundle = train_semantic_trait_head()
        else:
            with open(SEMANTIC_HEAD_PATH, "rb") as f:
                bundle = pickle.load(f)

    preds = []
    if v_vec is not None and np.linalg.norm(v_vec) > 1e-6:
        vn = v_vec.reshape(1, -1) / (np.linalg.norm(v_vec) + 1e-8)
        # Blend learned Ridge semantic prediction with direct ImageNet-1k semantic projection
        pred_v = bundle["reg_v"].predict(vn)[0].copy()
        inet_raw = np.maximum(v_vec[1280:2280], 0.0)
        if np.linalg.norm(inet_raw) > 1e-6:
            pred_v[11:] = 0.45 * pred_v[11:] + 0.95 * (inet_raw / (np.linalg.norm(inet_raw) + 1e-8))
        preds.append(pred_v)
    if a_vec is not None and np.linalg.norm(a_vec) > 1e-6:
        an = a_vec.reshape(1, -1) / (np.linalg.norm(a_vec) + 1e-8)
        preds.append(bundle["reg_a"].predict(an)[0])
    if not preds:
        return "", 0.0

    trait_hat = np.mean(preds, axis=0)
    trait_hat = trait_hat / (np.linalg.norm(trait_hat) + 1e-8)
    sims = bundle["cand_mat"] @ trait_hat
    best_idx = int(np.argmax(sims))
    return str(bundle["cand_names"][best_idx]), float(np.clip(sims[best_idx], 0.0, 1.0))


if __name__ == "__main__":
    b = train_semantic_trait_head()
    with np.load(MODELS_DIR / "real_extracted_features.npz", allow_pickle=True) as rf:
        for sp in ["Leopard", "Spotted_Deer"]:
            m = (rf["species"] == sp) & (rf["modality"] == "image")
            if m.any():
                cand, sim = predict_zero_shot_candidate(v_vec=rf["vision_embs"][m][0], bundle=b)
                print(f"Held-out {sp} -> Zero-Shot Predicted Candidate: {cand} (Trait Sim: {sim:.3f})")
