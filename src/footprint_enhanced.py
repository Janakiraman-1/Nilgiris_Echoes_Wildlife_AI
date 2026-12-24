from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC
from torchvision import models

from src.config import BASE_DIR, MODELS_DIR

FP_DIR = BASE_DIR / "dataset" / "footprint"
ENHANCED_FP_PATH = MODELS_DIR / "footprint_enhanced.pkl"

SPECIES_META: dict[str, tuple[str, str]] = {
    "Antilope_cervicapra":      ("Blackbuck (Antilope cervicapra)", "Cloven Hoofprint"),
    "Axis_axis":                ("Spotted Deer / Chital (Axis axis)", "Cloven Hoofprint"),
    "Bos_gaurus":               ("Indian Gaur (Bos gaurus)", "Cloven Hoofprint"),
    "Canis_aureus":             ("Golden Jackal (Canis aureus)", "Canid Pugmark"),
    "Cuon_alpinus":             ("Asiatic Wild Dog / Dhole (Cuon alpinus)", "Canid Pugmark"),
    "Elephas_maximus":          ("Asian Elephant (Elephas maximus)", "Elephant Track"),
    "Felis_chaus":              ("Jungle Cat (Felis chaus)", "Small Cat Pugmark"),
    "Hyaena_hyaena":            ("Striped Hyena (Hyaena hyaena)", "Canid Pugmark"),
    "Hystrix_indica":           ("Indian Crested Porcupine (Hystrix indica)", "Small Mammal Track"),
    "Melursus_ursinus":         ("Sloth Bear (Melursus ursinus)", "Bear Clawed Track"),
    "Muntiacus_vaginalis":      ("Northern Red Muntjac (Muntiacus vaginalis)", "Cloven Hoofprint"),
    "Panthera_tigris":          ("Bengal Tiger (Panthera tigris)", "Big Cat Pugmark"),
    "Prionailurus_bengalensis": ("Leopard Cat (Prionailurus bengalensis)", "Small Cat Pugmark"),
    "Prionailurus_rubiginosus": ("Rusty-Spotted Cat (Prionailurus rubiginosus)", "Small Cat Pugmark"),
    "Rusa_unicolor":            ("Sambar Deer (Rusa unicolor)", "Cloven Hoofprint"),
    "Sus_scrofa":               ("Indian Wild Boar (Sus scrofa)", "Cloven Hoofprint"),
    "Viverricula_indica":       ("Small Indian Civet (Viverricula indica)", "Small Carnivore Track"),
    "Panthera_pardus":          ("Indian Leopard (Panthera pardus)", "Big Cat Pugmark"),
}

HELD_OUT_TRACK_SPECIES = {"Panthera_pardus"}

class CenterPadTrackExtractor:
    """Extracts center-cropped track CNN features + morphological Black-Hat pad geometry."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = models.EfficientNet_B0_Weights.DEFAULT
        self.tf = weights.transforms()
        net = models.efficientnet_b0(weights=weights)
        net.classifier = torch.nn.Identity()
        self.net = net.to(self.device).eval()

    @torch.inference_mode()
    def extract(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        cy1, cy2 = int(h * 0.175), int(h * 0.825)
        cx1, cx2 = int(w * 0.175), int(w * 0.825)
        crop = bgr[cy1:cy2, cx1:cx2] if (cy2 > cy1 and cx2 > cx1) else bgr

        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
        clahe_bgr = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

        gray = cv2.cvtColor(cv2.resize(crop, (224, 224)), cv2.COLOR_BGR2GRAY)
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        bh = cv2.normalize(bh, None, 0, 255, cv2.NORM_MINMAX)
        bh_bgr = cv2.cvtColor(bh, cv2.COLOR_GRAY2BGR)

        _, thresh = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        hu = cv2.HuMoments(cv2.moments(thresh)).flatten()
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area_ratio = float(np.sum(thresh > 0)) / float(thresh.size)
        n_lobes = float(sum(1 for c in cnts if cv2.contourArea(c) > 40)) / 10.0
        geom = np.concatenate([hu.astype(np.float32), np.array([area_ratio, n_lobes], dtype=np.float32)])

        imgs = [
            Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)),
            Image.fromarray(cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2RGB)),
            Image.fromarray(cv2.cvtColor(bh_bgr, cv2.COLOR_BGR2RGB)),
        ]
        batch = torch.stack([self.tf(im) for im in imgs]).to(self.device)
        feats = self.net(batch).cpu().numpy()
        fused_cnn = normalize(np.mean(feats, axis=0, keepdims=True))[0]
        return np.concatenate([fused_cnn, geom])

def train_enhanced_footprint_model() -> dict[str, Any]:
    ext = CenterPadTrackExtractor()
    non_fp_set: set[str] = set()
    nf_csv = BASE_DIR / "footprint_v2" / "not_footprints.csv"
    if nf_csv.exists():
        import pandas as pd
        nf_df = pd.read_csv(nf_csv)
        for col in nf_df.columns:
            non_fp_set.update(Path(str(v)).stem for v in nf_df[col].dropna())

    X_list, y_sp, y_guild = [], [], []
    X_unk = []

    for sp_dir in sorted(FP_DIR.iterdir()):
        if not sp_dir.is_dir() or sp_dir.name not in SPECIES_META:
            continue
        sp_name = sp_dir.name
        _, guild = SPECIES_META[sp_name]
        for f in sorted(sp_dir.glob("*")):
            if not f.is_file() or f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            if f.stem in non_fp_set:
                continue
            bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                continue
            vec = ext.extract(bgr)
            if sp_name in HELD_OUT_TRACK_SPECIES:
                X_unk.append(vec)
            else:
                X_list.append(vec)
                y_sp.append(sp_name)
                y_guild.append(guild)

    X = np.stack(X_list)
    y_guild_arr = np.array(y_guild)
    y_sp_arr = np.array(y_sp)

    valid_sp = {s for s in set(y_sp_arr) if np.sum(y_sp_arr == s) >= 4}
    keep = np.isin(y_sp_arr, list(valid_sp))
    X, y_sp_arr, y_guild_arr = X[keep], y_sp_arr[keep], y_guild_arr[keep]

    clf_sp = make_pipeline(
        StandardScaler(),
        VotingClassifier(
            estimators=[
                ("lr", LogisticRegression(C=1.5, max_iter=1000, class_weight="balanced", random_state=42)),
                ("svc", SVC(C=2.5, probability=True, class_weight="balanced", random_state=42)),
                ("et", ExtraTreesClassifier(n_estimators=200, class_weight="balanced", random_state=42)),
            ],
            voting="soft",
        ),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(clf_sp, X, y_sp_arr, cv=cv, method="predict_proba")
    oof_preds = clf_sp.fit(X, y_sp_arr).classes_[np.argmax(oof_probs, axis=1)]
    sp_cv_acc = float(np.mean(oof_preds == y_sp_arr))

    oof_guilds = np.array([SPECIES_META[s][1] for s in oof_preds])
    guild_cv_acc = float(np.mean(oof_guilds == y_guild_arr))

    Xn = normalize(X[:, :1280])
    centroids = {c: normalize(Xn[y_sp_arr == c].mean(axis=0, keepdims=True))[0] for c in clf_sp.classes_}
    cent_mat = np.stack([centroids[c] for c in clf_sp.classes_])

    oof_sims = np.max(Xn @ cent_mat.T, axis=1)
    sim_gate = float(np.quantile(oof_sims, 0.22))

    unk_rej = 0.0
    if X_unk:
        Xu = np.stack(X_unk)
        Xun = normalize(Xu[:, :1280])
        u_sims = np.max(Xun @ cent_mat.T, axis=1)
        u_confs = np.max(clf_sp.predict_proba(Xu), axis=1)
        unk_rej = float(np.mean((u_sims < sim_gate) | (u_confs < 0.52)))

    bundle = {
        "clf_sp": clf_sp,
        "classes": list(clf_sp.classes_),
        "cent_mat": cent_mat,
        "sim_gate": sim_gate,
        "conf_gate": 0.52,
        "metrics": {
            "n_clean_tracks": int(len(X)),
            "n_species_trained": int(len(clf_sp.classes_)),
            "species_5fold_cv_accuracy": round(sp_cv_acc, 4),
            "track_guild_5fold_cv_accuracy": round(guild_cv_acc, 4),
            "heldout_leopard_rejection_rate": round(unk_rej, 4),
        },
    }
    with open(ENHANCED_FP_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print("Enhanced Center-Pad Footprint Model Trained:", json.dumps(bundle["metrics"], indent=2))
    return bundle

if __name__ == "__main__":
    train_enhanced_footprint_model()
