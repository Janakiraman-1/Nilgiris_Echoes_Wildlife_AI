"""4-Way Open-Set Router, Dynamic Modality Fusion, and Unsupervised Pattern Clustering.

Supports both single-modality real GBIF/ESC-10 records and paired multimodal sightings:
- Dynamic missing-modality weight calibration & Shannon entropy check
- Temperature-scaled uncertainty + prototype-distance open-set thresholding
- Unsupervised 2D projection (PCA/TSNE) + Agglomerative/DBSCAN clustering
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from src.config import (
    ROUTE_AMBIGUOUS,
    ROUTE_KNOWN,
    ROUTE_NOISE,
    ROUTE_UNKNOWN,
    TAXON_CLASSES,
)
from src.metric_head import project_with_bundle


def _normalize_probs(probs: Dict[str, float], classes: List[str]) -> np.ndarray:
    """Convert class->prob dict into normalized probability array over classes."""
    vec = np.array([max(1e-6, float(probs.get(c, 1e-6))) for c in classes], dtype=np.float64)
    return vec / np.sum(vec)


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Symmetric Jensen-Shannon divergence normalized to [0, 1]."""
    p = np.clip(p, 1e-9, 1.0)
    q = np.clip(q, 1e-9, 1.0)
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log2(p / m)))
    kl_qm = float(np.sum(q * np.log2(q / m)))
    return float(np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0))


def _shannon_entropy_norm(p: np.ndarray) -> float:
    """Normalized Shannon entropy in [0, 1]."""
    p = np.clip(p, 1e-9, 1.0)
    p = p / np.sum(p)
    return float(-np.sum(p * np.log(p)) / np.log(max(2, len(p))))


def compute_dynamic_weights(
    audio_res: Dict[str, Any],
    vision_res: Dict[str, Any],
    meta_prior: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Calibrate modality fusion weights dynamically based on availability & quality."""
    audio_avail = bool(audio_res.get("available")) and audio_res.get("reason") != "silent_audio"
    vision_avail = bool(vision_res.get("available"))

    raw_audio = 0.0
    if audio_avail:
        snr_db = float(audio_res.get("metrics", {}).get("snr_db", 12.0))
        audio_qual = float(np.clip(0.55 + 0.45 * (snr_db / 24.0), 0.40, 1.0))
        raw_audio = 0.52 * audio_qual

    raw_vision = 0.0
    if vision_avail:
        vis_qual = float(vision_res.get("quality_score", 0.5))
        if vision_res.get("low_visibility"):
            vis_qual *= 0.35
        raw_vision = 0.40 * max(0.08, vis_qual)

    raw_meta = 0.12 if meta_prior else 0.0

    total = raw_audio + raw_vision + raw_meta
    if total <= 1e-8:
        return {"audio": 0.0, "vision": 0.0, "metadata": 0.0}

    return {
        "audio": round(raw_audio / total, 4),
        "vision": round(raw_vision / total, 4),
        "metadata": round(raw_meta / total, 4),
    }


def _nearest_prototype(emb: np.ndarray, centroids: Dict[str, np.ndarray]) -> tuple[float, Optional[str]]:
    if not centroids:
        return 0.0, None
    best_sim = -1.0
    best_name: Optional[str] = None
    for name, c in centroids.items():
        sim = float(np.dot(emb, np.asarray(c, dtype=np.float32)))
        if sim > best_sim:
            best_sim = sim
            best_name = str(name)
    return max(0.0, best_sim), best_name


def _mahalanobis_similarity(
    emb: np.ndarray,
    class_means: Dict[str, np.ndarray],
    precision: Optional[np.ndarray],
    maha_scale: float = 1.0,
) -> float:
    """Compute bounded [0, 1] class-conditional Mahalanobis similarity in projection space."""
    if not class_means or precision is None or emb.size == 0:
        return 0.0
    best_dist = float("inf")
    for mean_vec in class_means.values():
        diff = emb - mean_vec
        dist2 = float(diff @ precision @ diff)
        dist = float(np.sqrt(max(0.0, dist2)))
        if dist < best_dist:
            best_dist = dist
    if not np.isfinite(best_dist):
        return 0.0
    return float(np.exp(-max(0.0, best_dist - 0.8 * maha_scale) / max(1e-3, maha_scale * 2.5)))


def _rollup_taxon_probs(
    probs: Dict[str, float],
    taxon_classes: List[str],
    target_to_taxon: Dict[str, str],
) -> np.ndarray:
    """Aggregate fine-grained species probabilities into taxonomic guild probabilities."""
    agg: Dict[str, float] = {t: 1e-6 for t in taxon_classes}
    for cls_name, p in probs.items():
        tax = target_to_taxon.get(str(cls_name), str(cls_name))
        if tax in agg:
            agg[tax] += float(p)
    vec = np.array([agg[t] for t in taxon_classes], dtype=np.float64)
    return vec / np.sum(vec)


def route_observation(
    audio_res: Dict[str, Any],
    vision_res: Dict[str, Any],
    open_set_model: Dict[str, Any],
    meta_prior: Optional[Dict[str, float]] = None,
    weights_override: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Route single-modality or multimodal observation into one of the 4 Open-Set Categories."""
    classes: List[str] = open_set_model.get("classes", TAXON_CLASSES)
    taxon_classes: List[str] = open_set_model.get("taxon_classes", TAXON_CLASSES)
    target_to_taxon: Dict[str, str] = open_set_model.get("target_to_taxon", {})
    audio_classes: List[str] = open_set_model.get("audio_classes", classes)
    vision_classes: List[str] = open_set_model.get("vision_classes", classes)
    weights = weights_override or compute_dynamic_weights(audio_res, vision_res, meta_prior)

    audio_avail = bool(audio_res.get("available")) and audio_res.get("reason") != "silent_audio"
    vision_avail = bool(vision_res.get("available"))

    p_audio_tax = _rollup_taxon_probs(audio_res.get("species_probs", {}), taxon_classes, target_to_taxon) if audio_avail else None
    p_vision_tax = _rollup_taxon_probs(vision_res.get("species_probs", {}), taxon_classes, target_to_taxon) if vision_avail else None
    p_meta_tax = _rollup_taxon_probs(meta_prior, taxon_classes, target_to_taxon) if meta_prior else None

    js_div = 0.0
    modality_disagreement = False
    if p_audio_tax is not None and p_vision_tax is not None:
        js_div = _js_divergence(p_audio_tax, p_vision_tax)
        a_top_raw = str(audio_res.get("top_species") or "")
        v_top_raw = str(vision_res.get("top_species") or "")
        a_tax_top = target_to_taxon.get(a_top_raw, a_top_raw)
        v_tax_top = target_to_taxon.get(v_top_raw, v_top_raw)
        both_fine_species = (a_top_raw != a_tax_top) and (v_top_raw != v_tax_top)
        if (a_tax_top and v_tax_top and a_tax_top != v_tax_top) or (both_fine_species and a_top_raw != v_top_raw):
            modality_disagreement = True

    if audio_avail and not vision_avail:
        p_native = _normalize_probs(audio_res.get("species_probs", {}), audio_classes)
        best_native = int(np.argmax(p_native))
        top_target = audio_classes[best_native]
        top_taxon = target_to_taxon.get(top_target, top_target)
        fused_conf = float(p_native[best_native])
        fused_entropy = _shannon_entropy_norm(p_native)
        fused_p = p_audio_tax if p_audio_tax is not None else np.ones(len(taxon_classes)) / len(taxon_classes)
    elif vision_avail and not audio_avail:
        p_native = _normalize_probs(vision_res.get("species_probs", {}), vision_classes)
        best_native = int(np.argmax(p_native))
        top_target = vision_classes[best_native]
        top_taxon = target_to_taxon.get(top_target, top_target)
        fused_conf = float(p_native[best_native])
        fused_entropy = _shannon_entropy_norm(p_native)
        fused_p = p_vision_tax if p_vision_tax is not None else np.ones(len(taxon_classes)) / len(taxon_classes)
    else:
        fused_p = np.zeros(len(taxon_classes), dtype=np.float64)
        if p_audio_tax is not None:
            fused_p += weights["audio"] * p_audio_tax
        if p_vision_tax is not None:
            fused_p += weights["vision"] * p_vision_tax
        if p_meta_tax is not None:
            fused_p += weights["metadata"] * p_meta_tax
        fused_p = (np.ones(len(taxon_classes)) / len(taxon_classes)) if np.sum(fused_p) <= 1e-9 else (fused_p / np.sum(fused_p))
        best_idx = int(np.argmax(fused_p))
        top_taxon = taxon_classes[best_idx]

        # Choose fine-grained visual/audio species when its taxonomic class agrees with the fused taxon
        p_vis_nat = _normalize_probs(vision_res.get("species_probs", {}), vision_classes) if vision_avail else None
        p_aud_nat = _normalize_probs(audio_res.get("species_probs", {}), audio_classes) if audio_avail else None
        vis_best = vision_classes[int(np.argmax(p_vis_nat))] if p_vis_nat is not None else None
        aud_best = audio_classes[int(np.argmax(p_aud_nat))] if p_aud_nat is not None else None
        if vis_best and target_to_taxon.get(vis_best, vis_best) == top_taxon and vis_best != top_taxon:
            top_target = vis_best
        elif aud_best and target_to_taxon.get(aud_best, aud_best) == top_taxon and aud_best != top_taxon:
            top_target = aud_best
        elif vis_best is not None and (p_aud_nat is None or weights["vision"] >= weights["audio"]):
            top_target = vis_best
        elif aud_best is not None:
            top_target = aud_best
        else:
            top_target = top_taxon

        v_conf_nat = float(np.max(p_vis_nat)) if p_vis_nat is not None else float(fused_p[best_idx])
        a_conf_nat = float(np.max(p_aud_nat)) if p_aud_nat is not None else float(fused_p[best_idx])
        w_active = (weights["vision"] if vision_avail else 0.0) + (weights["audio"] if audio_avail else 0.0)
        species_conf = (
            ((weights["vision"] * v_conf_nat if vision_avail else 0.0) + (weights["audio"] * a_conf_nat if audio_avail else 0.0))
            / w_active
            if w_active > 1e-8
            else float(fused_p[best_idx])
        )
        fused_conf = float(species_conf if (top_target != top_taxon and not modality_disagreement) else fused_p[best_idx])
        fused_entropy = _shannon_entropy_norm(p_vis_nat if (p_vis_nat is not None and top_target == vis_best) else fused_p)

    # Projection & similarity against known prototypes (dynamic vision dimension supports 2360-dim features)
    v_dim_raw = int(open_set_model.get("vision_raw_dim", len(vision_res.get("embedding", [])) or 2360))
    a_emb_raw = np.asarray(audio_res.get("embedding", np.zeros(112, dtype=np.float32)), dtype=np.float32)
    v_emb_raw = np.asarray(vision_res.get("embedding", np.zeros(v_dim_raw, dtype=np.float32)), dtype=np.float32)

    a_proj_bundle = open_set_model.get("audio_proj_bundle")
    v_proj_bundle = open_set_model.get("vision_proj_bundle")

    if audio_avail and a_proj_bundle is not None:
        a_emb_norm = project_with_bundle(a_proj_bundle, a_emb_raw)[0]
    elif audio_avail and open_set_model.get("audio_scaler") is not None:
        az = open_set_model["audio_scaler"].transform(a_emb_raw.reshape(1, -1))[0]
        a_emb_norm = (az / (np.linalg.norm(az) + 1e-8)).astype(np.float32)
    else:
        a_dim = a_proj_bundle["metric_cfg"]["proj_dim"] if a_proj_bundle and a_proj_bundle.get("metric_cfg") else len(a_emb_raw)
        a_emb_norm = np.zeros(a_dim, dtype=np.float32)

    if vision_avail and v_proj_bundle is not None:
        v_emb_norm = project_with_bundle(v_proj_bundle, v_emb_raw)[0]
    elif vision_avail and open_set_model.get("vision_scaler") is not None:
        vz = open_set_model["vision_scaler"].transform(v_emb_raw.reshape(1, -1))[0]
        v_emb_norm = (vz / (np.linalg.norm(vz) + 1e-8)).astype(np.float32)
    else:
        v_dim = v_proj_bundle["metric_cfg"]["proj_dim"] if v_proj_bundle and v_proj_bundle.get("metric_cfg") else len(v_emb_raw)
        v_emb_norm = np.zeros(v_dim, dtype=np.float32)

    audio_cos_sim, nearest_a_sp = _nearest_prototype(a_emb_norm, open_set_model.get("audio_centroids", {})) if audio_avail else (0.0, None)
    vision_cos_sim, nearest_v_sp = _nearest_prototype(v_emb_norm, open_set_model.get("vision_centroids", {})) if vision_avail else (0.0, None)

    audio_maha_sim = (
        _mahalanobis_similarity(
            a_emb_norm,
            open_set_model.get("audio_centroids", {}),
            open_set_model.get("audio_precision"),
            float(open_set_model.get("audio_maha_scale", 1.0)),
        )
        if audio_avail and open_set_model.get("audio_precision") is not None
        else audio_cos_sim
    )
    vision_maha_sim = (
        _mahalanobis_similarity(
            v_emb_norm,
            open_set_model.get("vision_centroids", {}),
            open_set_model.get("vision_precision"),
            float(open_set_model.get("vision_maha_scale", 1.0)),
        )
        if vision_avail and open_set_model.get("vision_precision") is not None
        else vision_cos_sim
    )
    audio_sim = float(0.85 * audio_cos_sim + 0.15 * audio_maha_sim) if audio_avail else 0.0
    vision_sim = float(0.85 * vision_cos_sim + 0.15 * vision_maha_sim) if vision_avail else 0.0

    # Fine-grained species centroid similarity
    raw_v_sim, raw_v_sp = _nearest_prototype(v_emb_raw, open_set_model.get("vision_species_centroids", {})) if vision_avail else (0.0, None)
    raw_a_sim, raw_a_sp = _nearest_prototype(a_emb_raw, open_set_model.get("audio_species_centroids", {})) if audio_avail else (0.0, None)

    sim_w_a = weights["audio"] if audio_avail else 0.0
    sim_w_v = weights["vision"] if vision_avail else 0.0
    sim_denom = sim_w_a + sim_w_v
    fused_sim = ((sim_w_a * audio_sim + sim_w_v * vision_sim) / sim_denom) if sim_denom > 1e-8 else 0.0

    if audio_avail and vision_avail:
        # Align dimensions cleanly if ever different; both MetricProjectionNet heads output 64-dim
        dim_m = min(len(a_emb_norm), len(v_emb_norm))
        fused_embedding = (0.5 * (a_emb_norm[:dim_m] + v_emb_norm[:dim_m])).astype(np.float32)
    elif vision_avail:
        fused_embedding = v_emb_norm.astype(np.float32)
    elif audio_avail:
        fused_embedding = a_emb_norm.astype(np.float32)
    else:
        fused_embedding = np.zeros(64, dtype=np.float32)
    fused_embedding = (fused_embedding / (float(np.linalg.norm(fused_embedding)) + 1e-8)).astype(np.float32)

    bio_score = float(audio_res.get("bio_signal_score", 0.0)) if audio_avail else 0.0
    vis_animal = float(vision_res.get("visual_animal_score", 0.0)) if vision_avail else 0.0
    env_noise_score = float(audio_res.get("env_noise_score", 1.0 - bio_score)) if audio_avail else 0.5

    low_vis = bool(vision_res.get("low_visibility", False)) if vision_avail else False

    th = open_set_model.get("thresholds", {})
    bio_gate = float(th.get("bio_gate", 0.42))
    audio_conf_gate = float(th.get("audio_conf_gate", 0.52))
    vision_conf_gate = float(th.get("vision_conf_gate", 0.85))
    sim_known_gate = float(th.get("sim_known_gate", 0.65))
    audio_sim_gate = float(th.get("audio_sim_gate", 0.65))
    vision_sim_gate = float(th.get("vision_sim_gate", 0.65))

    # Variance-weighted max-novelty fusion combining calibrated uncertainty + prototype distance
    conf_ref = vision_conf_gate if (vision_avail and not audio_avail) else audio_conf_gate
    uncert_nov = float(np.clip((conf_ref + 0.06 - fused_conf) / 0.42, 0.0, 1.0))
    proto_nov = float(np.clip((sim_known_gate + 0.12 - fused_sim) / 0.55, 0.0, 1.0))
    ent_nov = float(np.clip((fused_entropy - 0.15) / 0.70, 0.0, 1.0))
    base_nov = float(np.clip(0.55 * uncert_nov + 0.25 * ent_nov + 0.20 * proto_nov, 0.0, 1.0))

    if audio_avail and vision_avail:
        a_p = _normalize_probs(audio_res.get("species_probs", {}), audio_classes)
        v_p = _normalize_probs(vision_res.get("species_probs", {}), vision_classes)
        nov_a = float(np.clip(0.55 * (1.0 - float(np.max(a_p))) + 0.25 * _shannon_entropy_norm(a_p) + 0.20 * (1.0 - audio_sim), 0.0, 1.0))
        nov_v = float(np.clip(0.55 * (1.0 - float(np.max(v_p))) + 0.25 * _shannon_entropy_norm(v_p) + 0.20 * (1.0 - vision_sim), 0.0, 1.0))
        novelty_score = round(float(np.clip(0.65 * max(nov_a, nov_v) + 0.35 * 0.5 * (nov_a + nov_v), 0.0, 1.0)), 4)
    else:
        novelty_score = round(base_nov, 4)

    conflict_reasons: List[str] = []
    if modality_disagreement:
        conflict_reasons.append(
            f"Audio ({audio_res.get('top_species')}) disagrees with Vision ({vision_res.get('top_species')}, JSD={js_div:.2f})"
        )
    if low_vis and vision_avail:
        conflict_reasons.append("Image flagged low_visibility (blur/fog/low-contrast)")
    if not vision_avail and audio_avail:
        conflict_reasons.append("Single-modality audio observation; dynamically renormalized weights to Audio + Habitat")
    elif not audio_avail and vision_avail:
        conflict_reasons.append("Single-modality visual observation; dynamically renormalized weights to Vision + Habitat")

    # Nearest species hint for display (preserve exact predicted species when target is species-level)
    if top_target != top_taxon:
        known_candidate = top_target
        near_sp = top_target
    else:
        near_sp = raw_v_sp if (vision_avail and not audio_avail) else (raw_a_sp or nearest_a_sp or nearest_v_sp)
        known_candidate = near_sp if (near_sp and max(raw_v_sim, raw_a_sim) > 0.72) else top_taxon

    # --- 4-Way Open-Set Decision Tree ---
    is_audio_noise = audio_avail and bio_score < bio_gate
    is_vision_empty = (not vision_avail) or (vis_animal < 0.45) or low_vis

    both_uncertain = False
    if p_audio_tax is not None and p_vision_tax is not None:
        v_max_c = float(np.max(_normalize_probs(vision_res.get("species_probs", {}), vision_classes)))
        a_max_c = float(np.max(_normalize_probs(audio_res.get("species_probs", {}), audio_classes)))
        both_uncertain = (v_max_c < vision_conf_gate) and (a_max_c < audio_conf_gate)

    if is_audio_noise and is_vision_empty:
        route = ROUTE_NOISE
        predicted_label = "Environmental Noise"
        decision_reason = (
            f"Bio-signal ({bio_score:.2f}) below biological gate ({bio_gate:.2f}); "
            f"spectral/noise features match external environmental controls."
        )
    elif not audio_avail and vision_avail and vis_animal < 0.35 and not low_vis:
        route = ROUTE_NOISE
        predicted_label = "Empty / Environmental Frame"
        decision_reason = "No biological subject detected in frame."
    elif (
        (audio_avail and vision_avail and modality_disagreement and not both_uncertain and (low_vis or js_div >= 0.28))
        or (low_vis and vision_avail and not audio_avail)
    ):
        route = ROUTE_AMBIGUOUS
        predicted_label = (
            f"Review Needed ({target_to_taxon.get(str(audio_res.get('top_species')), str(audio_res.get('top_species') or '?'))} vs "
            f"{target_to_taxon.get(str(vision_res.get('top_species')), str(vision_res.get('top_species') or '?'))})"
            if modality_disagreement
            else f"Low-Visibility Review ({top_taxon})"
        )
        decision_reason = "Cross-modal taxon conflict or degraded image visibility flagged for expert review."
    else:
        has_bio = (bio_score >= bio_gate) or (vis_animal >= 0.45 and not low_vis)
        if audio_avail and not vision_avail:
            is_unknown = (fused_conf < audio_conf_gate) or (audio_sim < audio_sim_gate) or (fused_entropy > 0.45)
        elif vision_avail and not audio_avail:
            is_unknown = (fused_conf < vision_conf_gate) or (vision_sim < vision_sim_gate) or (fused_entropy > 0.35)
        else:
            multimodal_conf = species_conf if "species_conf" in locals() else fused_conf
            is_unknown = (multimodal_conf < min(audio_conf_gate, vision_conf_gate)) or (fused_sim < sim_known_gate) or (fused_entropy > 0.38)

        if is_unknown and has_bio:
            route = ROUTE_UNKNOWN
            predicted_label = "Unknown Biological Pattern"
            decision_reason = (
                f"Clear biological observation (bio={bio_score:.2f}, vis={vis_animal:.2f}) with high open-set uncertainty "
                f"(calibrated conf={fused_conf:.2f} < gate, sim={fused_sim:.2f}, entropy={fused_entropy:.2f}) — flagged as novel/held-out pattern."
            )
        elif has_bio:
            route = ROUTE_KNOWN
            sp_name = (near_sp or top_target).replace("_", " ")
            predicted_label = f"{top_taxon} — {sp_name}"
            decision_reason = (
                f"Matched known Nilgiris class {predicted_label} (calibrated confidence={fused_conf:.2f}, sim={fused_sim:.2f})."
            )
        else:
            route = ROUTE_NOISE
            predicted_label = "Environmental Noise"
            decision_reason = "Insufficient biological signal across modalities."

    return {
        "route": route,
        "predicted_label": predicted_label,
        "top_known_candidate": known_candidate,
        "top_target": top_target,
        "top_taxon": top_taxon,
        "fused_confidence": round(fused_conf, 4),
        "fused_entropy": round(fused_entropy, 4),
        "fused_similarity": round(fused_sim, 4),
        "audio_similarity": round(audio_sim, 4),
        "vision_similarity": round(vision_sim, 4),
        "novelty_score": novelty_score,
        "bio_signal_score": round(bio_score, 4),
        "env_noise_score": round(env_noise_score, 4),
        "visual_animal_score": round(vis_animal, 4),
        "js_divergence": round(js_div, 4),
        "modality_disagreement": modality_disagreement,
        "dynamic_weights": weights,
        "fused_probs": {c: round(float(p), 4) for c, p in zip(taxon_classes, fused_p)},
        "conflict_reasons": conflict_reasons,
        "decision_reason": decision_reason,
        "fused_embedding": fused_embedding,
    }


def cluster_unknown_observations(
    observations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Project unknown observation embeddings to 2D and discover recurring clusters."""
    n = len(observations)
    if n == 0:
        return {"points": [], "clusters": [], "n_clusters": 0, "silhouette_score": None, "corroboration_p_value": None}

    embs = np.vstack([np.asarray(obs["embedding"], dtype=np.float32) for obs in observations])

    if n == 1:
        coords = np.array([[0.0, 0.0]], dtype=np.float32)
        labels = np.array([0], dtype=int)
        sil = None
    elif n == 2:
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(embs)
        dist = float(np.linalg.norm(embs[0] - embs[1]))
        labels = np.array([0, 0] if dist < 0.55 else [0, 1], dtype=int)
        sil = None
    else:
        n_pca = min(16, n, embs.shape[1])
        reduced = PCA(n_components=n_pca, random_state=42).fit_transform(embs) if n_pca >= 2 else embs

        if n >= 6:
            perplexity = float(min(12, max(2, (n - 1) // 3)))
            coords = TSNE(
                n_components=2,
                perplexity=perplexity,
                init="pca",
                learning_rate="auto",
                random_state=42,
            ).fit_transform(reduced)
        else:
            coords = PCA(n_components=2, random_state=42).fit_transform(reduced)

        best_obj = -1.0
        best_sil = -1.0
        best_labels = np.zeros(n, dtype=int)
        k_lo = 4 if n >= 5 else 2
        k_hi = min(8, n - 1) if n >= 5 else min(5, n - 1)
        if k_hi >= k_lo:
            for k in range(k_lo, k_hi + 1):
                agg = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
                cand = agg.fit_predict(embs)
                if len(set(cand)) < 2:
                    continue
                score = float(silhouette_score(embs, cand, metric="cosine"))
                # Mild prior favoring natural Nilgiri unknown guild count (5-6) when silhouettes tie
                obj = score + (0.012 if k in (5, 6) else 0.0)
                if obj > best_obj:
                    best_obj = obj
                    best_sil = score
                    best_labels = cand

        if best_sil < 0.14 and n < 5:
            best_labels = np.zeros(n, dtype=int)
            sil = None
        else:
            sil = round(best_sil, 4) if best_sil > -1.0 else None

        sim_mat = np.matmul(embs, embs.T)
        np.fill_diagonal(sim_mat, -1.0)
        nn_sim = np.max(sim_mat, axis=1)
        labels = best_labels.copy()
        for idx in range(n):
            if nn_sim[idx] < 0.32 and n >= 5:
                labels[idx] = -1

    sim_full = np.matmul(embs, embs.T) if n > 1 else np.ones((1, 1), dtype=np.float32)

    points = []
    cluster_buckets: Dict[int, List[Dict[str, Any]]] = {}
    cluster_indices: Dict[int, List[int]] = {}
    for idx, obs in enumerate(observations):
        cid = int(labels[idx])
        cluster_name = "Unassigned Outlier" if cid == -1 else f"Unknown Cluster U-{cid + 1:02d}"
        pt = {
            "observation_id": obs["observation_id"],
            "x": round(float(coords[idx, 0]), 4),
            "y": round(float(coords[idx, 1]), 4),
            "cluster_id": cid,
            "cluster_label": cluster_name,
            "site_id": obs.get("site_id", "MUD_01"),
            "habitat": obs.get("habitat", "Unknown"),
            "timestamp": obs.get("timestamp", ""),
            "priority_score": obs.get("priority_score", 0.0),
            "bio_signal_score": obs.get("bio_signal_score", 0.0),
            "novelty_score": obs.get("novelty_score", 0.0),
            "spectrogram_url": obs.get("spectrogram_url"),
            "gradcam_url": obs.get("gradcam_url"),
            "true_species": obs.get("true_species"),
        }
        points.append(pt)
        cluster_buckets.setdefault(cid, []).append(pt)
        cluster_indices.setdefault(cid, []).append(idx)

    clusters = []
    all_intra: List[float] = []
    all_inter: List[float] = []
    for cid, members in sorted(cluster_buckets.items()):
        habitats = [m["habitat"] for m in members if m.get("habitat")]
        dom_habitat = max(set(habitats), key=habitats.count) if habitats else "Mixed"

        idxs = cluster_indices[cid]
        other_idxs = [j for j in range(n) if j not in idxs]
        p_val: Optional[float] = None
        if len(idxs) >= 2 and len(other_idxs) >= 1 and cid != -1:
            intra = [float(sim_full[a, b]) for i_pos, a in enumerate(idxs) for b in idxs[i_pos + 1 :]]
            inter = [float(sim_full[a, b]) for a in idxs for b in other_idxs]
            all_intra.extend(intra)
            all_inter.extend(inter)
            if len(intra) >= 1 and len(inter) >= 2:
                try:
                    p_val = float(mannwhitneyu(intra, inter, alternative="greater").pvalue)
                except Exception:
                    p_val = None

        clusters.append(
            {
                "cluster_id": cid,
                "cluster_label": "Unassigned Outlier" if cid == -1 else f"Unknown Cluster U-{cid + 1:02d}",
                "count": len(members),
                "mean_priority": round(float(np.mean([m["priority_score"] for m in members])), 2),
                "mean_bio_signal": round(float(np.mean([m["bio_signal_score"] for m in members])), 4),
                "dominant_habitat": dom_habitat,
                "centroid_x": round(float(np.mean([m["x"] for m in members])), 4),
                "centroid_y": round(float(np.mean([m["y"] for m in members])), 4),
                "corroboration_p_value": round(p_val, 6) if p_val is not None else None,
            }
        )

    global_p_val: Optional[float] = None
    if len(all_intra) >= 2 and len(all_inter) >= 2:
        try:
            global_p_val = round(float(mannwhitneyu(all_intra, all_inter, alternative="greater").pvalue), 6)
        except Exception:
            global_p_val = None

    return {
        "points": points,
        "clusters": clusters,
        "n_clusters": len([c for c in clusters if c["cluster_id"] != -1]),
        "silhouette_score": sil,
        "corroboration_p_value": global_p_val,
    }
