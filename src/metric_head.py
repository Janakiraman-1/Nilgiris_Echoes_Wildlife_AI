"""Iterative multi-epoch PyTorch metric projection head & CV ensemble trainer.

Shared single source of truth used by train.py, audio_model.py, vision_model.py,
open_set.py, and evaluate_ablation.py.
"""

from __future__ import annotations

import copy
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class MetricProjectionNet(nn.Module):
    """L2-normalized projection MLP + learnable cosine-similarity prototypes."""

    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        hidden_dim: int = 128,
        proj_dim: int = 64,
        dropout: float = 0.20,
        scale: float = 14.0,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.prototypes = nn.Parameter(torch.randn(n_classes, proj_dim) * 0.1)
        self.scale = scale

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        return F.normalize(z, p=2, dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        p = F.normalize(self.prototypes, p=2, dim=1)
        logits = self.scale * torch.matmul(z, p.T)
        return logits, z


def _fit_single_metric_run(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: Optional[np.ndarray],
    y_val: Optional[np.ndarray],
    n_classes: int,
    hidden_dim: int,
    proj_dim: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    n_epochs: int,
    seed: int = 42,
    class_weights: Optional[torch.Tensor] = None,
) -> Tuple[MetricProjectionNet, Dict[str, Any]]:
    torch.manual_seed(seed)
    model = MetricProjectionNet(
        in_dim=x_tr.shape[1],
        n_classes=n_classes,
        hidden_dim=hidden_dim,
        proj_dim=proj_dim,
        dropout=dropout,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    tx = torch.from_numpy(x_tr.astype(np.float32))
    ty = torch.from_numpy(y_tr.astype(np.int64))
    has_val = x_val is not None and y_val is not None and len(x_val) > 0
    if has_val:
        vx = torch.from_numpy(x_val.astype(np.float32))
        vy = torch.from_numpy(y_val.astype(np.int64))

    best_state = copy.deepcopy(model.state_dict())
    best_score = -1.0
    best_epoch = 1
    no_improve = 0
    patience = 12
    history: List[Dict[str, float]] = []

    for epoch in range(1, n_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits, z = model(tx)
        ce_loss = criterion(logits, ty)
        # Compactness loss pulls each sample close to its own learnable class prototype
        proto = F.normalize(model.prototypes, p=2, dim=1)
        pos_sim = torch.sum(z * proto[ty], dim=1)
        compact_loss = torch.mean(1.0 - pos_sim)
        loss = ce_loss + 0.35 * compact_loss
        loss.backward()
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            tr_logits, _ = model(tx)
            tr_acc = float((torch.argmax(tr_logits, dim=1) == ty).float().mean().item())
            if has_val:
                v_logits, _ = model(vx)
                v_loss = float(criterion(v_logits, vy).item())
                v_acc = float((torch.argmax(v_logits, dim=1) == vy).float().mean().item())
                # Score breaks accuracy ties using lower validation loss
                score = v_acc - 0.05 * v_loss
            else:
                v_loss = float(loss.item())
                v_acc = tr_acc
                score = tr_acc - 0.05 * v_loss

        if score > best_score + 1e-4:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if epoch in (1, 20, 40, 60, n_epochs):
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(float(loss.item()), 4),
                    "train_acc": round(tr_acc, 4),
                    "val_acc": round(v_acc, 4),
                }
            )
        if has_val and no_improve >= patience and epoch >= 20:
            break

    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_epoch, "best_score": round(best_score, 4), "history": history}


def train_iterative_modality_head(
    X_raw: np.ndarray,
    y_labels: np.ndarray,
    classes: List[str],
    sample_groups: Optional[np.ndarray] = None,
    n_epochs: int = 90,
    seed: int = 42,
    tag: str = "modality",
) -> Dict[str, Any]:
    """Iteratively search CV hyperparameters + train PyTorch MetricHead + Sklearn Ensemble.

    If sample_groups is provided (e.g. grouping augmented views by original sample_id),
    cross-validation splits strictly by original sample group to prevent leakage.
    """
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[str(c)] for c in y_labels], dtype=np.int64)

    scaler = StandardScaler().fit(X_raw)
    X_scaled = scaler.transform(X_raw).astype(np.float32)

    counts = np.bincount(y_idx, minlength=len(classes)).astype(np.float32)
    inv_w = np.sqrt(np.max(counts) / np.maximum(1.0, counts))
    inv_w = np.clip(inv_w, 1.0, 2.5)
    cls_weights_t = torch.from_numpy((inv_w / np.mean(inv_w)).astype(np.float32))

    # Group-aware fold splitting; if any class has only 1 original sample group, stratify by augmented samples
    if sample_groups is not None:
        uniq_groups, uniq_first_idx = np.unique(sample_groups, return_index=True)
        uniq_y = y_idx[uniq_first_idx]
        min_grp = int(np.min(np.bincount(uniq_y, minlength=len(classes))))
        if min_grp >= 2:
            n_splits = min(5, min_grp)
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            fold_pairs = []
            for g_tr, g_va in skf.split(uniq_groups, uniq_y):
                tr_set = set(uniq_groups[g_tr].tolist())
                va_set = set(uniq_groups[g_va].tolist())
                tr_mask = np.array([g in tr_set for g in sample_groups])
                va_mask = np.array([g in va_set for g in sample_groups])
                fold_pairs.append((np.where(tr_mask)[0], np.where(va_mask)[0]))
        else:
            n_splits = min(3, max(2, int(np.min(np.bincount(y_idx, minlength=len(classes))))))
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            fold_pairs = list(skf.split(X_scaled, y_idx))
    else:
        n_splits = min(4, max(2, int(np.min(np.bincount(y_idx)))))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        fold_pairs = list(skf.split(X_scaled, y_idx))

    # Round 1: CV grid search over PyTorch MetricProjectionNet configs (with dropout=0.30 & weight_decay=0.02)
    metric_configs = [
        {"hidden_dim": 128, "proj_dim": 64, "lr": 3e-3, "weight_decay": 2e-2, "dropout": 0.30},
        {"hidden_dim": 192, "proj_dim": 64, "lr": 3e-3, "weight_decay": 2e-2, "dropout": 0.25},
        {"hidden_dim": 128, "proj_dim": 64, "lr": 4e-3, "weight_decay": 1e-2, "dropout": 0.20},
    ]
    best_cfg = metric_configs[0]
    best_cv_acc = -1.0
    best_cv_epoch = n_epochs

    for cfg in metric_configs:
        fold_accs = []
        fold_epochs = []
        for f_idx, (tr_i, va_i) in enumerate(fold_pairs):
            m, info = _fit_single_metric_run(
                X_scaled[tr_i],
                y_idx[tr_i],
                X_scaled[va_i],
                y_idx[va_i],
                n_classes=len(classes),
                n_epochs=n_epochs,
                seed=seed + f_idx,
                class_weights=cls_weights_t,
                **cfg,
            )
            with torch.no_grad():
                v_logits, _ = m(torch.from_numpy(X_scaled[va_i]))
                acc = float((torch.argmax(v_logits, dim=1).numpy() == y_idx[va_i]).mean())
            fold_accs.append(acc)
            fold_epochs.append(info["best_epoch"])
        mean_acc = float(np.mean(fold_accs))
        if mean_acc > best_cv_acc:
            best_cv_acc = mean_acc
            best_cfg = cfg
            best_cv_epoch = max(35, int(np.median(fold_epochs)))

    # Final iterative multi-epoch fit of MetricProjectionNet on full train set
    metric_net, final_info = _fit_single_metric_run(
        X_scaled,
        y_idx,
        None,
        None,
        n_classes=len(classes),
        n_epochs=max(60, best_cv_epoch + 15),
        seed=seed,
        class_weights=cls_weights_t,
        **best_cfg,
    )
    print(
        f"[{tag}] MetricHead CV Acc={best_cv_acc:.4f} | cfg={best_cfg} | "
        f"trained {max(60, best_cv_epoch + 15)} epochs -> final train_acc={final_info['history'][-1]['train_acc']:.4f}"
    )

    # Round 2: 5-fold CV grid search over Sklearn Ensemble (LR + MLP + RBF-SVC with C & gamma)
    best_alpha = 0.5
    best_lr_acc = -1.0
    for alpha in [0.1, 0.25, 0.5, 1.0, 2.5]:
        accs = []
        for tr_i, va_i in fold_pairs:
            clf = LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=1000, random_state=seed)
            clf.fit(X_scaled[tr_i], y_labels[tr_i])
            accs.append(float((clf.predict(X_scaled[va_i]) == y_labels[va_i]).mean()))
        if float(np.mean(accs)) > best_lr_acc:
            best_lr_acc = float(np.mean(accs))
            best_alpha = alpha

    best_svc_c = 1.0
    best_svc_gamma = "scale"
    best_svc_acc = -1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c_val in [0.1, 0.5, 1.0, 2.5, 5.0]:
            for g_val in ["scale", "auto"]:
                accs = []
                for tr_i, va_i in fold_pairs:
                    clf = SVC(C=c_val, gamma=g_val, kernel="rbf", class_weight="balanced", probability=True, random_state=seed)
                    clf.fit(X_scaled[tr_i], y_labels[tr_i])
                    accs.append(float((clf.predict(X_scaled[va_i]) == y_labels[va_i]).mean()))
                if float(np.mean(accs)) > best_svc_acc:
                    best_svc_acc = float(np.mean(accs))
                    best_svc_c = c_val
                    best_svc_gamma = g_val

    lr_clf = LogisticRegression(alpha=best_alpha, class_weight="balanced", max_iter=1200, random_state=seed)
    lr_clf.fit(X_scaled, y_labels)

    mlp_clf = MLPClassifier(
        hidden_layer_sizes=(192, 64),
        alpha=0.02,
        max_iter=600,
        early_stopping=True,
        n_iter_no_change=12,
        random_state=seed,
    )
    mlp_clf.fit(X_scaled, y_labels)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_clf = VotingClassifier(
            estimators=[
                ("lr", LogisticRegression(alpha=best_alpha, class_weight="balanced", max_iter=1200, random_state=seed)),
                ("mlp", MLPClassifier(hidden_layer_sizes=(192, 64), alpha=0.02, max_iter=600, early_stopping=True, n_iter_no_change=12, random_state=seed)),
                ("svc", SVC(C=best_svc_c, gamma=best_svc_gamma, kernel="rbf", class_weight="balanced", probability=True, random_state=seed)),
            ],
            voting="soft",
            weights=[1.0, 1.2, 1.1],
        )
        ensemble_clf.fit(X_scaled, y_labels)

    print(
        f"[{tag}] Sklearn Ensemble CV: LR(alpha={best_alpha})={best_lr_acc:.4f}, "
        f"SVC(C={best_svc_c})={best_svc_acc:.4f}"
    )

    return {
        "classes": classes,
        "scaler": scaler,
        "metric_state": {k: v.cpu().numpy() for k, v in metric_net.state_dict().items()},
        "metric_cfg": {"in_dim": int(X_scaled.shape[1]), "n_classes": len(classes), **best_cfg},
        "species_clf": ensemble_clf,
        "cam_linear_clf": lr_clf,
        "cv_metrics": {
            "metric_cv_acc": round(best_cv_acc, 4),
            "lr_cv_acc": round(best_lr_acc, 4),
            "svc_cv_acc": round(best_svc_acc, 4),
            "best_alpha": best_alpha,
            "best_svc_c": best_svc_c,
        },
    }


def _load_metric_net(bundle: Dict[str, Any]) -> Optional[MetricProjectionNet]:
    cfg = bundle.get("metric_cfg")
    state = bundle.get("metric_state")
    if not cfg or not state:
        return None
    net = MetricProjectionNet(
        in_dim=cfg["in_dim"],
        n_classes=cfg["n_classes"],
        hidden_dim=cfg["hidden_dim"],
        proj_dim=cfg["proj_dim"],
        dropout=cfg["dropout"],
    )
    net.load_state_dict({k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in state.items()})
    net.eval()
    return net


def project_with_bundle(bundle: Dict[str, Any], raw_embs: np.ndarray) -> np.ndarray:
    """Project raw embeddings into learned L2-normalized metric space (fallback: centered-L2)."""
    x_2d = np.atleast_2d(raw_embs).astype(np.float32)
    scaler = bundle.get("scaler")
    x_scaled = scaler.transform(x_2d).astype(np.float32) if scaler is not None else x_2d

    net = bundle.get("_cached_net")
    if net is None and bundle.get("metric_state"):
        net = _load_metric_net(bundle)
        bundle["_cached_net"] = net

    if net is not None:
        with torch.no_grad():
            z = net.encode(torch.from_numpy(x_scaled))
        return z.cpu().numpy().astype(np.float32)

    norms = np.linalg.norm(x_scaled, axis=1, keepdims=True) + 1e-8
    return (x_scaled / norms).astype(np.float32)


def predict_probs_with_bundle(bundle: Dict[str, Any], raw_embs: np.ndarray) -> np.ndarray:
    """Predict calibrated class probabilities combining MetricProjectionNet + Sklearn Ensemble."""
    x_2d = np.atleast_2d(raw_embs).astype(np.float32)
    scaler = bundle.get("scaler")
    x_scaled = scaler.transform(x_2d).astype(np.float32) if scaler is not None else x_2d

    clf = bundle.get("species_clf")
    p_ens = clf.predict_proba(x_scaled) if clf is not None else None

    net = bundle.get("_cached_net")
    if net is None and bundle.get("metric_state"):
        net = _load_metric_net(bundle)
        bundle["_cached_net"] = net

    if net is not None:
        with torch.no_grad():
            logits, _ = net(torch.from_numpy(x_scaled))
            p_net = torch.softmax(logits, dim=1).cpu().numpy()
        p_out = 0.55 * p_net + 0.45 * p_ens if p_ens is not None else p_net
    elif p_ens is not None:
        p_out = p_ens
    else:
        n_c = max(2, len(bundle.get("classes", [])))
        p_out = np.full((len(x_2d), n_c), 1.0 / n_c, dtype=np.float64)

    p_out = np.clip(p_out, 1e-6, 1.0)
    temperature = float(bundle.get("temperature", 1.0))
    if abs(temperature - 1.0) > 1e-4:
        logits = np.log(p_out) / max(0.05, temperature)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        p_out = np.exp(logits)
    p_out = p_out / np.sum(p_out, axis=1, keepdims=True)
    return p_out
