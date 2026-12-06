"""Honest, uninflated accuracy audit: Binary Hyperarousal vs Rest-of-Life + GW5 LODO."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from emotibit_ptsd_model.data_loader import load_cache
from emotibit_ptsd_model.train_and_validate import WINDOW_S, STRIDE_S, build_raw_and_feature_dataset
from emotibit_ptsd_model.train_gw5 import build_gw5_dataset


def bin_metrics(y_true_3class: np.ndarray, p_hyper: np.ndarray, p_phys: np.ndarray, p_base: np.ndarray, thr: float) -> dict:
    yb = (y_true_3class == 2).astype(int)
    pred = ((p_hyper >= thr) & (p_phys < p_hyper) & (p_hyper > p_base)).astype(int)
    rec = float(recall_score(yb, pred, zero_division=0))
    spec = float((pred[yb == 0] == 0).mean())
    prec = float(precision_score(yb, pred, zero_division=0))
    f1 = float(f1_score(yb, pred, zero_division=0))
    bacc_2 = 0.5 * (rec + spec)
    acc = float((pred == yb).mean())
    auc = float(roc_auc_score(yb, p_hyper))
    return {
        "binary_balanced_acc": round(bacc_2, 4),
        "raw_accuracy": round(acc, 4),
        "roc_auc": round(auc, 4),
        "recall_sensitivity": round(rec, 4),
        "specificity": round(spec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "calm_only_specificity": round(float((pred[y_true_3class == 0] == 0).mean()), 4),
        "exercise_only_specificity": round(float((pred[y_true_3class == 1] == 0).mean()), 4),
    }


def eval_hgbt_cv_and_lodo(data: dict, name: str, op_thr: float) -> dict:
    X, y, groups, ds = data["X"], data["y"], data["subject"], data["dataset"]
    cv = StratifiedGroupKFold(n_splits=5)
    oof = np.zeros((len(y), 3), dtype=np.float64)
    for f, (tr, te) in enumerate(cv.split(X, y, groups)):
        clf = HistGradientBoostingClassifier(
            max_iter=250, max_depth=5, learning_rate=0.05, min_samples_leaf=20,
            class_weight="balanced", random_state=42 + f,
        )
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])

    cv_bin_arg = bin_metrics(y, oof[:, 2], oof[:, 1], oof[:, 0], 0.0)
    cv_bin_op = bin_metrics(y, oof[:, 2], oof[:, 1], oof[:, 0], op_thr)

    # Strict LODO (unseen study + unseen protocol)
    lodo = {}
    for held in sorted(set(ds)):
        tr_m = ds != held
        te_m = ds == held
        clf = HistGradientBoostingClassifier(
            max_iter=250, max_depth=5, learning_rate=0.05, min_samples_leaf=20,
            class_weight="balanced", random_state=42,
        )
        clf.fit(X[tr_m], y[tr_m])
        p_raw = clf.predict_proba(X[te_m])
        p = np.zeros((te_m.sum(), 3), dtype=np.float64)
        for ci, c in enumerate(clf.classes_):
            p[:, int(c)] = p_raw[:, ci]
        yt = y[te_m]
        if (yt == 2).any() and (yt != 2).any():
            lodo[str(held)] = {
                "n_subjects": int(len(np.unique(groups[te_m]))),
                "n_windows": int(te_m.sum()),
                "at_argmax": bin_metrics(yt, p[:, 2], p[:, 1], p[:, 0], 0.0),
                "at_op_thresh": bin_metrics(yt, p[:, 2], p[:, 1], p[:, 0], op_thr),
            }

    # Aggregate LODO average across held-out studies
    lodo_baccs_arg = [v["at_argmax"]["binary_balanced_acc"] for v in lodo.values()]
    lodo_aucs = [v["at_argmax"]["roc_auc"] for v in lodo.values()]
    return {
        "model": name,
        "op_thresh": op_thr,
        "cv_5fold_binary_at_argmax": cv_bin_arg,
        "cv_5fold_binary_at_op_thresh": cv_bin_op,
        "lodo_mean_binary_bacc_argmax": round(float(np.mean(lodo_baccs_arg)), 4),
        "lodo_mean_roc_auc": round(float(np.mean(lodo_aucs)), 4),
        "lodo_per_study": lodo,
    }


def main():
    segs = load_cache(Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/cache"))
    gw5_data = build_gw5_dataset(segs)
    ble_data = build_raw_and_feature_dataset(segs, mode="ble")
    wifi_data = build_raw_and_feature_dataset(segs, mode="wifi")

    rep = {
        "gw5_ppg_acc_skintemp": eval_hgbt_cv_and_lodo(gw5_data, "GW5 (PPG+ACC+SkinTemp)", 0.59),
        "ble_ppg_acc": eval_hgbt_cv_and_lodo(ble_data, "EmotiBit BLE (PPG+ACC)", 0.67),
        "wifi_ppg_acc_eda_temp": eval_hgbt_cv_and_lodo(wifi_data, "EmotiBit Wi-Fi (PPG+ACC+EDA+TEMP)", 0.58),
    }
    out = Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/results/real_accuracy_audit.json")
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
