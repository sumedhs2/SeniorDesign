"""Context-window & dual-intake (BLE vs Wi-Fi) sweep across all cohorts.

Evaluates causal trailing window lengths W in {5, 10, 15, 20, 30, 60} seconds
under both EmotiBit intake modes:
- "ble":  PPG (25 Hz) + ACC (25 Hz)
- "wifi": PPG (25 Hz) + ACC (25 Hz) + EDA (4 Hz) + TEMP (4 Hz)

Uses strictly causal per-subject baseline calibration (first baseline segment
reserved solely for calibration, never scored) and 5-fold subject-disjoint CV.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from emotibit_ptsd_model.data_loader import (
    ACC_HZ, EDA_HZ, PPG_HZ, TEMP_HZ, Segment, load_cache,
)
from emotibit_ptsd_model.features import (
    ALL_FEATURE_NAMES, BLE_FEATURE_NAMES, extract_window_features,
)

STATE_TO_ID = {"baseline": 0, "physical": 1, "hyperarousal": 2}
ID_TO_STATE = {0: "baseline", 1: "physical", 2: "hyperarousal"}


def build_window_table(
    segs: List[Segment],
    window_s: int,
    mode: str,
    stride_s: int = 5,
    cal_sec: int = 30,
) -> Dict[str, np.ndarray]:
    """Slice segments into windows with causal per-subject baseline calibration."""
    # Filter to segments that have the required sensors for this intake mode
    eligible: List[Segment] = []
    for s in segs:
        if s.ppg is None or s.acc is None:
            continue
        if mode == "wifi" and (s.eda is None or s.temp is None):
            continue
        if s.duration_s < window_s:
            continue
        eligible.append(s)

    # Identify earliest baseline segment per subject for causal calibration
    by_subj: Dict[str, List[Segment]] = defaultdict(list)
    for s in eligible:
        by_subj[s.subject].append(s)

    X_raw, X_cal, y, groups, datasets, subtasks, sqis = [], [], [], [], [], [], []
    step = max(stride_s, 5 if window_s >= 10 else 3)

    for subj, s_list in sorted(by_subj.items()):
        # Find earliest baseline segment with sufficient duration for calibration
        cal_seg = next((s for s in s_list if s.state == "baseline" and s.duration_s >= max(window_s, 20)), None)
        if cal_seg is None:
            continue

        # Compute calibration baseline vector from the leading slice of cal_seg
        cal_w = min(int(cal_seg.duration_s), max(window_s, cal_sec))
        cal_vecs = []
        cal_hop = max(5, window_s // 2)
        for st in range(0, max(1, cal_w - window_s + 1), cal_hop):
            en = st + window_s
            p_sl = cal_seg.ppg[st * PPG_HZ : en * PPG_HZ]
            a_sl = cal_seg.acc[st * ACC_HZ : en * ACC_HZ]
            e_sl = cal_seg.eda[st * EDA_HZ : en * EDA_HZ] if (mode == "wifi" and cal_seg.eda is not None) else None
            t_sl = cal_seg.temp[st * TEMP_HZ : en * TEMP_HZ] if (mode == "wifi" and cal_seg.temp is not None) else None
            vec, qual = extract_window_features(p_sl, a_sl, e_sl, t_sl, mode=mode)
            if qual.valid:
                cal_vecs.append(vec)
        if not cal_vecs:
            # Fallback to first window even if SQI was low
            p_sl = cal_seg.ppg[: window_s * PPG_HZ]
            a_sl = cal_seg.acc[: window_s * ACC_HZ]
            e_sl = cal_seg.eda[: window_s * EDA_HZ] if (mode == "wifi" and cal_seg.eda is not None) else None
            t_sl = cal_seg.temp[: window_s * TEMP_HZ] if (mode == "wifi" and cal_seg.temp is not None) else None
            vec, _ = extract_window_features(p_sl, a_sl, e_sl, t_sl, mode=mode)
            cal_vecs.append(vec)
        ref = np.median(np.stack(cal_vecs, axis=0), axis=0).astype(np.float32)

        # Evaluate on remaining segments (and remainder of cal_seg strictly after cal_w)
        for s in s_list:
            start_offset = cal_w if s is cal_seg else 0
            max_start = int(s.duration_s) - window_s
            if max_start < start_offset:
                continue
            for st in range(start_offset, max_start + 1, step):
                en = st + window_s
                p_sl = s.ppg[st * PPG_HZ : en * PPG_HZ]
                a_sl = s.acc[st * ACC_HZ : en * ACC_HZ]
                e_sl = s.eda[st * EDA_HZ : en * EDA_HZ] if (mode == "wifi" and s.eda is not None) else None
                t_sl = s.temp[st * TEMP_HZ : en * TEMP_HZ] if (mode == "wifi" and s.temp is not None) else None
                vec, qual = extract_window_features(p_sl, a_sl, e_sl, t_sl, mode=mode)
                if not qual.valid:
                    continue
                delta = vec - ref
                X_raw.append(vec)
                X_cal.append(np.concatenate([vec, delta], axis=0))
                y.append(STATE_TO_ID[s.state])
                groups.append(subj)
                datasets.append(s.dataset)
                subtasks.append(s.subtask)
                sqis.append(qual.ppg_sqi)

    return {
        "X_raw": np.stack(X_raw, axis=0) if X_raw else np.empty((0, 1)),
        "X_cal": np.stack(X_cal, axis=0) if X_cal else np.empty((0, 1)),
        "y": np.asarray(y, dtype=np.int64),
        "subject": np.asarray(groups),
        "dataset": np.asarray(datasets),
        "subtask": np.asarray(subtasks),
        "sqi": np.asarray(sqis, dtype=np.float32),
    }


def evaluate_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, model_type: str = "hgbt") -> Dict[str, float]:
    cv = StratifiedGroupKFold(n_splits=5)
    oof_probs = np.zeros((len(y), 3), dtype=np.float64)
    for tr, te in cv.split(X, y, groups):
        if model_type == "hgbt":
            clf = HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=5,
                learning_rate=0.06,
                min_samples_leaf=20,
                class_weight="balanced",
                random_state=42,
            )
        else:
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=42),
            )
        clf.fit(X[tr], y[tr])
        oof_probs[te] = clf.predict_proba(X[te])

    preds = np.argmax(oof_probs, axis=1)
    bacc = float(balanced_accuracy_score(y, preds))
    cm = confusion_matrix(y, preds, labels=[0, 1, 2])
    # Hyperarousal (class 2) vs rest metrics
    y_hyper = (y == 2).astype(int)
    p_hyper = oof_probs[:, 2]
    auc_hyper = float(roc_auc_score(y_hyper, p_hyper))
    hyper_recall = float(cm[2, 2] / max(cm[2].sum(), 1))
    hyper_prec = float(cm[2, 2] / max(cm[:, 2].sum(), 1))
    phys_fpr_as_hyper = float(cm[1, 2] / max(cm[1].sum(), 1))
    base_fpr_as_hyper = float(cm[0, 2] / max(cm[0].sum(), 1))
    phys_recall = float(cm[1, 1] / max(cm[1].sum(), 1))
    base_recall = float(cm[0, 0] / max(cm[0].sum(), 1))
    return {
        "balanced_acc_3class": round(bacc, 4),
        "hyper_auc": round(auc_hyper, 4),
        "hyper_recall": round(hyper_recall, 4),
        "hyper_precision": round(hyper_prec, 4),
        "base_recall": round(base_recall, 4),
        "phys_recall": round(phys_recall, 4),
        "base_fpr_as_hyper": round(base_fpr_as_hyper, 4),
        "phys_fpr_as_hyper": round(phys_fpr_as_hyper, 4),
    }


def main():
    t_start = time.time()
    cache_dir = Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/cache")
    segs = load_cache(cache_dir)
    out_dir = Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for mode in ("ble", "wifi"):
        for w in (5, 10, 15, 20, 30, 60):
            t0 = time.time()
            tab = build_window_table(segs, window_s=w, mode=mode, stride_s=5)
            n_subj = len(np.unique(tab["subject"]))
            counts = {ID_TO_STATE[k]: int((tab["y"] == k).sum()) for k in (0, 1, 2)}
            res_raw = evaluate_cv(tab["X_raw"], tab["y"], tab["subject"], "hgbt")
            res_cal = evaluate_cv(tab["X_cal"], tab["y"], tab["subject"], "hgbt")
            res_lr = evaluate_cv(tab["X_cal"], tab["y"], tab["subject"], "logreg")
            row = {
                "mode": mode,
                "window_s": w,
                "n_windows": int(len(tab["y"])),
                "n_subjects": int(n_subj),
                "class_counts": counts,
                "hgbt_uncalibrated": res_raw,
                "hgbt_calibrated": res_cal,
                "logreg_calibrated": res_lr,
                "elapsed_s": round(time.time() - t0, 1),
            }
            results.append(row)
            print(
                f"[{mode.upper():4s} W={w:2d}s] N={len(tab['y']):5d} subj={n_subj:3d} | "
                f"Uncal bAcc={res_raw['balanced_acc_3class']:.3f} AUC={res_raw['hyper_auc']:.3f} | "
                f"Cal HGBT bAcc={res_cal['balanced_acc_3class']:.3f} AUC={res_cal['hyper_auc']:.3f} "
                f"HypRec={res_cal['hyper_recall']:.3f} PhysFPR={res_cal['phys_fpr_as_hyper']:.3f} "
                f"BaseFPR={res_cal['base_fpr_as_hyper']:.3f} ({row['elapsed_s']}s)",
                flush=True,
            )

    (out_dir / "window_sweep.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Done in {time.time() - t_start:.1f}s -> {out_dir / 'window_sweep.json'}")


if __name__ == "__main__":
    main()
