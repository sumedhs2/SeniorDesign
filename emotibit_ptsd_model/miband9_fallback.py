"""Mi Band 9 fallback model: 1 Hz Heart Rate (BPM) + Phone/Wrist Motion (ACC).

Because Xiaomi Smart Band 9 does not expose raw 25 Hz PPG or raw ACC over open BLE
(only 1 Hz HR via Gadgetbridge/auth-key or Health Connect, without beat-to-beat
RMSSD or EDA), this trains and validates a W=20s (and W=30s) HR+Motion model
across the same 118-subject multi-cohort dataset, comparing:
- HR_only (1 Hz BPM + baseline deltas)
- HR_plus_motion (1 Hz BPM + coarse motion energy/stillness, e.g. phone ACC)
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from emotibit_ptsd_model.data_loader import ACC_HZ, PPG_HZ, Segment, load_cache
from emotibit_ptsd_model.models import TinyPhysioMLP

STATE_TO_ID = {"baseline": 0, "physical": 1, "hyperarousal": 2}
_B_PPG, _A_PPG = butter(2, [0.65 / (PPG_HZ / 2.0), 3.5 / (PPG_HZ / 2.0)], btype="bandpass")

HR_FEATURE_NAMES = [
    "hr_1hz_mean",
    "hr_1hz_median",
    "hr_1hz_std",
    "hr_1hz_min",
    "hr_1hz_max",
    "hr_1hz_range",
    "hr_1hz_slope_bpm_min",
    "hr_1hz_rmssd_bpm",
]

MOTION_FEATURE_NAMES = [
    "acc_dyn_mean_g",
    "acc_dyn_p90_g",
    "acc_still_frac",
    "hr_over_motion",
]


def segment_to_1hz_hr_and_motion(seg: Segment) -> Tuple[np.ndarray, np.ndarray]:
    """Compute realistic 1 Hz optical HR (BPM) + 1 Hz dynamic ACC (g) series."""
    x = np.asarray(seg.ppg, dtype=np.float64)
    x = x - np.mean(x)
    if len(x) > 18:
        x = filtfilt(_B_PPG, _A_PPG, x)
    sd = max(float(np.std(x)), 1e-6)
    xn = x / sd
    peaks, _ = find_peaks(xn, distance=max(4, int(0.30 * PPG_HZ)), prominence=0.35)
    t_peaks = peaks / float(PPG_HZ)
    ibis = np.diff(t_peaks)
    valid = (ibis >= 0.30) & (ibis <= 1.55)
    t_mid = t_peaks[1:][valid]
    hr_pts = 60.0 / ibis[valid]

    n_sec = int(seg.duration_s)
    t_1hz = np.arange(n_sec, dtype=np.float64) + 0.5
    if len(hr_pts) >= 2:
        # Band-style 5-second smoothed 1 Hz HR readout
        hr_1hz = np.interp(t_1hz, t_mid, hr_pts)
        kernel = np.ones(5, dtype=np.float64) / 5.0
        pad = 2
        hr_1hz = np.convolve(np.pad(hr_1hz, (pad, pad), mode="edge"), kernel, mode="valid")[:n_sec]
        # Quantize to integer BPM like Mi Band 9 optical readout
        hr_1hz = np.round(np.clip(hr_1hz, 40.0, 200.0)).astype(np.float32)
    else:
        hr_1hz = np.full(n_sec, 72.0, dtype=np.float32)

    acc = np.asarray(seg.acc, dtype=np.float64)[: n_sec * ACC_HZ].reshape(n_sec, ACC_HZ, 3)
    dyn = acc - acc.mean(axis=1, keepdims=True)
    acc_1hz = np.sqrt(np.mean(np.sum(dyn ** 2, axis=2), axis=1)).astype(np.float32)
    return hr_1hz, acc_1hz


def extract_hr_motion_features(hr_1hz: np.ndarray, acc_1hz: np.ndarray, with_motion: bool) -> np.ndarray:
    h = np.asarray(hr_1hz, dtype=np.float64)
    half = max(1, len(h) // 2)
    dur_min = len(h) / 60.0
    slope = (np.mean(h[half:]) - np.mean(h[:half])) / max(dur_min / 2.0, 1e-3)
    diffs = np.diff(h)
    hr_rmssd = float(np.sqrt(np.mean(diffs ** 2))) if len(diffs) >= 1 else 0.0
    feats = [
        float(np.mean(h)),
        float(np.median(h)),
        float(np.std(h)),
        float(np.min(h)),
        float(np.max(h)),
        float(np.max(h) - np.min(h)),
        float(np.clip(slope, -60.0, 60.0)),
        hr_rmssd,
    ]
    if with_motion:
        a = np.asarray(acc_1hz, dtype=np.float64)
        a_mean = float(np.mean(a))
        a_p90 = float(np.percentile(a, 90))
        still_frac = float(np.mean(a < 0.035))
        hr_over_mot = float(np.clip((np.median(h) - 55.0) / (a_mean + 0.03), -500.0, 4000.0))
        feats.extend([a_mean, a_p90, still_frac, hr_over_mot])
    return np.asarray(feats, dtype=np.float32)


def main():
    t0 = time.time()
    segs = load_cache(Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/cache"))
    eligible = [s for s in segs if s.ppg is not None and s.acc is not None and s.duration_s >= 20]
    by_subj: Dict[str, List[Tuple[Segment, np.ndarray, np.ndarray]]] = defaultdict(list)
    for s in eligible:
        hr1, acc1 = segment_to_1hz_hr_and_motion(s)
        by_subj[s.subject].append((s, hr1, acc1))

    report = {}
    res_dir = Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/results")
    exp_dir = res_dir / "exported"

    for window_s in (20, 30):
        for with_motion in (False, True):
            tag = f"{'hr_motion' if with_motion else 'hr_only'}_w{window_s}s"
            X, y, groups = [], [], []
            for subj, items in sorted(by_subj.items()):
                cal_item = next((it for it in items if it[0].state == "baseline" and it[0].duration_s >= max(window_s, 20)), None)
                if cal_item is None:
                    continue
                cal_seg, cal_hr, cal_acc = cal_item
                cal_w = min(int(cal_seg.duration_s), max(window_s, 30))
                ref = extract_hr_motion_features(cal_hr[:window_s], cal_acc[:window_s], with_motion)
                for s, hr1, acc1 in items:
                    st0 = cal_w if s is cal_seg else 0
                    for st in range(st0, len(hr1) - window_s + 1, 5):
                        v = extract_hr_motion_features(hr1[st : st + window_s], acc1[st : st + window_s], with_motion)
                        X.append(np.concatenate([v, v - ref], axis=0))
                        y.append(STATE_TO_ID[s.state])
                        groups.append(subj)

            X_arr = np.stack(X, axis=0)
            y_arr = np.asarray(y, dtype=np.int64)
            g_arr = np.asarray(groups)

            cv = StratifiedGroupKFold(n_splits=5)
            oof = np.zeros((len(y_arr), 3), dtype=np.float64)
            for fold, (tr, te) in enumerate(cv.split(X_arr, y_arr, g_arr)):
                clf = HistGradientBoostingClassifier(
                    max_iter=200, max_depth=5, learning_rate=0.05, min_samples_leaf=20,
                    class_weight="balanced", random_state=42 + fold,
                )
                clf.fit(X_arr[tr], y_arr[tr])
                oof[te] = clf.predict_proba(X_arr[te])

            preds = oof.argmax(1)
            cm = confusion_matrix(y_arr, preds, labels=[0, 1, 2])
            bacc = float(balanced_accuracy_score(y_arr, preds))
            auc = float(roc_auc_score((y_arr == 2).astype(int), oof[:, 2]))
            phys_fpr = float(cm[1, 2] / max(cm[1].sum(), 1))
            base_fpr = float(cm[0, 2] / max(cm[0].sum(), 1))
            hyp_rec = float(cm[2, 2] / max(cm[2].sum(), 1))

            report[tag] = {
                "n_windows": int(len(y_arr)),
                "n_subjects": int(len(np.unique(g_arr))),
                "balanced_acc_3class": round(bacc, 4),
                "hyper_roc_auc": round(auc, 4),
                "hyper_recall": round(hyp_rec, 4),
                "base_fpr_as_hyper": round(base_fpr, 4),
                "phys_fpr_as_hyper": round(phys_fpr, 4),
            }
            print(f"[{tag:16s}] bAcc={bacc:.3f} AUC={auc:.3f} HypRec={hyp_rec:.3f} BaseFPR={base_fpr:.3f} PhysFPR={phys_fpr:.3f}", flush=True)

            # Export the W=20s HR+Motion model for Android Studio
            if window_s == 20 and with_motion:
                final_hgbt = HistGradientBoostingClassifier(
                    max_iter=200, max_depth=5, learning_rate=0.05, min_samples_leaf=20,
                    class_weight="balanced", random_state=42,
                )
                final_hgbt.fit(X_arr, y_arr)
                joblib.dump(final_hgbt, exp_dir / "miband9_hgbt.joblib")

                # Also fit TinyPhysioMLP for tiny standalone bundle
                gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
                tr_i, val_i = next(gss.split(X_arr, y_arr, g_arr))
                mlp = TinyPhysioMLP(X_arr.shape[1])
                mlp.set_norm_stats(torch.from_numpy(X_arr[tr_i].mean(0)), torch.from_numpy(np.maximum(X_arr[tr_i].std(0), 1e-4)))
                counts = np.bincount(y_arr[tr_i], minlength=3).astype(np.float32)
                weights = counts.sum() / (3.0 * np.maximum(counts, 1.0))
                loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights))
                opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-3)
                loader = DataLoader(TensorDataset(torch.from_numpy(X_arr[tr_i]), torch.from_numpy(y_arr[tr_i])), batch_size=256, shuffle=True)
                for _ in range(25):
                    mlp.train()
                    for xb, yb in loader:
                        opt.zero_grad()
                        loss = loss_fn(mlp(xb), yb)
                        loss.backward()
                        opt.step()
                mlp.eval()
                torch.save(mlp.state_dict(), exp_dir / "miband9_mlp_weights.pt")

    (res_dir / "miband9_fallback_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
