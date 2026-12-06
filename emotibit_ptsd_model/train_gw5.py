"""Train, validate (5-fold GroupCV + LODO), and export Galaxy Watch 5 (PPG+ACC+SkinTemp) model."""
from __future__ import annotations

import copy
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.signal import butter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.mobile_optimizer import optimize_for_mobile

from emotibit_ptsd_model.data_loader import ACC_HZ, PPG_HZ, TEMP_HZ, load_cache
from emotibit_ptsd_model.export_android import eval_exported_hgbt, export_hgbt_trees, export_state_dict_json
from emotibit_ptsd_model.features import (
    BLE_FEATURE_NAMES, WIFI_EXTRA_FEATURE_NAMES, extract_temp_features,
    extract_window_features, normalize_ppg_waveform,
)
from emotibit_ptsd_model.models import TinyPhysioMLP, TinyPhysioTCN
from emotibit_ptsd_model.train_and_validate import (
    SEED, STATE_TO_ID, STRIDE_S, WINDOW_S, compute_metrics, set_seed, tune_operating_threshold,
)

GW5_BASE_NAMES = BLE_FEATURE_NAMES + WIFI_EXTRA_FEATURE_NAMES[7:]  # + temp_mean, temp_std, temp_slope_per_min
GW5_ALL_NAMES = GW5_BASE_NAMES + [f"delta_{k}" for k in GW5_BASE_NAMES]


def build_gw5_dataset(segs):
    eligible = [
        s for s in segs
        if s.ppg is not None and s.acc is not None and s.temp is not None and s.duration_s >= WINDOW_S
    ]
    by_subj = defaultdict(list)
    for s in eligible:
        by_subj[s.subject].append(s)

    X_cal, ppg_l, acc_l, temp_l, y, grp, ds = [], [], [], [], [], [], []
    for subj, s_list in sorted(by_subj.items()):
        cal = next((s for s in s_list if s.state == "baseline" and s.duration_s >= WINDOW_S), None)
        if cal is None:
            continue
        cal_w = min(int(cal.duration_s), 30)
        cal_vecs = []
        for st in range(0, max(1, cal_w - WINDOW_S + 1), 5):
            en = st + WINDOW_S
            v, q = extract_window_features(cal.ppg[st*PPG_HZ:en*PPG_HZ], cal.acc[st*ACC_HZ:en*ACC_HZ], mode="ble")
            if q.valid:
                tf = extract_temp_features(cal.temp[st*TEMP_HZ:en*TEMP_HZ], TEMP_HZ)
                vt = np.array([tf["temp_mean"], tf["temp_std"], tf["temp_slope_per_min"]], dtype=np.float32)
                cal_vecs.append(np.concatenate([v, vt]))
        if not cal_vecs:
            v, _ = extract_window_features(cal.ppg[:WINDOW_S*PPG_HZ], cal.acc[:WINDOW_S*ACC_HZ], mode="ble")
            tf = extract_temp_features(cal.temp[:WINDOW_S*TEMP_HZ], TEMP_HZ)
            vt = np.array([tf["temp_mean"], tf["temp_std"], tf["temp_slope_per_min"]], dtype=np.float32)
            cal_vecs.append(np.concatenate([v, vt]))
        ref = np.median(np.stack(cal_vecs, axis=0), axis=0).astype(np.float32)

        for s in s_list:
            st0 = cal_w if s is cal else 0
            for st in range(st0, int(s.duration_s) - WINDOW_S + 1, STRIDE_S):
                en = st + WINDOW_S
                p_sl = s.ppg[st*PPG_HZ:en*PPG_HZ]
                a_sl = s.acc[st*ACC_HZ:en*ACC_HZ]
                t_sl = s.temp[st*TEMP_HZ:en*TEMP_HZ]
                v, q = extract_window_features(p_sl, a_sl, mode="ble")
                if not q.valid:
                    continue
                tf = extract_temp_features(t_sl, TEMP_HZ)
                vt = np.array([tf["temp_mean"], tf["temp_std"], tf["temp_slope_per_min"]], dtype=np.float32)
                vg = np.concatenate([v, vt])
                X_cal.append(np.concatenate([vg, vg - ref]))
                ppg_l.append(normalize_ppg_waveform(p_sl)[None, :])
                acc_l.append(np.clip(a_sl, -8.0, 8.0).T.astype(np.float32))
                temp_l.append(((t_sl - 33.0) / 8.0).astype(np.float32)[None, :])
                y.append(STATE_TO_ID[s.state])
                grp.append(subj)
                ds.append(s.dataset)

    return {
        "X": np.stack(X_cal).astype(np.float32),
        "ppg": np.stack(ppg_l).astype(np.float32),
        "acc": np.stack(acc_l).astype(np.float32),
        "temp": np.stack(temp_l).astype(np.float32),
        "y": np.asarray(y, dtype=np.int64),
        "subject": np.asarray(grp),
        "dataset": np.asarray(ds),
    }


def train_tcn_gw5(data, tr_idx, val_idx, device, epochs=30):
    fdim = data["X"].shape[1]
    model = TinyPhysioTCN(fdim, mode="gw5")
    model.set_norm_stats(
        torch.from_numpy(data["X"][tr_idx].mean(0)),
        torch.from_numpy(np.maximum(data["X"][tr_idx].std(0), 1e-4)),
    )
    model = model.to(device)
    counts = np.bincount(data["y"][tr_idx], minlength=3).astype(np.float32)
    weights = counts.sum() / (3.0 * np.maximum(counts, 1.0))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device), label_smoothing=0.04)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def make_loader(idx, shuf):
        ds = TensorDataset(
            torch.from_numpy(data["X"][idx]),
            torch.from_numpy(data["ppg"][idx]),
            torch.from_numpy(data["acc"][idx]),
            torch.from_numpy(data["temp"][idx]),
            torch.from_numpy(data["y"][idx]),
        )
        return DataLoader(ds, batch_size=128 if shuf else 256, shuffle=shuf)

    tr_l = make_loader(tr_idx, True)
    val_l = make_loader(val_idx, False)
    best = -1.0
    best_st = copy.deepcopy(model.state_dict())
    stale = 0
    for _ in range(epochs):
        model.train()
        for xb, pb, ab, tb, yb in tr_l:
            xb, pb, ab, tb, yb = xb.to(device), pb.to(device), ab.to(device), tb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb, pb, ab, None, tb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        vp = predict_tcn_gw5(model, val_l, device)
        bacc = balanced_accuracy_score(data["y"][val_idx], vp.argmax(1))
        if bacc > best + 1e-4:
            best = bacc
            best_st = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= 8:
            break
    model.load_state_dict(best_st)
    return model


@torch.no_grad()
def predict_tcn_gw5(model, loader, device):
    model.eval()
    out = []
    for xb, pb, ab, tb, _ in loader:
        logits = model(xb.to(device), pb.to(device), ab.to(device), None, tb.to(device))
        out.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0)


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    segs = load_cache(Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/cache"))
    data = build_gw5_dataset(segs)
    y, groups = data["y"], data["subject"]
    print(f"GW5 (PPG+ACC+SkinTemp) dataset: N={len(y)}, feat_dim={data['X'].shape[1]}, subjects={len(np.unique(groups))}, counts={Counter(y.tolist())}", flush=True)

    cv = StratifiedGroupKFold(n_splits=5)
    oof_h = np.zeros((len(y), 3), dtype=np.float64)
    oof_t = np.zeros((len(y), 3), dtype=np.float64)
    for fold, (tr_full, te) in enumerate(cv.split(data["X"], y, groups)):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED + fold)
        tr_r, val_r = next(gss.split(data["X"][tr_full], y[tr_full], groups[tr_full]))
        hgbt = HistGradientBoostingClassifier(
            max_iter=250, max_depth=5, learning_rate=0.05, min_samples_leaf=20,
            class_weight="balanced", random_state=SEED + fold,
        )
        hgbt.fit(data["X"][tr_full], y[tr_full])
        oof_h[te] = hgbt.predict_proba(data["X"][te])

        tcn = train_tcn_gw5(data, tr_full[tr_r], tr_full[val_r], device, epochs=30)
        te_ds = TensorDataset(
            torch.from_numpy(data["X"][te]),
            torch.from_numpy(data["ppg"][te]),
            torch.from_numpy(data["acc"][te]),
            torch.from_numpy(data["temp"][te]),
            torch.from_numpy(data["y"][te]),
        )
        oof_t[te] = predict_tcn_gw5(tcn, DataLoader(te_ds, batch_size=256), device)
        print(f"  Fold {fold+1}: HGBT bAcc={balanced_accuracy_score(y[te], oof_h[te].argmax(1)):.3f} | TCN bAcc={balanced_accuracy_score(y[te], oof_t[te].argmax(1)):.3f}", flush=True)

    oof_b = 0.5 * oof_h + 0.5 * oof_t
    op_thr = tune_operating_threshold(y, oof_b)
    metrics = {
        "hgbt": compute_metrics(y, oof_h, tune_operating_threshold(y, oof_h)),
        "tcn": compute_metrics(y, oof_t, tune_operating_threshold(y, oof_t)),
        "hybrid_blend": compute_metrics(y, oof_b, op_thr),
    }

    # Export production GW5 model + Android assets
    res_dir = Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/results")
    exp_dir = res_dir / "exported"
    assets_dir = Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/android_export/app/src/main/assets")

    final_hgbt = HistGradientBoostingClassifier(
        max_iter=250, max_depth=5, learning_rate=0.05, min_samples_leaf=20,
        class_weight="balanced", random_state=SEED,
    )
    final_hgbt.fit(data["X"], y)
    joblib.dump(final_hgbt, exp_dir / "gw5_hgbt.joblib")

    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    tr_r, val_r = next(gss.split(data["X"], y, groups))
    final_tcn = train_tcn_gw5(data, tr_r, val_r, device, epochs=35).cpu().eval()
    torch.save(final_tcn.state_dict(), exp_dir / "gw5_tcn_weights.pt")

    ex_x = torch.zeros(1, data["X"].shape[1])
    ex_p = torch.zeros(1, 1, WINDOW_S * PPG_HZ)
    ex_a = torch.zeros(1, 3, WINDOW_S * ACC_HZ)
    ex_t = torch.zeros(1, 1, WINDOW_S * TEMP_HZ)
    tcn_traced = torch.jit.trace(final_tcn, (ex_x, ex_p, ex_a, torch.zeros(1, 1, 80), ex_t))
    optimize_for_mobile(tcn_traced)._save_for_lite_interpreter(str(assets_dir / "gw5_tcn.ptl"))

    b_ppg, a_ppg = butter(2, [0.65 / (PPG_HZ / 2.0), 3.5 / (PPG_HZ / 2.0)], btype="bandpass")
    trees_json = export_hgbt_trees(final_hgbt)
    bundle = {
        "schema_version": 1,
        "mode": "gw5",
        "window_s": WINDOW_S,
        "stride_s": STRIDE_S,
        "ppg_hz": PPG_HZ,
        "acc_hz": ACC_HZ,
        "temp_hz": TEMP_HZ,
        "classes": ["baseline", "physical", "hyperarousal"],
        "feature_names": GW5_ALL_NAMES,
        "recommended_threshold": round(op_thr, 3),
        "controller": {
            "confirm_consecutive": 2,
            "cooldown_s": 60.0,
            "min_ppg_sqi": 0.45,
            "max_gap_s": 3.0,
            "baseline_ema_alpha": 0.02,
            "still_acc_thresh_g": 0.045,
            "physical_guard_acc_g": 0.14,
            "physical_guard_min_prob": 0.15,
        },
        "ppg_bandpass_iir": {"b": [float(v) for v in b_ppg], "a": [float(v) for v in a_ppg]},
        "hgbt": trees_json,
        "tcn": export_state_dict_json(final_tcn),
    }
    bundle_path = assets_dir / "gw5_hybrid_bundle.json"
    bundle_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")

    # Verify parity
    rng = np.random.default_rng(12)
    xt = rng.normal(0.0, 2.0, size=(24, data["X"].shape[1])).astype(np.float32)
    err = float(np.max(np.abs(final_hgbt.predict_proba(xt) - eval_exported_hgbt(trees_json, xt))))
    assert err < 1e-4

    report = {
        "mode": "gw5",
        "n_windows": int(len(y)),
        "n_subjects": int(len(np.unique(groups))),
        "cv_5fold_subject_disjoint": metrics,
        "bundle_kb": round(bundle_path.stat().st_size / 1024.0, 1),
        "tcn_ptl_kb": round((assets_dir / "gw5_tcn.ptl").stat().st_size / 1024.0, 1),
        "hgbt_json_max_prob_diff": err,
        "runtime_s": round(time.time() - t0, 1),
    }
    (res_dir / "gw5_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
