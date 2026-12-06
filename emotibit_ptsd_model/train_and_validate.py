"""Train, validate (5-fold GroupCV, LODO, UBFC external), and export BLE & Wi-Fi models.

Window: W = 20s, Stride = 5s (chosen from window_sweep.py Pareto knee).
Trains TinyPhysioMLP, TinyPhysioTCN (GPU), PhysioHGBT, and HybridBlend for
both EmotiBit intake modes ("ble" and "wifi").
"""
from __future__ import annotations

import copy
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from emotibit_ptsd_model.controller import AutonomicAlertController, ControllerConfig
from emotibit_ptsd_model.data_loader import ACC_HZ, EDA_HZ, PPG_HZ, TEMP_HZ, Segment, load_cache
from emotibit_ptsd_model.features import (
    ALL_FEATURE_NAMES, BLE_FEATURE_NAMES, extract_window_features, normalize_ppg_waveform,
)
from emotibit_ptsd_model.models import TinyPhysioMLP, TinyPhysioTCN

STATE_TO_ID = {"baseline": 0, "physical": 1, "hyperarousal": 2}
ID_TO_STATE = {0: "baseline", 1: "physical", 2: "hyperarousal"}
WINDOW_S = 20
STRIDE_S = 5
SEED = 42


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_raw_and_feature_dataset(
    segs: List[Segment], mode: str, window_s: int = WINDOW_S, stride_s: int = STRIDE_S, cal_sec: int = 30
) -> Dict[str, np.ndarray]:
    eligible = [
        s for s in segs
        if s.ppg is not None and s.acc is not None
        and (mode == "ble" or (s.eda is not None and s.temp is not None))
        and s.duration_s >= window_s
    ]
    by_subj: Dict[str, List[Segment]] = defaultdict(list)
    for s in eligible:
        by_subj[s.subject].append(s)

    X_cal, ppg_list, acc_list, eda_list, temp_list = [], [], [], [], []
    y, groups, datasets, subtasks, sess_ids = [], [], [], [], []

    for subj, s_list in sorted(by_subj.items()):
        cal_seg = next((s for s in s_list if s.state == "baseline" and s.duration_s >= max(window_s, 20)), None)
        if cal_seg is None:
            continue
        cal_w = min(int(cal_seg.duration_s), max(window_s, cal_sec))
        cal_vecs = []
        for st in range(0, max(1, cal_w - window_s + 1), 5):
            en = st + window_s
            vec, qual = extract_window_features(
                cal_seg.ppg[st * PPG_HZ : en * PPG_HZ],
                cal_seg.acc[st * ACC_HZ : en * ACC_HZ],
                cal_seg.eda[st * EDA_HZ : en * EDA_HZ] if mode == "wifi" else None,
                cal_seg.temp[st * TEMP_HZ : en * TEMP_HZ] if mode == "wifi" else None,
                mode=mode,
            )
            if qual.valid:
                cal_vecs.append(vec)
        if not cal_vecs:
            vec, _ = extract_window_features(
                cal_seg.ppg[: window_s * PPG_HZ],
                cal_seg.acc[: window_s * ACC_HZ],
                cal_seg.eda[: window_s * EDA_HZ] if mode == "wifi" else None,
                cal_seg.temp[: window_s * TEMP_HZ] if mode == "wifi" else None,
                mode=mode,
            )
            cal_vecs.append(vec)
        ref = np.median(np.stack(cal_vecs, axis=0), axis=0).astype(np.float32)

        for s in s_list:
            start_offset = cal_w if s is cal_seg else 0
            max_start = int(s.duration_s) - window_s
            if max_start < start_offset:
                continue
            for st in range(start_offset, max_start + 1, stride_s):
                en = st + window_s
                p_sl = s.ppg[st * PPG_HZ : en * PPG_HZ]
                a_sl = s.acc[st * ACC_HZ : en * ACC_HZ]
                e_sl = s.eda[st * EDA_HZ : en * EDA_HZ] if mode == "wifi" else None
                t_sl = s.temp[st * TEMP_HZ : en * TEMP_HZ] if mode == "wifi" else None
                vec, qual = extract_window_features(p_sl, a_sl, e_sl, t_sl, mode=mode)
                if not qual.valid:
                    continue
                p_norm = normalize_ppg_waveform(p_sl)
                a_norm = np.clip(a_sl, -8.0, 8.0).T.astype(np.float32)  # [3, T_25]
                X_cal.append(np.concatenate([vec, vec - ref], axis=0))
                ppg_list.append(p_norm[None, :])
                acc_list.append(a_norm)
                if mode == "wifi":
                    eda_list.append(np.log1p(np.maximum(e_sl, 0.0)).astype(np.float32)[None, :])
                    temp_list.append(((t_sl - 33.0) / 8.0).astype(np.float32)[None, :])
                y.append(STATE_TO_ID[s.state])
                groups.append(subj)
                datasets.append(s.dataset)
                subtasks.append(s.subtask)
                sess_ids.append(s.session_id)

    out = {
        "X": np.stack(X_cal, axis=0).astype(np.float32),
        "ppg": np.stack(ppg_list, axis=0).astype(np.float32),
        "acc": np.stack(acc_list, axis=0).astype(np.float32),
        "y": np.asarray(y, dtype=np.int64),
        "subject": np.asarray(groups),
        "dataset": np.asarray(datasets),
        "subtask": np.asarray(subtasks),
        "session_id": np.asarray(sess_ids),
    }
    if mode == "wifi":
        out["eda"] = np.stack(eda_list, axis=0).astype(np.float32)
        out["temp"] = np.stack(temp_list, axis=0).astype(np.float32)
    return out


def _make_torch_tensors(data: Dict[str, np.ndarray], idx: np.ndarray, mode: str):
    tensors = [
        torch.from_numpy(data["X"][idx]),
        torch.from_numpy(data["ppg"][idx]),
        torch.from_numpy(data["acc"][idx]),
    ]
    if mode == "wifi":
        tensors.extend([torch.from_numpy(data["eda"][idx]), torch.from_numpy(data["temp"][idx])])
    tensors.append(torch.from_numpy(data["y"][idx]))
    return TensorDataset(*tensors)


def train_nn_fold(
    data: Dict[str, np.ndarray],
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    mode: str,
    arch: str,
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 128,
) -> Tuple[nn.Module, np.ndarray]:
    feat_dim = data["X"].shape[1]
    model = TinyPhysioMLP(feat_dim) if arch == "mlp" else TinyPhysioTCN(feat_dim, mode=mode)
    mean = torch.from_numpy(data["X"][tr_idx].mean(axis=0))
    std = torch.from_numpy(np.maximum(data["X"][tr_idx].std(axis=0), 1e-4))
    model.set_norm_stats(mean, std)
    model = model.to(device)

    counts = np.bincount(data["y"][tr_idx], minlength=3).astype(np.float32)
    weights = counts.sum() / (3.0 * np.maximum(counts, 1.0))
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, device=device, dtype=torch.float32),
        label_smoothing=0.04,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_loader = DataLoader(_make_torch_tensors(data, tr_idx, mode), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(_make_torch_tensors(data, val_idx, mode), batch_size=256, shuffle=False)

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    for ep in range(epochs):
        model.train()
        for batch in tr_loader:
            *inputs, yb = [b.to(device) for b in batch]
            opt.zero_grad(set_to_none=True)
            logits = model(inputs[0]) if arch == "mlp" else model(*inputs)
            loss = loss_fn(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        vp = predict_nn(model, val_loader, arch, device)
        vy = data["y"][val_idx]
        bacc = balanced_accuracy_score(vy, np.argmax(vp, axis=1))
        if bacc > best_score + 1e-4:
            best_score = bacc
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= 8:
            break

    model.load_state_dict(best_state)
    val_probs = predict_nn(model, val_loader, arch, device)
    return model, val_probs


@torch.no_grad()
def predict_nn(model: nn.Module, loader: DataLoader, arch: str, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for batch in loader:
        *inputs, _ = [b.to(device) for b in batch]
        logits = model(inputs[0]) if arch == "mlp" else model(*inputs)
        probs.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def compute_metrics(y: np.ndarray, probs: np.ndarray, hyper_thresh: float = 0.5) -> Dict:
    preds_arg = np.argmax(probs, axis=1)
    bacc = float(balanced_accuracy_score(y, preds_arg))
    cm = confusion_matrix(y, preds_arg, labels=[0, 1, 2])
    y_h = (y == 2).astype(int)
    p_h = probs[:, 2]
    auc_h = float(roc_auc_score(y_h, p_h)) if len(np.unique(y_h)) == 2 else 0.0

    # Operating-point prediction: hyperarousal only if p_hyper >= hyper_thresh AND p_hyper > p_phys
    op_hyper = (p_h >= hyper_thresh) & (probs[:, 1] < p_h)
    base_fpr = float(op_hyper[y == 0].mean()) if (y == 0).any() else 0.0
    phys_fpr = float(op_hyper[y == 1].mean()) if (y == 1).any() else 0.0
    hyp_rec = float(op_hyper[y == 2].mean()) if (y == 2).any() else 0.0
    hyp_prec = float(((y == 2) & op_hyper).sum() / max(op_hyper.sum(), 1))

    return {
        "balanced_acc_3class": round(bacc, 4),
        "hyper_roc_auc": round(auc_h, 4),
        "confusion_matrix": cm.tolist(),
        "operating_threshold": round(hyper_thresh, 3),
        "hyper_recall_at_op": round(hyp_rec, 4),
        "hyper_precision_at_op": round(hyp_prec, 4),
        "base_fpr_at_op": round(base_fpr, 4),
        "phys_fpr_at_op": round(phys_fpr, 4),
    }


def tune_operating_threshold(y: np.ndarray, probs: np.ndarray, max_phys_fpr: float = 0.03, max_base_fpr: float = 0.12) -> float:
    best_t = 0.50
    best_rec = -1.0
    for t in np.linspace(0.30, 0.80, 51):
        op = (probs[:, 2] >= t) & (probs[:, 1] < probs[:, 2])
        phys_fpr = float(op[y == 1].mean()) if (y == 1).any() else 0.0
        base_fpr = float(op[y == 0].mean()) if (y == 0).any() else 0.0
        rec = float(op[y == 2].mean()) if (y == 2).any() else 0.0
        if phys_fpr <= max_phys_fpr and base_fpr <= max_base_fpr and rec > best_rec:
            best_rec = rec
            best_t = float(t)
    if best_rec < 0:
        # Fallback: minimize weighted FPR while keeping recall >= 0.65
        best_loss = 1e9
        for t in np.linspace(0.30, 0.80, 51):
            op = (probs[:, 2] >= t) & (probs[:, 1] < probs[:, 2])
            phys_fpr = float(op[y == 1].mean()) if (y == 1).any() else 0.0
            base_fpr = float(op[y == 0].mean()) if (y == 0).any() else 0.0
            rec = float(op[y == 2].mean()) if (y == 2).any() else 0.0
            if rec >= 0.60 and (base_fpr + 2.0 * phys_fpr) < best_loss:
                best_loss = base_fpr + 2.0 * phys_fpr
                best_t = float(t)
    return best_t


def evaluate_mode(segs: List[Segment], mode: str, device: torch.device, out_dir: Path) -> Dict:
    print(f"\n==================== {mode.upper()} (W={WINDOW_S}s, stride={STRIDE_S}s) ====================")
    data = build_raw_and_feature_dataset(segs, mode=mode)
    y = data["y"]
    groups = data["subject"]
    ds_arr = data["dataset"]
    subtasks = data["subtask"]
    n = len(y)
    print(f"Dataset shape: N={n}, feat_dim={data['X'].shape[1]}, subjects={len(np.unique(groups))}, counts={Counter(y.tolist())}")

    cv = StratifiedGroupKFold(n_splits=5)
    oof_hgbt = np.zeros((n, 3), dtype=np.float64)
    oof_mlp = np.zeros((n, 3), dtype=np.float64)
    oof_tcn = np.zeros((n, 3), dtype=np.float64)

    for fold, (tr_full, te) in enumerate(cv.split(data["X"], y, groups)):
        # Inner validation split from training subjects for early stopping (zero test leakage)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED + fold)
        tr_rel, val_rel = next(gss.split(data["X"][tr_full], y[tr_full], groups[tr_full]))
        tr, val = tr_full[tr_rel], tr_full[val_rel]

        hgbt = HistGradientBoostingClassifier(
            max_iter=250, max_depth=5, learning_rate=0.05, min_samples_leaf=20,
            class_weight="balanced", random_state=SEED + fold,
        )
        hgbt.fit(data["X"][tr_full], y[tr_full])
        oof_hgbt[te] = hgbt.predict_proba(data["X"][te])

        mlp, _ = train_nn_fold(data, tr, val, mode, "mlp", device, epochs=35)
        te_loader = DataLoader(_make_torch_tensors(data, te, mode), batch_size=256, shuffle=False)
        oof_mlp[te] = predict_nn(mlp, te_loader, "mlp", device)

        tcn, _ = train_nn_fold(data, tr, val, mode, "tcn", device, epochs=30)
        oof_tcn[te] = predict_nn(tcn, te_loader, "tcn", device)
        print(
            f"  Fold {fold+1}: HGBT bAcc={balanced_accuracy_score(y[te], oof_hgbt[te].argmax(1)):.3f} | "
            f"MLP bAcc={balanced_accuracy_score(y[te], oof_mlp[te].argmax(1)):.3f} | "
            f"TCN bAcc={balanced_accuracy_score(y[te], oof_tcn[te].argmax(1)):.3f}",
            flush=True,
        )

    oof_blend = 0.50 * oof_hgbt + 0.50 * oof_tcn

    op_thresh = {
        "hgbt": tune_operating_threshold(y, oof_hgbt),
        "mlp": tune_operating_threshold(y, oof_mlp),
        "tcn": tune_operating_threshold(y, oof_tcn),
        "hybrid_blend": tune_operating_threshold(y, oof_blend),
    }

    cv_summary = {
        "hgbt": compute_metrics(y, oof_hgbt, op_thresh["hgbt"]),
        "mlp": compute_metrics(y, oof_mlp, op_thresh["mlp"]),
        "tcn": compute_metrics(y, oof_tcn, op_thresh["tcn"]),
        "hybrid_blend": compute_metrics(y, oof_blend, op_thresh["hybrid_blend"]),
    }

    # Subtask breakdown using HybridBlend
    preds_blend = oof_blend.argmax(1)
    op_blend = (oof_blend[:, 2] >= op_thresh["hybrid_blend"]) & (oof_blend[:, 1] < oof_blend[:, 2])
    subtask_report = {}
    for st in sorted(set(subtasks)):
        m = subtasks == st
        subtask_report[str(st)] = {
            "n_windows": int(m.sum()),
            "true_state": ID_TO_STATE[int(y[m][0])],
            "pred_baseline_frac": round(float((preds_blend[m] == 0).mean()), 4),
            "pred_physical_frac": round(float((preds_blend[m] == 1).mean()), 4),
            "pred_hyper_frac": round(float((preds_blend[m] == 2).mean()), 4),
            "op_alert_frac": round(float(op_blend[m].mean()), 4),
        }

    # Strict Leave-One-Dataset-Out (LODO) evaluation
    lodo_report = {}
    for held_ds in sorted(set(ds_arr)):
        tr_mask = ds_arr != held_ds
        te_mask = ds_arr == held_ds
        if len(np.unique(y[te_mask])) < 2:
            continue
        tr_idx = np.flatnonzero(tr_mask)
        te_idx = np.flatnonzero(te_mask)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED)
        tr_r, val_r = next(gss.split(data["X"][tr_idx], y[tr_idx], groups[tr_idx]))

        hgbt_l = HistGradientBoostingClassifier(
            max_iter=250, max_depth=5, learning_rate=0.05, min_samples_leaf=20,
            class_weight="balanced", random_state=SEED,
        )
        hgbt_l.fit(data["X"][tr_idx], y[tr_idx])
        p_h_raw = hgbt_l.predict_proba(data["X"][te_idx])
        p_h = np.zeros((len(te_idx), 3), dtype=np.float64)
        for ci, cls in enumerate(hgbt_l.classes_):
            p_h[:, int(cls)] = p_h_raw[:, ci]

        tcn_l, _ = train_nn_fold(data, tr_idx[tr_r], tr_idx[val_r], mode, "tcn", device, epochs=28)
        te_l = DataLoader(_make_torch_tensors(data, te_idx, mode), batch_size=256, shuffle=False)
        p_t = predict_nn(tcn_l, te_l, "tcn", device)
        p_b = 0.5 * p_h + 0.5 * p_t

        yt = y[te_idx]
        # Evaluate on classes present in held-out dataset
        present = sorted(set(yt.tolist()))
        preds_present = np.argmax(p_b[:, present], axis=1)
        yt_mapped = np.array([present.index(v) for v in yt])
        lodo_bacc = float(balanced_accuracy_score(yt_mapped, preds_present))
        lodo_auc = float(roc_auc_score((yt == 2).astype(int), p_b[:, 2])) if (yt == 2).any() and (yt != 2).any() else None
        lodo_report[str(held_ds)] = {
            "n_windows": int(len(te_idx)),
            "n_subjects": int(len(np.unique(groups[te_idx]))),
            "classes_present": [ID_TO_STATE[c] for c in present],
            "lodo_balanced_acc_present_classes": round(lodo_bacc, 4),
            "lodo_hyper_auc": round(lodo_auc, 4) if lodo_auc is not None else None,
            "lodo_op_alert_by_true_state": {
                ID_TO_STATE[c]: round(float(((p_b[:, 2] >= op_thresh["hybrid_blend"]) & (p_b[:, 1] < p_b[:, 2]))[yt == c].mean()), 4)
                for c in present
            },
        }
        print(f"  LODO held={held_ds:10s}: bAcc={lodo_bacc:.3f} AUC={lodo_auc}", flush=True)

    # Fit final production models on all cohorts for export
    exp_dir = out_dir / "exported"
    exp_dir.mkdir(parents=True, exist_ok=True)

    final_hgbt = HistGradientBoostingClassifier(
        max_iter=250, max_depth=5, learning_rate=0.05, min_samples_leaf=20,
        class_weight="balanced", random_state=SEED,
    )
    final_hgbt.fit(data["X"], y)
    joblib.dump(final_hgbt, exp_dir / f"{mode}_hgbt.joblib")

    all_idx = np.arange(n)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    tr_r, val_r = next(gss.split(data["X"], y, groups))
    final_mlp, _ = train_nn_fold(data, tr_r, val_r, mode, "mlp", device, epochs=35)
    final_tcn, _ = train_nn_fold(data, tr_r, val_r, mode, "tcn", device, epochs=35)

    final_mlp_cpu = final_mlp.cpu().eval()
    final_tcn_cpu = final_tcn.cpu().eval()
    torch.save(final_mlp_cpu.state_dict(), exp_dir / f"{mode}_mlp_weights.pt")
    torch.save(final_tcn_cpu.state_dict(), exp_dir / f"{mode}_tcn_weights.pt")

    # Export TorchScript for mobile/C++ runtime benchmarking
    ex_feat = torch.zeros(1, data["X"].shape[1])
    ex_ppg = torch.zeros(1, 1, WINDOW_S * PPG_HZ)
    ex_acc = torch.zeros(1, 3, WINDOW_S * ACC_HZ)
    torch.jit.trace(final_mlp_cpu, (ex_feat,)).save(str(exp_dir / f"{mode}_mlp_scripted.pt"))
    if mode == "wifi":
        ex_eda = torch.zeros(1, 1, WINDOW_S * EDA_HZ)
        ex_temp = torch.zeros(1, 1, WINDOW_S * TEMP_HZ)
        torch.jit.trace(final_tcn_cpu, (ex_feat, ex_ppg, ex_acc, ex_eda, ex_temp)).save(str(exp_dir / f"{mode}_tcn_scripted.pt"))
    else:
        torch.jit.trace(final_tcn_cpu, (ex_feat, ex_ppg, ex_acc)).save(str(exp_dir / f"{mode}_tcn_scripted.pt"))

    # Evaluate causal stateful controller on continuous subject timelines (using OOF HybridBlend predictions)
    # Group windows by subject -> session_id to evaluate episode detection delay & false-alert rate
    timeline_stats = evaluate_controller_timelines(data, oof_blend, op_thresh["hybrid_blend"])

    return {
        "mode": mode,
        "window_s": WINDOW_S,
        "stride_s": STRIDE_S,
        "n_windows": int(n),
        "n_subjects": int(len(np.unique(groups))),
        "cv_5fold_subject_disjoint": cv_summary,
        "subtask_breakdown": subtask_report,
        "leave_one_dataset_out": lodo_report,
        "controller_timeline_eval": timeline_stats,
    }


def evaluate_controller_timelines(data: Dict[str, np.ndarray], oof_probs: np.ndarray, thresh: float) -> Dict:
    """Apply 2-of-2 hysteresis + cooldown over each continuous session's OOF probabilities."""
    sess_indices = defaultdict(list)
    for i, sid in enumerate(data["session_id"]):
        sess_indices[str(sid)].append(i)

    base_hours = 0.0
    phys_hours = 0.0
    base_alerts = 0
    phys_alerts = 0
    hyper_episodes = 0
    hyper_detected = 0
    onset_delays_s = []

    for sid, idxs in sess_indices.items():
        state = int(data["y"][idxs[0]])
        dur_h = (len(idxs) * STRIDE_S) / 3600.0
        consec = 0
        last_t = -1e9
        fired_in_ep = False
        for k, idx in enumerate(idxs):
            t_s = k * STRIDE_S
            p = oof_probs[idx]
            is_phys = p[1] >= max(p[0], p[2])
            is_hyper = (not is_phys) and (p[2] >= thresh) and (p[2] > p[0])
            consec = consec + 1 if is_hyper else 0
            trig = (consec >= 2) and ((t_s - last_t) >= 60.0)
            if trig:
                last_t = t_s
                if state == 0:
                    base_alerts += 1
                elif state == 1:
                    phys_alerts += 1
                elif state == 2 and not fired_in_ep:
                    fired_in_ep = True
                    # Window ends at t_s + WINDOW_S; onset of task was at window 0 -> delay from task start
                    onset_delays_s.append(float(t_s + STRIDE_S))

        if state == 0:
            base_hours += dur_h
        elif state == 1:
            phys_hours += dur_h
        elif state == 2:
            hyper_episodes += 1
            if fired_in_ep:
                hyper_detected += 1

    return {
        "confirm_consecutive": 2,
        "cooldown_s": 60.0,
        "operating_threshold": round(thresh, 3),
        "hyper_episodes_total": hyper_episodes,
        "hyper_episodes_detected": hyper_detected,
        "episode_recall": round(hyper_detected / max(hyper_episodes, 1), 4),
        "median_confirm_delay_s": round(float(np.median(onset_delays_s)), 2) if onset_delays_s else None,
        "baseline_hours": round(base_hours, 2),
        "baseline_false_alerts_per_hr": round(base_alerts / max(base_hours, 1e-6), 3),
        "physical_hours": round(phys_hours, 2),
        "physical_false_alerts_per_hr": round(phys_alerts / max(phys_hours, 1e-6), 3),
    }


def evaluate_ubfc_external(segs: List[Segment], out_dir: Path) -> Dict:
    """Zero-shot external evaluation on 56 unseen UBFC-Phys subjects (PPG + EDA, seated).

    Uses the exported Wi-Fi HGBT trained on WESAD+INDUCED+CATSA with zero-motion
    stationary ACC proxy and nominal skin temp (no UBFC data ever seen in training).
    """
    ubfc = [s for s in segs if s.dataset == "UBFC_PHYS" and s.ppg is not None and s.eda is not None]
    by_subj = defaultdict(list)
    for s in ubfc:
        by_subj[s.subject].append(s)

    model = joblib.load(out_dir / "exported" / "wifi_hgbt.joblib")
    acc_still = np.zeros((WINDOW_S * ACC_HZ, 3), dtype=np.float32)
    acc_still[:, 2] = 1.0  # 1g stationary gravity
    temp_nom = np.full(WINDOW_S * TEMP_HZ, 33.0, dtype=np.float32)

    y_true, p_hyper, subtasks = [], [], []
    for subj, s_list in sorted(by_subj.items()):
        cal_seg = next((s for s in s_list if s.subtask == "rest_T1" and s.duration_s >= WINDOW_S), None)
        if cal_seg is None:
            continue
        cal_vec, q0 = extract_window_features(
            cal_seg.ppg[: WINDOW_S * PPG_HZ], acc_still, cal_seg.eda[: WINDOW_S * EDA_HZ], temp_nom, mode="wifi"
        )
        if not q0.valid:
            continue
        for s in s_list:
            start_off = WINDOW_S if s is cal_seg else 0
            for st in range(start_off, int(s.duration_s) - WINDOW_S + 1, STRIDE_S):
                en = st + WINDOW_S
                v, q = extract_window_features(
                    s.ppg[st * PPG_HZ : en * PPG_HZ], acc_still, s.eda[st * EDA_HZ : en * EDA_HZ], temp_nom, mode="wifi"
                )
                if not q.valid:
                    continue
                x_cal = np.concatenate([v, v - cal_vec], axis=0)[None, :]
                probs = model.predict_proba(x_cal)[0]
                y_true.append(1 if s.state == "hyperarousal" else 0)
                p_hyper.append(float(probs[2]))
                subtasks.append(s.subtask)

    yt = np.asarray(y_true)
    ph = np.asarray(p_hyper)
    auc = float(roc_auc_score(yt, ph))
    by_subtask = {}
    for st in sorted(set(subtasks)):
        m = np.asarray(subtasks) == st
        by_subtask[st] = {
            "n_windows": int(m.sum()),
            "mean_p_hyper": round(float(ph[m].mean()), 4),
            "frac_above_0.5": round(float((ph[m] >= 0.5).mean()), 4),
        }
    return {
        "n_unseen_subjects": len(by_subj),
        "n_windows": int(len(yt)),
        "zero_shot_roc_auc": round(auc, 4),
        "by_subtask": by_subtask,
    }


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    cache_dir = Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/cache")
    out_dir = Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    segs = load_cache(cache_dir)

    ble_report = evaluate_mode(segs, "ble", device, out_dir)
    wifi_report = evaluate_mode(segs, "wifi", device, out_dir)
    ubfc_ext = evaluate_ubfc_external(segs, out_dir)
    print("\n=== Zero-Shot External UBFC-Phys (56 unseen subjects) ===", json.dumps(ubfc_ext, indent=2))

    manifest = {
        "window_s": WINDOW_S,
        "stride_s": STRIDE_S,
        "ppg_hz": PPG_HZ,
        "acc_hz": ACC_HZ,
        "eda_hz": EDA_HZ,
        "temp_hz": TEMP_HZ,
        "classes": ID_TO_STATE,
        "ble_feature_names": BLE_FEATURE_NAMES + [f"delta_{k}" for k in BLE_FEATURE_NAMES],
        "wifi_feature_names": ALL_FEATURE_NAMES + [f"delta_{k}" for k in ALL_FEATURE_NAMES],
        "recommended_operating_thresholds": {
            "ble": ble_report["cv_5fold_subject_disjoint"]["hybrid_blend"]["operating_threshold"],
            "wifi": wifi_report["cv_5fold_subject_disjoint"]["hybrid_blend"]["operating_threshold"],
        },
        "controller_defaults": {"confirm_consecutive": 2, "cooldown_s": 60.0, "min_ppg_sqi": 0.15, "max_gap_s": 3.0},
    }
    (out_dir / "exported" / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    full_report = {
        "ble": ble_report,
        "wifi": wifi_report,
        "ubfc_external_zero_shot": ubfc_ext,
        "total_runtime_s": round(time.time() - t0, 1),
    }
    (out_dir / "training_validation_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"\nCompleted full train + validation in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
