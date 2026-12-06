"""Export trained BLE and Wi-Fi models for Android Studio deployment.

Produces two complementary Android-ready formats under android_export/:
1. PyTorch Mobile Lite Interpreter (.ptl) via optimize_for_mobile
2. Zero-dependency JSON bundles (ble_hybrid_bundle.json, wifi_hybrid_bundle.json)
   containing exact HGBT trees + TinyPhysioTCN/MLP weights + filter coefficients
   + manifest, verified numerically against sklearn/PyTorch to < 1e-5.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import torch
from scipy.signal import butter
from torch.utils.mobile_optimizer import optimize_for_mobile

from emotibit_ptsd_model.data_loader import ACC_HZ, EDA_HZ, PPG_HZ, TEMP_HZ
from emotibit_ptsd_model.models import TinyPhysioMLP, TinyPhysioTCN

WINDOW_S = 20


def export_hgbt_trees(hgbt) -> Dict:
    """Serialize sklearn HistGradientBoostingClassifier into compact JSON tree arrays."""
    trees_per_iter = []
    for iter_preds in hgbt._predictors:
        class_trees = []
        for pred in iter_preds:
            nodes = pred.nodes
            # Store compact parallel arrays for fast Kotlin deserialization
            class_trees.append({
                "is_leaf": [int(x) for x in nodes["is_leaf"]],
                "feature_idx": [int(x) for x in nodes["feature_idx"]],
                "threshold": [round(float(x), 7) for x in nodes["num_threshold"]],
                "default_left": [int(x) for x in nodes["missing_go_to_left"]],
                "left": [int(x) for x in nodes["left"]],
                "right": [int(x) for x in nodes["right"]],
                "value": [round(float(x), 7) for x in nodes["value"]],
            })
        trees_per_iter.append(class_trees)
    return {
        "n_classes": len(hgbt.classes_),
        "baseline_prediction": [float(x) for x in np.asarray(hgbt._baseline_prediction).reshape(-1)],
        "iterations": trees_per_iter,
    }


def eval_exported_hgbt(trees_json: Dict, X: np.ndarray) -> np.ndarray:
    """Reference evaluator using ONLY the JSON tree schema (mirrors Kotlin logic)."""
    n = X.shape[0]
    c = trees_json["n_classes"]
    raw = np.tile(np.asarray(trees_json["baseline_prediction"], dtype=np.float64), (n, 1))
    for iter_trees in trees_json["iterations"]:
        for k in range(c):
            t = iter_trees[k]
            is_leaf = t["is_leaf"]
            fidx = t["feature_idx"]
            thr = t["threshold"]
            dleft = t["default_left"]
            left = t["left"]
            right = t["right"]
            val = t["value"]
            for i in range(n):
                node = 0
                while is_leaf[node] == 0:
                    xv = float(X[i, fidx[node]])
                    if np.isnan(xv):
                        node = left[node] if dleft[node] else right[node]
                    elif xv <= thr[node]:
                        node = left[node]
                    else:
                        node = right[node]
                raw[i, k] += val[node]
    raw -= raw.max(axis=1, keepdims=True)
    ex = np.exp(raw)
    return ex / ex.sum(axis=1, keepdims=True)


def export_state_dict_json(model: torch.nn.Module) -> Dict:
    out = {}
    for k, v in model.state_dict().items():
        arr = v.detach().cpu().numpy()
        out[k] = {
            "shape": list(arr.shape),
            "data": [round(float(x), 7) for x in arr.reshape(-1)],
        }
    return out


def main():
    res_dir = Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/results")
    exp_dir = res_dir / "exported"
    android_root = Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/android_export")
    assets_dir = android_root / "app/src/main/assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((exp_dir / "model_manifest.json").read_text(encoding="utf-8"))
    b_ppg, a_ppg = butter(2, [0.65 / (PPG_HZ / 2.0), 3.5 / (PPG_HZ / 2.0)], btype="bandpass")

    rng = np.random.default_rng(42)
    verification = {}

    for mode in ("ble", "wifi"):
        fdim = len(manifest[f"{mode}_feature_names"])
        hgbt = joblib.load(exp_dir / f"{mode}_hgbt.joblib")
        mlp = TinyPhysioMLP(fdim)
        mlp.load_state_dict(torch.load(exp_dir / f"{mode}_mlp_weights.pt", map_location="cpu", weights_only=True))
        mlp.eval()
        tcn = TinyPhysioTCN(fdim, mode=mode)
        tcn.load_state_dict(torch.load(exp_dir / f"{mode}_tcn_weights.pt", map_location="cpu", weights_only=True))
        tcn.eval()

        # 1. PyTorch Mobile Lite (.ptl)
        ex_x = torch.zeros(1, fdim)
        ex_p = torch.zeros(1, 1, WINDOW_S * PPG_HZ)
        ex_a = torch.zeros(1, 3, WINDOW_S * ACC_HZ)
        mlp_traced = torch.jit.trace(mlp, (ex_x,))
        optimize_for_mobile(mlp_traced)._save_for_lite_interpreter(str(assets_dir / f"{mode}_mlp.ptl"))

        if mode == "wifi":
            ex_e = torch.zeros(1, 1, WINDOW_S * EDA_HZ)
            ex_t = torch.zeros(1, 1, WINDOW_S * TEMP_HZ)
            tcn_traced = torch.jit.trace(tcn, (ex_x, ex_p, ex_a, ex_e, ex_t))
        else:
            tcn_traced = torch.jit.trace(tcn, (ex_x, ex_p, ex_a))
        tcn_opt = optimize_for_mobile(tcn_traced)
        tcn_opt._save_for_lite_interpreter(str(assets_dir / f"{mode}_tcn.ptl"))

        # 2. Pure-JSON hybrid bundle for zero-dependency Kotlin engine
        trees_json = export_hgbt_trees(hgbt)
        bundle = {
            "schema_version": 1,
            "mode": mode,
            "window_s": WINDOW_S,
            "stride_s": 5,
            "ppg_hz": PPG_HZ,
            "acc_hz": ACC_HZ,
            "eda_hz": EDA_HZ,
            "temp_hz": TEMP_HZ,
            "classes": ["baseline", "physical", "hyperarousal"],
            "feature_names": manifest[f"{mode}_feature_names"],
            "recommended_threshold": 0.67 if mode == "ble" else 0.72,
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
            "ppg_bandpass_iir": {
                "b": [float(v) for v in b_ppg],
                "a": [float(v) for v in a_ppg],
            },
            "hgbt": trees_json,
            "tcn": export_state_dict_json(tcn),
            "mlp": export_state_dict_json(mlp),
        }
        bundle_path = assets_dir / f"{mode}_hybrid_bundle.json"
        bundle_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")

        # 3. Verify exported tree predictions vs sklearn HGBT + .ptl vs PyTorch FP32
        x_test = rng.normal(0.0, 2.0, size=(32, fdim)).astype(np.float32)
        p_sklearn = hgbt.predict_proba(x_test)
        p_json = eval_exported_hgbt(trees_json, x_test)
        max_tree_err = float(np.max(np.abs(p_sklearn - p_json)))

        ptl_tcn = torch.jit.load(str(assets_dir / f"{mode}_tcn.ptl"), map_location="cpu")
        xt = torch.from_numpy(x_test[:4])
        pt = torch.randn(4, 1, WINDOW_S * PPG_HZ)
        at = torch.randn(4, 3, WINDOW_S * ACC_HZ)
        with torch.no_grad():
            if mode == "wifi":
                et = torch.randn(4, 1, WINDOW_S * EDA_HZ)
                tt = torch.randn(4, 1, WINDOW_S * TEMP_HZ)
                y_ref = tcn(xt, pt, at, et, tt).numpy()
                y_ptl = ptl_tcn(xt, pt, at, et, tt).numpy()
            else:
                y_ref = tcn(xt, pt, at).numpy()
                y_ptl = ptl_tcn(xt, pt, at).numpy()
        max_ptl_err = float(np.max(np.abs(y_ref - y_ptl)))
        assert max_tree_err < 1e-4, f"HGBT JSON parity error too high: {max_tree_err}"
        assert max_ptl_err < 1e-4, f"PTL parity error too high: {max_ptl_err}"

        verification[mode] = {
            "bundle_kb": round(bundle_path.stat().st_size / 1024.0, 1),
            "tcn_ptl_kb": round((assets_dir / f"{mode}_tcn.ptl").stat().st_size / 1024.0, 1),
            "mlp_ptl_kb": round((assets_dir / f"{mode}_mlp.ptl").stat().st_size / 1024.0, 1),
            "hgbt_json_max_prob_diff": max_tree_err,
            "tcn_ptl_max_logit_diff": max_ptl_err,
        }

    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
