"""Export Mi Band 9 (1 Hz HR + Phone Motion) fallback model to Android Studio."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.utils.mobile_optimizer import optimize_for_mobile

from emotibit_ptsd_model.export_android import (
    eval_exported_hgbt, export_hgbt_trees, export_state_dict_json,
)
from emotibit_ptsd_model.miband9_fallback import HR_FEATURE_NAMES, MOTION_FEATURE_NAMES
from emotibit_ptsd_model.models import TinyPhysioMLP


def main():
    res_dir = Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/results")
    exp_dir = res_dir / "exported"
    assets_dir = Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/android_export/app/src/main/assets")
    assets_dir.mkdir(parents=True, exist_ok=True)

    hgbt = joblib.load(exp_dir / "miband9_hgbt.joblib")
    base_names = HR_FEATURE_NAMES + MOTION_FEATURE_NAMES
    fnames = base_names + [f"delta_{k}" for k in base_names]
    fdim = len(fnames)

    mlp = TinyPhysioMLP(fdim)
    mlp.load_state_dict(torch.load(exp_dir / "miband9_mlp_weights.pt", map_location="cpu", weights_only=True))
    mlp.eval()
    optimize_for_mobile(torch.jit.trace(mlp, (torch.zeros(1, fdim),)))._save_for_lite_interpreter(
        str(assets_dir / "miband9_mlp.ptl")
    )

    trees_json = export_hgbt_trees(hgbt)
    bundle = {
        "schema_version": 1,
        "mode": "miband9_hr_phone_acc",
        "window_s": 20,
        "stride_s": 5,
        "hr_hz": 1,
        "classes": ["baseline", "physical", "hyperarousal"],
        "feature_names": fnames,
        "recommended_threshold": 0.65,
        "controller": {
            "confirm_consecutive": 2,
            "cooldown_s": 60.0,
            "max_hr_gap_s": 10.0,
            "baseline_ema_alpha": 0.02,
            "still_acc_thresh_g": 0.045,
            "physical_guard_acc_g": 0.14,
            "physical_guard_min_prob": 0.15,
        },
        "hgbt": trees_json,
        "mlp": export_state_dict_json(mlp),
    }
    out_json = assets_dir / "miband9_bundle.json"
    out_json.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")

    rng = np.random.default_rng(7)
    x_test = rng.normal(0.0, 2.0, size=(24, fdim)).astype(np.float32)
    err = float(np.max(np.abs(hgbt.predict_proba(x_test) - eval_exported_hgbt(trees_json, x_test))))
    assert err < 1e-4, f"Parity mismatch: {err}"
    print(json.dumps({
        "miband9_bundle_kb": round(out_json.stat().st_size / 1024.0, 1),
        "miband9_mlp_ptl_kb": round((assets_dir / "miband9_mlp.ptl").stat().st_size / 1024.0, 1),
        "hgbt_json_max_prob_diff": err,
    }, indent=2))


if __name__ == "__main__":
    main()
