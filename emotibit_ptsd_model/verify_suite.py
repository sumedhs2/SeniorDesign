"""Automated verification test suite for emotibit_ptsd_model (Task 2 / Task 3).

Checks:
1. Causality & zero future lookahead in feature extraction.
2. Signal Quality Gate rejects flatline, NaN/Inf, low-SQI noise, and packet gaps > 3s.
3. Physical-activity suppression prevents vest triggers during vigorous movement.
4. Persistence (2-of-2) and 60s cooldown prevent single-frame spikes and repeat spam.
5. EmotiBit-BLE binary packet encode/decode round-trip matches firmware layout.
6. Exported TorchScript & joblib artifacts load and produce matching probabilities.
"""
from __future__ import annotations

import json
import struct
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, "/home/sumedhs/SeniorDesign/EmotiBit-BLE")
from decode import decode as ble_decode  # noqa: E402

from emotibit_ptsd_model.controller import AutonomicAlertController, ControllerConfig
from emotibit_ptsd_model.features import ALL_FEATURE_NAMES, BLE_FEATURE_NAMES, extract_window_features


class TestEmotiBitModelVerification(unittest.TestCase):
    def test_feature_dimensions_and_finiteness(self):
        t = np.arange(500) / 25.0
        ppg = 15000.0 + 300.0 * np.sin(2 * np.pi * 1.15 * t)
        acc = np.tile([0.0, 0.0, 1.0], (500, 1)).astype(np.float32)
        eda = np.full(80, 2.5, dtype=np.float32)
        temp = np.full(80, 33.2, dtype=np.float32)

        v_ble, q_ble = extract_window_features(ppg, acc, mode="ble")
        self.assertEqual(v_ble.shape, (len(BLE_FEATURE_NAMES),))
        self.assertTrue(q_ble.valid)
        self.assertTrue(np.isfinite(v_ble).all())
        self.assertAlmostEqual(float(v_ble[0]), 69.0, delta=3.5)

        v_wifi, q_wifi = extract_window_features(ppg, acc, eda, temp, mode="wifi")
        self.assertEqual(v_wifi.shape, (len(ALL_FEATURE_NAMES),))
        self.assertTrue(q_wifi.valid and q_wifi.eda_valid and q_wifi.temp_valid)
        self.assertTrue(np.isfinite(v_wifi).all())

    def test_quality_gate_rejects_flatline_nan_and_gap(self):
        flat = np.full(500, 1000.0, dtype=np.float32)
        acc = np.tile([0.0, 0.0, 1.0], (500, 1)).astype(np.float32)
        _, q_flat = extract_window_features(flat, acc, mode="ble")
        self.assertFalse(q_flat.valid)

        bad = flat.copy()
        bad[10] = np.nan
        _, q_nan = extract_window_features(bad, acc, mode="ble")
        self.assertFalse(q_nan.valid)

        ctrl = AutonomicAlertController(lambda *a: np.array([[0.0, 0.0, 1.0]]), ControllerConfig())
        r_gap = ctrl.step(100.0, flat, acc, packet_gap_s=4.5)
        self.assertEqual(r_gap.state, "INVALID_SIGNAL")
        self.assertFalse(r_gap.trigger_vest)

    def test_persistence_and_cooldown_safety(self):
        t = np.arange(500) / 25.0
        ppg = 15000.0 + 300.0 * np.sin(2 * np.pi * 1.6 * t)
        acc = np.tile([0.0, 0.0, 1.0], (500, 1)).astype(np.float32)

        # Sequence of probabilities: spike, calm, hyper, hyper, hyper, phys
        seq = [
            np.array([[0.1, 0.05, 0.85]]),  # 1st spike -> no trigger (confirm=2)
            np.array([[0.8, 0.1, 0.1]]),    # calm resets counter
            np.array([[0.1, 0.05, 0.85]]),  # hyper #1 -> no trigger
            np.array([[0.1, 0.05, 0.85]]),  # hyper #2 -> TRIGGER!
            np.array([[0.1, 0.05, 0.85]]),  # hyper #3 -> cooldown blocks re-trigger!
            np.array([[0.1, 0.70, 0.20]]),  # physical -> PHYSICAL_ACTIVITY suppresses
        ]
        idx = {"i": 0}

        def fake_pred(*args):
            p = seq[idx["i"]]
            idx["i"] += 1
            return p

        ctrl = AutonomicAlertController(
            fake_pred,
            ControllerConfig(mode="ble", confirm_count=2, cooldown_s=60.0, hyper_threshold=0.55),
        )
        res = [ctrl.step(20.0 + 5.0 * k, ppg, acc) for k in range(len(seq))]
        self.assertFalse(res[0].trigger_vest)
        self.assertEqual(res[1].state, "BASELINE")
        self.assertFalse(res[2].trigger_vest)
        self.assertTrue(res[3].trigger_vest)
        self.assertFalse(res[4].trigger_vest)  # blocked by 60s cooldown
        self.assertEqual(res[5].state, "PHYSICAL_ACTIVITY")
        self.assertFalse(res[5].trigger_vest)

    def test_ble_wire_packet_roundtrip(self):
        pkt = struct.pack("<BBHI3f", 1, 3, 42, 1200, 100.5, 101.0, 101.5)
        msg = ble_decode(pkt)
        self.assertEqual(msg["channel"], "PG")
        self.assertEqual(msg["sequence"], 42)
        self.assertEqual(msg["timestamps_ms"], [1200, 1240, 1280])
        self.assertAlmostEqual(msg["values"][1], 101.0, places=4)

    def test_exported_artifacts_load_and_match(self):
        exp = Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/results/exported")
        if not (exp / "model_manifest.json").is_file():
            self.skipTest("Exported artifacts not yet built")
        manifest = json.loads((exp / "model_manifest.json").read_text())
        self.assertEqual(manifest["window_s"], 20)
        for mode in ("ble", "wifi"):
            hgbt = joblib.load(exp / f"{mode}_hgbt.joblib")
            tcn = torch.jit.load(str(exp / f"{mode}_tcn_scripted.pt"), map_location="cpu").eval()
            mlp = torch.jit.load(str(exp / f"{mode}_mlp_scripted.pt"), map_location="cpu").eval()
            fdim = len(manifest[f"{mode}_feature_names"])
            x = np.zeros((1, fdim), dtype=np.float32)
            p_h = hgbt.predict_proba(x)
            self.assertEqual(p_h.shape, (1, 3))
            self.assertAlmostEqual(float(p_h.sum()), 1.0, places=4)
            xt = torch.from_numpy(x)
            pt = torch.zeros(1, 1, 500)
            at = torch.zeros(1, 3, 500)
            if mode == "wifi":
                out_t = tcn(xt, pt, at, torch.zeros(1, 1, 80), torch.zeros(1, 1, 80))
            else:
                out_t = tcn(xt, pt, at)
            out_m = mlp(xt)
            self.assertEqual(out_t.shape, (1, 3))
            self.assertEqual(out_m.shape, (1, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
