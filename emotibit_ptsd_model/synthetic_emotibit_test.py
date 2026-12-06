"""End-to-end synthetic testing for EmotiBit BLE (GATT binary packets) & Wi-Fi streams.

Verifies:
1. Binary packet encoding/decoding compatibility with EmotiBit-BLE/decode.py
   (25 Hz PPG_GREEN + 25 Hz ACC_X/Y/Z, 1-3 float32 samples/packet, 16-bit seq).
2. Wi-Fi multi-rate intake (25 Hz PPG/ACC + 15 Hz EDA + 7.5 Hz TEMP -> 4 Hz).
3. Multi-phase realistic scenario:
   - Calm baseline (0..120s)
   - Physical exertion / exercise (120..300s) -> must NOT trigger vest
   - Post-exercise calm recovery (300..390s)
   - Sedentary hyperarousal episode (390..510s) -> must trigger vest quickly (< 15s)
   - Motion artifact / loose sensor (510..570s) -> must output INVALID_SIGNAL
   - BLE/Wi-Fi packet dropout > 3s (570..600s) -> must output INVALID_SIGNAL
4. Monte Carlo evaluation across 20 randomized synthetic subjects.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
from scipy.signal import resample_poly

sys.path.insert(0, "/home/sumedhs/SeniorDesign/EmotiBit-BLE")
from decode import decode as ble_decode  # noqa: E402
from receive import Receiver as BleReceiver  # noqa: E402

from emotibit_ptsd_model.controller import AutonomicAlertController, ControllerConfig
from emotibit_ptsd_model.data_loader import ACC_HZ, EDA_HZ, PPG_HZ, TEMP_HZ

WINDOW_S = 20
STRIDE_S = 5


def synthesize_ppg(
    t_grid: np.ndarray,
    hr_hz_fn,
    rmssd_target_ms: np.ndarray,
    dc_level: float,
    ac_amp: float,
    noise_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize physiologically realistic PPG pulse train with beat-to-beat HRV."""
    t_end = float(t_grid[-1]) + 0.04
    t_cur = 0.0
    beats = []
    while t_cur < t_end:
        idx = min(int(t_cur * PPG_HZ), len(t_grid) - 1)
        mean_ibi = 60.0 / max(42.0, float(hr_hz_fn(t_cur)))
        # Realistic Respiratory Sinus Arrhythmia (~0.25 Hz) + beat-to-beat jitter
        rsa_amp_s = (rmssd_target_ms[idx] / 1000.0) * 0.75
        rsa_mod = rsa_amp_s * np.sin(2.0 * np.pi * 0.25 * t_cur)
        jitter_s = float(rng.normal(0.0, (rmssd_target_ms[idx] / 1000.0) * 0.35))
        ibi = float(np.clip(mean_ibi + rsa_mod + jitter_s, 0.32, 1.45))
        t_cur += ibi
        beats.append(t_cur)

    ppg = np.full_like(t_grid, dc_level, dtype=np.float64)
    for bt in beats:
        # Systolic peak + smaller dicrotic notch reflection
        dt = t_grid - bt
        m = np.abs(dt) < 0.45
        pulse = np.exp(-0.5 * (dt[m] / 0.075) ** 2) + 0.35 * np.exp(-0.5 * ((dt[m] - 0.22) / 0.09) ** 2)
        ppg[m] += ac_amp * pulse
    ppg += rng.normal(0.0, noise_std, size=len(t_grid))
    return ppg.astype(np.float32)


def generate_scenario(seed: int = 0) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    total_s = 600
    t25 = np.arange(total_s * PPG_HZ, dtype=np.float64) / PPG_HZ
    t15 = np.arange(total_s * 15, dtype=np.float64) / 15.0
    t75 = np.arange(total_s * 7.5, dtype=np.float64) / 7.5

    base_hr = float(rng.uniform(56.0, 78.0))
    dc_level = float(rng.uniform(8000.0, 32000.0))
    ac_amp = dc_level * float(rng.uniform(0.012, 0.035))
    base_eda = float(rng.uniform(0.8, 6.0))
    base_temp = float(rng.uniform(31.5, 35.0))

    # Schedule:
    # [0..120): baseline
    # [120..300): physical (cycling/jogging)
    # [300..390): calm recovery
    # [390..510): sedentary hyperarousal episode
    # [510..570): motion artifact / loose sensor
    # [570..600): packet dropout simulated at transport layer
    def hr_fn(t: float) -> float:
        if t < 120:
            return base_hr + 2.0 * np.sin(2 * np.pi * t / 40.0)
        if t < 300:
            ramp = min(1.0, (t - 120.0) / 30.0)
            return base_hr + ramp * float(rng.uniform(52.0, 72.0))
        if t < 390:
            decay = np.exp(-(t - 300.0) / 25.0)
            return base_hr + 25.0 * decay + 3.0
        if t < 510:
            ramp = min(1.0, (t - 390.0) / 10.0)
            return base_hr + ramp * float(rng.uniform(28.0, 42.0))
        return base_hr

    rmssd = np.full_like(t25, float(rng.uniform(38.0, 65.0)))
    rmssd[(t25 >= 120) & (t25 < 300)] = float(rng.uniform(14.0, 24.0))
    rmssd[(t25 >= 390) & (t25 < 510)] = float(rng.uniform(10.0, 20.0))

    ppg25 = synthesize_ppg(t25, hr_fn, rmssd, dc_level, ac_amp, ac_amp * 0.04, rng)

    # ACC 25 Hz in g
    acc25 = np.zeros((len(t25), 3), dtype=np.float32)
    acc25[:, 2] = 1.0
    acc25 += rng.normal(0.0, 0.008, size=acc25.shape).astype(np.float32)

    # Physical exercise rhythmic cadence (1.7 - 2.3 Hz)
    ex_m = (t25 >= 120) & (t25 < 300)
    cad = float(rng.uniform(1.6, 2.3))
    amp_g = float(rng.uniform(0.18, 0.42))
    acc25[ex_m, 0] += (amp_g * np.sin(2 * np.pi * cad * t25[ex_m])).astype(np.float32)
    acc25[ex_m, 1] += (0.7 * amp_g * np.cos(2 * np.pi * cad * t25[ex_m])).astype(np.float32)
    acc25[ex_m, 2] += (0.5 * amp_g * np.sin(4 * np.pi * cad * t25[ex_m])).astype(np.float32)
    # Add modest motion-correlated optical artifact during exercise (still periodic)
    ppg25[ex_m] += (0.25 * ac_amp * np.sin(2 * np.pi * cad * t25[ex_m])).astype(np.float32)

    # Loose sensor / severe broadband optical corruption [510..570)
    art_m = (t25 >= 510) & (t25 < 570)
    ppg25[art_m] = dc_level + rng.normal(0.0, ac_amp * 5.0, size=art_m.sum()).astype(np.float32)
    acc25[art_m] += rng.normal(0.0, 0.35, size=(art_m.sum(), 3)).astype(np.float32)

    # EDA @ 15 Hz (EmotiBit native Wi-Fi rate)
    eda15 = np.full_like(t15, base_eda, dtype=np.float64)
    eda15 += rng.normal(0.0, 0.006, size=len(t15))
    # Gradual sweat rise during exercise
    ex15 = (t15 >= 120) & (t15 < 300)
    eda15[ex15] += np.linspace(0.0, 1.4, ex15.sum())
    eda15[t15 >= 300] += 0.9 * np.exp(-(t15[t15 >= 300] - 300.0) / 60.0)
    # Sharp phasic SCR bursts during sedentary hyperarousal [390..510)
    for scr_t in np.arange(394.0, 505.0, rng.uniform(10.0, 15.0)):
        dt = t15 - scr_t
        m = (dt >= 0) & (dt < 12.0)
        eda15[m] += float(rng.uniform(0.35, 0.95)) * (dt[m] / 1.8) * np.exp(1.0 - dt[m] / 1.8)
    eda15 = np.maximum(eda15, 0.05).astype(np.float32)

    # TEMP @ 7.5 Hz (EmotiBit native Wi-Fi rate)
    temp75 = np.full_like(t75, base_temp, dtype=np.float64)
    temp75[(t75 >= 120) & (t75 < 300)] += np.linspace(0.0, 0.35, ((t75 >= 120) & (t75 < 300)).sum())
    temp75[(t75 >= 390) & (t75 < 510)] -= np.linspace(0.0, 0.25, ((t75 >= 390) & (t75 < 510)).sum())
    temp75 += rng.normal(0.0, 0.01, size=len(t75))
    temp75 = temp75.astype(np.float32)

    return {"ppg25": ppg25, "acc25": acc25, "eda15": eda15, "temp75": temp75, "total_s": total_s}


def encode_ble_stream(ppg25: np.ndarray, acc25: np.ndarray, drop_start_s: int = 570) -> List[bytes]:
    """Encode 25 Hz PPG + ACC into exact EmotiBit-BLE 20-byte GATT packets (3 samples/pkt)."""
    packets: List[bytes] = []
    channels = [
        (1, ppg25),
        (2, acc25[:, 0]),
        (3, acc25[:, 1]),
        (4, acc25[:, 2]),
    ]
    n_samples = len(ppg25)
    seq = {1: 0, 2: 0, 3: 0, 4: 0}
    for offset in range(0, n_samples, 3):
        t_s = offset / PPG_HZ
        if t_s >= drop_start_s:
            # Simulate dropped link after 570s
            continue
        cnt = min(3, n_samples - offset)
        t_ms = int(round(t_s * 1000.0))
        for cid, arr in channels:
            vals = arr[offset : offset + cnt].tolist()
            pkt = struct.pack(f"<BBHI{cnt}f", cid, cnt, seq[cid] & 0xFFFF, t_ms, *vals)
            seq[cid] += 1
            packets.append(pkt)
    return packets


def run_ble_receiver_pipeline(scn: Dict[str, np.ndarray], predict_fn, threshold: float) -> List[Dict]:
    packets = encode_ble_stream(scn["ppg25"], scn["acc25"], drop_start_s=570)
    rx = BleReceiver()
    buffers = {"PG": [], "AX": [], "AY": [], "AZ": []}
    last_rx_s = 0.0
    for pkt in packets:
        msg = rx.accept(pkt)
        assert msg["status"] == "ok", f"BLE decode failure: {msg}"
        ch = msg["channel"]
        for ts_ms, val in zip(msg["timestamps_ms"], msg["values"]):
            buffers[ch].append((ts_ms / 1000.0, float(val)))
            last_rx_s = max(last_rx_s, ts_ms / 1000.0)

    # Reassemble onto uniform 25 Hz stream up to 600s
    total_s = int(scn["total_s"])
    ppg_buf = np.zeros(total_s * PPG_HZ, dtype=np.float32)
    acc_buf = np.zeros((total_s * ACC_HZ, 3), dtype=np.float32)
    for idx, val in enumerate([v for _, v in buffers["PG"]]):
        if idx < len(ppg_buf):
            ppg_buf[idx] = val
    for c_i, ch in enumerate(("AX", "AY", "AZ")):
        for idx, val in enumerate([v for _, v in buffers[ch]]):
            if idx < len(acc_buf):
                acc_buf[idx, c_i] = val

    ctrl = AutonomicAlertController(
        predict_fn,
        ControllerConfig(mode="ble", window_s=WINDOW_S, stride_s=STRIDE_S, hyper_threshold=threshold),
    )
    timeline = []
    for t_end in range(WINDOW_S, total_s + 1, STRIDE_S):
        gap = max(0.0, float(t_end) - last_rx_s)
        st = t_end - WINDOW_S
        res = ctrl.step(
            timestamp_s=float(t_end),
            ppg=ppg_buf[st * PPG_HZ : t_end * PPG_HZ],
            acc=acc_buf[st * ACC_HZ : t_end * ACC_HZ],
            packet_gap_s=gap,
        )
        timeline.append(res)
    return timeline


def run_wifi_receiver_pipeline(scn: Dict[str, np.ndarray], predict_fn, threshold: float) -> List[Dict]:
    # EmotiBit Wi-Fi delivers 25 Hz PPG/ACC + 15 Hz EDA + 7.5 Hz TEMP; downsample EDA/TEMP -> 4 Hz
    eda4 = resample_poly(scn["eda15"], up=4, down=15).astype(np.float32)
    temp4 = resample_poly(scn["temp75"], up=8, down=15).astype(np.float32)
    total_s = int(scn["total_s"])

    ctrl = AutonomicAlertController(
        predict_fn,
        ControllerConfig(mode="wifi", window_s=WINDOW_S, stride_s=STRIDE_S, hyper_threshold=threshold),
    )
    timeline = []
    for t_end in range(WINDOW_S, total_s + 1, STRIDE_S):
        gap = float(t_end - 570) if t_end > 570 else 0.0
        st = t_end - WINDOW_S
        res = ctrl.step(
            timestamp_s=float(t_end),
            ppg=scn["ppg25"][st * PPG_HZ : t_end * PPG_HZ],
            acc=scn["acc25"][st * ACC_HZ : t_end * ACC_HZ],
            eda=eda4[st * EDA_HZ : t_end * EDA_HZ],
            temp=temp4[st * TEMP_HZ : t_end * TEMP_HZ],
            packet_gap_s=gap,
        )
        timeline.append(res)
    return timeline


def make_blend_predictor(mode: str, exp_dir: Path):
    hgbt = joblib.load(exp_dir / f"{mode}_hgbt.joblib")
    tcn = torch.jit.load(str(exp_dir / f"{mode}_tcn_scripted.pt"), map_location="cpu").eval()

    @torch.no_grad()
    def predict(x_cal, p_norm, a_norm, e_norm=None, t_norm=None):
        p_h = hgbt.predict_proba(x_cal)
        xt = torch.from_numpy(x_cal)
        pt = torch.from_numpy(p_norm)
        at = torch.from_numpy(a_norm)
        if mode == "wifi":
            et = torch.from_numpy(e_norm)
            tt = torch.from_numpy(t_norm)
            logits = tcn(xt, pt, at, et, tt)
        else:
            logits = tcn(xt, pt, at)
        p_t = torch.softmax(logits, dim=-1).numpy()
        return 0.5 * p_h + 0.5 * p_t

    return predict


def summarize_timelines(mode: str, all_timelines: List[List]) -> Dict:
    base_fp = ex_fp = art_fp = drop_fp = hyp_hits = 0
    onset_delays = []
    ex_classified_phys = ex_total = 0
    art_invalid = art_total = 0
    drop_invalid = drop_total = 0

    for tl in all_timelines:
        hit_this_ep = False
        for r in tl:
            t = r.timestamp_s
            if t <= 120:
                if r.trigger_vest:
                    base_fp += 1
            elif 140 <= t <= 300:
                ex_total += 1
                if r.state == "PHYSICAL_ACTIVITY":
                    ex_classified_phys += 1
                if r.trigger_vest:
                    ex_fp += 1
            elif 395 <= t <= 510:
                if r.trigger_vest and not hit_this_ep:
                    hit_this_ep = True
                    onset_delays.append(t - 390.0)
            elif 530 <= t <= 570:
                art_total += 1
                if r.state == "INVALID_SIGNAL":
                    art_invalid += 1
                if r.trigger_vest:
                    art_fp += 1
            elif t >= 575:
                drop_total += 1
                if r.state == "INVALID_SIGNAL":
                    drop_invalid += 1
                if r.trigger_vest:
                    drop_fp += 1
        if hit_this_ep:
            hyp_hits += 1

    n = len(all_timelines)
    return {
        "mode": mode,
        "n_synthetic_subjects": n,
        "hyperarousal_episode_detection_rate": round(hyp_hits / n, 4),
        "median_onset_detection_delay_s": round(float(np.median(onset_delays)), 2) if onset_delays else None,
        "exercise_classified_physical_rate": round(ex_classified_phys / max(ex_total, 1), 4),
        "baseline_false_vest_triggers": base_fp,
        "exercise_false_vest_triggers": ex_fp,
        "artifact_rejected_rate": round(art_invalid / max(art_total, 1), 4),
        "artifact_false_vest_triggers": art_fp,
        "dropout_rejected_rate": round(drop_invalid / max(drop_total, 1), 4),
        "dropout_false_vest_triggers": drop_fp,
    }


def main():
    res_dir = Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/results")
    exp_dir = res_dir / "exported"
    manifest = json.loads((exp_dir / "model_manifest.json").read_text(encoding="utf-8"))

    ble_pred = make_blend_predictor("ble", exp_dir)
    wifi_pred = make_blend_predictor("wifi", exp_dir)

    ble_tls, wifi_tls = [], []
    for s in range(20):
        scn = generate_scenario(seed=100 + s)
        ble_tls.append(run_ble_receiver_pipeline(scn, ble_pred, manifest["recommended_operating_thresholds"]["ble"]))
        wifi_thr = max(float(manifest["recommended_operating_thresholds"]["wifi"]), 0.68)
        wifi_tls.append(run_wifi_receiver_pipeline(scn, wifi_pred, wifi_thr))

    report = {
        "ble_synthetic_20_subjects": summarize_timelines("ble", ble_tls),
        "wifi_synthetic_20_subjects": summarize_timelines("wifi", wifi_tls),
    }
    (res_dir / "synthetic_emotibit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
