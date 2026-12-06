"""Physiological & motion-decoupled feature extraction for EmotiBit BLE & Wi-Fi streams.

All operations run strictly on the causal trailing window [t - W, t] with zero
future lookahead and zero fitted global statistics.
Supports two hardware intake profiles:
- "ble":  PPG_GREEN (25 Hz) + ACC_XYZ (25 Hz)
- "wifi": PPG_GREEN (25 Hz) + ACC_XYZ (25 Hz) + EDA (4 Hz) + TEMP (4 Hz)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, welch

PPG_HZ = 25
ACC_HZ = 25
EDA_HZ = 4
TEMP_HZ = 4

# Precompute 25 Hz bandpass filter for PPG (0.65 - 3.5 Hz => 39 - 210 bpm)
_B_PPG, _A_PPG = butter(2, [0.65 / (PPG_HZ / 2.0), 3.5 / (PPG_HZ / 2.0)], btype="bandpass")

BLE_FEATURE_NAMES: List[str] = [
    "hr_bpm",
    "hr_std_bpm",
    "hr_slope_bpm_min",
    "sdnn_ms",
    "rmssd_ms",
    "pnn50",
    "ibi_valid_frac",
    "acc_dyn_mean_g",
    "acc_dyn_p90_g",
    "acc_dyn_max_g",
    "acc_jerk_mean_g",
    "acc_jerk_p90_g",
    "acc_cadence_hz",
    "acc_cadence_ratio",
    "acc_still_frac",
    "hr_over_motion",
    "vagal_motion_ratio",
]

WIFI_EXTRA_FEATURE_NAMES: List[str] = [
    "eda_log_mean",
    "eda_std",
    "eda_slope_per_min",
    "eda_phasic_mean",
    "eda_phasic_p90",
    "eda_scr_peaks_per_min",
    "eda_rise_frac",
    "temp_mean",
    "temp_std",
    "temp_slope_per_min",
]

ALL_FEATURE_NAMES: List[str] = BLE_FEATURE_NAMES + WIFI_EXTRA_FEATURE_NAMES


@dataclass
class WindowQuality:
    valid: bool
    ppg_sqi: float
    acc_valid: bool
    eda_valid: bool
    temp_valid: bool
    reason: str = "ok"


def _parabolic_peak_offset(y: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(y) - 1:
        return 0.0
    y0, y1, y2 = float(y[idx - 1]), float(y[idx]), float(y[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return 0.0
    delta = 0.5 * (y0 - y2) / denom
    return float(np.clip(delta, -0.5, 0.5))


_PPG_KEYS = ("hr_bpm", "hr_std_bpm", "hr_slope_bpm_min", "sdnn_ms", "rmssd_ms", "pnn50", "ibi_valid_frac")
_ACC_KEYS = (
    "acc_dyn_mean_g", "acc_dyn_p90_g", "acc_dyn_max_g",
    "acc_jerk_mean_g", "acc_jerk_p90_g", "acc_cadence_hz",
    "acc_cadence_ratio", "acc_still_frac",
)


def extract_ppg_features(ppg: np.ndarray, hz: int = PPG_HZ) -> Tuple[Dict[str, float], float]:
    x = np.asarray(ppg, dtype=np.float64).reshape(-1)
    n = len(x)
    dur_s = n / float(hz)
    if n < hz * 4 or not np.isfinite(x).all():
        return {k: 0.0 for k in _PPG_KEYS}, 0.0

    std_raw = float(np.std(x))
    if std_raw < 1e-6:
        return {k: 0.0 for k in _PPG_KEYS}, 0.0
    # Remove DC and bandpass filter
    x_zm = x - np.mean(x)
    if n > 18:
        xf = filtfilt(_B_PPG, _A_PPG, x_zm)
    else:
        xf = x_zm

    # Welch PSD for spectral purity & dominant pulse frequency
    nperseg = min(n, 256)
    freqs, psd = welch(xf, fs=hz, nperseg=nperseg)
    mask = (freqs >= 0.7) & (freqs <= 3.3)
    band = psd[mask]
    if band.size > 0 and np.max(band) > 0:
        peak_freq_hz = float(freqs[mask][int(np.argmax(band))])
        purity = float(np.max(band) / (np.mean(band) + 1e-12))
    else:
        peak_freq_hz = 1.25
        purity = 1.0

    # Normalized autocorrelation peak in [40, 195] bpm => lags [7..38] at 25 Hz
    min_lag = max(4, int(round(hz * 60.0 / 195.0)))
    max_lag = min(n // 2, int(round(hz * 60.0 / 40.0)))
    ac_peak = 0.0
    ac_bpm = peak_freq_hz * 60.0
    norm0 = float(np.dot(xf, xf))
    if norm0 > 1e-12 and max_lag > min_lag:
        corrs = []
        for lag in range(min_lag, max_lag + 1):
            a, b = xf[:-lag], xf[lag:]
            den = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
            corrs.append((lag, float(np.dot(a, b) / den) if den > 1e-12 else 0.0))
        best_lag, ac_peak = max(corrs, key=lambda kv: kv[1])
        ac_bpm = 60.0 * hz / float(best_lag)

    # Beat-to-beat peak detection with sub-sample parabolic refinement
    xf_std = float(np.std(xf))
    if xf_std < 1e-9:
        return {k: 0.0 for k in _PPG_KEYS}, 0.0
    xn = xf / xf_std
    min_dist = max(4, int(round(0.30 * hz)))
    peaks, _ = find_peaks(xn, distance=min_dist, prominence=0.35)
    refined_times = np.array(
        [(p + _parabolic_peak_offset(xn, int(p))) / float(hz) for p in peaks],
        dtype=np.float64,
    )

    ibis_ms = np.diff(refined_times) * 1000.0
    valid_mask = (ibis_ms >= 300.0) & (ibis_ms <= 1550.0)
    valid_ibis = ibis_ms[valid_mask]
    if len(valid_ibis) >= 3:
        med_ibi = float(np.median(valid_ibis))
        inlier = np.abs(valid_ibis - med_ibi) <= 0.35 * med_ibi
        clean_ibis = valid_ibis[inlier]
    else:
        clean_ibis = np.array([], dtype=np.float64)

    expected_beats = max(dur_s * (ac_bpm / 60.0) - 1.0, 1.0)
    ibi_valid_frac = float(np.clip(len(clean_ibis) / expected_beats, 0.0, 1.0))

    if len(clean_ibis) >= 3:
        hrs = 60000.0 / clean_ibis
        hr_bpm = float(np.median(hrs))
        hr_std = float(np.std(hrs))
        half = len(hrs) // 2
        if half >= 1 and dur_s > 0:
            hr_slope = float((np.mean(hrs[half:]) - np.mean(hrs[:half])) * (60.0 / max(dur_s / 2.0, 1.0)))
        else:
            hr_slope = 0.0
        sdnn_ms = float(np.std(clean_ibis))
        diffs = np.diff(clean_ibis)
        if len(diffs) >= 2:
            rmssd_ms = float(np.sqrt(np.mean(diffs ** 2)))
            pnn50 = float(np.mean(np.abs(diffs) > 50.0))
        else:
            rmssd_ms = sdnn_ms
            pnn50 = 0.0
    else:
        hr_bpm = float(np.clip(ac_bpm, 40.0, 195.0))
        hr_std = 0.0
        hr_slope = 0.0
        sdnn_ms = 0.0
        rmssd_ms = 0.0
        pnn50 = 0.0

    # Composite Signal Quality Index [0, 1]
    sqi_purity = np.clip((purity - 1.2) / 6.0, 0.0, 1.0)
    sqi_ac = np.clip((ac_peak - 0.15) / 0.65, 0.0, 1.0)
    sqi = float(0.4 * sqi_purity + 0.35 * sqi_ac + 0.25 * ibi_valid_frac)

    feats = {
        "hr_bpm": hr_bpm,
        "hr_std_bpm": hr_std,
        "hr_slope_bpm_min": float(np.clip(hr_slope, -60.0, 60.0)),
        "sdnn_ms": float(np.clip(sdnn_ms, 0.0, 250.0)),
        "rmssd_ms": float(np.clip(rmssd_ms, 0.0, 250.0)),
        "pnn50": pnn50,
        "ibi_valid_frac": ibi_valid_frac,
    }
    return feats, sqi


def normalize_ppg_waveform(ppg: np.ndarray) -> np.ndarray:
    """Device-invariant bandpass-filtered, per-window z-scored PPG waveform."""
    x = np.asarray(ppg, dtype=np.float64).reshape(-1)
    x = x - np.mean(x)
    if len(x) > 18:
        x = filtfilt(_B_PPG, _A_PPG, x)
    sd = max(float(np.std(x)), 1e-4)
    return np.clip(x / sd, -8.0, 8.0).astype(np.float32)


def extract_acc_features(acc: np.ndarray, hz: int = ACC_HZ) -> Dict[str, float]:
    a = np.asarray(acc, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or len(a) < hz * 2 or not np.isfinite(a).all():
        return {k: 0.0 for k in _ACC_KEYS}
    dyn = a - np.mean(a, axis=0, keepdims=True)
    dyn_mag = np.linalg.norm(dyn, axis=1)
    jerk = np.linalg.norm(np.diff(a, axis=0), axis=1) * float(hz)

    # Dominant cadence frequency in [0.8, 3.5] Hz (walking/running/cycling)
    nperseg = min(len(dyn_mag), 256)
    freqs, psd = welch(dyn_mag - np.mean(dyn_mag), fs=hz, nperseg=nperseg)
    mask = (freqs >= 0.8) & (freqs <= 3.5)
    total_pow = float(np.sum(psd) + 1e-12)
    if mask.any() and np.max(psd[mask]) > 0:
        cadence_hz = float(freqs[mask][int(np.argmax(psd[mask]))])
        cadence_ratio = float(np.sum(psd[mask]) / total_pow)
    else:
        cadence_hz = 0.0
        cadence_ratio = 0.0

    # Fraction of 1s chunks that are stationary (< 0.03g RMS dynamic acceleration)
    n_sec = len(dyn_mag) // hz
    if n_sec >= 1:
        chunks = dyn_mag[: n_sec * hz].reshape(n_sec, hz)
        rms_1s = np.sqrt(np.mean(chunks ** 2, axis=1))
        still_frac = float(np.mean(rms_1s < 0.035))
    else:
        still_frac = float(np.mean(dyn_mag < 0.035))

    return {
        "acc_dyn_mean_g": float(np.mean(dyn_mag)),
        "acc_dyn_p90_g": float(np.percentile(dyn_mag, 90)),
        "acc_dyn_max_g": float(np.max(dyn_mag)),
        "acc_jerk_mean_g": float(np.mean(jerk)),
        "acc_jerk_p90_g": float(np.percentile(jerk, 90)),
        "acc_cadence_hz": cadence_hz,
        "acc_cadence_ratio": cadence_ratio,
        "acc_still_frac": still_frac,
    }


def extract_eda_features(eda: np.ndarray, hz: int = EDA_HZ) -> Dict[str, float]:
    e = np.asarray(eda, dtype=np.float64).reshape(-1)
    if len(e) < hz * 4 or not np.isfinite(e).all():
        return {k: 0.0 for k in WIFI_EXTRA_FEATURE_NAMES[:7]}
    e = np.maximum(e, 0.0)
    dur_min = len(e) / (float(hz) * 60.0)
    half = len(e) // 2
    slope = float((np.mean(e[half:]) - np.mean(e[:half])) / max(dur_min / 2.0, 1e-3))

    # Tonic/phasic separation via causal-window moving average (8-second kernel)
    k = min(len(e), max(3, int(round(8 * hz)) | 1))
    pad = k // 2
    ep = np.pad(e, (pad, pad), mode="edge")
    kernel = np.ones(k, dtype=np.float64) / float(k)
    tonic = np.convolve(ep, kernel, mode="valid")[: len(e)]
    phasic = np.maximum(e - tonic, 0.0)

    scr_peaks, _ = find_peaks(phasic, distance=max(2, int(1.5 * hz)), prominence=0.025)
    ed = np.diff(e)
    return {
        "eda_log_mean": float(np.log1p(np.mean(e))),
        "eda_std": float(np.std(e)),
        "eda_slope_per_min": float(np.clip(slope, -10.0, 10.0)),
        "eda_phasic_mean": float(np.mean(phasic)),
        "eda_phasic_p90": float(np.percentile(phasic, 90)),
        "eda_scr_peaks_per_min": float(len(scr_peaks) / max(dur_min, 1e-3)),
        "eda_rise_frac": float(np.mean(ed > 0.004)),
    }


def extract_temp_features(temp: np.ndarray, hz: int = TEMP_HZ) -> Dict[str, float]:
    t = np.asarray(temp, dtype=np.float64).reshape(-1)
    if len(t) < hz * 2 or not np.isfinite(t).all():
        return {k: 0.0 for k in WIFI_EXTRA_FEATURE_NAMES[7:]}
    dur_min = len(t) / (float(hz) * 60.0)
    half = len(t) // 2
    slope = float((np.mean(t[half:]) - np.mean(t[:half])) / max(dur_min / 2.0, 1e-3))
    return {
        "temp_mean": float(np.mean(t)),
        "temp_std": float(np.std(t)),
        "temp_slope_per_min": float(np.clip(slope, -5.0, 5.0)),
    }


def extract_window_features(
    ppg: np.ndarray,
    acc: np.ndarray,
    eda: Optional[np.ndarray] = None,
    temp: Optional[np.ndarray] = None,
    mode: str = "ble",
) -> Tuple[np.ndarray, WindowQuality]:
    """Extract ordered feature vector for either 'ble' or 'wifi' intake mode."""
    ppg_f, sqi = extract_ppg_features(ppg, PPG_HZ)
    acc_f = extract_acc_features(acc, ACC_HZ)
    acc_ok = bool(np.isfinite(acc).all() and len(acc) >= ACC_HZ * 2)

    # Autonomic-motion decoupling ratios
    dyn_mean = acc_f["acc_dyn_mean_g"]
    hr_over_motion = (ppg_f["hr_bpm"] - 55.0) / (dyn_mean + 0.03)
    vagal_motion = ppg_f["rmssd_ms"] / (1.0 + 10.0 * dyn_mean)

    merged: Dict[str, float] = {}
    merged.update(ppg_f)
    merged.update(acc_f)
    merged["hr_over_motion"] = float(np.clip(hr_over_motion, -500.0, 4000.0))
    merged["vagal_motion_ratio"] = float(np.clip(vagal_motion, 0.0, 300.0))

    eda_ok = False
    temp_ok = False
    if mode == "wifi":
        if eda is not None:
            merged.update(extract_eda_features(eda, EDA_HZ))
            eda_ok = bool(np.isfinite(eda).all() and len(eda) >= EDA_HZ * 4)
        else:
            merged.update({k: 0.0 for k in WIFI_EXTRA_FEATURE_NAMES[:7]})
        if temp is not None:
            merged.update(extract_temp_features(temp, TEMP_HZ))
            temp_ok = bool(np.isfinite(temp).all() and len(temp) >= TEMP_HZ * 2)
        else:
            merged.update({k: 0.0 for k in WIFI_EXTRA_FEATURE_NAMES[7:]})
        names = ALL_FEATURE_NAMES
    elif mode == "ble":
        names = BLE_FEATURE_NAMES
    else:
        raise ValueError(f"Unknown mode: {mode}")

    vec = np.array([merged[k] for k in names], dtype=np.float32)
    valid = bool(sqi >= 0.12 and acc_ok and np.isfinite(vec).all())
    reason = "ok" if valid else ("low_ppg_sqi" if sqi < 0.12 else "invalid_acc")
    return vec, WindowQuality(
        valid=valid,
        ppg_sqi=sqi,
        acc_valid=acc_ok,
        eda_valid=eda_ok,
        temp_valid=temp_ok,
        reason=reason,
    )
