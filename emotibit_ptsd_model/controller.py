"""Stateful causal inference controller for real-time EmotiBit -> Android -> Dog Vest.

Enforces:
1. Signal Quality Gate (PPG SQI, valid ACC, no stale/dropout gaps > 3s)
2. Causal Subject Resting-Baseline EMA (updates slowly ONLY during calm, still baseline)
3. Physical-Exertion Suppression Gate (prevents exercise / brisk locomotion false alerts)
4. Hysteresis & Persistence (k consecutive elevated windows + cooldown timer)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional

import numpy as np

from emotibit_ptsd_model.features import BLE_FEATURE_NAMES, extract_window_features, normalize_ppg_waveform

_ACC_DYN_IDX = BLE_FEATURE_NAMES.index("acc_dyn_mean_g")
_HR_IDX = BLE_FEATURE_NAMES.index("hr_bpm")


@dataclass
class ControllerConfig:
    mode: str = "ble"               # "ble" or "wifi"
    window_s: int = 20
    stride_s: int = 5
    min_ppg_sqi: float = 0.45
    hyper_threshold: float = 0.67
    confirm_count: int = 2          # consecutive elevated strides (2 * 5s = 10s max confirm)
    cooldown_s: float = 60.0        # minimum gap between vest cue triggers
    baseline_ema_alpha: float = 0.02
    still_acc_thresh_g: float = 0.045
    max_gap_s: float = 3.0


@dataclass
class InferenceResult:
    timestamp_s: float
    state: str                      # INVALID_SIGNAL | BASELINE | PHYSICAL_ACTIVITY | ELEVATED_AROUSAL
    trigger_vest: bool
    probs: Dict[str, float]
    ppg_sqi: float
    acc_dyn_mean_g: float
    hr_bpm: float
    consecutive_elevated: int
    reason: str


class AutonomicAlertController:
    """Wraps a calibrated 3-class model with causal baseline tracking & safety gates."""

    def __init__(self, predict_fn, config: ControllerConfig, initial_baseline: Optional[np.ndarray] = None):
        self.predict_fn = predict_fn
        self.cfg = config
        self.baseline_ref: Optional[np.ndarray] = (
            initial_baseline.astype(np.float32).copy() if initial_baseline is not None else None
        )
        self.warmup_vecs: list[np.ndarray] = []
        self.consec_hyper: int = 0
        self.last_trigger_t: float = -1e9
        self.prob_history: Deque[np.ndarray] = deque(maxlen=4)

    def step(
        self,
        timestamp_s: float,
        ppg: Optional[np.ndarray],
        acc: Optional[np.ndarray],
        eda: Optional[np.ndarray] = None,
        temp: Optional[np.ndarray] = None,
        packet_gap_s: float = 0.0,
    ) -> InferenceResult:
        if ppg is None or acc is None or packet_gap_s > self.cfg.max_gap_s:
            self.consec_hyper = 0
            return InferenceResult(
                timestamp_s=timestamp_s,
                state="INVALID_SIGNAL",
                trigger_vest=False,
                probs={"baseline": 0.0, "physical": 0.0, "hyperarousal": 0.0},
                ppg_sqi=0.0,
                acc_dyn_mean_g=0.0,
                hr_bpm=0.0,
                consecutive_elevated=0,
                reason="packet_gap_or_missing" if packet_gap_s > self.cfg.max_gap_s else "missing_sensors",
            )

        vec, qual = extract_window_features(ppg, acc, eda, temp, mode=self.cfg.mode)
        hr_bpm = float(vec[_HR_IDX])
        acc_dyn = float(vec[_ACC_DYN_IDX])

        if not qual.valid or qual.ppg_sqi < self.cfg.min_ppg_sqi:
            self.consec_hyper = 0
            return InferenceResult(
                timestamp_s=timestamp_s,
                state="INVALID_SIGNAL",
                trigger_vest=False,
                probs={"baseline": 0.0, "physical": 0.0, "hyperarousal": 0.0},
                ppg_sqi=qual.ppg_sqi,
                acc_dyn_mean_g=acc_dyn,
                hr_bpm=hr_bpm,
                consecutive_elevated=0,
                reason=f"low_sqi ({qual.ppg_sqi:.2f})",
            )

        # Initialize causal resting baseline from first calm low-motion windows if not pre-calibrated
        if self.baseline_ref is None:
            if acc_dyn < self.cfg.still_acc_thresh_g * 1.5:
                self.warmup_vecs.append(vec)
            elif len(self.warmup_vecs) == 0:
                self.warmup_vecs.append(vec)
            self.baseline_ref = np.median(np.stack(self.warmup_vecs, axis=0), axis=0).astype(np.float32)

        delta = vec - self.baseline_ref
        x_cal = np.concatenate([vec, delta], axis=0)[None, :]

        # Build raw tensors if predict_fn accepts raw waveforms
        p_norm = normalize_ppg_waveform(ppg)[None, None, :]
        a_raw = np.clip(np.asarray(acc, dtype=np.float32), -8.0, 8.0).T[None, :, :]
        if self.cfg.mode == "wifi":
            e_raw = np.log1p(np.maximum(np.asarray(eda, dtype=np.float32), 0.0))[None, None, :] if eda is not None else np.zeros((1, 1, self.cfg.window_s * 4), dtype=np.float32)
            t_raw = ((np.asarray(temp, dtype=np.float32) - 33.0) / 8.0)[None, None, :] if temp is not None else np.zeros((1, 1, self.cfg.window_s * 4), dtype=np.float32)
            probs_arr = self.predict_fn(x_cal, p_norm, a_raw, e_raw, t_raw)[0]
        else:
            probs_arr = self.predict_fn(x_cal, p_norm, a_raw)[0]

        probs = {
            "baseline": float(probs_arr[0]),
            "physical": float(probs_arr[1]),
            "hyperarousal": float(probs_arr[2]),
        }

        # State decision with explicit physical activity protection
        if probs["physical"] >= max(probs["baseline"], probs["hyperarousal"]) or (
            acc_dyn >= 0.14 and probs["physical"] >= 0.15
        ):
            state = "PHYSICAL_ACTIVITY"
            self.consec_hyper = 0
            reason = "physical_exertion_detected"
        elif probs["hyperarousal"] >= self.cfg.hyper_threshold and probs["hyperarousal"] > probs["baseline"]:
            state = "ELEVATED_AROUSAL"
            self.consec_hyper += 1
            reason = "autonomic_hyperarousal"
        else:
            state = "BASELINE"
            self.consec_hyper = 0
            reason = "calm_baseline"
            # Causal slow adaptation of resting baseline ONLY during confirmed calm & still baseline
            if acc_dyn < self.cfg.still_acc_thresh_g and qual.ppg_sqi >= 0.40:
                a = self.cfg.baseline_ema_alpha
                self.baseline_ref = ((1.0 - a) * self.baseline_ref + a * vec).astype(np.float32)

        trigger = False
        if (
            state == "ELEVATED_AROUSAL"
            and self.consec_hyper >= self.cfg.confirm_count
            and (timestamp_s - self.last_trigger_t) >= self.cfg.cooldown_s
        ):
            trigger = True
            self.last_trigger_t = timestamp_s
            reason = "vest_cue_triggered"

        return InferenceResult(
            timestamp_s=timestamp_s,
            state=state,
            trigger_vest=trigger,
            probs=probs,
            ppg_sqi=qual.ppg_sqi,
            acc_dyn_mean_g=acc_dyn,
            hr_bpm=hr_bpm,
            consecutive_elevated=self.consec_hyper,
            reason=reason,
        )
