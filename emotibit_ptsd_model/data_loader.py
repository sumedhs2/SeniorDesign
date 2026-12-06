"""Unified multi-cohort continuous stream loader resampled to EmotiBit native rates.

Target internal sample rates (matching EmotiBit hardware capabilities):
- PPG_GREEN: 25 Hz (BLE & Wi-Fi)
- ACC_XYZ:   25 Hz in units of g (BLE & Wi-Fi)
- EDA:        4 Hz in microsiemens (Wi-Fi; EmotiBit 15 Hz downsamples cleanly to 4 Hz)
- TEMP:       4 Hz in deg C (Wi-Fi; EmotiBit 7.5 Hz downsamples cleanly to 4 Hz)

Labels are harmonized into three operational physiological states:
- "baseline": calm rest, neutral, meditation, amusement, non-stress control tasks
- "physical": aerobic cycling, anaerobic sprints, structured physical activity
- "hyperarousal": cognitive stress, socio-evaluative/speech stress (proxy for
  non-exertion sympathetic hyperarousal; NOT a clinical PTSD label)
"""
from __future__ import annotations

import csv
import io
import json
import pickle
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

PPG_HZ = 25
ACC_HZ = 25
EDA_HZ = 4
TEMP_HZ = 4


@dataclass
class Segment:
    dataset: str
    subject: str
    session_id: str
    state: str          # "baseline", "physical", "hyperarousal"
    subtask: str
    ppg: Optional[np.ndarray]    # [T_25] float32
    acc: Optional[np.ndarray]    # [T_25, 3] float32 in g
    eda: Optional[np.ndarray]    # [T_4] float32 in uS
    temp: Optional[np.ndarray]   # [T_4] float32 in degC
    duration_s: float


def _resample_1d(x: np.ndarray, src_hz: float, dst_hz: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if len(x) < 4:
        return np.array([], dtype=np.float32)
    if abs(src_hz - dst_hz) < 1e-6:
        return x.astype(np.float32)
    up, down = int(round(dst_hz)), int(round(src_hz))
    g = np.gcd(up, down)
    up //= g
    down //= g
    # Pad edges slightly to avoid boundary ringing
    pad = min(len(x) - 1, int(round(src_hz)))
    xp = np.pad(x, (pad, pad), mode="edge")
    y = resample_poly(xp, up, down)
    out_pad = int(round(pad * up / down))
    y = y[out_pad : out_pad + int(round(len(x) * dst_hz / src_hz))]
    return y.astype(np.float32)


def _resample_acc(acc: np.ndarray, src_hz: float, dst_hz: float) -> np.ndarray:
    cols = [_resample_1d(acc[:, c], src_hz, dst_hz) for c in range(3)]
    m = min(len(c) for c in cols)
    return np.stack([c[:m] for c in cols], axis=1).astype(np.float32)


def _trim_segment(
    dataset: str,
    subject: str,
    session_id: str,
    state: str,
    subtask: str,
    ppg: Optional[np.ndarray],
    acc: Optional[np.ndarray],
    eda: Optional[np.ndarray],
    temp: Optional[np.ndarray],
    min_sec: float = 15.0,
) -> Optional[Segment]:
    durs = []
    if ppg is not None:
        if len(ppg) == 0 or not np.isfinite(ppg).all() or np.std(ppg) < 1e-6:
            return None
        durs.append(len(ppg) / PPG_HZ)
    if acc is not None:
        if len(acc) == 0 or not np.isfinite(acc).all():
            return None
        gn = float(np.median(np.linalg.norm(acc, axis=1)))
        if not (0.3 <= gn <= 2.5):
            return None
        durs.append(len(acc) / ACC_HZ)
    if eda is not None:
        if len(eda) == 0 or not np.isfinite(eda).all() or eda.min() < -0.1 or eda.max() > 100.0:
            return None
        durs.append(len(eda) / EDA_HZ)
    if temp is not None:
        if len(temp) == 0 or not np.isfinite(temp).all() or temp.min() < 18.0 or temp.max() > 44.0:
            return None
        durs.append(len(temp) / TEMP_HZ)
    if not durs:
        return None
    dur = float(min(durs))
    if dur < min_sec:
        return None
    n25 = int(dur * PPG_HZ)
    n4 = int(dur * EDA_HZ)
    dur_aligned = min(n25 / PPG_HZ, n4 / EDA_HZ)
    n25 = int(round(dur_aligned * PPG_HZ))
    n4 = int(round(dur_aligned * EDA_HZ))
    return Segment(
        dataset=dataset,
        subject=subject,
        session_id=session_id,
        state=state,
        subtask=subtask,
        ppg=ppg[:n25].astype(np.float32) if ppg is not None else None,
        acc=acc[:n25].astype(np.float32) if acc is not None else None,
        eda=eda[:n4].astype(np.float32) if eda is not None else None,
        temp=temp[:n4].astype(np.float32) if temp is not None else None,
        duration_s=dur_aligned,
    )


def load_wesad(wesad_dir: Path, edge_trim_s: float = 5.0) -> List[Segment]:
    segments: List[Segment] = []
    label_map = {
        1: ("baseline", "baseline"),
        2: ("hyperarousal", "tsst_stress"),
        3: ("baseline", "amusement"),
        4: ("baseline", "meditation"),
    }
    for pkl in sorted(wesad_dir.glob("S*/S*.pkl")):
        subj = f"WESAD:{pkl.parent.name}"
        with pkl.open("rb") as f:
            rec = pickle.load(f, encoding="latin1")
        wrist = rec["signal"]["wrist"]
        bvp = np.asarray(wrist["BVP"], dtype=np.float32).reshape(-1)
        eda = np.asarray(wrist["EDA"], dtype=np.float32).reshape(-1)
        temp = np.asarray(wrist["TEMP"], dtype=np.float32).reshape(-1)
        acc = np.asarray(wrist["ACC"], dtype=np.float32) / 64.0
        lab = np.asarray(rec["label"]).reshape(-1)

        # Find contiguous label runs at 700 Hz
        changes = np.flatnonzero(lab[1:] != lab[:-1]) + 1
        bounds = np.concatenate(([0], changes, [len(lab)]))
        run_idx = 0
        for s_idx, e_idx in zip(bounds[:-1], bounds[1:]):
            code = int(lab[s_idx])
            if code not in label_map:
                continue
            t_start = s_idx / 700.0 + edge_trim_s
            t_end = e_idx / 700.0 - edge_trim_s
            if t_end - t_start < 20.0:
                continue
            state, subtask = label_map[code]
            b_seg = _resample_1d(bvp[int(t_start * 64) : int(t_end * 64)], 64, PPG_HZ)
            a_seg = _resample_acc(acc[int(t_start * 32) : int(t_end * 32)], 32, ACC_HZ)
            e_seg = eda[int(t_start * 4) : int(t_end * 4)]
            t_seg = temp[int(t_start * 4) : int(t_end * 4)]
            seg = _trim_segment(
                "WESAD", subj, f"{subj}_{subtask}_{run_idx}", state, subtask,
                b_seg, a_seg, e_seg, t_seg, min_sec=20.0,
            )
            if seg is not None:
                segments.append(seg)
                run_idx += 1
    return segments


def _read_e4_from_zip(zf: zipfile.ZipFile, folder: str, name: str, max_rows: Optional[int] = None) -> Tuple[float, float, np.ndarray]:
    with zf.open(f"{folder}/{name}.csv") as f:
        first = f.readline().decode("utf-8").strip().split(",")[0]
        rate = float(f.readline().decode("utf-8").strip().split(",")[0])
        try:
            t0 = float(first)
        except ValueError:
            ts = pd.Timestamp(first)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            t0 = ts.timestamp()
        arr = pd.read_csv(f, header=None, nrows=max_rows).to_numpy(dtype=np.float32)
        if name != "ACC":
            arr = arr.reshape(-1)
        else:
            arr = arr / 64.0
    return t0, rate, arr


def load_induced_and_exercise(zip_path: Path, edge_trim_s: float = 5.0) -> List[Segment]:
    segments: List[Segment] = []
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        # Group folders by (protocol, raw_subject_id)
        for proto in ("STRESS", "AEROBIC", "ANAEROBIC"):
            folders = sorted({
                n.rsplit("/", 1)[0]
                for n in names
                if f"/Wearable_Dataset/{proto}/" in n and n.endswith("/EDA.csv")
            })
            for folder in folders:
                raw_sub = folder.split("/")[-1]
                # Skip documented sensor-covered failure f07 in STRESS
                if proto == "STRESS" and raw_sub == "f07":
                    continue
                base_sub = raw_sub.split("_")[0]
                subj = f"INDUCED:{base_sub}"
                # Handle documented S02 duplicate rows in STRESS
                max_rows = None
                if proto == "STRESS" and raw_sub == "S02":
                    max_rows = {"BVP": 99090, "EDA": 6194, "TEMP": 6194, "ACC": 49544}
                try:
                    t_b, r_b, bvp = _read_e4_from_zip(zf, folder, "BVP", None if max_rows is None else max_rows["BVP"])
                    t_e, r_e, eda = _read_e4_from_zip(zf, folder, "EDA", None if max_rows is None else max_rows["EDA"])
                    t_t, r_t, temp = _read_e4_from_zip(zf, folder, "TEMP", None if max_rows is None else max_rows["TEMP"])
                    t_a, r_a, acc = _read_e4_from_zip(zf, folder, "ACC", None if max_rows is None else max_rows["ACC"])
                except Exception:
                    continue

                tname = f"{folder}/tags.csv"
                tags: List[float] = []
                if tname in names:
                    for line in zf.read(tname).decode("utf-8", errors="replace").splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        ts = pd.Timestamp(line)
                        if ts.tzinfo is None:
                            ts = ts.tz_localize("UTC")
                        tags.append(ts.timestamp() - t_b)

                total_dur = min(len(bvp) / r_b, len(eda) / r_e, len(temp) / r_t, len(acc) / r_a)
                intervals: List[Tuple[float, float, str, str]] = []
                if proto == "STRESS":
                    if raw_sub.startswith("S") and len(tags) >= 13:
                        intervals = [
                            (tags[1], tags[2], "baseline", "baseline"),
                            (tags[2], tags[3], "hyperarousal", "stroop"),
                            (tags[3], tags[4], "baseline", "first_rest"),
                            (tags[4], tags[5], "hyperarousal", "tmct"),
                            (tags[5], tags[6], "baseline", "second_rest"),
                            (tags[7], tags[8], "hyperarousal", "real_opinion"),
                            (tags[9], tags[10], "hyperarousal", "opposite_opinion"),
                            (tags[11], tags[12], "hyperarousal", "subtract"),
                        ]
                    elif raw_sub.startswith("f") and len(tags) >= 9:
                        intervals = [
                            (tags[0], tags[1], "baseline", "baseline"),
                            (tags[1], tags[2], "hyperarousal", "tmct"),
                            (tags[2], tags[3], "baseline", "first_rest"),
                            (tags[3], tags[4], "hyperarousal", "real_opinion"),
                            (tags[4], tags[5], "hyperarousal", "opposite_opinion"),
                            (tags[5], tags[6], "baseline", "second_rest"),
                            (tags[7], tags[8], "hyperarousal", "subtract"),
                        ]
                elif proto == "AEROBIC":
                    # Pre-exercise quiet baseline (if stationary) + active cycling between tags[0]..tags[-1]
                    if len(tags) >= 2:
                        if tags[0] > 40:
                            pre_acc = acc[int(10 * r_a) : int((tags[0] - 5) * r_a)]
                            if len(pre_acc) > 32:
                                dyn = float(np.mean(np.linalg.norm(pre_acc - pre_acc.mean(0, keepdims=True), axis=1)))
                                if dyn < 0.06:
                                    intervals.append((10.0, tags[0] - 5.0, "baseline", "pre_aerobic_rest"))
                        intervals.append((tags[0], tags[-1], "physical", "aerobic_cycling"))
                elif proto == "ANAEROBIC":
                    if len(tags) >= 2:
                        if tags[0] > 40:
                            pre_acc = acc[int(10 * r_a) : int((tags[0] - 5) * r_a)]
                            if len(pre_acc) > 32:
                                dyn = float(np.mean(np.linalg.norm(pre_acc - pre_acc.mean(0, keepdims=True), axis=1)))
                                if dyn < 0.06:
                                    intervals.append((10.0, tags[0] - 5.0, "baseline", "pre_anaerobic_rest"))
                        # Sprints are short bursts (20-60s) between consecutive tags; label full sprint bout block
                        for k in range(len(tags) - 1):
                            dt = tags[k + 1] - tags[k]
                            if 18.0 <= dt <= 65.0:
                                intervals.append((tags[k], tags[k + 1], "physical", "anaerobic_sprint"))

                for idx_seg, (a_s, b_s, state, subtask) in enumerate(intervals):
                    # Apply mild edge trim for longer intervals
                    trim = edge_trim_s if (b_s - a_s) >= 45.0 else 1.0
                    s0 = max(0.0, a_s + trim)
                    s1 = min(total_dur, b_s - trim)
                    if s1 - s0 < 18.0:
                        continue
                    b_seg = _resample_1d(bvp[int(s0 * r_b) : int(s1 * r_b)], r_b, PPG_HZ)
                    a_seg = _resample_acc(acc[int(s0 * r_a) : int(s1 * r_a)], r_a, ACC_HZ)
                    e_seg = eda[int(s0 * r_e) : int(s1 * r_e)]
                    t_seg = temp[int(s0 * r_t) : int(s1 * r_t)]
                    seg = _trim_segment(
                        "INDUCED", subj, f"INDUCED_{proto}_{raw_sub}_{subtask}_{idx_seg}",
                        state, subtask, b_seg, a_seg, e_seg, t_seg, min_sec=18.0,
                    )
                    if seg is not None:
                        segments.append(seg)
    return segments


def load_catsa(zip_path: Path, edge_trim_s: float = 5.0) -> List[Segment]:
    segments: List[Segment] = []
    task_map = {
        "Baseline": ("baseline", "baseline"),
        "Logic": ("hyperarousal", "logic"),
        "Stroop": ("hyperarousal", "stroop"),
        "Sudoku": ("hyperarousal", "sudoku"),
    }
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        subs = sorted({n.split("/")[1] for n in names if n.startswith("CATSA/Sub") and n.endswith("/BVP.csv")})
        for raw_sub in subs:
            subj = f"CATSA:{raw_sub}"
            for task_dir, (state, subtask) in task_map.items():
                prefix = f"CATSA/{raw_sub}/{task_dir}"
                req = [f"{prefix}/{c}.csv" for c in ("BVP", "EDA", "TEMP", "ACC")]
                if not all(r in names for r in req):
                    continue
                try:
                    bvp = pd.read_csv(zf.open(f"{prefix}/BVP.csv")).to_numpy(dtype=np.float32).reshape(-1)
                    eda = pd.read_csv(zf.open(f"{prefix}/EDA.csv")).to_numpy(dtype=np.float32).reshape(-1)
                    temp = pd.read_csv(zf.open(f"{prefix}/TEMP.csv")).to_numpy(dtype=np.float32).reshape(-1)
                    acc = pd.read_csv(zf.open(f"{prefix}/ACC.csv")).to_numpy(dtype=np.float32) / 64.0
                except Exception:
                    continue
                dur = min(len(bvp) / 64.0, len(eda) / 4.0, len(temp) / 4.0, len(acc) / 32.0)
                s0, s1 = edge_trim_s, dur - edge_trim_s
                if s1 - s0 < 20.0:
                    continue
                b_seg = _resample_1d(bvp[int(s0 * 64) : int(s1 * 64)], 64, PPG_HZ)
                a_seg = _resample_acc(acc[int(s0 * 32) : int(s1 * 32)], 32, ACC_HZ)
                e_seg = eda[int(s0 * 4) : int(s1 * 4)]
                t_seg = temp[int(s0 * 4) : int(s1 * 4)]
                seg = _trim_segment(
                    "CATSA", subj, f"{subj}_{subtask}", state, subtask,
                    b_seg, a_seg, e_seg, t_seg, min_sec=20.0,
                )
                if seg is not None:
                    segments.append(seg)
    return segments


def _parse_iso(val: str) -> float:
    ts = pd.Timestamp(val)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.timestamp()


def load_vitastress(zip_path: Path, edge_trim_s: float = 5.0) -> List[Segment]:
    segments: List[Segment] = []
    boundaries = {
        "baseline": (("Baseline Start (Start of Experiment)",), ("Baseline Stop",)),
        "physical": (("Physical: Start", "Physical Start"), ("Physical: Stop",)),
        "cognitive": (("Cognitive: Start",), ("Cognitive: Stop", "Cognitive Stop")),
        "speaking": (("Public Speaking Start",), ("Public Speaking Stop",)),
    }
    state_map = {
        "baseline": ("baseline", "baseline"),
        "physical": ("physical", "physical"),
        "cognitive": ("hyperarousal", "cognitive"),
        "speaking": ("hyperarousal", "speaking"),
    }
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        ann_files = sorted(n for n in names if n.endswith("_annotation.csv"))
        for ann_path in ann_files:
            stem = ann_path.removesuffix("_annotation.csv")
            raw_sub = stem.rsplit("/", 1)[-1]
            subj = f"VITASTRESS:{raw_sub}"
            ppg_path = stem + "_ppg2_green_6.csv"
            acc_path = stem + "_acc.csv"
            temp_path = stem + "_temperature.csv"
            if not ({ppg_path, acc_path} <= names):
                continue
            ann_df = pd.read_csv(zf.open(ann_path)).dropna(subset=["timestamp", "Button Name"])
            intervals = []
            for task, (starts, stops) in boundaries.items():
                s_rows = ann_df[ann_df["Button Name"].isin(starts)]["timestamp"].tolist()
                e_rows = ann_df[ann_df["Button Name"].isin(stops)]["timestamp"].tolist()
                if len(s_rows) != 1 or len(e_rows) != 1:
                    continue
                try:
                    t0, t1 = _parse_iso(s_rows[0]), _parse_iso(e_rows[0])
                except Exception:
                    continue
                if t1 <= t0 or (task == "baseline" and t1 - t0 > 950):
                    continue
                intervals.append((t0 + edge_trim_s, t1 - edge_trim_s, task))
            if not intervals:
                continue

            ppg_df = pd.read_csv(zf.open(ppg_path), usecols=["date", "value"])
            acc_df = pd.read_csv(zf.open(acc_path), usecols=["date", "accX", "accY", "accZ"])
            ppg_t = pd.to_datetime(ppg_df["date"], format="ISO8601", utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy() / 1e9
            ppg_v = ppg_df["value"].to_numpy(dtype=np.float64)
            acc_t = pd.to_datetime(acc_df["date"], format="ISO8601", utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy() / 1e9
            acc_v = acc_df[["accX", "accY", "accZ"]].to_numpy(dtype=np.float64)
            # Calibrate VitaStress ACC count unit (~512 counts per 1g)
            g_scale = float(np.median(np.linalg.norm(acc_v, axis=1)))
            if 400.0 <= g_scale <= 650.0:
                acc_v = acc_v / 512.0
            else:
                acc_v = acc_v / max(g_scale, 1.0)

            temp_t = temp_v = None
            if temp_path in names:
                tdf = pd.read_csv(zf.open(temp_path))
                col = "temp_sk1" if "temp_sk1" in tdf.columns else ("skin_temp" if "skin_temp" in tdf.columns else None)
                if col is not None and "date" in tdf.columns:
                    temp_t = pd.to_datetime(tdf["date"], format="ISO8601", utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy() / 1e9
                    temp_v = tdf[col].to_numpy(dtype=np.float64)

            for t0, t1, task in intervals:
                if t1 - t0 < 20.0:
                    continue
                # Interpolate onto uniform 25 Hz (PPG/ACC) and 4 Hz (TEMP) grids
                pm = (ppg_t >= t0) & (ppg_t <= t1)
                am = (acc_t >= t0) & (acc_t <= t1)
                if pm.sum() < 0.7 * 64 * (t1 - t0) or am.sum() < 0.7 * 32 * (t1 - t0):
                    continue
                if np.max(np.diff(ppg_t[pm])) > 1.0 or np.max(np.diff(acc_t[am])) > 1.0:
                    continue
                dur = t1 - t0
                grid25 = np.arange(0, int(dur * PPG_HZ)) / PPG_HZ + t0
                ppg_25 = np.interp(grid25, ppg_t[pm], ppg_v[pm]).astype(np.float32)
                acc_25 = np.stack([np.interp(grid25, acc_t[am], acc_v[am, c]) for c in range(3)], axis=1).astype(np.float32)
                temp_4 = None
                if temp_t is not None:
                    tm = (temp_t >= t0 - 2.0) & (temp_t <= t1 + 2.0)
                    if tm.sum() >= 5:
                        grid4 = np.arange(0, int(dur * TEMP_HZ)) / TEMP_HZ + t0
                        temp_4 = np.interp(grid4, temp_t[tm], temp_v[tm]).astype(np.float32)
                state, subtask = state_map[task]
                seg = _trim_segment(
                    "VITASTRESS", subj, f"{subj}_{subtask}", state, subtask,
                    ppg_25, acc_25, None, temp_4, min_sec=20.0,
                )
                if seg is not None:
                    segments.append(seg)
    return segments


def load_ubfc_phys(ubfc_dir: Path, edge_trim_s: float = 5.0) -> List[Segment]:
    segments: List[Segment] = []
    for folder in sorted(ubfc_dir.glob("s*")):
        if not folder.is_dir():
            continue
        info_file = folder / f"info_{folder.name}.txt"
        group = "unknown"
        if info_file.is_file():
            lines = [x.strip() for x in info_file.read_text().splitlines() if x.strip()]
            if len(lines) >= 3:
                group = lines[2].lower()
        subj = f"UBFC:{folder.name}"
        for task_num in (1, 2, 3):
            bfile = folder / f"bvp_{folder.name}_T{task_num}.csv"
            efile = folder / f"eda_{folder.name}_T{task_num}.csv"
            if not (bfile.is_file() and efile.is_file()):
                continue
            try:
                bvp = np.loadtxt(bfile, delimiter=",", dtype=np.float32).reshape(-1)
                eda = np.loadtxt(efile, delimiter=",", dtype=np.float32).reshape(-1)
            except Exception:
                continue
            dur = min(len(bvp) / 64.0, len(eda) / 4.0)
            if abs(len(bvp) / 64.0 - len(eda) / 4.0) > 4.0 or dur < 30.0:
                continue
            if task_num == 1:
                state, subtask = "baseline", "rest_T1"
            elif group == "test":
                state = "hyperarousal"
                subtask = "speech_stress_T2" if task_num == 2 else "math_stress_T3"
            elif group == "ctrl":
                state = "baseline"
                subtask = "ctrl_speech_T2" if task_num == 2 else "ctrl_math_T3"
            else:
                continue
            s0, s1 = edge_trim_s, dur - edge_trim_s
            b_seg = _resample_1d(bvp[int(s0 * 64) : int(s1 * 64)], 64, PPG_HZ)
            e_seg = eda[int(s0 * 4) : int(s1 * 4)]
            seg = _trim_segment(
                "UBFC_PHYS", subj, f"{subj}_T{task_num}", state, subtask,
                b_seg, None, e_seg, None, min_sec=20.0,
            )
            if seg is not None:
                segments.append(seg)
    return segments


def load_all_cohorts(root: Path = Path("/home/sumedhs/SeniorDesign")) -> List[Segment]:
    segs: List[Segment] = []
    segs.extend(load_wesad(root / "WESAD"))
    segs.extend(load_induced_and_exercise(root / "Stage6_Multidataset_Research/data/datasets/wearable-device-dataset-1.0.1.zip"))
    segs.extend(load_catsa(root / "Stage6_Multidataset_Research/downloads/catsa/CATSA.zip"))
    segs.extend(load_vitastress(root / "Stage6_Multidataset_Research/downloads/vitastress/VitaStress-v1.1.zip"))
    segs.extend(load_ubfc_phys(root / "datasets/raw/ubfc_phys"))
    return segs


def save_cache(segs: List[Segment], cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    meta = []
    for idx, s in enumerate(segs):
        entry = {
            "idx": idx,
            "dataset": s.dataset,
            "subject": s.subject,
            "session_id": s.session_id,
            "state": s.state,
            "subtask": s.subtask,
            "duration_s": s.duration_s,
            "has_ppg": s.ppg is not None,
            "has_acc": s.acc is not None,
            "has_eda": s.eda is not None,
            "has_temp": s.temp is not None,
        }
        if s.ppg is not None:
            arrays[f"ppg_{idx}"] = s.ppg
        if s.acc is not None:
            arrays[f"acc_{idx}"] = s.acc
        if s.eda is not None:
            arrays[f"eda_{idx}"] = s.eda
        if s.temp is not None:
            arrays[f"temp_{idx}"] = s.temp
        meta.append(entry)
    np.savez_compressed(cache_dir / "segments.npz", **arrays)
    (cache_dir / "segments_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_cache(cache_dir: Path) -> List[Segment]:
    meta = json.loads((cache_dir / "segments_meta.json").read_text(encoding="utf-8"))
    with np.load(cache_dir / "segments.npz", allow_pickle=False) as z:
        out: List[Segment] = []
        for entry in meta:
            i = entry["idx"]
            out.append(Segment(
                dataset=entry["dataset"],
                subject=entry["subject"],
                session_id=entry["session_id"],
                state=entry["state"],
                subtask=entry["subtask"],
                ppg=z[f"ppg_{i}"] if entry["has_ppg"] else None,
                acc=z[f"acc_{i}"] if entry["has_acc"] else None,
                eda=z[f"eda_{i}"] if entry["has_eda"] else None,
                temp=z[f"temp_{i}"] if entry["has_temp"] else None,
                duration_s=float(entry["duration_s"]),
            ))
    return out


if __name__ == "__main__":
    all_segs = load_all_cohorts()
    save_cache(all_segs, Path("/home/sumedhs/SeniorDesign/emotibit_ptsd_model/cache"))
    from collections import Counter, defaultdict
    by_ds = defaultdict(lambda: Counter())
    dur_ds = defaultdict(float)
    subj_ds = defaultdict(set)
    for s in all_segs:
        by_ds[s.dataset][s.state] += 1
        dur_ds[f"{s.dataset}:{s.state}"] += s.duration_s
        subj_ds[s.dataset].add(s.subject)
    print(f"Total continuous segments: {len(all_segs)}")
    for ds in sorted(by_ds):
        print(f"  {ds} ({len(subj_ds[ds])} subjects): {dict(by_ds[ds])} | mins={ {k.split(':')[1]: round(v/60, 1) for k,v in dur_ds.items() if k.startswith(ds+':')} }")
