"""Train and replay a portable, research-only assistance prompt model."""

import argparse
import csv
import io
import json
import math
import statistics as stats
from bisect import bisect_left
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from stage72_vitastress import CLASSES, covered, read_sensor, task_windows


RATE = 25
WINDOW = 30
SIZE = RATE * WINDOW


def vector(ppg, acceleration):
    if len(ppg) != SIZE or len(acceleration) != SIZE:
        raise ValueError("Expected 750 green PPG samples and 750 XYZ samples")
    if any(len(row) != 3 for row in acceleration):
        raise ValueError("Acceleration samples must be XYZ triples")
    if not all(map(math.isfinite, ppg)) or not all(
        math.isfinite(x) for row in acceleration for x in row
    ):
        raise ValueError("Samples must be finite")
    optical_level = abs(stats.median(ppg))
    gravity = stats.median(math.hypot(*row) for row in acceleration)
    if optical_level <= 0 or gravity <= 0 or max(ppg) == min(ppg):
        raise ValueError("Unusable optical or accelerometer signal")
    return (
        stats.pstdev(ppg) / optical_level,
        stats.mean(abs(b - a) for a, b in zip(ppg, ppg[1:])) / optical_level,
        math.hypot(*(stats.pstdev(axis) for axis in zip(*acceleration))) / gravity,
        stats.mean(math.dist(a, b) for a, b in zip(acceleration, acceleration[1:])) / gravity,
    )


def resample(samples, start):
    times = [time for time, _ in samples]
    values = []
    for n in range(SIZE):
        time = start + n / RATE
        right = bisect_left(times, time)
        if right == 0 or right == len(times):
            values.append(samples[min(right, len(times) - 1)][1])
            continue
        left = right - 1
        fraction = (time - times[left]) / (times[right] - times[left])
        values.append(tuple(a + fraction * (b - a)
                            for a, b in zip(samples[left][1], samples[right][1])))
    return values


def recordings(path, selected=None):
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        for name in sorted(n for n in names if n.endswith("_annotation.csv")):
            stem = name.removesuffix("_annotation.csv")
            if selected is not None and stem not in selected:
                continue
            with archive.open(name) as stream:
                windows = task_windows(
                    list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))), []
                )
            ppg, acc = stem + "_ppg2_green_6.csv", stem + "_acc.csv"
            if not windows or not {ppg, acc} <= names:
                continue
            try:
                pulses = read_sensor(archive, ppg, windows, ("value",))
                motions = read_sensor(archive, acc, windows, ("accX", "accY", "accZ"))
            except ValueError:
                continue
            for (start, task), pulse, motion in zip(windows, pulses, motions):
                if not (covered(pulse, start, 64) and covered(motion, start, 32)):
                    continue
                raw = {
                    "sample_rate_hz": RATE,
                    "green_ppg": [row[0] for row in resample(pulse, start)],
                    "acc_xyz": resample(motion, start),
                }
                try:
                    values = vector(raw["green_ppg"], raw["acc_xyz"])
                except ValueError:
                    continue
                yield stem, task, values, raw


def fit(rows):
    scales = [stats.pstdev(col) or 1 for col in zip(*(values for _, values in rows))]
    groups = {
        label: [values for task, values in rows
                if (task if task in CLASSES else "stress") == label]
        for label in CLASSES
    }
    return {
        "schema_version": 1,
        "sample_rate_hz": RATE,
        "window_seconds": WINDOW,
        "scales": scales,
        "centroids": {label: list(map(stats.mean, zip(*samples)))
                      for label, samples in groups.items()},
    }


def margin(model, values):
    distances = {
        label: sum(((v - m) / s) ** 2
                   for v, m, s in zip(values, centroid, model["scales"]))
        for label, centroid in model["centroids"].items()
    }
    return min(distances["baseline"], distances["physical"]) - distances["stress"]


def infer(model, window, profile=None):
    if window["sample_rate_hz"] != RATE:
        raise ValueError("Expected uniformly sampled 25 Hz input")
    values = vector(window["green_ppg"], window["acc_xyz"])
    score = margin(model, values)
    candidate = None
    if profile and all(profile.get(label, {}).get("count", 0) >= 5
                       for label in ("assistance_needed", "ordinary")):
        distance = {
            label: sum(((v - m) / s) ** 2 for v, m, s in zip(
                values, profile[label]["mean"], model["scales"]
            ))
            for label in ("assistance_needed", "ordinary")
        }
        candidate = distance["ordinary"] > distance["assistance_needed"]
    return {
        "possible_episode": score > model["threshold"],
        "score": score,
        "threshold": model["threshold"],
        "experimental_personal_flag": candidate,
    }


def update_profile(profile, window, label):
    if label not in ("assistance_needed", "ordinary"):
        raise ValueError("Expected explicit assistance_needed or ordinary feedback")
    if window["sample_rate_hz"] != RATE:
        raise ValueError("Expected uniformly sampled 25 Hz input")
    values = vector(window["green_ppg"], window["acc_xyz"])
    group = profile.get(label, {"count": 0, "mean": values})
    count = group["count"] + 1
    return {**profile, label: {
        "count": count,
        "mean": [m + (x - m) / count for x, m in zip(values, group["mean"])],
    }}


def train(archive, out):
    participants = {}
    for participant, task, values, _ in recordings(archive):
        participants.setdefault(participant, []).append((task, values))

    # Deterministic, participant-disjoint split. Only calibration participants
    # contribute to the exercise threshold. Test recordings are for replay.
    people = sorted(participants)
    training = [p for i, p in enumerate(people) if i % 5 not in (0, 1)]
    calibration = people[::5]
    testing = people[1::5]
    model = fit([row for p in training for row in participants[p]])
    exercise = sorted(margin(model, values) for p in calibration
                      for task, values in participants[p] if task == "physical")
    model["threshold"] = max(0, exercise[math.ceil(0.85 * len(exercise)) - 1])
    metrics = {}
    for p in testing:
        for task, values in participants[p]:
            counter = metrics.setdefault(task, Counter())
            counter["windows"] += 1
            counter["flagged"] += margin(model, values) > model["threshold"]
    model["validation"] = {
        "source": "VitaStress laboratory tasks",
        "training_participants": len(training),
        "calibration_participants": len(calibration),
        "test_participants": len(testing),
        "test_by_task": metrics,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    replay = {}
    for _, task, values, raw in recordings(archive, set(testing)):
        flag = margin(model, values) > model["threshold"]
        replay.setdefault((task, flag), {"task": task, **raw})
    (out / "replay.json").write_text(json.dumps(list(replay.values())) + "\n", encoding="utf-8")
    print(json.dumps(model["validation"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("archive", type=Path)
    training.add_argument("out", type=Path)
    replay = commands.add_parser("replay")
    replay.add_argument("model", type=Path)
    replay.add_argument("windows", type=Path)
    replay.add_argument("--profile", type=Path)
    feedback = commands.add_parser("feedback")
    feedback.add_argument("profile", type=Path)
    feedback.add_argument("window", type=Path)
    feedback.add_argument("label", choices=("assistance_needed", "ordinary"))
    args = parser.parse_args()
    if args.command == "train":
        train(args.archive, args.out)
    elif args.command == "replay":
        model = json.loads(args.model.read_text(encoding="utf-8"))
        profile = json.loads(args.profile.read_text(encoding="utf-8")) if args.profile else None
        for window in json.loads(args.windows.read_text(encoding="utf-8")):
            print(json.dumps({"task": window.get("task"), **infer(model, window, profile)}))
    else:
        profile = (
            json.loads(args.profile.read_text(encoding="utf-8")) if args.profile.exists() else {}
        )
        window = json.loads(args.window.read_text(encoding="utf-8"))
        updated = update_profile(profile, window, args.label)
        temp = args.profile.with_suffix(args.profile.suffix + ".tmp")
        temp.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.profile)


if __name__ == "__main__":
    main()
