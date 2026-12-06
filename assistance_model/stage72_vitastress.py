"""VitaStress task classification with leave-one-participant-out evaluation."""

import argparse
import csv
import io
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile


BOUNDARIES = {
    "baseline": (("Baseline Start (Start of Experiment)",), ("Baseline Stop",)),
    "physical": (("Physical: Start", "Physical Start"), ("Physical: Stop",)),
    "cognitive": (("Cognitive: Start",), ("Cognitive: Stop", "Cognitive Stop")),
    "speaking": (("Public Speaking Start",), ("Public Speaking Stop",)),
}
CLASSES = ("baseline", "physical", "stress")
WINDOW_SECONDS = 30
EDGE_SECONDS = 10


def timestamp(value):
    date = datetime.fromisoformat(value)
    if date.tzinfo is None:
        raise ValueError("Expected a timezone-aware timestamp")
    return date.timestamp()


def task_windows(annotations, issues):
    intervals = []
    for task, (start_names, stop_names) in BOUNDARIES.items():
        starts = [row["timestamp"] for row in annotations if row["Button Name"] in start_names]
        stops = [row["timestamp"] for row in annotations if row["Button Name"] in stop_names]
        try:
            if len(starts) != 1 or len(stops) != 1:
                raise ValueError("ambiguous boundary")
            start, stop = timestamp(starts[0]), timestamp(stops[0])
            if stop <= start:
                raise ValueError("reversed boundary")
            if task == "baseline" and stop - start > 900:
                raise ValueError("baseline exceeds 15-minute audit limit")
        except ValueError as error:
            issues.append(f"{task}: {error}")
            continue
        intervals.append((start, stop, task))

    windows = []
    for start, stop, task in sorted(intervals):
        if any(other != task and start < end and begin < stop
               for begin, end, other in intervals):
            issues.append(f"{task}: overlapping task interval")
            continue
        start += EDGE_SECONDS
        count = max(0, int((stop - EDGE_SECONDS - start) // WINDOW_SECONDS))
        windows.extend((start + i * WINDOW_SECONDS, task) for i in range(count))
    return windows


def read_sensor(archive, name, windows, columns):
    samples = [[] for _ in windows]
    index = 0
    previous = float("-inf")
    with archive.open(name) as stream:
        for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
            try:
                time = timestamp(row["date"])
            except ValueError:
                continue
            if time < previous:
                raise ValueError(f"Out-of-order timestamps in {name}")
            previous = time
            while index < len(windows) and time >= windows[index][0] + WINDOW_SECONDS:
                index += 1
            if index == len(windows):
                break
            if time < windows[index][0]:
                continue
            try:
                values = tuple(float(row[column]) for column in columns)
            except (TypeError, ValueError):
                continue
            if all(map(math.isfinite, values)) and (
                not samples[index] or time > samples[index][-1][0]
            ):
                samples[index].append((time, values))
    return samples


def covered(samples, start, nominal_hz):
    if len(samples) < 0.7 * nominal_hz * WINDOW_SECONDS:
        return False
    times = [time for time, _ in samples]
    gaps = (b - a for a, b in zip(times, times[1:]))
    return max(times[0] - start, start + WINDOW_SECONDS - times[-1], max(gaps)) <= 1


def features(ppg, acc):
    pulse = [values[0] for _, values in ppg]
    # Optical DC level varies with fit and gain. Use relative variation.
    level = max(abs(statistics.median(pulse)), 1)
    pulse_steps = [abs(b - a) for a, b in zip(pulse, pulse[1:])]
    axes = list(zip(*(values for _, values in acc)))
    axis_sds = [statistics.pstdev(axis) for axis in axes]
    movement = [
        math.dist(a, b) for (_, a), (_, b) in zip(acc, acc[1:])
    ]
    return (
        statistics.pstdev(pulse) / level,
        statistics.mean(pulse_steps) / level,
        math.hypot(*axis_sds),
        statistics.mean(movement),
    )


def extract(archive_path):
    rows = []
    audit = {}
    with ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        for annotation in sorted(name for name in names if name.endswith("_annotation.csv")):
            stem = annotation.removesuffix("_annotation.csv")
            subject = stem.rsplit("/", 1)[-1]
            issues = []
            with archive.open(annotation) as stream:
                windows = task_windows(
                    list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))),
                    issues,
                )
            retained = Counter()
            ppg_name = stem + "_ppg2_green_6.csv"
            acc_name = stem + "_acc.csv"
            if windows and {ppg_name, acc_name} <= names:
                try:
                    ppg = read_sensor(archive, ppg_name, windows, ("value",))
                    acc = read_sensor(archive, acc_name, windows, ("accX", "accY", "accZ"))
                except ValueError as error:
                    issues.append(str(error))
                else:
                    for (start, task), pulse, motion in zip(windows, ppg, acc):
                        if covered(pulse, start, 64) and covered(motion, start, 32):
                            label = "stress" if task in ("cognitive", "speaking") else task
                            rows.append((subject, task, label, features(pulse, motion)))
                            retained[task] += 1
            elif windows:
                issues.append("missing green PPG or accelerometer")
            audit[subject] = {
                "candidate_windows": dict(Counter(task for _, task in windows)),
                "retained_windows": dict(retained),
                "issues": issues,
            }
    return rows, audit


def evaluate(rows, feature_indices):
    by_subject = defaultdict(list)
    for subject, task, label, values in rows:
        by_subject[subject].append((task, label, tuple(values[i] for i in feature_indices)))
    if len(by_subject) < 2:
        raise ValueError("At least two participants with usable windows are required")

    confusion = {label: Counter() for label in CLASSES}
    task_predictions = defaultdict(Counter)
    for held_out, held_rows in by_subject.items():
        training = [
            (label, values)
            for subject, subject_rows in by_subject.items() if subject != held_out
            for _, label, values in subject_rows
        ]
        scales = [statistics.pstdev(col) or 1 for col in zip(*(x for _, x in training))]
        centroids = {}
        for label in CLASSES:
            samples = [x for y, x in training if y == label]
            if not samples:
                raise ValueError(f"Fold lacks training examples for {label}")
            centroids[label] = tuple(statistics.mean(col) for col in zip(*samples))
        for task, label, values in held_rows:
            prediction = min(
                CLASSES,
                key=lambda candidate: sum(
                    ((x - center) / scale) ** 2
                    for x, center, scale in zip(values, centroids[candidate], scales)
                ),
            )
            confusion[label][prediction] += 1
            task_predictions[task][prediction] += 1
    recall = {
        label: confusion[label][label] / sum(confusion[label].values()) for label in CLASSES
    }
    return {
        "balanced_accuracy": statistics.mean(recall.values()),
        "recall": recall,
        "confusion": confusion,
        "predictions_by_task": dict(task_predictions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, audit = extract(args.archive)
    report = {
        "participants": len({subject for subject, *_ in rows}),
        "windows_by_task": dict(Counter(task for _, task, *_ in rows)),
        "participant_audit": audit,
        "models": {},
    }
    for model, indices in {"ppg_and_acc": (0, 1, 2, 3), "ppg": (0, 1), "acc": (2, 3)}.items():
        try:
            report["models"][model] = evaluate(rows, indices)
        except ValueError as error:
            report["models"][model] = {"error": str(error)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: val for key, val in report.items() if key != "participant_audit"}, indent=2))
    return int(any("error" in model for model in report["models"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
