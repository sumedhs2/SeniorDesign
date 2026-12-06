"""Compare RR features and prospective baseline calibration on VitaStress."""

import argparse
import csv
import io
import json
import math
import statistics as stats
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from stage72_vitastress import (
    CLASSES, WINDOW_SECONDS, covered, features, read_sensor, task_windows,
)


def load(archive_path):
    people = {}
    coverage = Counter()
    with ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        for name in sorted(n for n in names if n.endswith("_annotation.csv")):
            stem = name.removesuffix("_annotation.csv")
            with archive.open(name) as stream:
                windows = task_windows(
                    list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))), []
                )
            if not windows:
                continue
            streams = [
                (stem + "_ppg2_green_6.csv", ("value",)),
                (stem + "_acc.csv", ("accX", "accY", "accZ")),
                (stem + "_rr_interval.csv", ("rr",)),
            ]
            if any(file not in names for file, _ in streams[:2]):
                continue
            try:
                ppg, acc = [read_sensor(archive, file, windows, cols)
                            for file, cols in streams[:2]]
            except ValueError:
                continue
            rr_file, rr_cols = streams[2]
            try:
                rr = read_sensor(archive, rr_file, windows, rr_cols) if rr_file in names else None
            except ValueError:
                rr = None
            rows = []
            for i, ((start, task), pulse, motion) in enumerate(zip(windows, ppg, acc)):
                if not (covered(pulse, start, 64) and covered(motion, start, 32)):
                    continue
                coverage[f"{task}_ppg_acc"] += 1
                # RR observations are sparse. Use median rate and interval dispersion.
                # Successive-difference HRV would require verified consecutive beats.
                beats = [(t, v[0]) for t, v in rr[i] if 300 <= v[0] <= 2000] if rr else []
                extra = (None, None)
                if len(beats) >= 5 and beats[-1][0] - beats[0][0] >= 15:
                    intervals = [v for _, v in beats]
                    extra = (60000 / stats.median(intervals), stats.pstdev(intervals))
                    coverage[f"{task}_with_rr"] += 1
                rows.append((start, task, features(pulse, motion) + extra))
            if rows:
                people[stem.rsplit("/", 1)[-1]] = rows
    return people, coverage


def prepare(people, calibrated):
    cohort = {}
    for subject, rows in people.items():
        baseline = [row for row in rows if row[1] == "baseline"]
        if len(baseline) < 3:
            continue
        # Use only the first 90 seconds of eligible, contiguous baseline.
        reference = baseline[:3]
        if reference[-1][0] - reference[0][0] != 2 * WINDOW_SECONDS:
            continue
        center = tuple(
            stats.mean(observed) if (observed := [x for x in col if x is not None]) else None
            for col in zip(*(row[2] for row in reference))
        )
        end = reference[-1][0] + WINDOW_SECONDS
        cohort[subject] = [
            (task, tuple(x - c if x is not None and c is not None else None
                         for x, c in zip(values, center)) if calibrated else values)
            for start, task, values in rows if start >= end
        ]
    return {subject: rows for subject, rows in cohort.items() if rows}


def predict(training, testing, dimensions):
    # Fit imputation on training participants only. Missing RR falls back to the
    # same neutral feature value regardless of candidate class.
    fill = []
    for col in zip(*(x[:dimensions] for _, x in training)):
        observed = [x for x in col if x is not None]
        fill.append(stats.mean(observed) if observed else 0)

    def vector(values):
        return tuple(default if x is None else x for x, default in zip(values, fill))

    groups = defaultdict(list)
    for task, x in training:
        groups[task if task in CLASSES else "stress"].append(vector(x))
    if any(not groups[label] for label in CLASSES):
        raise ValueError("Training fold lacks one or more classes")
    scales = [stats.pstdev(col) or 1 for col in zip(*(vector(x) for _, x in training))]
    means = {label: tuple(map(stats.mean, zip(*groups[label]))) for label in CLASSES}
    output = []
    for task, x in testing:
        distances = {
            label: sum(((v - m) / s) ** 2
                       for v, m, s in zip(vector(x), means[label], scales))
            for label in CLASSES
        }
        other = min(("baseline", "physical"), key=distances.get)
        output.append((task, other, distances[other] - distances["stress"]))
    return output


def summarize(predictions, threshold):
    confusion = defaultdict(Counter)
    for task, other, score in predictions:
        confusion[task]["stress" if score > threshold else other] += 1
    rates = {
        task: values["stress"] / sum(values.values()) for task, values in confusion.items()
    }
    stress_hits = sum(confusion[task]["stress"] for task in ("cognitive", "speaking"))
    stress_total = sum(sum(confusion[task].values()) for task in ("cognitive", "speaking"))
    return {
        "stress_flag_rate_by_task": rates,
        "balanced_accuracy": stats.mean([
            confusion["baseline"]["baseline"] / sum(confusion["baseline"].values()),
            confusion["physical"]["physical"] / sum(confusion["physical"].values()),
            stress_hits / stress_total,
        ]),
        "predictions_by_task": dict(confusion),
    }


def evaluate(cohort, dimensions, exercise_target):
    zero_threshold = []
    tuned = []
    thresholds = {}
    for outer in cohort:
        training_people = {person: rows for person, rows in cohort.items() if person != outer}
        exercise_scores = []
        for inner, validation in training_people.items():
            training = [row for person, rows in training_people.items()
                        if person != inner for row in rows]
            exercise_scores.extend(score for task, _, score in predict(training, validation, dimensions)
                                   if task == "physical")
        if not exercise_scores:
            raise ValueError("No exercise validation windows for threshold calibration")
        exercise_scores.sort()
        rank = math.ceil((1 - exercise_target) * len(exercise_scores)) - 1
        threshold = max(0, exercise_scores[rank])
        thresholds[outer] = threshold
        training = [row for rows in training_people.values() for row in rows]
        held_out = predict(training, cohort[outer], dimensions)
        zero_threshold.extend(held_out)
        tuned.extend((task, other, score - threshold) for task, other, score in held_out)
    return {
        "default": summarize(zero_threshold, 0),
        "tuned": summarize(tuned, 0),
        "threshold_by_held_out_participant": thresholds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    people, coverage = load(args.archive)
    plain, calibrated = prepare(people, False), prepare(people, True)
    target = 0.15
    report = {
        "rr_coverage": coverage,
        "participants_with_rr_windows": sum(
            any(values[-1] is not None for _, _, values in rows) for rows in people.values()
        ),
        "matched_participants": len(plain),
        "matched_windows_by_task": Counter(task for rows in plain.values() for task, _ in rows),
        "exercise_validation_flag_rate_target": target,
        "models": {
            "ppg_acc": evaluate(plain, 4, target),
            "ppg_acc_rr": evaluate(plain, 6, target),
            "ppg_acc_calibrated": evaluate(calibrated, 4, target),
            "ppg_acc_rr_calibrated": evaluate(calibrated, 6, target),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, result in report["models"].items():
        print(name, {mode: result[mode]["stress_flag_rate_by_task"]
                     for mode in ("default", "tuned")}, flush=True)


if __name__ == "__main__":
    main()
