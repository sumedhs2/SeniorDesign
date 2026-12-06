"""Compare pulse features against the current assistance model on VitaStress."""

import argparse
import json
import math
import statistics as stats
from collections import Counter, defaultdict
from pathlib import Path

from assistance_model import RATE, fit, margin, recordings


def pulse_rate(samples):
    # Removing the local mean reduces slow optical drift. Estimate periodicity
    # from a normalized autocorrelation over a plausible pulse frequency band.
    width = 12
    prefix = [0]
    for sample in samples:
        prefix.append(prefix[-1] + sample)
    detrended = [
        samples[i] - (prefix[i + width + 1] - prefix[i - width]) / (2 * width + 1)
        for i in range(width, len(samples) - width)
    ]
    correlations = {}
    for lag in range(8, 43):
        a, b = detrended[:-lag], detrended[lag:]
        denominator = math.sqrt(sum(x*x for x in a) * sum(x*x for x in b))
        correlations[lag] = sum(x*y for x, y in zip(a, b)) / denominator if denominator else 0
    peaks = [
        lag for lag in range(9, 42)
        if correlations[lag] > correlations[lag-1] and correlations[lag] >= correlations[lag+1]
    ]
    if not peaks:
        return None
    best = max(correlations[lag] for lag in peaks)
    if best < 0.4:
        return None
    lag = next(lag for lag in peaks if correlations[lag] >= 0.9 * best)
    return 60 * RATE / lag


def pulse_features(samples):
    middle = len(samples) // 2
    first, second = pulse_rate(samples[:middle]), pulse_rate(samples[middle:])
    if first is None or second is None or abs(first - second) > 25:
        return None
    return ((first + second) / 2, second - first)


def compare(people, with_pulse):
    totals = defaultdict(Counter)
    participants = sorted(people)
    for i, held in enumerate(participants):
        others = [subject for subject in participants if subject != held]
        # Fixed rotating calibration groups. No test participant informs the
        # pulse imputation, the class centroids, or the operating threshold.
        calibration = {others[(i + offset) % len(others)] for offset in range(5)}
        train = [row for subject in others if subject not in calibration for row in people[subject]]
        observed = [pulse for _, _, pulse in train if pulse is not None]
        fill = tuple(map(stats.median, zip(*observed)))

        def features(values, pulse):
            return values + (pulse if pulse is not None else fill) if with_pulse else values

        model = fit([(task, features(values, pulse)) for task, values, pulse in train])
        exercise = sorted(
            margin(model, features(values, pulse))
            for subject in calibration for task, values, pulse in people[subject]
            if task == "physical"
        )
        threshold = max(0, exercise[math.ceil(0.85 * len(exercise)) - 1])
        for task, values, pulse in people[held]:
            totals[task]["windows"] += 1
            totals[task]["flagged"] += margin(model, features(values, pulse)) > threshold
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    people = defaultdict(list)
    coverage = defaultdict(Counter)
    for subject, task, values, raw in recordings(args.archive):
        pulse = pulse_features(raw["green_ppg"])
        people[subject].append((task, values, pulse))
        coverage[task]["windows"] += 1
        coverage[task]["pulse_estimate"] += pulse is not None
    result = {
        "participants": len(people),
        "exercise_calibration_target": 0.15,
        "coverage": dict(coverage),
        "baseline": compare(people, False),
        "with_pulse": compare(people, True),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
