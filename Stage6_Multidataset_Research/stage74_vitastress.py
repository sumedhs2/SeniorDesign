"""Check whether RR availability explains the VitaStress classification gain."""

import argparse
import json
from collections import Counter
from pathlib import Path

from stage73_vitastress import evaluate, load, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    people, coverage = load(args.archive)
    cohort = prepare(people, False)
    availability = {}
    conditioned_rr = {}
    by_task = Counter()
    for participant, rows in cohort.items():
        availability[participant] = []
        conditioned_rr[participant] = []
        for task, values in rows:
            present = int(values[4] is not None)
            by_task[f"{task}_total"] += 1
            by_task[f"{task}_with_rr"] += present
            availability[participant].append((task, values[:4] + (present,)))
            conditioned_rr[participant].append((task, values + (present,)))

    target = 0.15
    report = {
        "participants": len(cohort),
        "coverage_by_task": by_task,
        "full_archive_coverage": coverage,
        "exercise_validation_flag_rate_target": target,
        "models": {
            "ppg_acc": evaluate(cohort, 4, target),
            "ppg_acc_rr_availability": evaluate(availability, 5, target),
            "ppg_acc_rr_values": evaluate(cohort, 6, target),
            "ppg_acc_rr_availability_and_values": evaluate(conditioned_rr, 7, target),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        name: metrics["tuned"]["stress_flag_rate_by_task"]
        for name, metrics in report["models"].items()
    }, indent=2))


if __name__ == "__main__":
    main()
