"""Recalculate Table 2 from counts and per-call times using the standard library."""

import csv
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(filename):
    with (HERE / filename).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f1(row, phase):
    hits, event, noise = (
        int(row[phase + "_" + key]) for key in ("hits", "event_reports", "noise_reports")
    )
    if not (0 <= hits <= event <= 5000 and 0 <= noise <= 5000):
        raise ValueError(row)
    return 200 * hits / (5000 + event + noise)


def main():
    counts = read("table2_counts.csv")
    times = read("table2_ms.csv")
    if len(counts) != 7 or len(times) != 1000 or set(times[0]) != {r["model"] for r in counts}:
        raise ValueError("Expected seven models and 1,000 timings for each model.")
    print(f"{'Model':<23} {'Parameters':>10} {'P (%)':>8} {'S (%)':>8} {'ms':>8}")
    for row in counts:
        name = row["model"]
        values = [float(t[name]) for t in times]
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError(name)
        print(
            f"{name:<23} {int(row['parameters']):>10,} "
            f"{f1(row, 'p'):8.2f} {f1(row, 's'):8.2f} {median(values):8.3f}"
        )


if __name__ == "__main__":
    main()
