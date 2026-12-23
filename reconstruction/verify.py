"""Offline verification of the coarse-grid and LEQNet-V2B prediction release."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = (41, 42, 43)


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    for name, digest in json.loads((ROOT / "sha256.json").read_text()).items():
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    data = np.load(ROOT / "picks.npz", allow_pickle=False)
    cluster = data["cluster"]
    counts = np.bincount(cluster)
    check(len(cluster) == 5000 and len(counts) == 4955 and counts.min() > 0, "clusters")
    runs = read_csv("runs.csv")
    errors = {}
    for row in runs:
        key = row["key"]
        abs_err = np.abs(data[key + "_residual"].astype(float))
        report = data[key + "_report"].astype(bool)
        check(abs_err.shape == report.shape == (5000,), key)
        errors[key] = 10 * abs_err
        np.testing.assert_allclose(errors[key].mean(), float(row["mae_ms"]), atol=1e-9)
        n = report.sum() + int(row["noise_reports"])
        for tol in (50, 100, 200, 500):
            tp = np.count_nonzero(report & (errors[key] <= tol))
            np.testing.assert_allclose(2 * tp / (5000 + n), float(row[f"f1_{tol}"]), atol=1e-10)
    check(len(errors) == 78, "incomplete run roster")

    def mean_error(series, model, phase):
        return np.mean([errors[f"{series}_{model}_{s}_{phase}"] for s in SEEDS], axis=0)

    def delta(series, phase, model="LDR", reference="Linear"):
        return mean_error(series, model, phase) - mean_error(series, reference, phase)

    # All series have the same aligned test events. Draw each source as a unit.
    contrasts = {}
    for h in "ps":
        for r in (8, 16, 32, 64):
            contrasts[f"grid_{h}{r}"] = delta(f"grid{r}", h)
        base = delta("grid64", h)
        off = delta("followup64", h)
        contrasts[f"grid_{h}_interaction"] = base - delta("grid8", h)
        contrasts[f"followup_{h}64"] = off
        contrasts[f"followup_{h}_on"] = base
        contrasts[f"followup_{h}_off_minus_on"] = off - base
        for model, ref in (("LDR", "Linear"), ("LDR", "Original"), ("Linear", "Original")):
            contrasts[f"leq_{model}_{ref}_{h}"] = delta("leq108", h, model, ref)
    expected = read_csv("paired.csv")
    check(set(contrasts) == {row["key"] for row in expected}, "contrasts")
    totals = np.stack([np.bincount(cluster, weights=contrasts[row["key"]])
                       for row in expected], axis=1)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(250):
        idx = rng.integers(len(counts), size=(40, len(counts)))
        draws.append(totals[idx].sum(axis=1) / counts[idx].sum(axis=1)[:, None])
    ci = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    observed = np.column_stack([totals.sum(0) / len(cluster), ci.T])
    target = [[float(row[k]) for k in ("delta_ms", "lo", "hi")] for row in expected]
    np.testing.assert_allclose(observed, target, rtol=0, atol=1e-7)

    ref = np.tile(data["refbin_s"], 3)
    for model, near, far in (("Original", 1322, 7023), ("Linear", 15000, 0), ("LDR", 1244, 6910)):
        pred = np.concatenate([data[f"leq108_{model}_{s}_s_bin"] for s in SEEDS])
        err = np.concatenate([errors[f"leq108_{model}_{s}_s"] for s in SEEDS])
        check((pred == 0).sum() == near, model)
        check((ref >= 3).sum() == 10872 and ((ref >= 3) & (err <= 100)).sum() == far, model)
        for row in read_csv("s_bins.csv"):
            if row["model"] == model:
                mask = ref == int(row["start_samples"]) // 5
                check(mask.sum() == int(row["N"]), model)
                np.testing.assert_allclose(100 * np.mean(err[mask] <= 100), float(row["hit_pct"]))
    print("MAE (ms) in order: Linear P, LDR P, Linear S, LDR S")
    for series in ("grid8", "grid16", "grid32", "grid64", "followup64", "leq108"):
        print(series, [round(float(mean_error(series, m, h).mean()), 2)
                       for h in "ps" for m in ("Linear", "LDR")])
    for state in ("8_on", "8_off"):
        rows = [r for r in read_csv("factorial_8.csv") if r["setting"] == state]
        check(len(rows) == 12, state)
        print("factorial", state, [round(sum(float(r["mae_ms"]) for r in rows
              if r["phase"] == h and r["decoder"] == m) / 3, 2)
              for h in "ps" for m in ("Linear", "LDR")])
    print("PASS: 39 fits, 78 phase series, 312 F1 values, 22 paired contrasts, 33 S bins.")


if __name__ == "__main__":
    main()
