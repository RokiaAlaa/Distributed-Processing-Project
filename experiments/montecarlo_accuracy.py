"""Accuracy study: how the number of simulations affects the estimates.
Run from the repo root:  python experiments/montecarlo_accuracy.py --repeats 10
"""
import argparse
import csv
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import numpy as np

from core.montecarlo import run_sequential, theoretical_stats

SIZES = [100_000, 1_000_000, 10_000_000]
STATS = ["mean_return", "loss_probability", "var", "worst_case_mean"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--chunk-size", type=int, default=100_000)
    args = ap.parse_args()

    theory = theoretical_stats(3, 0.95)
    rows = []
    for n in SIZES:
        runs = [run_sequential(n, args.chunk_size, seed=1000 + r, n_assets=3)
                for r in range(args.repeats)]
        for stat in STATS:
            vals = np.array([r[stat] for r in runs])
            exact = theory[stat]
            err = np.abs(vals - exact).mean()
            rows.append({
                "n_simulations": n,
                "statistic": stat,
                "theoretical": round(exact, 6),
                "estimate_mean": round(vals.mean(), 6),
                "std_across_runs": round(vals.std(ddof=1), 6),
                "mean_abs_error": round(err, 6),
                "rel_error_pct": round(100 * err / abs(exact), 4),
            })
        print("done", n)

    out_dir = os.path.join(ROOT, "results", "csv")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "montecarlo_accuracy.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n%-12s %-17s %-12s %-12s %-12s %-12s" %
          ("N", "statistic", "theoretical", "estimate", "std", "abs_err"))
    for r in rows:
        print("%-12d %-17s %-12.6f %-12.6f %-12.6f %-12.6f" % (
            r["n_simulations"], r["statistic"], r["theoretical"],
            r["estimate_mean"], r["std_across_runs"], r["mean_abs_error"]))
    print("\nSaved to", path)


if __name__ == "__main__":
    main()
    