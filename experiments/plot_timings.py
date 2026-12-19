"""Log-log plot of time per step against number of links, one line per method.

Run from the repo root:
    .venv/bin/python -m experiments.plot_timings

Reads every results/*_timings.csv (transpose, pseudo-inverse, damped least
squares) and writes results/timing_loglog.png.
Only rows with n <= N_MAX are used, so every method covers the same range.
The legend shows the slope of a straight-line fit in log-log space.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
N_MAX = 100_000  # same range for every method: n = 3 ... 100,000 (10 points)


def load(csv_path):
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    keep = data[:, 0] <= N_MAX
    n = data[keep, 0]
    t_us = data[keep, 2]
    return n, t_us


def main():
    files = sorted(RESULTS.glob("*_timings.csv"))
    if not files:
        raise SystemExit("No results/*_timings.csv found. Run the timing experiments first.")

    fig, ax = plt.subplots(figsize=(6, 4))
    for f in files:
        name = f.stem.replace("_timings", "").replace("_", " ").title()
        n, t_us = load(f)
        slope, _ = np.polyfit(np.log10(n), np.log10(t_us), 1)
        ax.loglog(n, t_us, marker="o", label=f"{name} (slope {slope:.2f})")
        print(f"{name}: slope {slope:.2f}")

    ax.set_xlabel("Number of links n")
    ax.set_ylabel("Time per step (µs)")
    ax.set_title("Time per step vs number of links")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)

    out = RESULTS / "timing_loglog.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
