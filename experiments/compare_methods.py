"""Comparison table: every solver on the same random reachable targets.

Run from the repo root:  .venv/bin/python -m experiments.compare_methods
Writes results/comparison.csv
"""
import os
import csv
import time
import numpy as np

from ik.arm import fk
from ik.transpose import solve_transpose
from ik.pseudoinverse import solve_pseudoinverse
from ik.damped_least_squares import solve_damped_least_squares

LENGTHS = np.array([1.5, 1.2, 0.9])
TOL = 1e-3

# Every solver takes (theta0, target, lengths) and returns the list of theta per iteration
SOLVERS = {
    "Jacobian transpose": solve_transpose,
    "Pseudo-inverse": solve_pseudoinverse,
    "Damped least squares": solve_damped_least_squares,
}


def run(solver, theta0, target):
    """One solve -> (converged, iterations, final error, time per step)."""
    t0 = time.perf_counter()
    history = solver(theta0, target, LENGTHS)
    total = time.perf_counter() - t0

    final = history[-1] if history else np.array(theta0, dtype=float)
    final_error = np.linalg.norm(target - fk(final, LENGTHS))
    iters = len(history)
    per_step = total / iters if iters else 0.0
    return final_error < TOL, iters, final_error, per_step


def main():
    os.makedirs("results", exist_ok=True)

    # Same random reachable targets and start poses for every method (fixed seed)
    rng = np.random.default_rng(0)
    N = 100
    targets = [fk(rng.uniform(-np.pi, np.pi, 3), LENGTHS) for _ in range(N)]  # fk of a random pose is always reachable
    starts = [rng.uniform(-np.pi, np.pi, 3) for _ in range(N)]

    print(f"Comparison on {N} random reachable targets:")
    rows = []
    for name, solver in SOLVERS.items():
        results = [run(solver, s, t) for s, t in zip(starts, targets)]
        converged = [r for r in results if r[0]]

        success = 100 * len(converged) / N
        # mean iterations over converged runs only, so failures (500 each) don't distort it
        mean_iters = np.mean([r[1] for r in converged]) if converged else float("nan")
        mean_error = np.mean([r[2] for r in results])
        mean_step_us = 1e6 * np.mean([r[3] for r in results])

        rows.append([name, f"{success:.0f}", f"{mean_iters:.1f}", f"{mean_error:.2e}", f"{mean_step_us:.2f}"])
        print(f"  {name:<22} success {success:5.0f}%  iters {mean_iters:6.1f}  "
              f"error {mean_error:.2e}  time/step {mean_step_us:.2f} us")

    with open("results/comparison.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "Success (%)", "Mean iterations (converged)",
                         "Mean final error", "Mean time per step (us)"])
        writer.writerows(rows)
    print("Saved results/comparison.csv")


if __name__ == "__main__":
    main()
