"""Stress tests: every solver on hard cases (singular starts, reach boundary).

Run from the repo root:  .venv/bin/python -m experiments.stress_tests
Writes results/stress.csv
"""
import os
import csv
import numpy as np

from ik.arm import fk
from ik.transpose import solve_transpose
from ik.pseudoinverse import solve_pseudoinverse
from ik.damped_least_squares import solve_damped_least_squares

LENGTHS = np.array([1.5, 1.2, 0.9])
TOL = 1e-3

SOLVERS = {
    "Jacobian transpose": solve_transpose,
    "Pseudo-inverse": solve_pseudoinverse,
    "Damped least squares": solve_damped_least_squares,
}

L = LENGTHS.sum()                    # full reach = 3.6
BENT = np.array([0.3, 0.8, 0.6])     # an ordinary bent start pose

# case name -> (start pose, target)
CASES = {
    "Straight start, target along arm": (np.array([0.0, 0.0, 0.0]), np.array([2.0, 0.0])),
    "Nearly straight start":            (np.array([0.0, 0.01, -0.01]), np.array([2.0, 0.0])),
    "Target at full reach":             (BENT, np.array([L, 0.0])),
    "Target out of reach":              (BENT, np.array([5.0, 0.0])),
    "Target near the base":             (BENT, np.array([0.2, 0.1])),
}


def run(solver, theta0, target):
    """One solve -> (converged, iterations, final error, largest joint step)."""
    history = solver(theta0, target, LENGTHS)

    final = history[-1] if history else np.array(theta0, dtype=float)
    final_error = np.linalg.norm(target - fk(final, LENGTHS))

    # largest ||delta_theta|| between consecutive poses: shows a blow-up
    poses = [np.array(theta0, dtype=float)] + history
    steps = [np.linalg.norm(b - a) for a, b in zip(poses[:-1], poses[1:])]
    max_step = max(steps) if steps else 0.0

    return final_error < TOL, len(history), final_error, max_step


def main():
    os.makedirs("results", exist_ok=True)

    print("Stress tests:")
    rows = []
    for case, (theta0, target) in CASES.items():
        for name, solver in SOLVERS.items():
            ok, iters, err, max_step = run(solver, theta0, target)
            rows.append([case, name, ok, iters, f"{err:.3e}", f"{max_step:.3f}"])
            print(f"  {case:<34} {name:<22} converged={ok!s:<5} iters={iters:<4} "
                  f"error={err:.3e}  max step={max_step:.3f}")

    with open("results/stress.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Case", "Method", "Converged", "Iterations", "Final error", "Largest step"])
        writer.writerows(rows)
    print("Saved results/stress.csv")


if __name__ == "__main__":
    main()
