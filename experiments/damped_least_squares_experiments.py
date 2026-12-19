"""Log-log timing experiment for one Damped Least Squares IK update.

Run from the repository root:
    python experiments/damped_least_squares_experiments.py

The first five link counts match the team's existing timing experiments.
Larger synthetic link counts are added to expose the asymptotic trend, since
small problems are dominated by fixed Python/NumPy overhead.
The Jacobian is precomputed outside the timed section, like the other methods.

Writes:
    results/damped_least_squares_timings.csv
"""

import csv
import os
import statistics
import time

import numpy as np


LAMBDA = 0.1
LINK_COUNTS = [3, 10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
BATCHES = 5
WARMUP_CALLS = 20
TARGET_LINK_WORK_PER_BATCH = 50_000_000
MAX_REPEATS_PER_BATCH = 10_000
MIN_REPEATS_PER_BATCH = 20


def n_link_jacobian(theta, lengths):
    """Return the 2 x n Jacobian for an n-link planar serial arm."""
    cumulative_angles = np.cumsum(theta)
    sine_terms = lengths * np.sin(cumulative_angles)
    cosine_terms = lengths * np.cos(cumulative_angles)

    # Joint j affects link j and every link after it.
    row_x = -np.cumsum(sine_terms[::-1])[::-1]
    row_y = np.cumsum(cosine_terms[::-1])[::-1]
    return np.vstack((row_x, row_y))


def dls_step(J, error, lam, identity):
    """Compute one task-space DLS joint update for a 2 x n Jacobian."""
    system = J @ J.T + (lam ** 2) * identity
    return J.T @ np.linalg.solve(system, error)


def repeats_for(n):
    """Scale repetitions so large link counts do not make the run too long."""
    repeats = TARGET_LINK_WORK_PER_BATCH // n
    return max(MIN_REPEATS_PER_BATCH, min(MAX_REPEATS_PER_BATCH, repeats))


def main():
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(42)

    timing_rows = []
    average_times = []

    print("Damped Least Squares: solver update timing vs link count")
    print(f"Damping (lambda): {LAMBDA}")
    print(f"Batches per size: {BATCHES}")
    print("Reported time: median of the per-call batch averages")
    print(f"{'Links (n)':<12} | {'Avg Time (us)':<15} | {'Avg Time (s)'}")
    print("-" * 52)

    for n in LINK_COUNTS:
        # Precompute the Jacobian and error outside the timed region.
        theta = rng.uniform(-np.pi, np.pi, size=n)
        lengths = np.ones(n)
        J = n_link_jacobian(theta, lengths)
        error = np.array([0.1, -0.1])
        identity = np.eye(2)
        repeats = repeats_for(n)

        # Warm up NumPy operations before collecting measurements.
        for _ in range(WARMUP_CALLS):
            dls_step(J, error, LAMBDA, identity)

        batch_averages = []
        for _ in range(BATCHES):
            start = time.perf_counter()
            for _ in range(repeats):
                dls_step(J, error, LAMBDA, identity)
            elapsed = time.perf_counter() - start
            batch_averages.append(elapsed / repeats)

        median_s = statistics.median(batch_averages)
        median_us = median_s * 1e6
        average_times.append(median_s)
        timing_rows.append([n, f"{median_s:.8e}", f"{median_us:.3f}"])

        print(f"{n:<12} | {median_us:<15.3f} | {median_s:.8e}")

    overall_slope, _ = np.polyfit(np.log(LINK_COUNTS), np.log(average_times), 1)
    large_indices = [i for i, n in enumerate(LINK_COUNTS) if n >= 10_000]
    large_n = [LINK_COUNTS[i] for i in large_indices]
    large_times = [average_times[i] for i in large_indices]
    large_slope, _ = np.polyfit(np.log(large_n), np.log(large_times), 1)

    print(f"\nFitted log-log slope (all sizes): {overall_slope:.2f}")
    print(f"Fitted log-log slope (n >= 10,000): {large_slope:.2f}")
    print("Theoretical slope for this 2D task-space DLS update: 1.00 (O(n)).")
    print("The large-n fit is more informative when fixed call overhead dominates small n.")

    output_path = "results/damped_least_squares_timings.csv"
    with open(output_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        # Keep the same column names used by the team's other timing CSVs.
        writer.writerow(["Links (n)", "Avg Time (s)", "Avg Time (us)"])
        writer.writerows(timing_rows)

    print(f"Saved timings to {output_path}")


if __name__ == "__main__":
    main()
