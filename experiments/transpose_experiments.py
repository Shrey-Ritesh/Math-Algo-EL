import os
import csv
import time
import numpy as np

os.makedirs("results", exist_ok=True)


def n_link_jacobian(theta, lengths):
    """2 x n Jacobian for an n-link planar arm (same as Suhas's version)."""
    cum_angles = np.cumsum(theta)
    s = lengths * np.sin(cum_angles)
    c = lengths * np.cos(cum_angles)
    # Reverse cumulative sum: column j sums links j..n-1
    row0 = -np.cumsum(s[::-1])[::-1]
    row1 = np.cumsum(c[::-1])[::-1]
    return np.vstack([row0, row1])


def transpose_step(J, e, alpha=0.05):
    """One Jacobian transpose update: delta_theta = alpha * J^T e."""
    return alpha * J.T @ e


# Timing one solver update for 3, 10, 30, 100, and 300 links
print("Solver Timing vs Link Count (Jacobian transpose):")

rng = np.random.default_rng(42)
link_counts = [3, 10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000]
repeats = 1000
timing_rows = []
avg_times = []

print(f"{'Links (n)':<12} | {'Avg Time (us)':<15} | {'Avg Time (s)'}")
print("-" * 48)

for n in link_counts:
    # Precompute Jacobian and error before timing
    theta_n = rng.uniform(-np.pi, np.pi, size=n)
    lengths_n = np.ones(n)
    J_n = n_link_jacobian(theta_n, lengths_n)
    e_n = np.array([0.1, -0.1])

    # Warm-up call
    transpose_step(J_n, e_n)

    t0 = time.perf_counter()
    for _ in range(repeats):
        transpose_step(J_n, e_n)
    t1 = time.perf_counter()

    avg_s = (t1 - t0) / repeats
    avg_us = avg_s * 1e6
    avg_times.append(avg_s)
    timing_rows.append([n, f"{avg_s:.8e}", f"{avg_us:.3f}"])
    print(f"{n:<12} | {avg_us:<15.3f} | {avg_s:.8e}")

slope, _ = np.polyfit(np.log(link_counts), np.log(avg_times), 1)
print(f"\nFitted log-log slope: {slope:.2f} (theoretical O(n) slope = 1.00)")

with open("results/transpose_timings.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Links (n)", "Avg Time (s)", "Avg Time (us)"])
    writer.writerows(timing_rows)

print("Saved timings to results/transpose_timings.csv")