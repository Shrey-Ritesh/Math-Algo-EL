import os
import csv
import time
import numpy as np
from ik.arm import fk, jacobian
from ik.pseudoinverse import solver

os.makedirs("results", exist_ok=True)


# Null-space demonstration on Member 2's starting Jacobian
print("Null-Space Demonstration :")
J_start = np.array([[-2.0, -2.0, -1.0], [1.0, 0.0, 0.0]])
e_demo = np.array([1.0, -0.5])

# Two different joint turns that produce the exact same tip movement
dtheta1 = solver(J_start, e_demo)
null_vec = np.array([0.0, 1.0, -2.0])
dtheta2 = dtheta1 + null_vec
diff = dtheta2 - dtheta1

print(f"dtheta1          = {np.round(dtheta1, 4)}  (||dtheta1|| = {np.linalg.norm(dtheta1):.4f})")
print(f"dtheta2          = {np.round(dtheta2, 4)}  (||dtheta2|| = {np.linalg.norm(dtheta2):.4f})")
print(f"J @ dtheta1      = {np.round(J_start @ dtheta1, 6)}")
print(f"J @ dtheta2      = {np.round(J_start @ dtheta2, 6)}")
print(f"diff (d2 - d1)   = {np.round(diff, 4)}")
print(f"J @ diff         = {np.round(J_start @ diff, 6)}\n")


# Singularity behaviour (bent, nearly straight, fully straight)

print("Singularity Behaviour :")

poses = {
    "Bent arm": np.array([0.5, -0.8, 0.6]),
    "Nearly straight arm": np.array([0.0, 0.01, -0.01]),
    "Fully straight arm": np.array([0.0, 0.0, 0.0]),
}

desired_error = np.array([0.1, 0.1])

rows = []

print(f"{'Pose':<22} | {'sigma_min':<12} | {'||delta_theta||':<15} | {'Actual Tip Pos':<20} | {'Actual Error'}")
print("-" * 92)

for name, theta in poses.items():
    lengths = np.array([1.0, 1.0, 1.0])
    start_pos = fk(theta,lengths)
    target_pos = start_pos + desired_error

    J = jacobian(theta,lengths)
    _, s, _ = np.linalg.svd(J, full_matrices=False)
    sigma_min = s[-1]

    delta_theta = solver(J, desired_error)
    turn_magnitude = np.linalg.norm(delta_theta)

    new_theta = theta + delta_theta
    actual_pos = fk(new_theta,lengths)
    actual_error = np.linalg.norm(target_pos - actual_pos)

    print(f"{name:<22} | {sigma_min:<12.6e} | {turn_magnitude:<15.4f} | {np.round(actual_pos, 3)!s:<20} | {actual_error:.4f}")

    rows.append([name,f"{sigma_min:.6e}", f"{turn_magnitude:.4f}", f"({actual_pos[0]:.3f}, {actual_pos[1]:.3f})", f"{actual_error:.4f}"])

with open("results/pseudoinverse_singularity.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Pose", "Smallest Singular Value (sigma_min)", "Joint Turn Norm (||delta_theta||)", "Actual Tip Position", "Remaining Error"])
    writer.writerows(rows)

print("\nSaved table to results/pseudoinverse_singularity.csv\n")


#  Timing one solver update for 3, 10, 30, 100, and 300 links
print("Solver Timing vs Link Count :")


def n_link_jacobian(theta, lengths):
    """Compute the 2 x n Jacobian for an n-link planar arm."""
    cum_angles = np.cumsum(theta)
    s = lengths * np.sin(cum_angles)
    c = lengths * np.cos(cum_angles)
    # Reverse cumulative sum: column j sums links j..n-1
    row0 = -np.cumsum(s[::-1])[::-1]
    row1 = np.cumsum(c[::-1])[::-1]
    return np.vstack([row0, row1])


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
    solver(J_n, e_n)

    t0 = time.perf_counter()
    for _ in range(repeats):
        solver(J_n, e_n)
    t1 = time.perf_counter()

    avg_s = (t1 - t0) / repeats
    avg_us = avg_s * 1e6
    avg_times.append(avg_s)
    timing_rows.append([n, f"{avg_s:.8e}", f"{avg_us:.3f}"])
    print(f"{n:<12} | {avg_us:<15.3f} | {avg_s:.8e}")

slope, _ = np.polyfit(np.log(link_counts), np.log(avg_times), 1)
print(f"\nFitted log-log slope: {slope:.2f} (theoretical O(n) slope = 1.00)")

with open("results/pseudoinverse_timings.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Links (n)", "Avg Time (s)", "Avg Time (us)"])
    writer.writerows(timing_rows)

print("Saved timings to results/pseudoinverse_timings.csv")
