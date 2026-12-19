"""Damped least-squares inverse kinematics for the 3-link planar arm."""

import numpy as np
from ik.arm import fk, jacobian


def solve_damped_least_squares(
    theta0,
    target,
    lengths,
    lam=0.1,
    max_iters=500,
    tol=1e-3,
    step_size=1.0,
):
    """Return the joint-angle history while moving the tip towards target.

    Angles are in radians. ``lam`` is the positive DLS damping value.
    The returned history follows the same convention as the other IK solvers.
    """
    if lam <= 0:
        raise ValueError("lam must be greater than zero for damped least squares.")

    theta = np.asarray(theta0, dtype=float).copy()
    target = np.asarray(target, dtype=float)
    lengths = np.asarray(lengths, dtype=float)
    history = []
    identity = np.eye(2)

    for _ in range(max_iters):
        error = target - fk(theta, lengths)
        if np.linalg.norm(error) < tol:
            break

        J = jacobian(theta, lengths)
        system = J @ J.T + (lam ** 2) * identity
        delta_theta = J.T @ np.linalg.solve(system, error)

        theta += step_size * delta_theta
        history.append(theta.copy())

    return history
