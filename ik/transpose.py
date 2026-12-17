import numpy as np

from ik.arm import fk, jacobian


def solve_transpose(theta0, target, lengths, lam=None, alpha=0.05, tol=1e-3, max_iters=500):
    theta = np.array(theta0, dtype=float)
    history = []

    for _ in range(max_iters):
        e = target - fk(theta, lengths)
        #To find length of error vector
        if np.linalg.norm(e) < tol:
            break

        J = jacobian(theta, lengths)
        theta = theta + alpha * J.T @ e   # @ for matrix multiplication
        history.append(theta.copy())

    return history