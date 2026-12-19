import numpy as np
from ik.arm import fk,jacobian

def solver(J,error,tol=1e-10):
    U, s, Vt = np.linalg.svd(J, full_matrices=False)   # Decomposing the Jacobian using SVD
    s_inv = np.divide(1.0, s, out=np.zeros_like(s), where=s > tol)
    delta_theta = Vt.T @ (s_inv * (U.T @ error))       
    return delta_theta

def solve_pseudoinverse(theta_init,target,lengths,lam=None,max_iters=500,tol=1e-3,step_size=1.0):
    theta = np.array(theta_init,dtype=float)
    history = []

    for i in range(max_iters):
        error = target - fk(theta,lengths)

        if np.linalg.norm(error) <= tol:
            break

        J = jacobian(theta,lengths)
        delta_theta = solver(J,error)
        theta += step_size * delta_theta
        history.append(theta.copy())

    return history