import numpy as np 
from ik.pseudoinverse import solver

def test_solver():
    # Member 2's starting jacobian
    J1 = np.array([[-2.0, -2.0, -1.0],[ 1.0,  0.0,  0.0]])
    e1 = np.array([1.0, -0.5])
    assert np.allclose(solver(J1,e1),np.linalg.pinv(J1)@e1)

    # Random Matrix
    rng = np.random.default_rng(42)
    J2 = rng.normal(size=(2, 3))
    e2 = np.array([0.3, 0.8])
    assert np.allclose(solver(J2, e2), np.linalg.pinv(J2) @ e2)

    # Matrix for a fully straight arm
    J3 = np.array([[0.0, 0.0, 0.0],[3.0, 2.0, 1.0]])
    e3 = np.array([1.0, 1.0])
    assert np.allclose(solver(J3, e3), np.linalg.pinv(J3) @ e3)
