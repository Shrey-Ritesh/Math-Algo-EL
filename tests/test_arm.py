import numpy as np
from ik.arm import fk, jacobian

def test_jacobian_matches_finite_difference():
    lengths = np.array([1.5, 1.2, 0.9])
    rng = np.random.default_rng(0)          # fixed seed, so the test is repeatable

    for _ in range(5):                       # 5 random poses
        theta = rng.uniform(-np.pi, np.pi, size=3)
        J = jacobian(theta, lengths)

        h = 1e-6                             # tiny nudge
        J_num = np.zeros((2, 3))
        for i in range(3):
            step = np.zeros(3)
            step[i] = h
            # central difference: (f(θ+h) - f(θ-h)) / 2h ≈ ∂f/∂θi
            J_num[:, i] = (fk(theta + step, lengths) - fk(theta - step, lengths)) / (2 * h)

        assert np.allclose(J, J_num, atol=1e-6)