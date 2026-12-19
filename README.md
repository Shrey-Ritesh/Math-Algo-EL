# Inverse Kinematics for a 3-Link Planar Arm

Experiential Learning project for **Mathematical Algorithms for AI**

## What this project does

We move the tip of a simulated 3-link planar robot arm to a target point by solving inverse kinematics iteratively, and compare three update rules:

1. **Jacobian transpose**
2. **Jacobian pseudo-inverse** (via SVD)
3. **Damped least squares** (Levenberg–Marquardt), fixed and adaptive damping

They are compared on iterations to converge, time per step, behaviour near singular (straight-arm) configurations, and scaling with the number of links. All core algorithms are written from scratch in Python with NumPy; library routines are used only to validate results on small cases.

## Team

| Member | Area |
|--------|------|
| Aditya | Forward kinematics and workspace, Jacobian derivation and geometry, rank and singularities, SVD and the manipulability ellipse |
| Shrey | Jacobian transpose solver, shared IK loop, step-size analysis, timing plots |
| Suhas | Pseudo-inverse solver, null space, singularity behaviour |
| Samarth | Damped least squares (fixed and adaptive) |

## Setup

```bash
git clone https://github.com/Shrey-Ritesh/Math-Algo-EL.git
cd Math-Algo-EL
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Repository layout

| Path | Contents |
|------|----------|
| `ik/` | Core code: arm model, solvers, shared IK loop |
| `tests/` | Tests (e.g. Jacobian vs finite differences, pseudo-inverse vs `np.linalg.pinv`) |
| `experiments/` | Scripts that run the comparisons |
| `results/` | Plots and tables produced by `experiments/` |
| `report/` | LaTeX progress note and final report |
| `slides/` | Beamer slides |

## Reproducing results

_To be added: one command that regenerates every plot and table._

## AI-use log

Every use of an AI tool is recorded in [AI_LOG.md](AI_LOG.md), as required by the course AI-tool policy.
