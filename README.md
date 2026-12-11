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
| Member 1 | Arm model: forward kinematics, Jacobian, workspace, manipulability, animation |
| Member 2 | Jacobian transpose solver, shared IK loop, step-size analysis, timing plots |
| Member 3 | Pseudo-inverse solver, null space, singularity behaviour |
| Member 4 | Damped least squares (fixed and adaptive) |

## Setup

```bash
git clone https://github.com/Shrey-Ritesh/math-algo-el.git
cd math-algo-el
pip install -r requirements.txt
```

## Reproducing results

_To be added: one command that regenerates every plot and table._

## AI-use log

Every use of an AI tool is recorded in [AI_LOG.md](AI_LOG.md), as required by the course AI-tool policy.
