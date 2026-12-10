# Learned inverse kinematics for hyper-redundant planar robots



**Aim.** A planar arm with many more joints than the 2 numbers (x, y) it must reach has infinitely many valid
joint solutions for each target. This project studies how learned inverse kinematics (IK) behaves as the arm
grows from 2 to 50 links, comparing plain regression, forward-kinematics-loss regression and generative models
(a conditional VAE) on accuracy, solution diversity and path continuity, against classical solvers
(damped least squares, CCD, FABRIK).

**Status: work in progress.** The 2-link experiments and the 10-link cVAE are done; the obstacle-aware solver
and the scaling study are still being built.

## Setup

Planar serial chain, revolute joints, position-only targets (x, y), simulation only. Every network is written in
PyTorch and outputs (sin θ, cos θ) for each joint, decoded with `atan2`. Training data comes from forward
kinematics (sample angles, compute the hand position, keep the pair). Results are reported as **hand position
error in mm**, not as joint-space error.

## Folder guide

| Folder | What it is |
|---|---|
| `warmups/` | First exercises: 2-link forward/inverse kinematics scripts, and small networks that predict cubic roots (one with two output heads) |
| `task3_2dof_ik/` | A network for 2-link IK; shows why plain regression fails when two elbow solutions exist |
| `task4_10dof_cvae/` | 10-link arm: n-link kinematics, circle-obstacle collision maths, a conditional VAE with a forward-kinematics loss, training and evaluation |

## Results so far

**2 links (`task3_2dof_ik`), 20,000 unseen targets**

| Training data | Median error | 95th percentile | Worst |
|---|---|---|---|
| Both elbow branches, MSE loss | 358 mm | 1298 mm | 1416 mm |
| One elbow branch only | about 10 mm | about 31 mm | about 73 mm |

With both branches, plain MSE regression averages the elbow-up and elbow-down answers, giving a straight or
fully folded arm (a wrong answer). With one branch the error is small but grows near full stretch, a singularity.

**10 links (`task4_10dof_cvae`), 20,000 test targets, decoder with z = 0**

| Mean | Median | 95th percentile | Worst |
|---|---|---|---|
| 122.8 mm | 101.6 mm | 300.8 mm | 372.9 mm |

This is a first look, **not yet accurate enough**. The accuracy-focused step (sample many z, filter, refine) is
not built yet, so these numbers are the raw decoder output.

What is in place for the 10-link arm:

- n-link forward kinematics and sin/cos conversion, with 8 automated checks (`test_kinematics_n.py`)
- circle-obstacle and self-collision maths with differentiable clearance, 9 checks (`test_collision.py`)
- a **balanced dataset**: uniform random angles almost never reach the outer workspace (28 of 1,000,000 samples in the
  outermost 5 cm), so samples are balanced over 20 reach bins using a second "stretched" pool; 1,000,000 train,
  100,000 validation and 20,000 test targets
- a **conditional VAE** (1.6 M weights, 8-dimensional latent z) trained with a reconstruction term, KL annealing,
  a forward-kinematics term, and a unit-length penalty on each (sin, cos) pair; early stopping on validation hand error
- fixed seeds and one `config.py` for every setting

## Planned

- a collision-aware solver: sample many z per target, filter by clearance, refine by gradient steps (settings already in `config.py`)
- FK-loss regression baseline and classical solvers (damped least squares, CCD, FABRIK)
- the scaling study over n = 2, 3, 5, 10, 20, 50 links, with accuracy, diversity and path continuity
  (largest joint jump along a smooth task-space path, the metric called "mjac" in CppFlow, ICRA 2024)

## Running it

Python 3.10, in a fresh environment:

```bash
pip install -r requirements.txt
cd task4_10dof_cvae
python test_kinematics_n.py
python test_collision.py
jupyter notebook IK_10DoF_Obstacles.ipynb     # generates data/, trains, evaluates
python train_cvae.py                          # or train from the command line (after data/ exists)
```

`task4_10dof_cvae/checkpoints/cvae_full_best.pt` is the trained model from the full run. The dataset is not stored;
the notebook recreates it from seed 0.

## Related work

Closest prior work: Stephan et al., ICAR 2023 (neural IK with a forward-kinematics loss up to 20 DoF, accuracy only).
