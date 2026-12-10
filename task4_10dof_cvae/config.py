"""
config.py
ONE place for every setting of Task 4. Other files import from here, so to try
n = 2, 3, 5, 20 or 50 links you change N_LINKS here (or pass n_links to a function)
and nothing else.

Conventions (same as Task-3, extended to n joints)
--------------------------------------------------
- Base of the arm at (0, 0).
- theta_1 is measured from the x-axis to link 1.
- theta_k (k >= 2) is the angle of link k RELATIVE to link k-1 (0 = straight).
- Total arm length is normalised to 1 m, so each link is 1/n m long
  (n = 10 -> 0.1 m per link).
"""

import math
import random

import numpy as np
import torch

# ----------------------------------------------------------------------------
# The robot
# ----------------------------------------------------------------------------
N_LINKS = 10
TOTAL_LENGTH = 1.0                      # metres, kept at 1 m for every n

THETA1_LIMIT = math.pi                  # theta_1 in [-pi, pi]
OTHER_LIMIT = 2.0 * math.pi / 3.0       # theta_2 .. theta_n in [-2pi/3, 2pi/3]  (= +-120 deg)


def link_length(n_links=N_LINKS):
    """Length of ONE link in metres. Example: n = 10 -> 0.1 m."""
    return TOTAL_LENGTH / n_links


def joint_limits(n_links=N_LINKS, device="cpu"):
    """
    Lower and upper limits for every joint, each of shape (n_links,).
    Example for n = 3:  lo = [-3.14, -2.09, -2.09],  hi = [3.14, 2.09, 2.09]
    """
    hi = torch.full((n_links,), OTHER_LIMIT, device=device)
    hi[0] = THETA1_LIMIT
    return -hi, hi


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
N_BINS = 20                 # hand distance r from the base split into 20 equal bins
TRAIN_PER_BIN = 50_000      # 20 x 50,000 = 1,000,000 training samples
VAL_PER_BIN = 5_000         # 100,000 validation samples
TEST_PER_BIN = 1_000        # 20,000 test targets

# ----------------------------------------------------------------------------
# Model and training
# ----------------------------------------------------------------------------
def latent_size(n_links=N_LINKS):
    """
    Size of the cVAE dial z = n_links - 2 (degrees of freedom left after fixing x and y).
    Example: 10 joints - 2 position constraints = 8.  Never less than 1.
    """
    return max(1, n_links - 2)


HIDDEN = 512                # units per hidden layer
N_HIDDEN_LAYERS = 4
BATCH_SIZE = 1024
LR = 1e-3
LR_DECAY = 0.95             # learning rate multiplied by this after every epoch
MAX_EPOCHS = 60
PATIENCE = 8                # early stopping: stop after 8 epochs with no improvement

BETA_FINAL = 1e-2           # final weight of the KL term
BETA_WARMUP_EPOCHS = 10     # KL annealing: beta ramps 0 -> BETA_FINAL over these epochs
LAMBDA_FK = 100.0           # weight of the FK ("distal teaching") term. The FK error is in m^2,
                            # so it is tiny (1 cm error -> 1e-4) and needs a big weight to matter
FK_WARMUP_EPOCHS = 3        # ramp the FK weight 0 -> LAMBDA_FK over this many epochs (0 = no ramp)
LAMBDA_UNIT = 0.1           # weight of the unit-length penalty on each (sin, cos) pair

# ----------------------------------------------------------------------------
# Obstacle solver (sample -> filter -> refine)
# ----------------------------------------------------------------------------
MARGIN = 0.01               # metres of required clearance (10 mm)
K_SAMPLES = 512             # candidates drawn per target
TOP_K_REFINE = 8            # candidates refined in parallel
REFINE_STEPS = 100
REFINE_LR = 1e-2
W_COL = 100.0               # weight of the collision penalty while refining
W_LIM = 10.0                # weight of the joint-limit penalty while refining

# ----------------------------------------------------------------------------
# Reproducibility and device
# ----------------------------------------------------------------------------
SEED = 0
USE_MPS = False             # Apple GPU. Off: you asked for CUDA if present, else CPU.


def set_seed(seed=SEED):
    """Fix every random number generator so a run can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    """GPU if torch.cuda.is_available(), otherwise the CPU (Apple GPU only if USE_MPS)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if USE_MPS and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
