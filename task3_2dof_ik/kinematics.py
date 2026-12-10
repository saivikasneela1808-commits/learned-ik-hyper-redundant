"""
kinematics.py
Forward and inverse kinematics for a planar 2-link (2R) arm, written so they
work on many arm poses at once (NumPy arrays), which is what data generation needs.

Conventions
-----------
- Link lengths L1 = L2 = 1 m.
- theta1 is measured from the x-axis to link 1.
- theta2 is the angle of link 2 RELATIVE to link 1 (0 = arm straight).
- Angles are in radians, in the range (-pi, pi].
- theta2 > 0 means the elbow bends counter-clockwise. This is the branch your
  Task-1 script always picks (it takes sin(theta2) >= 0).
"""

import numpy as np

L1 = 1.0
L2 = 1.0


# ----------------------------------------------------------------------------
# Forward kinematics: angles -> positions
# ----------------------------------------------------------------------------
def fk(theta):
    """
    theta : array of shape (N, 2)  ->  [[theta1, theta2], ...]
    returns the end-effector positions, shape (N, 2)  ->  [[x, y], ...]
    """
    t1 = theta[:, 0]
    t12 = theta[:, 0] + theta[:, 1]
    x = L1 * np.cos(t1) + L2 * np.cos(t12)
    y = L1 * np.sin(t1) + L2 * np.sin(t12)
    return np.stack([x, y], axis=1)


def joint_positions(theta):
    """
    Positions of base, elbow and hand for ONE pose (for plotting).
    theta : [theta1, theta2]
    returns array of shape (3, 2): base, elbow, hand
    """
    t1, t2 = theta
    elbow = np.array([L1 * np.cos(t1), L1 * np.sin(t1)])
    hand = elbow + np.array([L2 * np.cos(t1 + t2), L2 * np.sin(t1 + t2)])
    return np.array([[0.0, 0.0], elbow, hand])


# ----------------------------------------------------------------------------
# Analytic inverse kinematics: positions -> angles (the exact answer)
# ----------------------------------------------------------------------------
def ik_analytic(xy, elbow=+1):
    """
    Exact IK, used only to CHECK the network (the network never sees it).
    xy    : array of shape (N, 2)
    elbow : +1 -> the theta2 > 0 solution, -1 -> the theta2 < 0 solution
    returns angles, shape (N, 2). Targets out of reach give NaN.
    """
    x, y = xy[:, 0], xy[:, 1]
    r2 = x**2 + y**2
    c2 = (r2 - L1**2 - L2**2) / (2 * L1 * L2)          # law of cosines
    reachable = np.abs(c2) <= 1.0
    c2 = np.clip(c2, -1.0, 1.0)
    s2 = elbow * np.sqrt(1.0 - c2**2)
    t2 = np.arctan2(s2, c2)
    t1 = np.arctan2(y, x) - np.arctan2(L2 * s2, L1 + L2 * c2)
    t1 = wrap(t1)
    out = np.stack([t1, t2], axis=1)
    out[~reachable] = np.nan
    return out


def wrap(angle):
    """Wrap any angle into (-pi, pi]."""
    return np.arctan2(np.sin(angle), np.cos(angle))


# ----------------------------------------------------------------------------
# sin/cos encoding: what the network outputs
# ----------------------------------------------------------------------------
def angles_to_sincos(theta):
    """(N, 2) angles -> (N, 4): [sin t1, cos t1, sin t2, cos t2]"""
    return np.stack([np.sin(theta[:, 0]), np.cos(theta[:, 0]),
                     np.sin(theta[:, 1]), np.cos(theta[:, 1])], axis=1)


def sincos_to_angles(sc):
    """
    (N, 4) -> (N, 2) angles.
    atan2 only needs the RATIO of sin to cos, so it still works if the network's
    sin/cos pair doesn't have length exactly 1.
    """
    t1 = np.arctan2(sc[:, 0], sc[:, 1])
    t2 = np.arctan2(sc[:, 2], sc[:, 3])
    return np.stack([t1, t2], axis=1)


# ----------------------------------------------------------------------------
# Data generation: pick angles, run FK, keep (position, angles) pairs
# ----------------------------------------------------------------------------
def generate_dataset(n, branch="both", rng=None):
    """
    branch = "both"     -> theta2 anywhere in (-pi, pi]   (both elbow solutions appear)
    branch = "positive" -> theta2 only in (0, pi)         (one elbow solution per target)

    returns
      X     : (n, 2) end-effector positions  -> network INPUT
      Y     : (n, 4) sin/cos of the angles   -> network TARGET
      theta : (n, 2) the angles themselves   -> kept for checking/plots
    """
    rng = np.random.default_rng() if rng is None else rng
    t1 = rng.uniform(-np.pi, np.pi, n)
    if branch == "both":
        t2 = rng.uniform(-np.pi, np.pi, n)
    elif branch == "positive":
        t2 = rng.uniform(0.0, np.pi, n)
    else:
        raise ValueError("branch must be 'both' or 'positive'")
    theta = np.stack([t1, t2], axis=1)
    X = fk(theta)
    Y = angles_to_sincos(theta)
    return X.astype(np.float32), Y.astype(np.float32), theta
