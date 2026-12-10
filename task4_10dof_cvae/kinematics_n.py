"""
kinematics_n.py
Forward kinematics, sin/cos helpers and balanced data generation for a planar
n-link arm. Same layout as Task-3's kinematics.py, but written in PyTorch so that
gradients can flow through FK (needed by the FK loss and by the refine step).

Every function works on a BATCH of arms at once: B arms, n joints each.

Conventions: see config.py (base at the origin, relative joint angles,
link length = 1/n so the total reach is always 1 m).
"""

import math

import numpy as np
import torch

from config import (N_LINKS, N_BINS, THETA1_LIMIT, OTHER_LIMIT,
                    link_length, joint_limits)


# ----------------------------------------------------------------------------
# Forward kinematics: angles -> positions of ALL joints
# ----------------------------------------------------------------------------
def fk_all(theta, link_len=None):
    """
    theta : tensor (B, n) of relative joint angles
    returns tensor (B, n+1, 2): base, joint 2, ..., joint n, hand

    How it works, for a 2-link arm with 0.5 m links and theta = [0, 90 deg]:
      absolute angles phi = cumulative sum of theta = [0, 90 deg]
      each link's step   = L * (cos phi, sin phi)  = (0.5, 0), (0, 0.5)
      joint positions    = cumulative sum of steps = (0.5, 0), (0.5, 0.5)
      add the base (0, 0) in front -> [(0, 0), (0.5, 0), (0.5, 0.5)]
    """
    n = theta.shape[-1]
    L = link_length(n) if link_len is None else link_len
    phi = torch.cumsum(theta, dim=-1)                            # (B, n) absolute angles
    steps = L * torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1)   # (B, n, 2)
    points = torch.cumsum(steps, dim=-2)                         # (B, n, 2)
    base = torch.zeros_like(points[..., :1, :])                  # (B, 1, 2)
    return torch.cat([base, points], dim=-2)                     # (B, n+1, 2)


def fk_hand(theta, link_len=None):
    """Hand position only: (B, n) -> (B, 2). The last point of fk_all."""
    return fk_all(theta, link_len)[..., -1, :]


def wrap(angle):
    """Wrap any angle into (-pi, pi].  Example: wrap(4.0) = 4.0 - 2*pi = -2.28."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


# ----------------------------------------------------------------------------
# sin/cos encoding: what the network outputs
# ----------------------------------------------------------------------------
def angles_to_sincos(theta):
    """
    (B, n) angles -> (B, 2n) numbers ordered [sin t1, cos t1, sin t2, cos t2, ...]
    (same order as Task-3). Example: theta = [0, pi/2] -> [0, 1, 1, 0].
    """
    sc = torch.stack([torch.sin(theta), torch.cos(theta)], dim=-1)   # (B, n, 2)
    return sc.flatten(start_dim=-2)


def sincos_to_angles(sc):
    """
    (B, 2n) -> (B, n) angles with atan2.
    atan2 only needs the RATIO of sin to cos, so a pair like (0.9, 0.0) and
    (1.0, 0.0) both give 90 deg, even though the first is not unit length.
    """
    pairs = sc.unflatten(-1, (-1, 2))                                # (B, n, 2)
    return torch.atan2(pairs[..., 0], pairs[..., 1])


def sincos_pairs(sc):
    """(B, 2n) -> (B, n, 2) view of the (sin, cos) pairs."""
    return sc.unflatten(-1, (-1, 2))


# ----------------------------------------------------------------------------
# Joint limits
# ----------------------------------------------------------------------------
def limit_violation(theta):
    """
    How far each joint is OUTSIDE its limits, in radians, shape (B, n).
    0 inside the limits. Example: theta_2 = 2.2 rad with limit 2.094 -> 0.106.
    """
    lo, hi = joint_limits(theta.shape[-1], device=theta.device)
    return torch.relu(lo - theta) + torch.relu(theta - hi)


def within_limits(theta, tol=1e-6):
    """(B, n) -> (B,) True where every joint respects its limits."""
    return (limit_violation(theta) <= tol).all(dim=-1)


# ----------------------------------------------------------------------------
# Data generation: balanced over the distance r of the hand from the base
# ----------------------------------------------------------------------------
def sample_uniform_pool(m, n_links=N_LINKS, generator=None):
    """
    m arms with every joint drawn uniformly inside its limits.
    Problem with this alone: for 10 links, almost no hands land near full reach,
    because a straight arm needs ALL ten angles near 0 at the same time.
    """
    u = torch.rand(m, n_links, generator=generator) * 2.0 - 1.0     # in [-1, 1]
    limits = torch.full((n_links,), OTHER_LIMIT)
    limits[0] = THETA1_LIMIT
    return u * limits


def sample_stretched_pool(m, n_links=N_LINKS, generator=None):
    """
    m arms with SMALLER joint angles, so the hand lands far from the base.
    Each arm gets its own spread s, drawn log-uniformly between 0.01 and 1:
      theta_k ~ uniform(-s * limit, s * limit)  for k >= 2  (theta_1 stays full range)
    Example: s = 0.05 -> every bend is within +-6 deg -> almost straight, r close to 1.
             s = 1    -> same as the uniform pool.
    """
    theta = sample_uniform_pool(m, n_links, generator)
    s = torch.exp(torch.rand(m, 1, generator=generator) * math.log(100.0)) / 100.0
    theta[:, 1:] = theta[:, 1:] * s
    return theta


def r_bin_edges(n_bins=N_BINS, r_min=0.0, r_max=1.0):
    """Equal-width bin edges. Example: 20 bins on [0, 1] -> 0, 0.05, 0.10, ..., 1.0"""
    return torch.linspace(r_min, r_max, n_bins + 1)


def bin_index(r, edges):
    """Which bin each r falls in (0 .. n_bins-1). r exactly at the top edge goes in the last bin."""
    n_bins = len(edges) - 1
    idx = torch.bucketize(r, edges[1:-1], right=True)
    return idx.clamp(0, n_bins - 1)


def build_balanced_dataset(per_bin, n_links=N_LINKS, n_bins=N_BINS, seed=0,
                           pool_size=2_000_000, max_rounds=200, verbose=False):
    """
    Build a dataset with the SAME number of samples in each r-bin.

    Recipe:
      1. Draw a big pool: half uniform angles, half "stretched" (small angles).
      2. Run FK, compute r = distance of the hand from the base, find each sample's bin.
      3. Keep samples only for bins that are not full yet. Repeat until all bins are full.

    For few links, with the +-120 deg limits, the hand cannot come close to the base
    (n = 2: r >= 0.5 m). So the bins span [r_min, 1], where r_min is the smallest r
    found in a first pool, rounded down to 0.01 m. For n = 10 r_min is 0.

    returns dict with
      theta : (N, n)  angles             -> network TARGET (after sin/cos)
      xy    : (N, 2)  hand positions     -> network INPUT
      r     : (N,)    distance from base
      bin   : (N,)    bin index
      edges : (n_bins+1,) bin edges
    """
    g = torch.Generator().manual_seed(seed)

    def draw(m):
        half = m // 2
        th = torch.cat([sample_uniform_pool(half, n_links, g),
                        sample_stretched_pool(m - half, n_links, g)])
        xy = fk_hand(th)
        return th, xy, xy.norm(dim=-1)

    th, xy, r = draw(pool_size)
    r_min = math.floor(r.min().item() * 100) / 100
    edges = r_bin_edges(n_bins, r_min, 1.0)

    kept = [[] for _ in range(n_bins)]
    counts = np.zeros(n_bins, dtype=int)
    for rnd in range(max_rounds):
        b = bin_index(r, edges)
        for k in range(n_bins):                      # loop over 20 bins, not over samples
            need = per_bin - counts[k]
            if need <= 0:
                continue
            idx = torch.nonzero(b == k).squeeze(1)[:need]
            if len(idx):
                kept[k].append((th[idx], xy[idx], r[idx]))
                counts[k] += len(idx)
        if verbose:
            print(f"round {rnd}: fullest bin {counts.max()}, emptiest bin {counts.min()} / {per_bin}")
        if counts.min() >= per_bin:
            break
        th, xy, r = draw(pool_size)
    else:
        raise RuntimeError(f"bins not filled after {max_rounds} rounds: {counts}")

    th = torch.cat([t for k in range(n_bins) for (t, _, _) in kept[k]])
    xy = torch.cat([p for k in range(n_bins) for (_, p, _) in kept[k]])
    r = torch.cat([q for k in range(n_bins) for (_, _, q) in kept[k]])
    perm = torch.randperm(len(th), generator=g)      # shuffle so bins are mixed
    th, xy, r = th[perm], xy[perm], r[perm]
    return {"theta": th, "xy": xy, "r": r, "bin": bin_index(r, edges), "edges": edges}


def make_splits(out_dir="data", n_links=N_LINKS, train_per_bin=None, val_per_bin=None,
                test_per_bin=None, verbose=True):
    """
    Build and save train / val / test sets, each balanced over the r-bins, with
    different seeds so no arm appears in two sets. Saved as data/{train,val,test}.pt.
    Defaults come from config.py (50,000 / 5,000 / 1,000 per bin).
    """
    import os
    import time
    from config import TRAIN_PER_BIN, VAL_PER_BIN, TEST_PER_BIN
    sizes = {"train": train_per_bin or TRAIN_PER_BIN,
             "val": val_per_bin or VAL_PER_BIN,
             "test": test_per_bin or TEST_PER_BIN}
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for seed, (name, per_bin) in enumerate(sizes.items(), start=100):
        t0 = time.time()
        d = build_balanced_dataset(per_bin, n_links=n_links, seed=seed)
        torch.save(d, os.path.join(out_dir, f"{name}.pt"))
        out[name] = d
        if verbose:
            print(f"{name:5s}: {len(d['theta']):>9,} samples ({per_bin:,} per bin) "
                  f"in {time.time() - t0:.1f} s")
    return out
