"""
plots.py
All figures for Task 4, saved to figures/. Kept separate so the notebook and the
scripts draw exactly the same pictures.
"""

import os

import matplotlib
import matplotlib.pyplot as plt
import torch

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#6b6b6b"
TEXT = "#333333"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9c9c9c", "axes.labelcolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 10,
})


def _save(fig, name, out_dir="figures"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def r_histogram_before_after(r_uniform, r_balanced, edges, out_dir="figures"):
    """
    Two panels with the same 20 r-bins: left = joint angles sampled uniformly,
    right = the balanced dataset. Separate y-axes because the counts differ a lot.
    """
    edges = edges.cpu()
    width = (edges[1] - edges[0]).item()
    centres = (edges[:-1] + width / 2).numpy()
    n_bins = len(edges) - 1

    def counts(r):
        from kinematics_n import bin_index
        return torch.bincount(bin_index(r.cpu(), edges), minlength=n_bins).numpy()

    c_before, c_after = counts(r_uniform), counts(r_balanced)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    panels = [(axes[0], c_before, ORANGE, f"Before: uniform joint angles ({len(r_uniform):,} arms)"),
              (axes[1], c_after, BLUE, f"After: balanced over r ({len(r_balanced):,} arms)")]
    for ax, c, colour, title in panels:
        ax.bar(centres, c, width=width * 0.9, color=colour)
        ax.set_title(title, loc="left", color=TEXT, fontsize=10.5)
        ax.set_xlabel("hand distance from base, r (m)")
        ax.set_xlim(edges[0].item(), edges[-1].item())
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[0].set_ylabel("samples per bin")
    # label the emptiest outer bin so the problem is visible in numbers
    axes[0].annotate(f"{c_before[-1]:,}", (centres[-1], c_before[-1]),
                     xytext=(0, 4), textcoords="offset points", ha="center", color=TEXT, fontsize=9)
    fig.tight_layout()
    return _save(fig, "r_histogram_before_after.png", out_dir)


def training_curves(hist, tag="full", out_dir="figures"):
    """Left: the training loss and its parts (log scale). Right: validation hand error in mm."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    for col, colour, label in [("total", BLUE, "total loss"), ("recon", ORANGE, "reconstruction"),
                               ("kl", "#00b894", "KL (before x beta)")]:
        ax.plot(hist["epoch"], hist[col], color=colour, lw=2, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_title("Training loss", loc="left", color=TEXT, fontsize=10.5)
    ax.legend(frameon=False)
    ax = axes[1]
    ax.plot(hist["epoch"], hist["val_mean_mm"], color=BLUE, lw=2, label="mean")
    ax.plot(hist["epoch"], hist["val_median_mm"], color=ORANGE, lw=2, label="median")
    ax.set_xlabel("epoch")
    ax.set_ylabel("hand error (mm)")
    ax.set_title("Validation hand error, z = 0", loc="left", color=TEXT, fontsize=10.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _save(fig, f"training_curves_{tag}.png", out_dir)


def draw_arm(ax, points, color=BLUE, lw=2.0, alpha=1.0, joints=True, zorder=3):
    """Draw ONE arm. points: (n+1, 2) from fk_all. Base drawn as a square."""
    p = points.detach().cpu().numpy()
    ax.plot(p[:, 0], p[:, 1], "-", color=color, lw=lw, alpha=alpha, zorder=zorder)
    if joints:
        ax.plot(p[1:-1, 0], p[1:-1, 1], "o", ms=3.5, color=color, alpha=alpha, zorder=zorder)
        ax.plot(p[0, 0], p[0, 1], "s", ms=7, color=TEXT, zorder=zorder + 1)


def draw_circles(ax, circles, color=GREY):
    """Draw obstacle circles (C, 3) as filled discs."""
    for cx, cy, r in circles.detach().cpu().tolist():
        if r > 0 and abs(cx) < 50:                    # skip far-away dummy circles
            ax.add_patch(matplotlib.patches.Circle((cx, cy), r, color=color, alpha=0.45, lw=0))


def arm_axes(ax, lim=1.05, title=None):
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    if title:
        ax.set_title(title, loc="left", color=TEXT, fontsize=10.5)
