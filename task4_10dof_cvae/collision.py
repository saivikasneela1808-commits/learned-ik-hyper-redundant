"""
collision.py
Collision maths for a planar arm and circular obstacles, all batched on tensors.

An arm is given by its joint positions, shape (B, n+1, 2) from fk_all, so link k
is the line SEGMENT from point k to point k+1.
A circle obstacle is (cx, cy, r).

Clearance of a link to a circle = (shortest distance from the circle's centre to
the segment) - (circle radius).
    clearance > 0  -> gap between link and circle
    clearance = 0  -> touching
    clearance < 0  -> the link cuts into the circle (penetration depth = -clearance)

Scenes with fewer circles than others can be padded with a dummy circle far away,
e.g. (100, 100, 0): its clearance is ~140 m, so it never matters.
"""

import torch


# ----------------------------------------------------------------------------
# Distance from points to segments
# ----------------------------------------------------------------------------
def point_segment_distance(p, a, b, eps=1e-12):
    """
    Shortest distance from point p to the segment a-b. Shapes (..., 2), broadcast.

    Recipe (tiny example: p = (0.5, 1), a = (0, 0), b = (1, 0)):
      1. Project p onto the infinite line through a and b:
            t = (p - a).(b - a) / |b - a|^2 = (0.5*1 + 1*0) / 1 = 0.5
         t = 0 means "at a", t = 1 means "at b".
      2. Clamp t into [0, 1] so the closest point stays ON the segment.
         (For p = (2, 0): t = 2 -> clamped to 1 -> closest point is b.)
      3. closest = a + t (b - a) = (0.5, 0);   distance = |p - closest| = 1.0
    eps stops a divide-by-zero if a == b (zero-length segment -> distance to a).
    """
    ab = b - a
    t = ((p - a) * ab).sum(-1) / ((ab * ab).sum(-1) + eps)
    t = t.clamp(0.0, 1.0)
    closest = a + t.unsqueeze(-1) * ab
    sq = ((p - closest) ** 2).sum(-1)
    # sqrt of a tiny floor instead of .norm(): .norm() gives a NaN gradient when the
    # distance is exactly 0, which would break the refine step.
    return torch.sqrt(sq.clamp_min(1e-30))


# ----------------------------------------------------------------------------
# Arm vs circles
# ----------------------------------------------------------------------------
def arm_circle_clearance(points, circles):
    """
    points  : (B, n+1, 2) joint positions of B arms
    circles : (C, 3) the same circles for every arm, or (B, C, 3) one set per arm
    returns : (B, n, C) clearance of every link to every circle, in metres
    """
    if circles.dim() == 2:
        circles = circles.unsqueeze(0).expand(points.shape[0], -1, -1)
    a = points[:, :-1, None, :]                 # (B, n, 1, 2) link start
    b = points[:, 1:, None, :]                  # (B, n, 1, 2) link end
    centre = circles[:, None, :, :2]            # (B, 1, C, 2)
    radius = circles[:, None, :, 2]             # (B, 1, C)
    return point_segment_distance(centre, a, b) - radius


def min_clearance(points, circles):
    """Smallest clearance of the whole arm to any circle, shape (B,)."""
    return arm_circle_clearance(points, circles).flatten(1).min(dim=1).values


# ----------------------------------------------------------------------------
# Self-collision: do two NON-adjacent links cross or touch?
# ----------------------------------------------------------------------------
def _cross(o, a, b):
    """2D cross product of (a - o) and (b - o): > 0 left turn, < 0 right turn, 0 in line."""
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - \
           (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])


def _nonadjacent_pairs(n_links, device):
    """Index pairs (i, j) with j >= i + 2. Adjacent links share a joint, so they are skipped.
    Example n = 4: (0, 2), (0, 3), (1, 3).  n = 10: 36 pairs."""
    ij = torch.triu_indices(n_links, n_links, offset=2, device=device)
    return ij[0], ij[1]


def segment_segment_distance(p1, p2, q1, q2):
    """
    Shortest distance between segments p1-p2 and q1-q2 (shapes (..., 2)).
    If they cross it is 0; otherwise it is the smallest of the four
    endpoint-to-other-segment distances.
    """
    d1, d2 = _cross(q1, q2, p1), _cross(q1, q2, p2)
    d3, d4 = _cross(p1, p2, q1), _cross(p1, p2, q2)
    crossing = (d1 * d2 < 0) & (d3 * d4 < 0)    # p1, p2 on opposite sides of q AND vice versa
    end_dist = torch.stack([point_segment_distance(p1, q1, q2),
                            point_segment_distance(p2, q1, q2),
                            point_segment_distance(q1, p1, p2),
                            point_segment_distance(q2, p1, p2)], -1).min(-1).values
    return torch.where(crossing, torch.zeros_like(end_dist), end_dist)


def self_collision(points, tol=1e-9):
    """
    points : (B, n+1, 2)  ->  (B,) True if any two non-adjacent links cross or touch.
    'Touch' means closer than tol (default 1e-9 m, i.e. effectively zero).
    """
    n = points.shape[1] - 1
    if n < 3:
        return torch.zeros(points.shape[0], dtype=torch.bool, device=points.device)
    i, j = _nonadjacent_pairs(n, points.device)
    d = segment_segment_distance(points[:, i], points[:, i + 1], points[:, j], points[:, j + 1])
    return (d <= tol).any(dim=1)
