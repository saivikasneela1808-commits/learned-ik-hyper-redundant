"""
test_collision.py
Hand-checkable tests for collision.py:
    pytest -q test_collision.py        (or:  python test_collision.py)
Every expected number below can be worked out with a pencil.
"""

import math

import torch

from kinematics_n import fk_all
from collision import (point_segment_distance, arm_circle_clearance, min_clearance,
                       segment_segment_distance, self_collision)

D = torch.float64
ATOL = 1e-12
STRAIGHT = fk_all(torch.zeros(1, 10, dtype=D))      # 10 links along +x, hand at (1, 0)


def t(*xy):
    return torch.tensor(xy, dtype=D)


def test_1_point_segment_distance():
    a, b = t(0.0, 0.0), t(1.0, 0.0)
    assert math.isclose(point_segment_distance(t(0.5, 1.0), a, b).item(), 1.0)            # above the middle
    assert math.isclose(point_segment_distance(t(2.0, 0.0), a, b).item(), 1.0)            # past end b
    assert math.isclose(point_segment_distance(t(-1.0, 1.0), a, b).item(), math.sqrt(2))  # before end a
    assert math.isclose(point_segment_distance(t(0.3, 0.0), a, b).item(), 0.0, abs_tol=ATOL)  # on it
    z = t(0.0, 0.0)
    assert math.isclose(point_segment_distance(t(3.0, 4.0), z, z).item(), 5.0)            # zero-length
    print("1. point-to-segment distance ............ OK")


def test_2_straight_arm_hand_at_1_0():
    assert torch.allclose(STRAIGHT[0, -1], t(1.0, 0.0), atol=ATOL)
    print("2. straight arm has hand at (1, 0) ...... OK")


def test_3_circle_above_arm_clearance_50mm():
    """Circle at (0.5, 0.1), r = 0.05: centre is 0.1 m above the arm -> clearance 0.1 - 0.05 = 0.05 m."""
    c = t(0.5, 0.1, 0.05).unsqueeze(0)
    assert math.isclose(min_clearance(STRAIGHT, c).item(), 0.05, abs_tol=ATOL)
    print("3. circle (0.5, 0.1, r 0.05): 0.05 m .... OK")


def test_4_circle_on_arm_collides():
    """Circle at (0.5, 0.0), r = 0.05: centre lies ON the arm -> clearance 0 - 0.05 = -0.05 (collision)."""
    c = t(0.5, 0.0, 0.05).unsqueeze(0)
    cl = min_clearance(STRAIGHT, c).item()
    assert math.isclose(cl, -0.05, abs_tol=ATOL) and cl < 0
    print("4. circle (0.5, 0.0, r 0.05) collides ... OK")


def test_5_circle_beyond_the_hand():
    """Circle at (2, 2), r = 0.1: nearest arm point is the hand (1, 0) -> sqrt(1 + 4) - 0.1."""
    c = t(2.0, 2.0, 0.1).unsqueeze(0)
    assert math.isclose(min_clearance(STRAIGHT, c).item(), math.sqrt(5) - 0.1, abs_tol=ATOL)
    print("5. circle past the hand ................. OK")


def test_6_shapes_and_per_arm_circles():
    """(B, n, C) output; with (B, C, 3) every arm gets its own circles."""
    pts = fk_all(torch.zeros(3, 10, dtype=D))
    circles = torch.stack([t(0.5, 0.1, 0.05), t(0.5, 0.0, 0.05), t(100.0, 100.0, 0.0)])  # (3, 3)
    assert arm_circle_clearance(pts, circles).shape == (3, 10, 3)
    per_arm = circles.unsqueeze(1)                                   # (B=3, C=1, 3)
    mc = min_clearance(pts, per_arm)
    assert torch.allclose(mc[:2], t(0.05, -0.05), atol=ATOL) and mc[2] > 100
    print("6. batched shapes, dummy circle ......... OK")


def test_7_segment_segment_distance():
    # an X: (0,0)-(1,1) and (0,1)-(1,0) cross at (0.5, 0.5)
    assert segment_segment_distance(t(0., 0.), t(1., 1.), t(0., 1.), t(1., 0.)).item() == 0.0
    # two parallel horizontal segments 0.3 apart
    d = segment_segment_distance(t(0., 0.), t(1., 0.), t(0., 0.3), t(1., 0.3)).item()
    assert math.isclose(d, 0.3, abs_tol=ATOL)
    print("7. segment-to-segment distance .......... OK")


def test_8_self_collision():
    # straight arm: no crossing
    assert not self_collision(STRAIGHT).item()
    # hand-made points: link 0 = (0,0)-(1,0), link 2 = (1,1)-(0.5,-0.5) crosses y = 0 at x = 0.75
    pts = torch.stack([t(0., 0.), t(1., 0.), t(1., 1.), t(0.5, -0.5)]).unsqueeze(0)
    assert self_collision(pts).item()
    # 4 links of 0.25 m, each turning 120 deg: links 1-3 form a triangle that closes
    # back on the base, then link 4 runs back over link 1 -> collision
    tri = fk_all(torch.tensor([[0.0, 2 * math.pi / 3, 2 * math.pi / 3, 2 * math.pi / 3]], dtype=D))
    assert torch.allclose(tri[0, 3], t(0.0, 0.0), atol=1e-12)        # the triangle closes
    assert self_collision(tri).item()
    # gentle zig-zag (+-60 deg alternately) for 10 links never crosses itself
    zz = torch.tensor([[0.0] + [(-1) ** k * math.pi / 3 for k in range(9)]], dtype=D)
    assert not self_collision(fk_all(zz)).item()
    print("8. self-collision ....................... OK")


def test_9_gradient_of_clearance():
    """The refine step needs d(clearance)/d(theta), so it must exist and be finite."""
    th = torch.zeros(1, 10, dtype=D, requires_grad=True)
    c = t(0.5, 0.1, 0.05).unsqueeze(0)
    min_clearance(fk_all(th), c).sum().backward()
    assert torch.isfinite(th.grad).all() and th.grad.abs().sum() > 0
    print("9. clearance has a usable gradient ...... OK")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\nAll collision checks passed.")
