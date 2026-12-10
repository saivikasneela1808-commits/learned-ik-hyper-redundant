"""
test_kinematics_n.py
Run before trusting any training result:
    pytest -q test_kinematics_n.py        (or:  python test_kinematics_n.py)
If forward kinematics has a bug, every network you train learns the bug.
"""

import math

import torch

from config import joint_limits
from kinematics_n import (fk_all, fk_hand, angles_to_sincos, sincos_to_angles,
                          limit_violation, within_limits, build_balanced_dataset)

D = torch.float64          # double precision so hand-checked answers match to 1e-12
ATOL = 1e-12


def test_1_straight_arm():
    """All angles 0 -> arm lies along +x, joints at 0, 0.1, ..., 1.0, hand at (1, 0)."""
    pts = fk_all(torch.zeros(1, 10, dtype=D))[0]
    expected = torch.stack([torch.linspace(0, 1, 11, dtype=D), torch.zeros(11, dtype=D)], 1)
    assert torch.allclose(pts, expected, atol=ATOL), pts
    print("1. straight arm: hand at (1, 0) ......... OK")


def test_2_straight_up():
    """theta_1 = 90 deg, rest 0 -> hand at (0, 1)."""
    th = torch.zeros(1, 10, dtype=D)
    th[0, 0] = math.pi / 2
    assert torch.allclose(fk_hand(th), torch.tensor([[0.0, 1.0]], dtype=D), atol=ATOL)
    print("2. straight up: hand at (0, 1) .......... OK")


def test_3_matches_task3_two_link_formula():
    """n = 2 (0.5 m links) must equal Task-3's closed-form FK, scaled to 0.5 m links."""
    th = (torch.rand(10_000, 2, dtype=D) * 2 - 1) * math.pi
    L = 0.5
    x = L * torch.cos(th[:, 0]) + L * torch.cos(th[:, 0] + th[:, 1])
    y = L * torch.sin(th[:, 0]) + L * torch.sin(th[:, 0] + th[:, 1])
    assert torch.allclose(fk_hand(th), torch.stack([x, y], 1), atol=ATOL)
    # hand-checked: theta = (0, 90 deg) -> (0.5, 0.5)
    assert torch.allclose(fk_hand(torch.tensor([[0.0, math.pi / 2]], dtype=D)),
                          torch.tensor([[0.5, 0.5]], dtype=D), atol=ATOL)
    print("3. n=2 matches the Task-3 formula ....... OK")


def test_4_every_n_shapes_and_link_lengths():
    """For n = 2, 3, 5, 10, 20, 50: shape (B, n+1, 2), base at 0, each link 1/n long, reach <= 1."""
    for n in (2, 3, 5, 10, 20, 50):
        th = (torch.rand(500, n, dtype=D) * 2 - 1) * math.pi
        pts = fk_all(th)
        assert pts.shape == (500, n + 1, 2)
        assert torch.allclose(pts[:, 0], torch.zeros(500, 2, dtype=D))
        seg = (pts[:, 1:] - pts[:, :-1]).norm(dim=-1)
        assert torch.allclose(seg, torch.full_like(seg, 1.0 / n), atol=ATOL)
        assert (pts[:, -1].norm(dim=-1) <= 1.0 + 1e-12).all()
    print("4. n = 2..50: shapes and link lengths ... OK")


def test_5_sincos_round_trip():
    th = (torch.rand(10_000, 10, dtype=D) * 2 - 1) * math.pi
    sc = angles_to_sincos(th)
    assert sc.shape == (10_000, 20)
    # hand-checked order: theta = (0, 90 deg) -> [sin 0, cos 0, sin 90, cos 90] = [0, 1, 1, 0]
    assert torch.allclose(angles_to_sincos(torch.tensor([[0.0, math.pi / 2]], dtype=D)),
                          torch.tensor([[0.0, 1.0, 1.0, 0.0]], dtype=D), atol=ATOL)
    back = sincos_to_angles(sc)
    assert torch.allclose(torch.sin(back - th), torch.zeros_like(th), atol=ATOL)
    # atan2 ignores the pair's length: (0.9, 0) and (1, 0) both mean 90 deg
    assert torch.allclose(sincos_to_angles(torch.tensor([[0.9, 0.0]], dtype=D)),
                          torch.tensor([[math.pi / 2]], dtype=D))
    print("5. angles -> sin/cos -> angles .......... OK")


def test_6_joint_limits():
    lo, hi = joint_limits(10)
    assert math.isclose(hi[0].item(), math.pi, rel_tol=1e-6)
    assert math.isclose(hi[1].item(), 2 * math.pi / 3, rel_tol=1e-6)
    th = torch.zeros(2, 10)
    th[1, 3] = 2.2                                     # 2.2 rad > 2.094 rad limit
    v = limit_violation(th)
    assert v[0].sum() == 0 and abs(v[1, 3].item() - (2.2 - 2 * math.pi / 3)) < 1e-6
    assert within_limits(th).tolist() == [True, False]
    print("6. joint limits and violation ........... OK")


def test_7_gradient_flows_through_fk():
    """The FK loss and the refine step need d(hand)/d(theta). Compare with finite differences."""
    th = torch.rand(4, 10, dtype=D, requires_grad=True)
    loss = fk_hand(th).pow(2).sum()
    loss.backward()
    eps = 1e-6
    th2 = th.detach().clone()
    th2[0, 4] += eps
    numeric = (fk_hand(th2).pow(2).sum() - loss.detach()) / eps
    assert abs(numeric - th.grad[0, 4]) < 1e-4
    print("7. gradient through FK is correct ....... OK")


def test_8_balanced_dataset():
    """FK(theta) == xy, all angles within limits, equal count in every r-bin (n = 10 and n = 3)."""
    for n in (10, 3):
        d = build_balanced_dataset(per_bin=200, n_links=n, seed=1, pool_size=200_000)
        assert torch.allclose(fk_hand(d["theta"]), d["xy"], atol=1e-6)
        assert within_limits(d["theta"]).all()
        counts = torch.bincount(d["bin"], minlength=20)
        assert (counts == 200).all(), counts
        assert torch.allclose(d["xy"].norm(dim=-1), d["r"])
    print("8. balanced dataset is consistent ....... OK")


if __name__ == "__main__":
    torch.manual_seed(0)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\nAll kinematics checks passed.")
