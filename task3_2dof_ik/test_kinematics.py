"""
test_kinematics.py
Run this BEFORE trusting any training result:   python test_kinematics.py
If forward kinematics has a bug, every network you train learns the bug.
"""

import numpy as np
from kinematics import (fk, ik_analytic, angles_to_sincos, sincos_to_angles,
                        generate_dataset, L1, L2)

rng = np.random.default_rng(0)
N = 100_000

# 1. FK of known poses
known = np.array([[0.0, 0.0],            # straight along x  -> (2, 0)
                  [np.pi / 2, 0.0],      # straight up       -> (0, 2)
                  [0.0, np.pi / 2],      # elbow 90 deg      -> (1, 1)
                  [0.0, np.pi]])         # folded back       -> (0, 0)
expected = np.array([[2, 0], [0, 2], [1, 1], [0, 0]], dtype=float)
assert np.allclose(fk(known), expected, atol=1e-12), fk(known)
print("1. FK of hand-checked poses ............ OK")

# 2. IK -> FK round trip, both elbow branches, random reachable targets
r = np.sqrt(rng.uniform(0.0001, 4.0, N))           # uniform over the disk area
a = rng.uniform(-np.pi, np.pi, N)
targets = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
for elbow in (+1, -1):
    err = np.linalg.norm(fk(ik_analytic(targets, elbow)) - targets, axis=1)
    assert err.max() < 1e-9, err.max()
print(f"2. FK(IK(x)) == x, both branches ....... OK (max error {err.max():.1e} m)")

# 3. the two branches really are different poses reaching the same point
up, down = ik_analytic(targets, +1), ik_analytic(targets, -1)
assert np.allclose(up[:, 1], -down[:, 1])
print("3. the two solutions have opposite theta2 OK")

# 4. sin/cos encoding round trip
theta = rng.uniform(-np.pi, np.pi, (N, 2))
back = sincos_to_angles(angles_to_sincos(theta))
assert np.allclose(np.sin(back - theta), 0, atol=1e-12)
print("4. angles -> sin/cos -> angles .......... OK")

# 5. out-of-reach targets are flagged, not silently 'solved'
assert np.isnan(ik_analytic(np.array([[2.5, 0.0]]))).all()
print("5. unreachable target returns NaN ....... OK")

# 6. generated data is self-consistent
X, Y, th = generate_dataset(1000, "positive", rng)
assert np.allclose(fk(th), X, atol=1e-6) and (th[:, 1] > 0).all()
print("6. generated dataset is consistent ...... OK")

print("\nAll kinematics checks passed.")
