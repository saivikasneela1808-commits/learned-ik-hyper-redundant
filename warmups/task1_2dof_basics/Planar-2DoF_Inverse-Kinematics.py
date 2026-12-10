import matplotlib.pyplot as plt
import numpy as np

L1 = 10.0
L2 = 10.0

x_target = float(input("Enter target X coordinate: "))
y_target = float(input("Enter target Y coordinate: "))

r2 = x_target**2 + y_target**2
cos_theta2 = (r2 - L1**2 - L2**2) / (2 * L1 * L2)
cos_theta2 = np.clip(cos_theta2, -1.0, 1.0)

sin_theta2 = np.sqrt(1 - cos_theta2**2)
theta2 = np.arctan2(sin_theta2, cos_theta2)

M = np.array([
    [L1 + L2 * cos_theta2, -L2 * sin_theta2],
    [L2 * sin_theta2, L1 + L2 * cos_theta2]
])

M_inv = np.linalg.inv(M)

cos_sin_theta1 = M_inv @ np.array([x_target, y_target])
theta1 = np.arctan2(cos_sin_theta1[1], cos_sin_theta1[0])

x1 = L1 * np.cos(theta1)
y1 = L1 * np.sin(theta1)
x2 = x1 + L2 * np.cos(theta1 + theta2)
y2 = y1 + L2 * np.sin(theta1 + theta2)

plt.figure()
plt.plot([0, x1, x2], [0, y1, y2], "b-o", linewidth=3)
plt.plot(x_target, y_target, "rx", markersize=10, markeredgewidth=2)
plt.xlim(-25, 25)
plt.ylim(-25, 25)
plt.gca().set_aspect("equal", adjustable="box")
plt.grid(True)
plt.title(f"Theta 1: {np.degrees(theta1):.2f}°, Theta 2: {np.degrees(theta2):.2f}°")
plt.show()