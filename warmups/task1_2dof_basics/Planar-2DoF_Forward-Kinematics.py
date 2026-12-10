import matplotlib.pyplot as plt
import numpy as np

L1 = 10.0
L2 = 10.0

theta1_deg = float(input("Theta 1 : "))
theta2_deg = float(input("Theta 2 : "))


theta1 = np.radians(theta1_deg)
theta2 = np.radians(theta2_deg)

phi = theta1 + theta2

x1 = L1 * np.cos(theta1)
y1 = L1 * np.sin(theta1)

x2 = x1 + L2 * np.cos(phi)
y2 = y1 + L2 * np.sin(phi)

X = [0, x1, x2]
Y = [0, y1, y2]

plt.figure()
plt.plot(X, Y, "b-o", linewidth=3, markersize=8)
plt.grid(True)
plt.title(f"End-Effector: X={x2:.2f}, Y={y2:.2f}, Phi={phi:.2f} rad")
plt.show()