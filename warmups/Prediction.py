

import numpy as np
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CubicRootNet(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 6),
        )

    def forward(self, x):
        return self.net(x)


def load_everything():
    model = CubicRootNet().to(DEVICE)
    model.load_state_dict(torch.load("cubic_root_net.pt", map_location=DEVICE))
    model.eval()  # prediction mode, not training mode

    stats = np.load("cubic_scalers.npz")
    x_mean, x_std = stats["x_mean"], stats["x_std"]
    y_mean, y_std = stats["y_mean"], stats["y_std"]
    return model, x_mean, x_std, y_mean, y_std


def predict_roots(model, x_mean, x_std, y_mean, y_std, a, b, c, d):
    coeffs = np.array([[a, b, c, d]], dtype=np.float32)
    x_in = torch.tensor((coeffs - x_mean) / x_std, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        y_pred = model(x_in).cpu().numpy()
    y_pred = y_pred * y_std + y_mean          # undo standardization
    y_pred = y_pred[0].reshape(3, 2)
    return y_pred[:, 0] + 1j * y_pred[:, 1]


if __name__ == "__main__":
    model, x_mean, x_std, y_mean, y_std = load_everything()
    print("Model loaded. No training needed.\n")
    print("Enter a, b, c, d for  a*x^3 + b*x^2 + c*x + d = 0  (or 'q' to quit)")

    while True:
        text = input("a b c d: ").strip()
        if text.lower() == "q":
            break
        try:
            a, b, c, d = [float(v) for v in text.split()]
        except ValueError:
            print("Please enter exactly 4 numbers, e.g.:  1 -6 11 -6")
            continue
        if a == 0:
            print("a can't be 0 (then it's not a cubic).")
            continue

        pred = predict_roots(model, x_mean, x_std, y_mean, y_std, a, b, c, d)
        true = np.roots([a, b, c, d])
        true = true[np.lexsort((true.imag, true.real))]

        print("Neural network says:", np.round(pred, 3))
        print("Exact answer (numpy):", np.round(true, 3))