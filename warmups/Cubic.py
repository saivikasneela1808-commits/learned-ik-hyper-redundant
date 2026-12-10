

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

SEED = 0
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------
# 1. Data generation
# ----------------------------------------------------------------------
def sample_one_root_set():
    """Sample a set of 3 roots, either all-real or real+complex-conjugate-pair."""
    if np.random.rand() < 0.5:
        # three real roots
        roots = np.random.uniform(-5, 5, size=3)
        roots = roots.astype(np.complex128)
    else:
        # one real root + a complex-conjugate pair
        real_root = np.random.uniform(-5, 5)
        alpha = np.random.uniform(-5, 5)          # real part of the pair
        beta = np.random.uniform(0.1, 5)          # imag part, kept positive
        roots = np.array([real_root, alpha + 1j * beta, alpha - 1j * beta])
    return roots


def roots_to_coeffs(roots, scale):
    """Multiply out (x-r0)(x-r1)(x-r2) -> monic coeffs, then scale by `a`."""
    monic = np.poly(roots)          # returns [1, p, q, r] (highest degree first)
    coeffs = scale * monic.real     # imaginary parts cancel out analytically;
    return coeffs                   # keep .real to drop tiny numerical noise


def canonical_roots(roots):
    """Sort roots by (real part, imag part) for a consistent target ordering."""
    order = np.lexsort((roots.imag, roots.real))
    r = roots[order]
    return np.stack([r.real, r.imag], axis=-1).reshape(-1)  # -> 6 numbers


def generate_dataset(n_samples):
    X = np.zeros((n_samples, 4), dtype=np.float64)
    Y = np.zeros((n_samples, 6), dtype=np.float64)
    for i in range(n_samples):
        roots = sample_one_root_set()
        scale = np.random.uniform(0.5, 3.0) * np.random.choice([-1.0, 1.0])
        X[i] = roots_to_coeffs(roots, scale)
        Y[i] = canonical_roots(roots)
    return X.astype(np.float32), Y.astype(np.float32)


class Standardizer:
    """Simple mean/std scaler, fit on training data only."""
    def fit(self, arr):
        self.mean = arr.mean(axis=0, keepdims=True)
        self.std = arr.std(axis=0, keepdims=True) + 1e-8
        return self

    def transform(self, arr):
        return (arr - self.mean) / self.std

    def inverse_transform(self, arr):
        return arr * self.std + self.mean


# ----------------------------------------------------------------------
# 2. Model
# ----------------------------------------------------------------------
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


# ----------------------------------------------------------------------
# 3. Training
# ----------------------------------------------------------------------
def train():
    n_train, n_val = 200_000, 20_000
    X_train, Y_train = generate_dataset(n_train)
    X_val, Y_val = generate_dataset(n_val)

    x_scaler = Standardizer().fit(X_train)
    y_scaler = Standardizer().fit(Y_train)

    Xt = torch.tensor(x_scaler.transform(X_train))
    Yt = torch.tensor(y_scaler.transform(Y_train))
    Xv = torch.tensor(x_scaler.transform(X_val)).to(DEVICE)
    Yv = torch.tensor(y_scaler.transform(Y_val)).to(DEVICE)

    train_loader = DataLoader(TensorDataset(Xt, Yt), batch_size=512, shuffle=True)

    model = CubicRootNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    loss_fn = nn.MSELoss()

    epochs = 40
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
        train_loss = running_loss / n_train

        model.eval()
        with torch.no_grad():
            val_pred = model(Xv)
            val_loss = loss_fn(val_pred, Yv).item()
        scheduler.step(val_loss)

        print(f"epoch {epoch:2d} | train MSE {train_loss:.5f} | val MSE {val_loss:.5f}")

    return model, x_scaler, y_scaler


# ----------------------------------------------------------------------
# 4. Sanity check against numpy.roots on fresh random cubics
# ----------------------------------------------------------------------
def evaluate(model, x_scaler, y_scaler, n_test=10):
    model.eval()
    print("\n--- Sanity check vs numpy.roots ---")
    for _ in range(n_test):
        roots_true = sample_one_root_set()
        scale = np.random.uniform(0.5, 3.0) * np.random.choice([-1.0, 1.0])
        coeffs = roots_to_coeffs(roots_true, scale)

        x_in = torch.tensor(x_scaler.transform(coeffs[None, :].astype(np.float32))).to(DEVICE)
        with torch.no_grad():
            y_pred = model(x_in).cpu().numpy()
        y_pred = y_scaler.inverse_transform(y_pred)[0]
        pred_roots = y_pred.reshape(3, 2)
        pred_roots = pred_roots[:, 0] + 1j * pred_roots[:, 1]

        ref_roots = np.roots(coeffs)
        ref_sorted = ref_roots[np.lexsort((ref_roots.imag, ref_roots.real))]

        print(f"coeffs={np.round(coeffs, 3)}")
        print(f"  predicted: {np.round(pred_roots, 3)}")
        print(f"  numpy.roots: {np.round(ref_sorted, 3)}")


def predict_roots(model, x_scaler, y_scaler, a, b, c, d):
    """Give it a, b, c, d -> returns the 3 predicted roots (as complex numbers)."""
    model.eval()
    coeffs = np.array([[a, b, c, d]], dtype=np.float32)
    x_in = torch.tensor(x_scaler.transform(coeffs)).to(DEVICE)
    with torch.no_grad():
        y_pred = model(x_in).cpu().numpy()
    y_pred = y_scaler.inverse_transform(y_pred)[0].reshape(3, 2)
    return y_pred[:, 0] + 1j * y_pred[:, 1]


def interactive_loop(model, x_scaler, y_scaler):
    print("\n--- Try your own cubic: a*x^3 + b*x^2 + c*x + d = 0 ---")
    print("(type 'q' to quit)")
    while True:
        text = input("Enter a b c d separated by spaces: ").strip()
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

        pred = predict_roots(model, x_scaler, y_scaler, a, b, c, d)
        true = np.roots([a, b, c, d])
        true = true[np.lexsort((true.imag, true.real))]

        print("Neural network says:", np.round(pred, 3))
        print("Exact answer (numpy):", np.round(true, 3))


if __name__ == "__main__":
    model, x_scaler, y_scaler = train()
    evaluate(model, x_scaler, y_scaler)

    # Save everything needed to use the model later WITHOUT retraining:
    # - the model's learned weights
    # - the input/output standardizer stats (mean/std) from Part 9
    torch.save(model.state_dict(), "cubic_root_net.pt")
    np.savez(
        "cubic_scalers.npz",
        x_mean=x_scaler.mean, x_std=x_scaler.std,
        y_mean=y_scaler.mean, y_std=y_scaler.std,
    )
    print("\nSaved cubic_root_net.pt and cubic_scalers.npz")
    print("Run predict_cubic.py any time to use the model without retraining.")