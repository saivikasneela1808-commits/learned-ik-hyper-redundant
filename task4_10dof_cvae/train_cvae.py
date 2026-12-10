"""
train_cvae.py
Train the cVAE on data/train.pt, pick the best epoch on data/val.pt.

    python train_cvae.py --epochs 2 --train-limit 100000 --tag short   # quick check
    python train_cvae.py                                               # full run

Saves
    checkpoints/cvae_<tag>_best.pt   best epoch (lowest validation hand error, z = 0)
    checkpoints/cvae_<tag>_last.pt   last epoch (to resume or inspect)
    results/train_history_<tag>.csv  one row per epoch
    figures/training_curves_<tag>.png
"""

import argparse
import os
import time

import pandas as pd
import torch

import config as C
from kinematics_n import angles_to_sincos, fk_hand
from models import CVAE, cvae_loss


@torch.no_grad()
def hand_error_mm(model, xy, batch=20_000):
    """Hand position error in mm for z = 0, one value per target."""
    errs = []
    for i in range(0, len(xy), batch):
        t = xy[i:i + batch]
        errs.append((fk_hand(model.solve(t)) - t).norm(dim=-1) * 1000.0)
    return torch.cat(errs)


def beta_at(epoch_float):
    """KL annealing. Example (warm-up 10 epochs, final 0.01): epoch 2.5 -> 0.01 * 2.5/10 = 0.0025."""
    return C.BETA_FINAL * min(1.0, epoch_float / C.BETA_WARMUP_EPOCHS)


def lam_fk_at(epoch_float):
    """FK-term warm-up: 0 -> LAMBDA_FK over FK_WARMUP_EPOCHS (0 = full weight from the start)."""
    if C.FK_WARMUP_EPOCHS <= 0:
        return C.LAMBDA_FK
    return C.LAMBDA_FK * min(1.0, epoch_float / C.FK_WARMUP_EPOCHS)


def train(n_links=C.N_LINKS, epochs=C.MAX_EPOCHS, train_limit=None, tag="full",
          data_dir="data", verbose=True):
    C.set_seed(C.SEED)
    device = C.get_device()
    if not os.path.exists(os.path.join(data_dir, "train.pt")):   # first run: build the data
        from kinematics_n import make_splits
        make_splits(data_dir, n_links=n_links)
    train_d = torch.load(os.path.join(data_dir, "train.pt"))
    val_d = torch.load(os.path.join(data_dir, "val.pt"))
    th, xy = train_d["theta"], train_d["xy"]
    if train_limit:
        th, xy = th[:train_limit], xy[:train_limit]          # data is already shuffled
    sc = angles_to_sincos(th).to(device)
    xy = xy.to(device)
    val_xy = val_d["xy"].to(device)

    model = CVAE(n_links).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=C.LR_DECAY)
    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"device {device}, {len(sc):,} training samples, {n_params:,} parameters, "
              f"latent {model.latent}")

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    history, best, since_best = [], float("inf"), 0
    steps_per_epoch = (len(sc) + C.BATCH_SIZE - 1) // C.BATCH_SIZE
    g = torch.Generator(device="cpu").manual_seed(C.SEED)

    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(sc), generator=g).to(device)
        sums = {}
        for step in range(steps_per_epoch):
            idx = perm[step * C.BATCH_SIZE:(step + 1) * C.BATCH_SIZE]
            beta = beta_at(epoch + step / steps_per_epoch)
            lam_fk = lam_fk_at(epoch + step / steps_per_epoch)
            sc_hat, mu, logvar = model(sc[idx], xy[idx])
            loss, parts = cvae_loss(sc_hat, sc[idx], mu, logvar, xy[idx],
                                    beta, lam_fk, C.LAMBDA_UNIT)
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
        sched.step()

        model.eval()
        err = hand_error_mm(model, val_xy)
        row = {"epoch": epoch + 1, **{k: v / steps_per_epoch for k, v in sums.items()},
               "beta": beta, "lam_fk": lam_fk, "lr": opt.param_groups[0]["lr"],
               "val_mean_mm": err.mean().item(), "val_median_mm": err.median().item(),
               "val_p95_mm": err.quantile(0.95).item(), "seconds": time.time() - t0}
        history.append(row)
        if verbose:
            print(f"epoch {row['epoch']:3d} | loss {row['total']:.4f} (recon {row['recon']:.4f}, "
                  f"kl {row['kl']:.2f}, fk {row['fk']:.2e}, unit {row['unit']:.1e}) | "
                  f"val hand error mean {row['val_mean_mm']:.1f} mm, median {row['val_median_mm']:.1f} mm "
                  f"| {row['seconds']:.0f} s")

        state = {"model": model.state_dict(), "n_links": n_links, "latent": model.latent,
                 "epoch": epoch + 1, "val_mean_mm": row["val_mean_mm"]}
        torch.save(state, f"checkpoints/cvae_{tag}_last.pt")
        if row["val_mean_mm"] < best:                 # early stopping on validation hand error
            best, since_best = row["val_mean_mm"], 0
            torch.save(state, f"checkpoints/cvae_{tag}_best.pt")
        else:
            since_best += 1
            if since_best >= C.PATIENCE:
                if verbose:
                    print(f"early stop: no improvement for {C.PATIENCE} epochs")
                break

    hist = pd.DataFrame(history)
    hist.to_csv(f"results/train_history_{tag}.csv", index=False)
    from plots import training_curves
    training_curves(hist, tag)
    return model, hist


def load_model(path, device=None):
    device = device or C.get_device()
    state = torch.load(path, map_location=device)
    model = CVAE(state["n_links"], state["latent"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=C.MAX_EPOCHS)
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--tag", default="full")
    a = ap.parse_args()
    train(epochs=a.epochs, train_limit=a.train_limit, tag=a.tag)
