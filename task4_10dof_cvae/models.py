"""
models.py
The conditional VAE (cVAE) for n-link IK and its loss.

Big picture, for one target (x, y):
  - The DECODER takes (z, x, y) and outputs (sin, cos) for every joint.
    z is a "dial" of latent_size numbers. Different z -> a different arm that
    (ideally) still reaches (x, y).
  - The ENCODER is only used in training. It looks at a TRUE arm from the data and
    says which dial setting describes it: a mean mu and a spread sigma for z.
  - At test time there is no true arm, so z is drawn from a standard bell curve
    N(0, I). The KL term in the loss is what makes that work.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import HIDDEN, N_HIDDEN_LAYERS, latent_size
from kinematics_n import fk_hand, sincos_to_angles, sincos_pairs


def mlp(n_in, n_out, hidden=HIDDEN, n_layers=N_HIDDEN_LAYERS):
    """n_in -> [Linear -> ReLU] x n_layers -> Linear -> n_out"""
    layers, width = [], n_in
    for _ in range(n_layers):
        layers += [nn.Linear(width, hidden), nn.ReLU()]
        width = hidden
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)


class CVAE(nn.Module):
    def __init__(self, n_links, latent=None, hidden=HIDDEN, n_layers=N_HIDDEN_LAYERS):
        super().__init__()
        self.n_links = n_links
        self.latent = latent_size(n_links) if latent is None else latent
        # encoder q(z | angles, target): (2n sin/cos + 2 target) -> mu and log(sigma^2)
        self.encoder = mlp(2 * n_links + 2, 2 * self.latent, hidden, n_layers)
        # decoder p(angles | z, target): (latent + 2 target) -> 2n sin/cos
        self.decoder = mlp(self.latent + 2, 2 * n_links, hidden, n_layers)

    def encode(self, sc, xy):
        mu, logvar = self.encoder(torch.cat([sc, xy], -1)).chunk(2, dim=-1)
        return mu, logvar.clamp(-12.0, 6.0)        # clamp keeps exp(logvar) from blowing up

    def decode(self, z, xy):
        """(B, latent), (B, 2) -> (B, 2n) sin/cos."""
        return self.decoder(torch.cat([z, xy], -1))

    def forward(self, sc, xy):
        """
        Training pass.
        Reparameterisation trick: instead of "draw z from N(mu, sigma^2)", which has no
        gradient, compute z = mu + sigma * eps with eps ~ N(0, 1).
        Example: mu = 0.4, sigma = 0.1, eps = -1.5 -> z = 0.4 + 0.1 * (-1.5) = 0.25,
        and z changes smoothly with mu and sigma, so gradients can flow back.
        """
        mu, logvar = self.encode(sc, xy)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode(z, xy), mu, logvar

    @torch.no_grad()
    def solve(self, xy, z=None):
        """Angles for targets xy (B, 2). Default z = 0, the centre of the bell curve."""
        if z is None:
            z = torch.zeros(xy.shape[0], self.latent, device=xy.device)
        return sincos_to_angles(self.decode(z, xy))

    @torch.no_grad()
    def sample(self, xy, k):
        """k different arms per target: xy (B, 2) -> angles (B, k, n) using z ~ N(0, I)."""
        B = xy.shape[0]
        z = torch.randn(B * k, self.latent, device=xy.device)
        th = sincos_to_angles(self.decode(z, xy.repeat_interleave(k, dim=0)))
        return th.view(B, k, self.n_links)


def cvae_loss(sc_hat, sc, mu, logvar, xy, beta, lam_fk, lam_unit):
    """
    Four terms (all averaged over the batch):

    1. recon : squared error between predicted and true sin/cos, summed over the 2n outputs.
               Example: true (sin, cos) = (0, 1), predicted (0.1, 0.9) -> 0.01 + 0.01 = 0.02
    2. kl    : how far the encoder's bell curve N(mu, sigma^2) is from N(0, 1), summed over z.
               Per dimension: 0.5 * (mu^2 + sigma^2 - 1 - log sigma^2).
               Example: mu = 0, sigma = 1 -> 0 (perfect).  mu = 2, sigma = 1 -> 0.5 * 4 = 2.
               Weighted by beta, which ramps up from 0 (KL annealing) so the decoder first
               learns to USE z before it is pushed towards the bell curve.
    3. fk    : ||FK(decoded angles) - target||^2 in m^2. This is "distal teaching"
               (Jordan & Rumelhart, 1992, Cognitive Science 16(3)): the network is
               taught through a known forward model, scoring WHERE THE HAND ENDS UP,
               so every correct arm scores 0 even if it differs from the data's arm.
               Example: hand at (0.502, 0.300), target (0.500, 0.300) -> 0.002^2 = 4e-6.
    4. unit  : pushes each (sin, cos) pair to length 1: (sin^2 + cos^2 - 1)^2.
               Example: (0.6, 0.6) -> 0.72 - 1 = -0.28 -> 0.078.
    """
    recon = ((sc_hat - sc) ** 2).sum(-1).mean()
    kl = (0.5 * (mu ** 2 + logvar.exp() - 1.0 - logvar)).sum(-1).mean()
    hand = fk_hand(sincos_to_angles(sc_hat))
    fk = ((hand - xy) ** 2).sum(-1).mean()
    unit = (((sincos_pairs(sc_hat) ** 2).sum(-1) - 1.0) ** 2).sum(-1).mean()
    total = recon + beta * kl + lam_fk * fk + lam_unit * unit
    return total, {"recon": recon.item(), "kl": kl.item(), "fk": fk.item(),
                   "unit": unit.item(), "total": total.item()}
