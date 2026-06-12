"""
Latent-space score / noise-prediction network S_psi(z_t, t)  (Section 3.2).

eps-prediction MLP with sinusoidal timestep conditioning and residual blocks.

Additions over the original release:
  * Optional spectral normalization on every linear layer. Needed for the
    Spectral-Norm baseline (jsTj-W4, xHCx-W2) and as the practical enforcement
    of the Lipschitz bound L_S in Prop. 4.7 / Appendix B.1.
  * `monotonicity_residual`: held-out audit of the strong-monotonicity
    assumption (Def. 4.2), so Theorem 4.8 is reported as a conditional guarantee
    with an empirical monitor (xHCx-W1, xPBe-Q4, xP38).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm


def sinusoidal_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / max(1, half - 1))
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = torch.nn.functional.pad(emb, (0, 1))
    return emb


def _maybe_sn(layer, use):
    return spectral_norm(layer) if use else layer


class LatentDenoiser(nn.Module):
    def __init__(self, latent_dim, width=512, depth=4, time_dim=128,
                 spectral_norm_on=False):
        super().__init__()
        self.latent_dim = latent_dim
        self.spectral_norm_on = spectral_norm_on
        sn = spectral_norm_on
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            _maybe_sn(nn.Linear(time_dim, width), sn), nn.SiLU(),
            _maybe_sn(nn.Linear(width, width), sn))
        self.input_proj = _maybe_sn(nn.Linear(latent_dim, width), sn)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.SiLU(), _maybe_sn(nn.Linear(width, width), sn),
                          nn.SiLU(), _maybe_sn(nn.Linear(width, width), sn))
            for _ in range(depth)])
        self.output_proj = nn.Sequential(
            nn.SiLU(), _maybe_sn(nn.Linear(width, latent_dim), sn))

    def forward(self, z_t, t):
        te = self.time_mlp(sinusoidal_embedding(t, self.time_dim))
        h = self.input_proj(z_t) + te
        for blk in self.blocks:
            h = h + blk(h)
        return self.output_proj(h)

    @torch.no_grad()
    def monotonicity_residual(self, z, t, mu=0.0):
        """mean ReLU(mu||dz||^2 - <S(z)-S(z'),dz>) and fraction-satisfied."""
        zp = z[torch.randperm(z.shape[0], device=z.device)]
        ds = self(z, t) - self(zp, t)
        dz = z - zp
        inner = (ds * dz).sum(-1)
        sq = dz.pow(2).sum(-1)
        slack = torch.relu(mu * sq - inner)
        frac = (inner >= mu * sq).float().mean().item()
        return slack.mean().item(), frac

    @classmethod
    def from_config(cls, config):
        return cls(latent_dim=config["latent_dim"],
                   width=config.get("denoiser_width", 512),
                   depth=config.get("denoiser_depth", 4),
                   time_dim=config.get("time_embed_dim", 128),
                   spectral_norm_on=config.get("spectral_norm", False))
