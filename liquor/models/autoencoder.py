"""
VAE with a latent regularizer (quantum noisy PQC, or a matched classical control).

Architecture (Section 3, Table 4), shared across every variant:

    x --Enc--> feature map (256,4,4) --flatten--> R^4096 = z0   (VAE latent)
       z0 --proj--> R^64 --amplitude embed--> noisy PQC --<Z>--> R^6
          --proj back--> R^4096 = ztilde0   (regularized latent)
    ztilde0 --Dec--> xhat

Only the bottleneck map z0 -> ztilde0 differs between variants:
  * quantum          : Linear(4096->64) -> amplitude PQC + noise -> Linear(6->4096)
  * noiseless        : identical PQC with gamma = 0
  * gauss            : Linear(4096->64) -> additive N(0, sigma^2) -> Linear(64->4096)
  * bottleneck_clean : same compression, no noise (isolates the compression
                       confound flagged by xHCx-W3)
  * identity         : no compression (full-capacity classical LDM reference)

The dropout / spectral-norm / weight-decay baselines apply their mechanism to
this same interface (see liquor.baselines). This matched design answers
"is the gain just a narrow stochastic bottleneck?" (xHCx-W3, xP38-Q): every
control keeps the same encoder, decoder, compression width, and diffusion
kernel, so attribution is clean.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .quantum import QuantumBlock


FEATURE_PRESETS = {"tiny": (16, 32), "small": (32, 64),
                   "base": (64, 128), "wide": (96, 192),
                   "paper": (64, 128, 256)}  # 3 downsamples: 32->4, 256ch -> (256,4,4)=4096


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        norm = (lambda c: nn.GroupNorm(min(8, c), c)) if cout >= 4 else (lambda c: nn.Identity())
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), norm(cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1), norm(cout), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class Encoder(nn.Module):
    def __init__(self, in_ch, features):
        super().__init__()
        self.blocks = nn.ModuleList()
        prev = in_ch
        for f in features:
            self.blocks.append(ConvBlock(prev, f))
            prev = f
        self.pool = nn.AvgPool2d(2)
        self.out_channels = features[-1]

    def forward(self, x):
        for b in self.blocks:
            x = self.pool(b(x))
        return x


class Decoder(nn.Module):
    def __init__(self, out_ch, channels):
        super().__init__()
        self.ups, self.blocks = nn.ModuleList(), nn.ModuleList()
        for i in range(len(channels) - 1):
            self.ups.append(nn.ConvTranspose2d(channels[i], channels[i + 1], 2, stride=2))
            self.blocks.append(ConvBlock(channels[i + 1], channels[i + 1]))
        self.final = nn.Conv2d(channels[-1], out_ch, 1)

    def forward(self, x):
        for up, blk in zip(self.ups, self.blocks):
            x = blk(up(x))
        return torch.tanh(self.final(x))


class LatentRegularizer(nn.Module):
    """Swappable bottleneck z0 (R^4096) -> ztilde0 (R^4096)."""

    def __init__(self, cfg):
        super().__init__()
        self.kind = cfg["mode"]
        self.latent_dim = cfg["latent_dim"]
        self.n_qubits = cfg["n_qubits"]
        self.embedding = cfg.get("embedding", "amplitude")
        self.gauss_sigma = float(cfg.get("gauss_sigma", cfg.get("gamma", 0.05)))
        self.dropout_p = float(cfg.get("dropout_p", 0.0))

        comp = 2 ** self.n_qubits if self.embedding == "amplitude" else self.n_qubits
        self.comp_dim = comp
        self.to_comp = nn.Linear(self.latent_dim, comp)
        readout_dim = self.n_qubits if self.kind in ("quantum", "noiseless") else comp
        self.from_comp = nn.Linear(readout_dim, self.latent_dim)
        self.dropout = nn.Dropout(self.dropout_p) if self.dropout_p > 0 else nn.Identity()

        if self.kind in ("quantum", "noiseless"):
            gamma = cfg["gamma"] if self.kind == "quantum" else 0.0
            self.qblock = QuantumBlock(
                n_qubits=self.n_qubits, depth=cfg["depth"], gamma=gamma,
                noise_type=cfg["noise_type"], noise_placement=cfg["noise_placement"],
                embedding=self.embedding)
        else:
            self.qblock = None

    @staticmethod
    def _safe_norm(x, eps=1e-8):
        x = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
        return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)

    def compress(self, z0):
        c = torch.tanh(self.to_comp(z0))
        if self.embedding == "amplitude" and self.kind in ("quantum", "noiseless"):
            c = self._safe_norm(c)
        return c

    def forward(self, z0):
        c = self.dropout(self.compress(z0))
        if self.kind in ("quantum", "noiseless"):
            r = self.qblock(c)
        elif self.kind == "gauss":
            r = c + self.gauss_sigma * torch.randn_like(c) if self.training else c
        elif self.kind in ("bottleneck_clean", "identity"):
            r = c
        else:
            raise ValueError(f"Unknown regularizer kind: {self.kind!r}")
        return self.from_comp(r)


class LiquorAutoencoder(nn.Module):
    """Full VAE + latent regularizer."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        feats = FEATURE_PRESETS[config["model_scale"]]
        self.encoder = Encoder(config["in_channels"], feats)

        with torch.no_grad():
            dummy = torch.zeros(1, config["in_channels"],
                                config["img_size"], config["img_size"])
            fm = self.encoder(dummy)
            self.fm_shape = tuple(fm.shape[1:])
            self.flat_dim = int(np.prod(self.fm_shape))

        self.latent_dim = config["latent_dim"]
        self.fc_mu = nn.Linear(self.flat_dim, self.latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim, self.latent_dim)
        self.regularizer = LatentRegularizer(config)
        self.from_latent = nn.Linear(self.latent_dim, self.flat_dim)
        dec_channels = [feats[-1]] + list(reversed(feats[:-1])) + [feats[0]]
        self.decoder = Decoder(config["in_channels"], dec_channels)
        self.img_size = config["img_size"]

    def encode_dist(self, x):
        fm = self.encoder(x).flatten(1)
        return self.fc_mu(fm), self.fc_logvar(fm).clamp(-8, 8)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def encode(self, x, sample=True):
        mu, logvar = self.encode_dist(x)
        z0 = self.reparameterize(mu, logvar) if sample else mu
        return z0, mu, logvar

    def regularize(self, z0):
        return self.regularizer(z0)

    def encode_regularized(self, x, sample=True):
        z0, mu, logvar = self.encode(x, sample=sample)
        return self.regularize(z0), z0, mu, logvar

    def decode(self, z):
        h = self.from_latent(z).view(-1, *self.fm_shape)
        xhat = self.decoder(h)
        if xhat.shape[-2:] != (self.img_size, self.img_size):
            xhat = F.interpolate(xhat, size=(self.img_size, self.img_size),
                                 mode="bilinear", align_corners=False)
        return xhat

    def forward(self, x, sample=True):
        ztilde0, z0, mu, logvar = self.encode_regularized(x, sample=sample)
        return self.decode(ztilde0), ztilde0, z0, mu, logvar

    @classmethod
    def from_config(cls, config):
        return cls(config)
