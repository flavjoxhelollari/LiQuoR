"""DDPM schedules and reverse-process sampling (Section 3.2)."""

from __future__ import annotations

import math
import torch
from tqdm import tqdm


def cosine_schedule(T, s=0.008):
    steps = T + 1
    x = torch.linspace(0, T, steps)
    ac = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    betas = 1 - (ac[1:] / ac[:-1])
    return torch.clip(betas, 1e-4, 0.999)


def linear_schedule(T, beta1=1e-4, beta2=0.02, scale=1.0):
    return torch.linspace(beta1 * scale, beta2 * scale, T).clamp(1e-5, 0.999)


def make_schedule(T, kind="cosine", scale=1.0, device="cpu"):
    betas = cosine_schedule(T) if kind == "cosine" else linear_schedule(T, scale=scale)
    betas = betas.to(device)
    alphas = 1.0 - betas
    acp = torch.cumprod(alphas, dim=0)
    return {
        "betas": betas, "alphas": alphas, "alphas_cumprod": acp,
        "sqrt_acp": torch.sqrt(acp), "sqrt_1m_acp": torch.sqrt(1 - acp),
        "sqrt_recip_alphas": torch.sqrt(1.0 / alphas),
        "posterior_var": betas * (1 - torch.cat(
            [torch.ones(1, device=device), acp[:-1]])) / (1 - acp),
    }


def extract(a, t, shape):
    out = a.gather(-1, t)
    return out.reshape(t.shape[0], *((1,) * (len(shape) - 1)))


@torch.no_grad()
def sample_latents(denoiser, n, latent_dim, T, device, ema=None,
                   schedule_kind="cosine", schedule_scale=1.0, progress=False):
    backup = None
    if ema is not None:
        backup = {k: v.detach().clone() for k, v in denoiser.state_dict().items()}
        ema.copy_to(denoiser)
    denoiser.eval()
    sch = make_schedule(T, schedule_kind, schedule_scale, device)
    z = torch.randn(n, latent_dim, device=device)
    it = reversed(range(T))
    if progress:
        it = tqdm(it, total=T, desc="sampling", leave=False)
    for t in it:
        tb = torch.full((n,), t, device=device, dtype=torch.long)
        eps = denoiser(z, tb)
        beta = extract(sch["betas"], tb, z.shape)
        s1m = extract(sch["sqrt_1m_acp"], tb, z.shape)
        sra = extract(sch["sqrt_recip_alphas"], tb, z.shape)
        mean = sra * (z - beta * eps / s1m)
        if t > 0:
            pv = extract(sch["posterior_var"], tb, z.shape)
            z = mean + torch.sqrt(pv) * torch.randn_like(z)
        else:
            z = mean
    if backup is not None:
        denoiser.load_state_dict(backup)
    return z


@torch.no_grad()
def sample_images(ae, denoiser, n, config, device, ema=None, progress=False):
    ae.eval()
    z = sample_latents(denoiser, n, config["latent_dim"], config["timesteps"],
                       device, ema, config.get("schedule_kind", "cosine"),
                       config.get("schedule_scale", 1.0), progress)
    return ae.decode(z)
