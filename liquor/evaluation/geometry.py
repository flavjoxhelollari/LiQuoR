"""
Latent geometry diagnostics (Fig. 6) and trainability diagnostics (Fig. 7, 10).

  * latent_smoothness: perceptual-path-length-style proxy. Interpolate between
    latent codes and measure mean decoded-image change per unit latent step.
    Lower = smoother (Fig. 6a).
  * prior_match_ks: KS statistic of the regularized latent vs a standard Gaussian
    (Fig. 6b). Lower = better prior matching.
  * gradient_variance_vs_depth: barren-plateau diagnostic (Fig. 10) -- variance
    of PQC-angle gradients as circuit depth grows, with and without noise.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def latent_smoothness(ae, z_latents, device, n_pairs=256, n_interp=8):
    """Mean decoded-image L2 change along latent interpolations (PPL proxy)."""
    ae.eval()
    z = z_latents.to(device)
    idx_a = torch.randint(0, z.shape[0], (n_pairs,), device=device)
    idx_b = torch.randint(0, z.shape[0], (n_pairs,), device=device)
    za, zb = z[idx_a], z[idx_b]
    total = 0.0
    prev = ae.decode(za)
    for k in range(1, n_interp + 1):
        t = k / n_interp
        cur = ae.decode((1 - t) * za + t * zb)
        total += (cur - prev).pow(2).flatten(1).mean(1).mean().item()
        prev = cur
    return total / n_interp


@torch.no_grad()
def prior_match_ks(z_latents):
    """KS statistic between standardized latents and N(0,1) (Fig. 6b)."""
    from scipy.stats import kstest
    z = z_latents.flatten().cpu().numpy()
    z = (z - z.mean()) / (z.std() + 1e-8)
    sample = np.random.choice(z, size=min(20000, z.size), replace=False)
    return float(kstest(sample, "norm").statistic)


def gradient_variance_vs_depth(config, device, depths=(2, 4, 6, 8, 12, 16, 20),
                               gammas=(0.0, 0.02, 0.05), n_samples=32):
    """
    Barren-plateau diagnostic (Fig. 10). For each depth and noise strength,
    measure the variance of d<Z>/d(theta) across random circuit instances.
    """
    from ..models.quantum import QuantumBlock
    results = {g: [] for g in gammas}
    for g in gammas:
        for L in depths:
            qb = QuantumBlock(n_qubits=config["n_qubits"], depth=L, gamma=g,
                              noise_type=config["noise_type"],
                              noise_placement=config["noise_placement"],
                              embedding=config.get("embedding", "amplitude")).to(device)
            grads = []
            for _ in range(n_samples):
                x = torch.randn(1, qb.input_dim(), device=device)
                if qb.embedding == "amplitude":
                    x = x / x.norm(dim=-1, keepdim=True)
                qb.zero_grad()
                out = qb(x).sum()
                out.backward()
                grads.append(qb.weights.grad.detach().reshape(-1).clone())
                qb.weights.grad = None
            G = torch.stack(grads)
            results[g].append(float(G.var(dim=0).mean().item()))
    return {"depths": list(depths), "variance": results}
