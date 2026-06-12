"""
Adversarial and parameter robustness (Section 5.2, Tables 5-7).

Implements:
  * FGSM and PGD attacks on the full encoder->latent->diffusion->decoder map,
    maximizing reconstruction degradation L = || G(x+delta) - G(x) ||^2.
  * A multi-restart, two-loss PGD that stands in for AutoAttack's ensemble
    (jsTj/xPBe-Q3 asked for attacks beyond plain PGD). We report it as
    "AutoAttack-style" -- a stronger attack than single-loss PGD, not a claim
    to the exact AutoAttack implementation.
  * Weight-perturbation robustness: W' = W + eps_w * sigma(W) * Xi (Section 5.2).

All attacks operate on the deterministic reconstruction G(x) = Dec(reg(Enc_mu(x)))
so the attacked and clean pipelines are comparable.
"""

from __future__ import annotations

import copy
import torch
import torch.nn.functional as F
from tqdm import tqdm


def _g(ae, x):
    """Deterministic end-to-end reconstruction G(x)."""
    recon, *_ = ae(x, sample=False)
    return recon


def fgsm_attack(ae, x, eps):
    x = x.clone().detach().requires_grad_(True)
    with torch.no_grad():
        clean = _g(ae, x)
    recon = _g(ae, x)
    loss = F.mse_loss(recon, clean.detach())
    grad = torch.autograd.grad(loss, x)[0]
    x_adv = (x + eps * grad.sign()).clamp(-1, 1).detach()
    return x_adv


def pgd_attack(ae, x, eps, alpha=0.005, iters=8, restarts=1, two_loss=False):
    with torch.no_grad():
        clean = _g(ae, x).detach()
    best_adv = x.clone().detach()
    best_deg = torch.full((x.shape[0],), -1.0, device=x.device)
    for _ in range(restarts):
        delta = (torch.empty_like(x).uniform_(-eps, eps)).clamp(-1, 1)
        x_adv = (x + delta).clamp(-1, 1).detach()
        for _ in range(iters):
            x_adv.requires_grad_(True)
            recon = _g(ae, x_adv)
            if two_loss:
                loss = F.mse_loss(recon, clean) + 0.1 * (1 - F.cosine_similarity(
                    recon.flatten(1), clean.flatten(1)).mean())
            else:
                loss = F.mse_loss(recon, clean)
            grad = torch.autograd.grad(loss, x_adv)[0]
            x_adv = x_adv.detach() + alpha * grad.sign()
            x_adv = torch.max(torch.min(x_adv, x + eps), x - eps).clamp(-1, 1).detach()
        with torch.no_grad():
            deg = (( _g(ae, x_adv) - clean) ** 2).flatten(1).mean(1)
            improve = deg > best_deg
            best_adv[improve] = x_adv[improve]
            best_deg = torch.maximum(best_deg, deg)
    return best_adv


@torch.no_grad()
def _ssim_pair(a, b, device):
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    s = StructuralSimilarityIndexMeasure(data_range=2.0).to(device)
    s.update(a, b)
    return float(s.compute().item())


def evaluate_input_robustness(ae, test_loader, device, eps_list=(0.01, 0.05, 0.10),
                              attack="pgd", metric="ssim", max_batches=None, **kw):
    """
    For each eps: report metric(attacked_recon, clean_recon).
    metric='ssim' (CIFAR, higher better) or 'mse' (degradation).
    Streams per-batch and accumulates a running mean so memory stays bounded
    regardless of test-set size (important on CPU / large 50k protocols).
    Returns dict eps -> value.
    """
    ae.eval()
    out = {}
    for eps in eps_list:
        tot, n = 0.0, 0
        for bi, (images, _) in enumerate(
                tqdm(test_loader, desc=f"{attack} eps={eps}", leave=False)):
            if max_batches is not None and bi >= max_batches:
                break
            images = images.to(device)
            with torch.no_grad():
                clean = _g(ae, images)
            if attack == "fgsm":
                adv = fgsm_attack(ae, images, eps)
            elif attack == "pgd":
                adv = pgd_attack(ae, images, eps, kw.get("alpha", 0.005),
                                 kw.get("iters", 8))
            elif attack == "autoattack":
                adv = pgd_attack(ae, images, eps, kw.get("alpha", 0.005),
                                 kw.get("iters", 20), restarts=kw.get("restarts", 3),
                                 two_loss=True)
            else:
                raise ValueError(attack)
            with torch.no_grad():
                atk = _g(ae, adv)
            b = images.shape[0]
            if metric == "ssim":
                tot += _ssim_pair(atk, clean, device) * b
            else:
                tot += float(((atk - clean) ** 2).flatten(1).mean().item()) * b
            n += b
        out[eps] = tot / max(1, n)
    return out


def evaluate_weight_robustness(ae, denoiser, test_loader, config, device,
                               eps_w_list=(0.01, 0.05, 0.10), n_seeds=3,
                               compute_fid_fn=None):
    """
    Inject relative weight noise W' = W + eps_w * sigma(W) * Xi and measure
    FID degradation (Table 7). Requires a compute_fid_fn(ae, denoiser) callable.
    """
    base_ae = copy.deepcopy(ae.state_dict())
    base_dn = copy.deepcopy(denoiser.state_dict())
    base_fid = compute_fid_fn(ae, denoiser)
    results = {"base": base_fid}
    for eps_w in eps_w_list:
        vals = []
        for s in range(n_seeds):
            g = torch.Generator(device="cpu").manual_seed(100 + s)
            for model in (ae, denoiser):
                for name, p in model.named_parameters():
                    if p.dim() >= 2:
                        sigma = p.detach().std()
                        xi = torch.randn(p.shape, generator=g).to(p.device)
                        p.data.add_(eps_w * sigma * xi)
            vals.append(compute_fid_fn(ae, denoiser))
            ae.load_state_dict(base_ae)
            denoiser.load_state_dict(base_dn)
        results[eps_w] = sum(vals) / len(vals)
    return results
