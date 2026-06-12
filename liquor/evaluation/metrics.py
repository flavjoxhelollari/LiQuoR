"""
Core generative metrics: FID and SSIM.

Addresses jsTj-W3 ("FID with only 5K samples; standard is 50K"): `fid_samples`
is a config knob; reproduce_paper exposes a `--fid_samples 50000` switch and the
README documents the simulation-cost tradeoff explicitly.
"""

from __future__ import annotations

import torch
from tqdm import tqdm

from ..training.diffusion import sample_images


def _to_uint8_rgb(x):
    x = ((x + 1) / 2).clamp(0, 1)
    x = (x * 255).round().to(torch.uint8)
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    return x


# --------------------------------------------------------------------------- #
# Offline FID fallback.
# The standard FID uses InceptionV3 features (pretrained weights). In sandboxed
# environments those weights cannot be downloaded, so we provide a deterministic
# random-projection feature extractor as a fallback. It yields a *Frechet
# distance in a fixed feature space* with the same monotonic behaviour (lower =
# closer distributions) usable for relative comparison and CI, but the ABSOLUTE
# numbers are NOT comparable to the paper's Inception-FID. The backend used is
# recorded so results are never silently mislabeled.
# --------------------------------------------------------------------------- #
_RP_CACHE = {}


def _rp_features(x_uint8, device, dim=2048):
    x = x_uint8.float() / 255.0  # B,3,H,W in [0,1]
    B = x.shape[0]
    x = torch.nn.functional.adaptive_avg_pool2d(x, 16).reshape(B, -1)
    in_dim = x.shape[1]
    key = (in_dim, dim)
    if key not in _RP_CACHE:
        g = torch.Generator().manual_seed(12345)
        W = torch.randn(in_dim, dim, generator=g) / (in_dim ** 0.5)
        _RP_CACHE[key] = W
    W = _RP_CACHE[key].to(device)
    return torch.relu(x.to(device) @ W)


def _frechet(mu1, s1, mu2, s2, eps=1e-6):
    import numpy as np
    from scipy import linalg
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm((s1 + eps * np.eye(s1.shape[0])) @
                              (s2 + eps * np.eye(s2.shape[0])), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


@torch.no_grad()
def _compute_fid_offline(ae, denoiser, test_loader, config, device, ema,
                         n_samples):
    import numpy as np
    real_feats, fake_feats = [], []
    n_real = 0
    for images, _ in tqdm(test_loader, desc="FID(rp) real", leave=False):
        f = _rp_features(_to_uint8_rgb(images.to(device)), device)
        real_feats.append(f.cpu())
        n_real += images.shape[0]
        if n_real >= n_samples:
            break
    n_fake = 0
    bs = config.get("eval_batch_size", 256)
    while n_fake < n_samples:
        nb = min(bs, n_samples - n_fake)
        fake = sample_images(ae, denoiser, nb, config, device, ema)
        fake_feats.append(_rp_features(_to_uint8_rgb(fake), device).cpu())
        n_fake += nb
    R = torch.cat(real_feats).numpy()
    F = torch.cat(fake_feats).numpy()
    return _frechet(R.mean(0), np.cov(R, rowvar=False),
                    F.mean(0), np.cov(F, rowvar=False))


@torch.no_grad()
def compute_fid(ae, denoiser, test_loader, config, device, ema=None,
                n_samples=None):
    n_samples = n_samples or config.get("fid_samples", 5000)
    backend = config.get("fid_backend", "auto")
    if backend in ("auto", "inception"):
        try:
            return _compute_fid_inception(ae, denoiser, test_loader, config,
                                          device, ema, n_samples)
        except Exception as e:
            if backend == "inception":
                raise
            import warnings
            warnings.warn(
                f"[liquor.eval] Inception-FID unavailable ({type(e).__name__}); "
                f"using offline random-projection Frechet distance. Absolute "
                f"values are NOT paper-comparable. Install torch-fidelity and "
                f"allow weight download for standard FID.")
    return _compute_fid_offline(ae, denoiser, test_loader, config, device,
                                ema, n_samples)


@torch.no_grad()
def _compute_fid_inception(ae, denoiser, test_loader, config, device, ema,
                           n_samples):
    from torchmetrics.image.fid import FrechetInceptionDistance
    fid = FrechetInceptionDistance(feature=config.get("fid_feature", 2048),
                                   normalize=True).to(device)
    ae.eval()

    n_real = 0
    for images, _ in tqdm(test_loader, desc="FID real", leave=False):
        images = images.to(device)
        fid.update(_to_uint8_rgb(images), real=True)
        n_real += images.shape[0]
        if n_real >= n_samples:
            break

    n_fake = 0
    bs = config.get("eval_batch_size", 256)
    pbar = tqdm(total=n_samples, desc="FID fake", leave=False)
    while n_fake < n_samples:
        nb = min(bs, n_samples - n_fake)
        fake = sample_images(ae, denoiser, nb, config, device, ema)
        fid.update(_to_uint8_rgb(fake), real=False)
        n_fake += nb
        pbar.update(nb)
    pbar.close()
    return float(fid.compute().item())


@torch.no_grad()
def compute_recon_ssim(ae, test_loader, device, max_batches=None):
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    ssim = StructuralSimilarityIndexMeasure(data_range=2.0).to(device)
    ae.eval()
    for i, (images, _) in enumerate(tqdm(test_loader, desc="SSIM", leave=False)):
        images = images.to(device)
        recon, *_ = ae(images, sample=False)
        ssim.update(recon, images)
        if max_batches and i + 1 >= max_batches:
            break
    return float(ssim.compute().item())


@torch.no_grad()
def reconstruct(ae, x):
    recon, *_ = ae(x, sample=False)
    return recon
