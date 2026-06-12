"""
Baseline / comparator registry (answers jsTj-W4, xHCx-W2, xP38, xPBe-Q3).

Each entry returns a config *patch* applied on top of a base config. ALL of them
share the encoder, decoder, compression width (2**n=64), diffusion kernel,
denoiser backbone, optimizer budget, and evaluation protocol. Only the latent
regularization mechanism changes. This is the matched-control protocol the
authors described in their rebuttal to xHCx, now made concrete and runnable.

Implemented comparators
-----------------------
  liquor            : quantum noisy PQC (the method)
  noiseless         : same PQC, gamma = 0
  gauss_latent      : additive Gaussian noise in the 64-d code
  bottleneck_gauss  : matched compression + Gaussian (controls the compression
                      confound, xHCx-W3)
  bottleneck_clean  : matched compression, no noise
  dropout           : standard dropout (Srivastava et al.) on the 64-d code
  specnorm          : spectral normalization (Miyato et al.) on the denoiser
  weight_decay      : AdamW weight decay on the denoiser
  classical_ldm     : full-capacity classical LDM (no quantum bottleneck)

Provenance of each comparator (the detail xHCx asked for) lives in BASELINE_REFS.
"""

from __future__ import annotations
import copy

BASELINE_REFS = {
    "specnorm": "Miyato et al., Spectral Normalization for GANs, ICLR 2018",
    "dropout": "Srivastava et al., Dropout, JMLR 2014",
    "weight_decay": "AdamW decoupled weight decay (Loshchilov & Hutter 2019)",
    "gauss_latent": "Additive latent Gaussian perturbation (paper Gaussian ablation)",
    "bottleneck_gauss": "Matched classical bottleneck + Gaussian (rebuttal control)",
    "bottleneck_clean": "Matched classical bottleneck, deterministic (rebuttal control)",
    "noiseless": "Noiseless PQC ablation (gamma=0)",
    "classical_ldm": "Full classical latent diffusion (Rombach et al. 2022 style)",
    "liquor": "Ours: noisy CPTP quantum channel regularizer",
}


def _patch(base, **kw):
    cfg = copy.deepcopy(base)
    cfg.update(kw)
    return cfg


def make_variant_config(base, variant):
    """Return a fully-resolved config for the named comparator."""
    v = variant
    if v == "liquor":
        return _patch(base, mode="quantum", spectral_norm=False, dropout_p=0.0)
    if v == "noiseless":
        return _patch(base, mode="noiseless", spectral_norm=False, dropout_p=0.0)
    if v == "gauss_latent":
        return _patch(base, mode="gauss", spectral_norm=False, dropout_p=0.0,
                      gauss_sigma=base.get("gamma", 0.05))
    if v == "bottleneck_gauss":
        return _patch(base, mode="gauss", spectral_norm=False, dropout_p=0.0,
                      gauss_sigma=base.get("gamma", 0.05))
    if v == "bottleneck_clean":
        return _patch(base, mode="bottleneck_clean", spectral_norm=False,
                      dropout_p=0.0)
    if v == "dropout":
        return _patch(base, mode="bottleneck_clean", spectral_norm=False,
                      dropout_p=base.get("dropout_p", 0.10))
    if v == "specnorm":
        return _patch(base, mode="bottleneck_clean", spectral_norm=True,
                      dropout_p=0.0)
    if v == "weight_decay":
        return _patch(base, mode="bottleneck_clean", spectral_norm=False,
                      dropout_p=0.0, diff_weight_decay=base.get("wd", 1e-2))
    if v == "classical_ldm":
        return _patch(base, mode="identity", spectral_norm=False, dropout_p=0.0)
    raise ValueError(f"Unknown variant {variant!r}. "
                     f"Valid: {sorted(BASELINE_REFS)}")


ALL_VARIANTS = ["liquor", "specnorm", "dropout", "noiseless",
                "bottleneck_gauss", "gauss_latent", "bottleneck_clean",
                "weight_decay", "classical_ldm"]
