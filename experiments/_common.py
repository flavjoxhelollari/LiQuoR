"""Shared helpers for LIQUOR experiment drivers.

Builds models/configs consistently so every driver and every baseline variant
goes through the same construction path (the matched-control protocol that
answers the compression-confound criticism of reviewers xHCx / xP38).
"""
import os
import copy
import yaml
import torch

from liquor.models import LiquorAutoencoder, LatentDenoiser
from liquor.training import (train_autoencoder, build_regularized_latents,
                             train_diffusion)
from liquor.baselines.registry import make_variant_config
from liquor.utils.common import set_seed, JsonLogger, count_trainable


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def merge_overrides(config, overrides):
    """overrides: dict of key->value (already typed) applied on a copy."""
    cfg = copy.deepcopy(config)
    for k, v in (overrides or {}).items():
        cfg[k] = v
    return cfg


def get_device(prefer="auto"):
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda" or (prefer == "auto" and torch.cuda.is_available()):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def build_models(config, device):
    ae = LiquorAutoencoder(config).to(device)
    denoiser = LatentDenoiser(
        latent_dim=config["latent_dim"],
        width=config.get("denoiser_width", 512),
        depth=config.get("denoiser_depth", 4),
        time_dim=config.get("time_embed_dim", 128),
        spectral_norm_on=config.get("spectral_norm", False),
    ).to(device)
    return ae, denoiser


def variant_config(base_config, variant):
    """Return a config for a named matched-control variant."""
    return make_variant_config(base_config, variant)


def train_full_pipeline(config, train_loader, device, logger=None,
                        verbose=True):
    """Run the complete LIQUOR pipeline for one config:
       VAE -> regularized latents -> diffusion (+ alignment loss).
    Returns (ae, denoiser, ema, stats).
    """
    ae, denoiser = build_models(config, device)
    stats = {}

    if verbose:
        print(f"  [params] trainable (excl. quantum) = "
              f"{count_trainable(ae, exclude_quantum=True) + count_trainable(denoiser):,}")

    # 1) VAE
    train_autoencoder(ae, train_loader, config, device, logger=logger)

    # 2) regularized latents ztilde0 (the fix: diffusion trains on these)
    z_train = build_regularized_latents(ae, train_loader, device)
    stats["n_latents"] = int(z_train.shape[0])

    # 3) diffusion with the ACTUAL quantum alignment loss (ae passed in).
    # train_diffusion builds + returns the EMA tracked during training.
    denoiser, ema = train_diffusion(denoiser, z_train, config, device,
                                    ae=ae, logger=logger)

    return ae, denoiser, ema, stats


def save_checkpoint(path, ae, denoiser, config, ema=None, extra=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "ae": ae.state_dict(),
        "denoiser": denoiser.state_dict(),
        "config": config,
    }
    if ema is not None:
        payload["ema"] = ema.shadow if hasattr(ema, "shadow") else None
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)
    return path


def load_checkpoint(path, device):
    payload = torch.load(path, map_location=device, weights_only=False)
    config = payload["config"]
    ae, denoiser = build_models(config, device)
    ae.load_state_dict(payload["ae"])
    denoiser.load_state_dict(payload["denoiser"])
    ema = None
    if payload.get("ema") is not None:
        from liquor.training.ema import EMA
        ema = EMA(denoiser, decay=config.get("ema_decay", 0.999))
        ema.shadow = payload["ema"]
    return ae, denoiser, ema, config
