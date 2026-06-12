"""Shared pytest fixtures. All tests run on CPU with a tiny config so the full
suite finishes quickly and offline (synthetic data, no downloads)."""
import os
import sys

os.environ.setdefault("LIQUOR_SYNTHETIC", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch


@pytest.fixture(scope="session")
def device():
    return torch.device("cpu")


@pytest.fixture
def tiny_config():
    """Small but structurally complete config (paper architecture preset)."""
    return {
        "dataset": "MNIST", "in_channels": 1, "img_size": 32,
        "subset_size": 64, "test_subset": 64,
        "ae_epochs": 1, "ae_batch_size": 32, "ae_lr": 1e-3,
        "lambda_kl": 1e-4, "weight_decay": 0.0, "amp": False, "grad_clip": 5.0,
        "diff_epochs": 1, "diff_batch_size": 32, "diff_lr": 2e-4,
        "diff_weight_decay": 0.0, "timesteps": 20, "schedule_kind": "cosine",
        "schedule_scale": 1.0, "lambda_q": 0.1, "mono_penalty": 0.0,
        "mono_mu": 0.05,
        "model_scale": "tiny", "latent_dim": 64, "denoiser_width": 64,
        "denoiser_depth": 2, "time_embed_dim": 32, "spectral_norm": False,
        "mode": "quantum", "n_qubits": 4, "depth": 2, "gamma": 0.05,
        "noise_type": "phase_flip", "noise_placement": "per_layer",
        "embedding": "amplitude",
        "use_ema": True, "ema_decay": 0.99, "fid_samples": 32,
        "fid_feature": 64, "eval_batch_size": 32, "num_workers": 0,
        "seed": 0, "quiet": True,
    }
