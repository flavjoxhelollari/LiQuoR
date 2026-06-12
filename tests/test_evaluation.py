"""Evaluation utilities: attacks respect budgets; metrics return finite scalars."""
import torch

from liquor.models import LiquorAutoencoder
from liquor.evaluation.robustness import (fgsm_attack, pgd_attack,
                                          evaluate_input_robustness)
from liquor.evaluation.geometry import prior_match_ks, latent_smoothness


def _ae(tiny_config, device):
    return LiquorAutoencoder(tiny_config).to(device)


def test_fgsm_respects_linf(tiny_config, device):
    ae = _ae(tiny_config, device)
    x = torch.randn(4, 1, 32, 32, device=device).clamp(-1, 1)
    adv = fgsm_attack(ae, x, eps=0.05)
    assert (adv - x).abs().max() <= 0.05 + 1e-5
    assert adv.min() >= -1 - 1e-5 and adv.max() <= 1 + 1e-5


def test_pgd_respects_linf(tiny_config, device):
    ae = _ae(tiny_config, device)
    x = torch.randn(4, 1, 32, 32, device=device).clamp(-1, 1)
    adv = pgd_attack(ae, x, eps=0.05, alpha=0.01, iters=4, restarts=2)
    assert (adv - x).abs().max() <= 0.05 + 1e-4


def test_input_robustness_streaming(tiny_config, device):
    ae = _ae(tiny_config, device)
    x = torch.randn(32, 1, 32, 32).clamp(-1, 1)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, torch.zeros(32, dtype=torch.long)),
        batch_size=16)
    out = evaluate_input_robustness(ae, loader, device, eps_list=(0.05,),
                                    attack="fgsm", metric="mse", max_batches=2)
    assert 0.05 in out and out[0.05] >= 0.0


def test_geometry_scalars(tiny_config, device):
    ae = _ae(tiny_config, device)
    z = torch.randn(128, tiny_config["latent_dim"], device=device)
    ks = prior_match_ks(z)
    ppl = latent_smoothness(ae, z, device, n_pairs=16, n_interp=4)
    assert 0.0 <= ks <= 1.0
    assert ppl >= 0.0
