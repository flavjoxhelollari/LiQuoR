"""Training: the central bug-fix invariant — alignment loss is actually computed
and nonzero — plus parameter accounting and the regularized-latent pipeline."""
import torch

from liquor.models import LiquorAutoencoder, LatentDenoiser
from liquor.training import (train_autoencoder, build_regularized_latents,
                             train_diffusion)
from liquor.utils.common import count_trainable, set_seed


def _loader(n=64, bs=32):
    x = torch.randn(n, 1, 32, 32)
    y = torch.zeros(n, dtype=torch.long)
    ds = torch.utils.data.TensorDataset(x, y)
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True)


def test_regularized_latents_extracted(tiny_config, device):
    set_seed(0)
    ae = LiquorAutoencoder(tiny_config).to(device)
    z = build_regularized_latents(ae, _loader(), device)
    assert z.shape == (64, tiny_config["latent_dim"])
    assert torch.isfinite(z).all()


def test_alignment_loss_is_active(tiny_config, device, capsys):
    """Regression test for the ORIGINAL bug: the quantum alignment loss was
    never computed. With ae passed and lambda_q>0 it must be > 0."""
    set_seed(0)
    cfg = dict(tiny_config, lambda_q=0.5)
    ae = LiquorAutoencoder(cfg).to(device)
    train_autoencoder(ae, _loader(), cfg, device)
    z = build_regularized_latents(ae, _loader(), device)

    captured = {}

    class Probe:
        def log(self, d):
            captured.update(d)

    dn = LatentDenoiser(cfg["latent_dim"], width=64, depth=2,
                        time_dim=32).to(device)
    train_diffusion(dn, z, cfg, device, ae=ae, logger=Probe())
    assert "diff/align" in captured
    assert captured["diff/align"] > 0.0


def test_alignment_off_without_ae(tiny_config, device):
    """If ae is not passed, alignment must stay exactly zero (no phantom loss)."""
    set_seed(0)
    z = torch.randn(64, tiny_config["latent_dim"])
    captured = {}

    class Probe:
        def log(self, d):
            captured.update(d)

    dn = LatentDenoiser(tiny_config["latent_dim"], width=64, depth=2,
                        time_dim=32).to(device)
    train_diffusion(dn, z, tiny_config, device, ae=None, logger=Probe())
    assert captured.get("diff/align", 0.0) == 0.0


def test_quantum_params_excluded_from_capacity(tiny_config, device):
    """Fig 2 fairness: PQC angles must be excludable from the capacity budget."""
    ae = LiquorAutoencoder(tiny_config).to(device)
    incl = count_trainable(ae, exclude_quantum=False)
    excl = count_trainable(ae, exclude_quantum=True)
    n_angles = ae.regularizer.qblock.weights.numel()  # (depth, n_qubits, 2)
    assert n_angles > 0
    assert incl - excl == n_angles
