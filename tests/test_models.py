"""Autoencoder + denoiser: shapes, VAE stochasticity, matched interface."""
import torch
import pytest

from liquor.models import LiquorAutoencoder, LatentDenoiser
from liquor.baselines.registry import ALL_VARIANTS, make_variant_config


def test_vae_roundtrip_shapes(tiny_config, device):
    ae = LiquorAutoencoder(tiny_config).to(device)
    x = torch.randn(6, 1, 32, 32, device=device)
    recon, ztilde0, z0, mu, logvar = ae(x)
    assert recon.shape == x.shape
    assert z0.shape == (6, tiny_config["latent_dim"])
    assert ztilde0.shape == z0.shape
    assert mu.shape == logvar.shape == z0.shape


def test_vae_is_stochastic(tiny_config, device):
    """Reparameterized sampling must give different z across calls; sample=False
    must be deterministic."""
    ae = LiquorAutoencoder(tiny_config).to(device)
    x = torch.randn(4, 1, 32, 32, device=device)
    z_a, _, _ = ae.encode(x, sample=True)
    z_b, _, _ = ae.encode(x, sample=True)
    assert not torch.allclose(z_a, z_b)
    z_c, _, _ = ae.encode(x, sample=False)
    z_d, _, _ = ae.encode(x, sample=False)
    assert torch.allclose(z_c, z_d)


def test_denoiser_eps_shape(tiny_config, device):
    dn = LatentDenoiser(tiny_config["latent_dim"], width=64, depth=2,
                        time_dim=32).to(device)
    z = torch.randn(5, tiny_config["latent_dim"], device=device)
    t = torch.randint(0, 20, (5,), device=device)
    eps = dn(z, t)
    assert eps.shape == z.shape
    assert torch.isfinite(eps).all()


@pytest.mark.parametrize("variant", ALL_VARIANTS)
def test_matched_interface_all_variants(variant, tiny_config, device):
    """Every comparator must expose the identical AE interface so the pipeline
    is truly a matched control -- only the latent mechanism differs."""
    cfg = make_variant_config(tiny_config, variant)
    ae = LiquorAutoencoder(cfg).to(device)
    x = torch.randn(4, 1, 32, 32, device=device)
    recon, ztilde0, z0, mu, logvar = ae(x)
    assert recon.shape == x.shape
    assert ztilde0.shape == (4, cfg["latent_dim"])
    # regularize is callable and shape-preserving for all variants
    reg = ae.regularize(z0)
    assert reg.shape == z0.shape


def test_spectral_norm_toggle(tiny_config, device):
    dn = LatentDenoiser(tiny_config["latent_dim"], width=64, depth=2,
                        time_dim=32, spectral_norm_on=True).to(device)
    z = torch.randn(3, tiny_config["latent_dim"], device=device)
    t = torch.randint(0, 20, (3,), device=device)
    assert dn(z, t).shape == z.shape
