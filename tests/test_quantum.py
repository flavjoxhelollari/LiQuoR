"""Quantum block: shapes, batching, gradients, noise contraction."""
import torch
import pytest

from liquor.models.quantum import (QuantumBlock, CHANNEL_CONTRACTION,
                                    VALID_NOISE)


@pytest.mark.parametrize("noise", sorted(VALID_NOISE))
def test_forward_shape_and_batch(noise, device):
    qb = QuantumBlock(n_qubits=4, depth=2, gamma=0.05, noise_type=noise,
                      noise_placement="per_layer", embedding="amplitude").to(device)
    x = torch.randn(8, qb.input_dim(), device=device)
    x = x / x.norm(dim=-1, keepdim=True)
    out = qb(x)
    assert out.shape == (8, 4)
    assert torch.isfinite(out).all()
    # Z-expectations are bounded in [-1, 1]
    assert out.abs().max() <= 1.0 + 1e-4


def test_gradients_flow_to_weights(device):
    qb = QuantumBlock(4, 3, 0.05, "phase_flip", "per_layer", "amplitude").to(device)
    x = torch.randn(4, qb.input_dim(), device=device)
    x = x / x.norm(dim=-1, keepdim=True)
    qb(x).sum().backward()
    assert qb.weights.grad is not None
    assert torch.isfinite(qb.weights.grad).all()
    assert qb.weights.grad.abs().sum() > 0


def test_noise_reduces_purity(device):
    """A noisy channel must not increase purity vs the clean circuit."""
    x = torch.randn(1, 2 ** 4, device=device)
    x = x / x.norm(dim=-1, keepdim=True)
    clean = QuantumBlock(4, 4, 0.0, "depol", "per_layer", "amplitude").to(device)
    noisy = QuantumBlock(4, 4, 0.15, "depol", "per_layer", "amplitude").to(device)
    noisy.weights.data.copy_(clean.weights.data)
    rc = clean.forward_state(x)[0]
    rn = noisy.forward_state(x)[0]
    pc = torch.trace(rc @ rc).real.item()
    pn = torch.trace(rn @ rn).real.item()
    assert pn <= pc + 1e-5


def test_readout_fisher_psd(device):
    qb = QuantumBlock(4, 3, 0.05, "phase_flip", "per_layer", "amplitude").to(device)
    x = torch.randn(1, qb.input_dim(), device=device)
    x = x / x.norm(dim=-1, keepdim=True)
    F = qb.readout_fisher(x)
    k = qb.weights.numel()
    assert F.shape == (k, k)
    ev = torch.linalg.eigvalsh(0.5 * (F + F.T))
    assert ev.min() >= -1e-5  # PSD up to numerical noise


def test_contraction_table_closed_forms():
    g = 0.05
    assert abs(CHANNEL_CONTRACTION["bit_flip"](g) - 1.0) < 1e-9
    assert abs(CHANNEL_CONTRACTION["phase_flip"](g) - 1.0) < 1e-9
    assert CHANNEL_CONTRACTION["depol"](g) < 1.0
    assert CHANNEL_CONTRACTION["amp_damp"](g) < 1.0
