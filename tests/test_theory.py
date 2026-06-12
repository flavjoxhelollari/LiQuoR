"""Theory checks return sane, correctly-signed quantities."""
import torch

from liquor.theory.verify import (verify_channel_contraction,
                                   verify_qfim_contraction,
                                   verify_pac_bayes_gap)


def test_channel_contraction_matches_closed_form():
    out = verify_channel_contraction(gamma=0.05, n_probe=60)
    for kind, d in out.items():
        # empirical worst-case ratio should not exceed predicted by much
        assert d["empirical_eta_tr"] <= d["predicted"] + 0.08
    # flip channels barely contract; depol/amp_damp contract more
    assert out["depol"]["predicted"] < out["bit_flip"]["predicted"]


def test_qfim_contracts_with_depth(tiny_config, device):
    out = verify_qfim_contraction(tiny_config, device, depths=(1, 2, 4),
                                  gamma=0.05, n_inputs=4)
    diffs = out["noisy_minus_clean"]
    # noisy Fisher logdet <= clean, and the gap grows (more negative) with depth
    assert diffs[-1] <= diffs[0] + 1e-6
    assert all(d <= 1e-6 for d in diffs)


def test_pac_bayes_gap_nonnegative(tiny_config, device):
    out = verify_pac_bayes_gap(tiny_config, device, gamma=0.05,
                               L=tiny_config["depth"], n_inputs=4)
    assert out["all_positive"]
    assert out["mean_kl_gap"] >= -1e-6
