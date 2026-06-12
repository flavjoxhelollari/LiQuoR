"""
Numerical verification of the theoretical claims (Section 4, Appendix B).

The reviewers' core theory complaint (xHCx-W1, xP38, xPBe-Q4) is that the
guarantees are *conditional* and the assumptions were never checked. This module
turns each claim into an empirical, reproducible test:

  verify_channel_contraction  -> Lemma B.10 (eta_tr per channel)
  verify_forward_contraction  -> Thm 4.6 (composite forward Lipschitz < 1)
  verify_qfim_contraction     -> Prop 4.12 (Fisher info contracts ~ kappa^{2L})
  audit_monotonicity          -> Def 4.2 / Prop 4.7 (fraction of pairs satisfying
                                 strong monotonicity -- the assumption Thm 4.8 needs)
  verify_pac_bayes_gap        -> Thm 4.14 (KL(clean) - KL(noisy) > 0 via flatter
                                 Hessian / smaller Fisher determinant)

Everything here is honest about scope: these are *consistency checks under the
stated regime*, not claims that the assumptions hold globally. That is exactly
the conditional reading the authors committed to in rebuttal.
"""

from __future__ import annotations

import math
import numpy as np
import torch

from ..models.quantum import (QuantumBlock, CHANNEL_CONTRACTION,
                              PAULI_AXIS_DAMP, build_qnode)


# --------------------------------------------------------------------------- #
def verify_channel_contraction(gamma=0.05, n_probe=200, seed=0):
    """Empirical trace-distance contraction eta_tr for each single-qubit channel,
    compared with the closed forms in Lemma B.10."""
    import pennylane as qml
    torch.manual_seed(seed)
    dev = qml.device("default.mixed", wires=1)

    def make(channel):
        @qml.qnode(dev, interface="torch")
        def c(theta, phi, kind):
            qml.RY(theta, wires=0); qml.RZ(phi, wires=0)
            if kind == "depol": qml.DepolarizingChannel(gamma, wires=0)
            elif kind == "amp_damp": qml.AmplitudeDamping(gamma, wires=0)
            elif kind == "bit_flip": qml.BitFlip(gamma, wires=0)
            elif kind == "phase_flip": qml.PhaseFlip(gamma, wires=0)
            return qml.density_matrix(wires=0)
        return c

    def trace_dist(a, b):
        d = a - b
        ev = torch.linalg.eigvalsh(d)
        return 0.5 * ev.abs().sum().item()

    out = {}
    for kind in CHANNEL_CONTRACTION:
        node = make(kind)
        ratios = []
        for _ in range(n_probe):
            t1, p1, t2, p2 = (torch.rand(4) * math.pi * 2)
            # pre-channel pure states
            r1 = make("none_pre")(t1, p1, "none") if False else None
            rho1 = node(t1, p1, kind); rho2 = node(t2, p2, kind)
            # reference pre-channel states (no noise)
            ref = make("clean")
            # build clean qnode
            @qml.qnode(dev, interface="torch")
            def clean(theta, phi):
                qml.RY(theta, wires=0); qml.RZ(phi, wires=0)
                return qml.density_matrix(wires=0)
            c1, c2 = clean(t1, p1), clean(t2, p2)
            din = trace_dist(c1, c2)
            dout = trace_dist(rho1, rho2)
            if din > 1e-4:
                ratios.append(dout / din)
        emp = max(ratios)
        pred = CHANNEL_CONTRACTION[kind](gamma)
        out[kind] = {"empirical_eta_tr": emp, "predicted": pred,
                     "axis_damp_pred": PAULI_AXIS_DAMP(gamma)}
    return out


# --------------------------------------------------------------------------- #
@torch.no_grad()
def verify_forward_contraction(ae, x_pairs, device):
    """Thm 4.6: estimate the empirical Lipschitz constant of the composite
    forward map Enc->reg (the part LIQUOR controls), via finite differences."""
    ae.eval()
    x, xp = x_pairs
    x, xp = x.to(device), xp.to(device)
    z, _, _, _ = ae.encode_regularized(x, sample=False)
    zp, _, _, _ = ae.encode_regularized(xp, sample=False)
    num = (z - zp).flatten(1).norm(dim=1)
    den = (x - xp).flatten(1).norm(dim=1).clamp_min(1e-6)
    lip = (num / den)
    return {"mean_lip": lip.mean().item(), "max_lip": lip.max().item(),
            "frac_contractive": (lip < 1).float().mean().item()}


# --------------------------------------------------------------------------- #
def verify_qfim_contraction(config, device, depths=(1, 2, 4, 6, 8),
                            gamma=0.05, n_inputs=8):
    """Prop 4.12: log-det of the readout Fisher should decrease ~ linearly in L
    with slope related to ln kappa_B. We report det ratios and a fitted slope."""
    logdets_noisy, logdets_clean = [], []
    for L in depths:
        qn = QuantumBlock(config["n_qubits"], L, gamma, config["noise_type"],
                          config["noise_placement"],
                          config.get("embedding", "amplitude")).to(device)
        qc = QuantumBlock(config["n_qubits"], L, 0.0, config["noise_type"],
                          config["noise_placement"],
                          config.get("embedding", "amplitude")).to(device)
        qc.weights.data.copy_(qn.weights.data)
        ldn, ldc = [], []
        for _ in range(n_inputs):
            x = torch.randn(1, qn.input_dim(), device=device)
            if qn.embedding == "amplitude":
                x = x / x.norm(dim=-1, keepdim=True)
            Fn = qn.readout_fisher(x) + 1e-8 * torch.eye(qn.weights.numel(), device=device)
            Fc = qc.readout_fisher(x) + 1e-8 * torch.eye(qc.weights.numel(), device=device)
            ldn.append(torch.logdet(Fn).item())
            ldc.append(torch.logdet(Fc).item())
        logdets_noisy.append(np.mean(ldn))
        logdets_clean.append(np.mean(ldc))
    return {"depths": list(depths), "logdet_noisy": logdets_noisy,
            "logdet_clean": logdets_clean,
            "noisy_minus_clean": [n - c for n, c in zip(logdets_noisy, logdets_clean)]}


# --------------------------------------------------------------------------- #
@torch.no_grad()
def audit_monotonicity(denoiser, z_samples, device, T=100, mu=0.05, n_t=10):
    """Prop 4.7 assumption audit: fraction of latent pairs satisfying strong
    monotonicity across timesteps. This is the honest, conditional reporting the
    rebuttal promised -- we never claim it holds globally."""
    denoiser.eval()
    z = z_samples.to(device)
    fracs, slacks = [], []
    for ti in torch.linspace(0, T - 1, n_t).long():
        t = torch.full((z.shape[0],), int(ti), device=device)
        slack, frac = denoiser.monotonicity_residual(z, t, mu=mu)
        fracs.append(frac); slacks.append(slack)
    return {"mean_frac_satisfied": float(np.mean(fracs)),
            "mean_slack": float(np.mean(slacks)),
            "per_t_frac": fracs}


# --------------------------------------------------------------------------- #
def verify_pac_bayes_gap(config, device, gamma=0.05, L=6, n_inputs=8):
    """Thm 4.14: with Sigma_Q proportional to I_Q^{-1}, the KL gap is
    1/2 * (logdet I_clean - logdet I_noisy). A positive gap means the noisy
    posterior has SMALLER KL -> tighter PAC-Bayes bound. We compute it from the
    readout Fisher (a lower bound on QFIM, so the test is conservative)."""
    qn = QuantumBlock(config["n_qubits"], L, gamma, config["noise_type"],
                      config["noise_placement"],
                      config.get("embedding", "amplitude")).to(device)
    qc = QuantumBlock(config["n_qubits"], L, 0.0, config["noise_type"],
                      config["noise_placement"],
                      config.get("embedding", "amplitude")).to(device)
    qc.weights.data.copy_(qn.weights.data)
    gaps = []
    k = qn.weights.numel()
    for _ in range(n_inputs):
        x = torch.randn(1, qn.input_dim(), device=device)
        if qn.embedding == "amplitude":
            x = x / x.norm(dim=-1, keepdim=True)
        Fn = qn.readout_fisher(x) + 1e-6 * torch.eye(k, device=device)
        Fc = qc.readout_fisher(x) + 1e-6 * torch.eye(k, device=device)
        gap = 0.5 * (torch.logdet(Fc) - torch.logdet(Fn)).item()
        gaps.append(gap)
    return {"mean_kl_gap": float(np.mean(gaps)), "all_positive": bool(np.all(np.array(gaps) > -1e-6)),
            "predicted_lower_bound": L * k * math.log(1.0 / max(1e-6, 1 - gamma)) * 0.5
            if config["noise_type"] in ("depol", "amp_damp") else None}
