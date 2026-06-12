"""
Quantum latent regularizer: noisy parameterized quantum circuit (PQC).

Implements Section 3.1 of "Can Quantum Noise Regularize Latent Diffusion Models?":

    Phi^gamma_reg(rho) = (E_gamma . U_{theta_L}) . ... . (E_gamma . U_{theta_1})(rho)

Design notes (these directly answer reviewer concerns):

  * Mixed-state (density-matrix) simulation via PennyLane `default.mixed`, so the
    CPTP noise channels are physically faithful rather than ad-hoc Gaussian
    injections (reviewers jsTj-W2, xHCx-W2, xP38).
  * Amplitude encoding on n qubits: the 4096-d latent is projected to 2**n=64
    and amplitude-embedded, exactly matching Appendix A / Remark B.8.
  * Vectorized batch execution. The original released code looped sample by
    sample inside `forward`, which was slow and broke autograd batching.
  * Correct information geometry. The original called `qml.qinfo.quantum_fisher`,
    removed in PennyLane >= 0.40. We compute the classical Fisher of the readout
    (an experimentally accessible lower bound on the QFIM, Prop. B.15) and verify
    the contraction predicted by Prop. 4.12.
  * `forward_state` exposes the post-circuit density matrix so the diffusion
    trainer can build the alignment auxiliary M(rho_t) that the original code
    never actually used.

The same module powers the noiseless ablation (gamma = 0). Classical baselines
wrap an identical pre/post interface so that "only the latent mechanism changes"
(xHCx-W3).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import pennylane as qml


# Trace-distance contraction coefficients eta_tr(E) (Lemma B.10).
CHANNEL_CONTRACTION = {
    "depol": lambda g: 1.0 - g,
    "amp_damp": lambda g: math.sqrt(max(0.0, 1.0 - g)),
    "bit_flip": lambda g: 1.0,
    "phase_flip": lambda g: 1.0,
}
PAULI_AXIS_DAMP = lambda g: abs(1.0 - 2.0 * g)
VALID_NOISE = set(CHANNEL_CONTRACTION.keys())


def _apply_noise(noise_type, gamma, n_qubits):
    if gamma <= 0.0:
        return
    table = {
        "phase_flip": qml.PhaseFlip,
        "bit_flip": qml.BitFlip,
        "amp_damp": qml.AmplitudeDamping,
        "depol": qml.DepolarizingChannel,
    }
    if noise_type not in table:
        raise ValueError(f"Unknown noise_type: {noise_type!r}")
    op = table[noise_type]
    for q in range(n_qubits):
        op(gamma, wires=q)


def build_qnode(n_qubits, gamma, noise_type, noise_placement, embedding,
                measure="expval", diff_method="backprop"):
    """Construct a mixed-state QNode. measure in {'expval','state'}."""
    dev = qml.device("default.mixed", wires=n_qubits)

    def _embed(inputs):
        if embedding == "amplitude":
            qml.AmplitudeEmbedding(inputs, wires=range(n_qubits),
                                   pad_with=0.0, normalize=True)
        elif embedding == "angle":
            qml.AngleEmbedding(inputs[..., :n_qubits],
                               wires=range(n_qubits), rotation="Y")
        else:
            raise ValueError(f"Unknown embedding: {embedding!r}")

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs, weights):
        _embed(inputs)
        depth = weights.shape[0]
        for layer in range(depth):
            for q in range(n_qubits):
                qml.RY(weights[layer, q, 0], wires=q)
                qml.RZ(weights[layer, q, 1], wires=q)
            for q in range(n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            if noise_placement == "per_layer":
                _apply_noise(noise_type, gamma, n_qubits)
        if noise_placement == "end_only":
            _apply_noise(noise_type, gamma, n_qubits)

        if measure == "state":
            return qml.density_matrix(wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


class QuantumBlock(nn.Module):
    """Noisy PQC latent regularizer (Table 4: n=6, L=6, gamma=0.05, amplitude)."""

    def __init__(self, n_qubits=6, depth=6, gamma=0.05, noise_type="phase_flip",
                 noise_placement="per_layer", embedding="amplitude"):
        super().__init__()
        if noise_type not in VALID_NOISE:
            raise ValueError(f"noise_type must be one of {sorted(VALID_NOISE)}")
        self.n_qubits = n_qubits
        self.depth = depth
        self.gamma = float(gamma)
        self.noise_type = noise_type
        self.noise_placement = noise_placement
        self.embedding = embedding
        self.weights = nn.Parameter(0.1 * torch.randn(depth, n_qubits, 2))

        self._expval_qnode = build_qnode(
            n_qubits, gamma, noise_type, noise_placement, embedding, "expval")
        self._state_qnode = build_qnode(
            n_qubits, gamma, noise_type, noise_placement, embedding, "state")

    def input_dim(self):
        return 2 ** self.n_qubits if self.embedding == "amplitude" else self.n_qubits

    def forward(self, x):
        """x: (B, input_dim) -> (B, n_qubits) Pauli-Z expectations in [-1, 1]."""
        out = self._expval_qnode(x, self.weights)
        out = torch.stack(out, dim=-1)
        return out.float().to(x.device)

    @torch.no_grad()
    def forward_state(self, x):
        """Post-circuit density matrices, (B, 2**n, 2**n) complex."""
        return self._state_qnode(x, self.weights)

    def readout_fisher(self, x):
        """Classical Fisher information matrix I_C(theta) of the Z-readout.

        Tractable, hardware-measurable, bounded above by the QFIM (Prop. B.15),
        and proportional to the loss Hessian (Lemma B.16). Used by the theory
        module to *empirically* verify the QFIM contraction of Prop. 4.12.
        """
        if x.ndim == 1:
            x = x.unsqueeze(0)
        x = x[:1]  # single representative input
        shape = self.weights.shape
        w = self.weights.detach().reshape(-1).clone().requires_grad_(True)

        def probs(flat):
            wr = flat.reshape(shape)
            ex = self._expval_qnode(x, wr)
            ex = torch.stack([e.reshape(-1)[0] for e in ex])
            return ((1.0 + ex) / 2.0).clamp(1e-6, 1 - 1e-6)

        p = probs(w).double()
        J = torch.autograd.functional.jacobian(probs, w).double()
        wdiag = 1.0 / (p * (1.0 - p))
        return (J.t() @ torch.diag(wdiag) @ J).detach()

    def extra_repr(self):
        return (f"n_qubits={self.n_qubits}, depth={self.depth}, gamma={self.gamma}, "
                f"noise={self.noise_type}, placement={self.noise_placement}, "
                f"embedding={self.embedding}")
