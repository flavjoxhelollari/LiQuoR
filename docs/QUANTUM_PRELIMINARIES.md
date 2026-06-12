# Quantum preliminaries

A self-contained reference for the quantum concepts LIQUOR uses, written for a
machine-learning reader. This directly answers the review point that the paper
used undefined quantum jargon. Nothing here is needed to *run* the code; it
exists to make the mechanism legible.

## State vectors and density matrices

A pure state of `n` qubits is a unit vector `|ψ⟩ ∈ ℂ^(2ⁿ)`. To describe noise we
need **mixed** states — statistical ensembles of pure states — represented by a
**density matrix** `ρ`, a `2ⁿ × 2ⁿ` matrix that is Hermitian (`ρ = ρ†`), positive
semidefinite (`ρ ⪰ 0`), and trace-one (`tr ρ = 1`). A pure state corresponds to
`ρ = |ψ⟩⟨ψ|`. **Purity** is `tr(ρ²) ∈ (1/2ⁿ, 1]`; it equals 1 iff the state is
pure and decreases as noise mixes the state. LIQUOR's noise channels strictly
decrease purity (tested in `tests/test_quantum.py::test_noise_reduces_purity`).

## Amplitude embedding

LIQUOR encodes a classical 64-d vector `v` as the amplitudes of a 6-qubit pure
state: normalize `v` to unit length and set `|ψ⟩ = Σᵢ vᵢ |i⟩` (since `2⁶ = 64`).
This is why the compression width is 64 and the qubit count is 6.

## Quantum channels (CPTP maps) and Kraus operators

A physically valid evolution of a density matrix is a **CPTP** map (Completely
Positive, Trace-Preserving) `𝓔`. Every CPTP map has a **Kraus** representation
`𝓔(ρ) = Σₖ Kₖ ρ Kₖ†` with `Σₖ Kₖ† Kₖ = I`. The single-qubit channels LIQUOR uses:

- **Bit flip** `(1−γ)ρ + γ XρX` — Kraus `{√(1−γ) I, √γ X}`.
- **Phase flip** `(1−γ)ρ + γ ZρZ` — Kraus `{√(1−γ) I, √γ Z}`.
- **Depolarizing** `(1−γ)ρ + (γ/3)(XρX + YρY + ZρZ)`.
- **Amplitude damping** with Kraus `{[[1,0],[0,√(1−γ)]], [[0,√γ],[0,0]]}` —
  models energy decay toward `|0⟩`.

A parameterized quantum circuit (PQC) interleaves trainable rotations
`RY(θ), RZ(φ)` and entangling gates; LIQUOR applies the chosen channel after each
layer (`noise_placement="per_layer"`), so depth `L` compounds the contraction.

## Readout and the Pauli-Z expectation

Measurement reads `⟨Zᵢ⟩ = tr(ρ Zᵢ) ∈ [−1, 1]` on each qubit, giving the 6-d
output that is projected back into latent space. Because `⟨Z⟩` is linear in `ρ`
and the channels contract `ρ` toward the maximally mixed state, the readout
becomes less input-sensitive as noise grows — the regularization mechanism.

## Trace distance and channel contraction (Lemma B.10)

The **trace distance** `½‖ρ − σ‖₁` measures distinguishability of two states. A
channel is **contractive** with factor `η` if it never increases trace distance
by more than `η`. The Pauli channels have closed-form single-qubit contraction
factors (e.g. phase flip leaves the dephasing axis unchanged, factor 1, but
shrinks the orthogonal plane by `1−2γ`). `verify_channel_contraction` checks the
empirical worst-case ratio against these closed forms.

## QFIM, SLD, and the classical readout Fisher

The **Quantum Fisher Information Matrix** (QFIM) measures how distinguishable
`ρ(θ)` is from `ρ(θ+dθ)`. It is defined via the **Symmetric Logarithmic
Derivative** (SLD) `Lⱼ`, the Hermitian solution of
`∂ⱼρ = ½(Lⱼ ρ + ρ Lⱼ)`, giving `[F_Q]ⱼₖ = ½ tr(ρ {Lⱼ, Lₖ})`. The QFIM upper-bounds
the **classical Fisher information** of any measurement; the achievable readout
Fisher `Iᶜ = Jᵀ diag(1/p) J` (with `J` the Jacobian of measurement
probabilities) is what we compute (`quantum.readout_fisher`). Using `Iᶜ ⪯ F_Q`
makes our contraction and PAC-Bayes checks **conservative**: the real quantum
quantity is at least as favorable.

## Why this is a regularizer

Noise contracts the Fisher information (Prop 4.12: `log det Iᶜ` decreases with
depth), shrinking the model's effective local capacity and flattening its
input→latent sensitivity. Under the PAC-Bayes view (Thm 4.14), a smaller Fisher
yields a smaller posterior-to-prior KL and hence a tighter generalization bound —
which is the precise sense in which "quantum noise regularizes."
