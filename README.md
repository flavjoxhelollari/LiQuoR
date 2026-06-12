# LIQUOR — Latent Diffusion via Quantum Noise Regularization (corrected rebuild)

This is a from-scratch, corrected, and reproducible reimplementation of the
LIQUOR codebase, rebuilt to (a) fix bugs that prevented the released code from
running or from computing its own central mechanism, and (b) supply the
experiments, baselines, and numerical theory checks needed to address the ICML
peer review.

> **Honesty note.** The claims here follow the narrowed, evidence-backed version
> from the authors' rebuttal: LIQUOR is **competitive on clean generation and
> modestly better on input/weight robustness** under a strict matched-control
> protocol. The theory is verified as *numerical consistency under the stated
> regime*, not as unconditional global proof. The quantum module is classically
> simulated; we are explicit about its simulation cost.

## Why this rebuild exists (bugs fixed)

| # | Bug in the original release | Consequence | Fix |
|---|---|---|---|
| 1 | `train.py` called diffusion **without** the autoencoder, so the quantum **alignment loss** (the paper's core mechanism) was never computed; when present it used a nonsensical `ae(ae.decode(pred_z0))`. | The advertised mechanism was inactive. | Diffusion trains on **regularized** latents and the alignment loss `‖pred_z0 − M(ρ(pred_z0))‖²` is actually computed (`liquor/training/trainer.py`). Regression-tested. |
| 2 | `qml.qinfo.quantum_fisher` removed in PennyLane ≥0.40 (installed 0.45). | Code could not import/run. | Hand-rolled readout Fisher `Iᶜ = Jᵀ diag(1/p) J` (`quantum.readout_fisher`). |
| 3 | PQC forward looped sample-by-sample. | Slow; broke batching/grad. | Vectorized mixed-state circuit over the batch. |
| 4 | Config mismatches (MNIST used angle embedding; missing `lambda_q`, `lambda_kl`). | Configs didn't match the paper appendix. | `configs/*.yaml` match the paper (amplitude embedding, n=6→64-d, etc.). |
| 5 | "VAE" was deterministic (no reparameterization). | Not actually a VAE. | Real VAE with reparameterization + KL. |
| 6 | `evaluate.py`, `reproduce_paper.py`, `scripts/` referenced but missing. | Not reproducible. | All provided here. |

## Install

```bash
pip install -r requirements.txt
pip install -e .          # optional: install the `liquor` package
```

Python ≥3.10. A GPU is strongly recommended for full-scale runs; everything also
runs on CPU at reduced scale. PennyLane 0.41–0.45.

## Quickstart (offline, no dataset/GPU needed)

```bash
bash scripts/run_smoke.sh
```

This trains one variant on synthetic data, runs the theory verification, and
evaluates — a full structural check of the pipeline in a couple of minutes.

> **Offline fallbacks.** If the real datasets or the Inception-FID weights can't
> be downloaded, the code falls back to (i) procedural **synthetic** images and
> (ii) a **random-projection Fréchet distance**. Both are clearly labeled and are
> for structural/CI use only — their absolute numbers are **not** comparable to
> the paper's Inception-FID. Set `LIQUOR_SYNTHETIC=1` to force synthetic data.

## Reproducing the paper

```bash
bash scripts/reproduce_mnist.sh      # Tables 2/5/6, Figs 2/3/10, theory
bash scripts/reproduce_cifar10.sh    # + AutoAttack, CIFAR->STL transfer
bash scripts/verify_theory.sh        # numerical theory report
```

Or directly:

```bash
# one variant, standard 50k-sample FID
python -m experiments.train --config configs/cifar10.yaml --variant liquor \
    --fid_samples 50000 --seed 11

# full matched-control sweep
python -m experiments.reproduce_paper --config configs/cifar10.yaml \
    --variants liquor specnorm dropout noiseless bottleneck_gauss \
    --seeds 11 22 33 --fid_samples 50000 --attacks pgd autoattack
```

## The matched-control protocol (the key methodological fix)

Every comparator shares the **same** encoder, decoder, 64-d compression width,
diffusion kernel, denoiser, optimizer budget, and evaluation protocol. **Only the
latent mechanism changes.** This isolates the effect of quantum noise from the
compression bottleneck — the central confound raised in review. Variants live in
`liquor/baselines/registry.py`:

`liquor` (quantum noise) · `noiseless` (same circuit, γ=0) · `gauss_latent` /
`bottleneck_gauss` (classical Gaussian latent noise) · `bottleneck_clean`
(compression only) · `dropout` · `specnorm` · `weight_decay` · `classical_ldm`
(no bottleneck).

## Repository layout

```
liquor/
  models/      quantum.py (mixed-state PQC + readout Fisher), autoencoder.py
               (VAE + swappable LatentRegularizer), denoiser.py
  training/    diffusion.py, trainer.py (alignment loss), ema.py
  data/        datasets.py (fixed 10k/3k subsets; synthetic fallback)
  evaluation/  metrics.py (FID/SSIM + offline FID), robustness.py
               (FGSM/PGD/AutoAttack, weight noise), geometry.py
  baselines/   registry.py (matched-control variants + citations)
  theory/      verify.py (Lemma B.10, Prop 4.12, Thm 4.14, audits)
  utils/       common.py (seeding, param counting, logging, timers)
experiments/   train.py, evaluate.py, verify_theory.py, reproduce_paper.py
configs/       mnist.yaml, cifar10.yaml
scripts/       run_smoke.sh, reproduce_*.sh, verify_theory.sh
tests/         pytest suite (32 tests)
docs/          QUANTUM_PRELIMINARIES.md, REVIEWER_RESPONSE.md, EVALUATION.md
```

## Tests

```bash
pytest tests/ -q      # 32 tests, CPU, offline
```

Includes the regression test that the **alignment loss is active** (the original
bug), attack-budget correctness, channel-contraction closed forms, and
matched-interface invariance across all variants.

## Documentation

- `docs/EVALUATION.md` — written evaluation of the paper and of the reviews.
- `docs/REVIEWER_RESPONSE.md` — point-by-point map from each reviewer concern to
  the code/experiment that addresses it.
- `docs/QUANTUM_PRELIMINARIES.md` — self-contained definitions (density
  matrices, CPTP/Kraus, QFIM/SLD) answering the "undefined jargon" critique.
