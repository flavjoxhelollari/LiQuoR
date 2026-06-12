# Point-by-point response map

Each reviewer concern is mapped to the concrete code path, experiment, or
document in this rebuild that addresses it. Reviewer IDs follow the OpenReview
thread: jsTj (reject), xPBe (weak accept), xHCx (reject), xP38 (reject).

## jsTj — presentation, scale, evaluation rigor

- **W1 small scale (FID ~20 vs <10 standard).** Honest reframing in
  `docs/EVALUATION.md` and the README: we claim *competitive clean / modestly
  better robustness* under matched control, not SOTA FID. Architecture presets
  (`autoencoder.FEATURE_PRESETS`) and `configs/` make scaling explicit; the
  orchestrator supports any preset.
- **W2 undefined quantum jargon.** `docs/QUANTUM_PRELIMINARIES.md` defines every
  term (density matrix, CPTP/Kraus, QFIM/SLD, trace distance) from an ML
  standpoint.
- **W3 FID with only 5K samples.** `compute_fid` takes `n_samples`; drivers
  expose `--fid_samples 50000`. The cost tradeoff is documented (mixed-state sim
  dominates), and the offline fallback is clearly labeled non-comparable.
- **W4 missing strong classical baselines (dropout, spectral norm).** Added as
  first-class matched variants in `baselines/registry.py` (`dropout`, `specnorm`,
  `weight_decay`) with literature citations in `BASELINE_REFS`.

## xPBe — weak accept; wanted compute + harder evals

- **Q1 wall-clock / compute.** `utils.common.timer` records per-stage seconds;
  the orchestrator emits a `compute_table`. The smoke run already shows LIQUOR
  slowest (mixed-state simulation), matching the rebuttal's transparency point.
- **Q2 TinyImageNet.** Transfer evaluation scaffolding exists
  (`data.get_transfer_loader`, STL-10); larger sets are a config/preset change.
  The simulation-cost reason for not going larger is documented honestly.
- **Q3 AutoAttack.** `robustness.evaluate_input_robustness(attack="autoattack")`
  (multi-restart, two-loss PGD ensemble); exposed via `--attacks autoattack`.
- **Q4 Thm 4.8 strong-monotonicity unverified.** `denoiser.monotonicity_residual`
  + `theory.audit_monotonicity` measure the assumption on held-out latents and
  report it as conditional, never as a global certificate.

## xHCx — theory conditional; baselines unfair; bottleneck confound; provenance

- **W1 theory verbal / assumptions unproven.** `theory/verify.py` turns each
  claim into a runnable check (Lemma B.10, Prop 4.12, Thm 4.14) with a driver
  (`verify_theory.py`). Monotonicity is audited, not assumed.
- **W2 baselines too weak/unfair.** All comparators share encoder, decoder,
  compression width, kernel, denoiser, optimizer budget, and eval protocol
  (`baselines/registry.py` + `_common.train_full_pipeline`).
- **W3 quantum module is just a narrow bottleneck (compression confound).** The
  decisive controls `bottleneck_clean` (compression, no noise) and `noiseless`
  (same circuit, γ=0) isolate noise from compression. If LIQUOR only matched
  these, the effect would be attributed to the bottleneck — the test is built in.
- **Provenance follow-up.** `BASELINE_REFS` records the source/citation for each
  comparator; subset indices are fixed by a dataset-only seed
  (`data._SUBSET_SEED`) so every variant sees identical images.

## xP38 — why quantum if classically simulable; no NISQ; missing classical reg.

- **Classically simulable / no hardware.** Acknowledged directly in
  `docs/EVALUATION.md`: at this scale the value is conceptual (a
  physically-structured, parameter-free regularizer), and the compute table is
  upfront about simulation cost. No NISQ claims are made.
- **Missing classical regularizer comparison.** Covered by the same matched
  classical variants (`gauss_latent`, `dropout`, `specnorm`, `weight_decay`),
  so "is quantum noise special vs. classical noise?" is directly testable.
