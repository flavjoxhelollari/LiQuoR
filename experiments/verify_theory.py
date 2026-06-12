"""Theory verification driver.

Turns the paper's analytical claims into runnable numerical consistency checks.
This directly answers the reviewers (xHCx-W1, xP38) who noted the theory was
"verbal only" and assumptions unverified: here every claim has an executable
check, and the monotonicity audit is reported honestly as conditional, never
as a global certificate.

Checks
------
  Lemma B.10  channel trace-distance contraction vs closed forms
  Thm 4.6     forward composite-map Lipschitz estimate (needs a checkpoint)
  Prop 4.12   layerwise QFIM/readout-Fisher contraction with depth
  Prop 4.7    strong-monotonicity audit on the trained denoiser (conditional)
  Thm 4.14    PAC-Bayes KL gap (noisy posterior smaller -> tighter bound)

Examples
--------
  python -m experiments.verify_theory --config configs/mnist.yaml
  python -m experiments.verify_theory --config configs/cifar10.yaml \
      --ckpt runs/cifar10_liquor_s42/ckpt.pt --out theory_report.json
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from experiments._common import load_config, get_device, load_checkpoint
from liquor.theory.verify import (verify_channel_contraction,
                                  verify_forward_contraction,
                                  verify_qfim_contraction,
                                  audit_monotonicity,
                                  verify_pac_bayes_gap)
from liquor.data.datasets import get_dataloaders
from liquor.training.trainer import build_regularized_latents
from liquor.utils.common import set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Verify LIQUOR theory numerically.")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", default=None,
                   help="optional checkpoint for forward-Lipschitz + monotonicity")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--out", default="theory_report.json")
    return p.parse_args()


def _fmt(x, n=4):
    return round(x, n) if isinstance(x, float) else x


def main():
    args = parse_args()
    config = load_config(args.config)
    device = get_device(args.device)
    set_seed(config.get("seed", 42))
    gamma = args.gamma if args.gamma is not None else config.get("gamma", 0.05)

    report = {"config": args.config, "gamma": gamma,
              "noise_type": config.get("noise_type")}

    print("== Lemma B.10: channel trace-distance contraction ==")
    cc = verify_channel_contraction(gamma=gamma)
    report["channel_contraction"] = cc
    for kind, d in cc.items():
        print(f"  {kind:11s} empirical eta_tr={d['empirical_eta_tr']:.3f} "
              f"predicted={d['predicted']:.3f}")

    print("== Prop 4.12: QFIM/readout-Fisher contraction with depth ==")
    qf = verify_qfim_contraction(config, device, gamma=gamma)
    report["qfim_contraction"] = qf
    print(f"  depths={qf['depths']}")
    print(f"  logdet(noisy)-logdet(clean)="
          f"{[round(v,3) for v in qf['noisy_minus_clean']]}  "
          f"(<=0 expected: noisy Fisher contracts)")

    print("== Thm 4.14: PAC-Bayes KL gap (noisy posterior tighter) ==")
    pb = verify_pac_bayes_gap(config, device, gamma=gamma,
                              L=config.get("depth", 6))
    report["pac_bayes_gap"] = pb
    print(f"  mean KL gap = {pb['mean_kl_gap']:.4f}  "
          f"all_positive={pb['all_positive']}  "
          f"(positive => KL(Qnoisy||P) < KL(Qclean||P))")

    if args.ckpt and os.path.exists(args.ckpt):
        print("== Thm 4.6 + Prop 4.7: checkpoint-dependent checks ==")
        ae, denoiser, ema, ckpt_cfg = load_checkpoint(args.ckpt, device)
        train_loader, test_loader = get_dataloaders(ckpt_cfg)
        # forward Lipschitz on real input pairs
        xb, _ = next(iter(test_loader))
        half = xb.shape[0] // 2
        fc = verify_forward_contraction(ae, (xb[:half], xb[half:2*half]), device)
        report["forward_contraction"] = fc
        print(f"  forward Lip: mean={fc['mean_lip']:.3f} max={fc['max_lip']:.3f} "
              f"frac<1={fc['frac_contractive']:.3f}")
        # monotonicity audit (conditional, honest)
        z = build_regularized_latents(ae, test_loader, device)
        mono = audit_monotonicity(denoiser, z[:512], device,
                                  T=ckpt_cfg.get("timesteps", 100),
                                  mu=ckpt_cfg.get("mono_mu", 0.05))
        report["monotonicity_audit"] = mono
        print(f"  monotonicity satisfied fraction = "
              f"{mono['mean_frac_satisfied']:.3f}  "
              f"(reported as CONDITIONAL; not a global certificate)")
    else:
        print("  [skip] no checkpoint -> forward-Lipschitz & monotonicity "
              "audit not run (pass --ckpt to enable).")

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nsaved theory report -> {args.out}")
    return report


if __name__ == "__main__":
    main()
