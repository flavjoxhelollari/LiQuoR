"""Evaluation driver: load a trained checkpoint and run the full eval suite.

Covers the metrics requested across the reviews:
  - clean FID (configurable n_samples; --fid_samples 50000 answers jsTj-W3)
  - clean reconstruction SSIM
  - input robustness: FGSM / PGD / AutoAttack-style (xPBe-Q3)
  - weight (parameter) robustness, Table 7
  - latent geometry diagnostics: smoothness + prior matching (Fig 6)

Examples
--------
  python -m experiments.evaluate --ckpt runs/mnist_liquor_s42/ckpt.pt
  python -m experiments.evaluate --ckpt runs/cifar10_liquor_s42/ckpt.pt \
      --attacks fgsm pgd autoattack --fid_samples 50000
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments._common import load_checkpoint, get_device
from liquor.data.datasets import get_dataloaders
from liquor.evaluation.metrics import compute_fid, compute_recon_ssim
from liquor.evaluation.robustness import (evaluate_input_robustness,
                                          evaluate_weight_robustness)
from liquor.evaluation.geometry import latent_smoothness, prior_match_ks
from liquor.training.trainer import build_regularized_latents
from liquor.utils.common import set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a LIQUOR checkpoint.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--fid_samples", type=int, default=None)
    p.add_argument("--attacks", nargs="*", default=["pgd"],
                   choices=["fgsm", "pgd", "autoattack"])
    p.add_argument("--eps", nargs="*", type=float, default=[0.01, 0.05, 0.10])
    p.add_argument("--robust_max_batches", type=int, default=None,
                   help="cap batches in robustness eval (memory/speed)")
    p.add_argument("--no_weight_robustness", action="store_true")
    p.add_argument("--no_geometry", action="store_true")
    p.add_argument("--out", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device(args.device)
    ae, denoiser, ema, config = load_checkpoint(args.ckpt, device)
    set_seed(config.get("seed", 42))
    if args.fid_samples is not None:
        config["fid_samples"] = args.fid_samples

    _, test_loader = get_dataloaders(config)
    metric = "ssim" if config["in_channels"] == 3 else "mse"

    results = {"ckpt": args.ckpt, "variant": config.get("mode"),
               "dataset": config["dataset"], "seed": config.get("seed")}

    # clean quality
    results["recon_ssim"] = compute_recon_ssim(ae, test_loader, device,
                                               max_batches=12)
    print(f"recon SSIM = {results['recon_ssim']:.4f}")

    fid = compute_fid(ae, denoiser, test_loader, config, device, ema=ema,
                      n_samples=config.get("fid_samples"))
    results["clean_fid"] = fid
    print(f"clean FID ({config.get('fid_samples')}) = {fid:.3f}")

    # input robustness
    results["input_robustness"] = {}
    for attack in args.attacks:
        r = evaluate_input_robustness(ae, test_loader, device,
                                      eps_list=tuple(args.eps),
                                      attack=attack, metric=metric,
                                      max_batches=args.robust_max_batches)
        results["input_robustness"][attack] = {str(k): v for k, v in r.items()}
        print(f"{attack} ({metric}): " +
              ", ".join(f"eps={k}:{v:.4f}" for k, v in r.items()))

    # weight robustness (Table 7)
    if not args.no_weight_robustness:
        def _fid_fn(a, d):
            return compute_fid(a, d, test_loader, config, device, ema=None,
                               n_samples=min(2000, config.get("fid_samples", 5000)))
        wr = evaluate_weight_robustness(ae, denoiser, test_loader, config,
                                        device, eps_w_list=tuple(args.eps),
                                        n_seeds=2, compute_fid_fn=_fid_fn)
        results["weight_robustness"] = {str(k): v for k, v in wr.items()}
        print("weight robustness:",
              {k: round(v, 2) for k, v in results["weight_robustness"].items()})

    # latent geometry (Fig 6)
    if not args.no_geometry:
        z = build_regularized_latents(ae, test_loader, device)
        results["latent_smoothness_ppl"] = latent_smoothness(ae, z, device)
        results["prior_match_ks"] = prior_match_ks(z)
        print(f"latent smoothness (PPL proxy) = "
              f"{results['latent_smoothness_ppl']:.4f}")
        print(f"prior match KS = {results['prior_match_ks']:.4f}")

    out = args.out or os.path.join(os.path.dirname(args.ckpt), "eval.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved -> {out}")
    return results


if __name__ == "__main__":
    main()
