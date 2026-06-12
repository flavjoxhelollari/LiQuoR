"""Single-variant training driver for LIQUOR.

Trains one variant end-to-end (VAE -> regularized latents -> latent diffusion
with the quantum alignment loss), evaluates clean FID/SSIM, and saves a
checkpoint. Every variant runs through the identical matched-control pipeline;
only the latent regularizer changes.

Examples
--------
  python -m experiments.train --config configs/mnist.yaml
  python -m experiments.train --config configs/cifar10.yaml --variant specnorm
  python -m experiments.train --config configs/mnist.yaml --seed 11 \
      --fid_samples 50000 --out runs/mnist_liquor_s11
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments._common import (load_config, merge_overrides, get_device,
                                 variant_config, train_full_pipeline,
                                 save_checkpoint)
from liquor.data.datasets import get_dataloaders
from liquor.evaluation.metrics import compute_fid, compute_recon_ssim
from liquor.utils.common import set_seed, JsonLogger, timer


def parse_args():
    p = argparse.ArgumentParser(description="Train one LIQUOR variant.")
    p.add_argument("--config", required=True)
    p.add_argument("--variant", default="liquor",
                   help="matched-control variant name (see baselines.registry)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--fid_samples", type=int, default=None,
                   help="override fid_samples (set 50000 for standard protocol)")
    p.add_argument("--epochs", type=int, default=None,
                   help="override BOTH ae_epochs and diff_epochs (quick runs)")
    p.add_argument("--subset", type=int, default=None,
                   help="override train subset size (fast structural runs)")
    p.add_argument("--test_subset", type=int, default=None)
    p.add_argument("--no_fid", action="store_true",
                   help="skip FID (e.g. smoke tests); still reports recon SSIM")
    p.add_argument("--out", default=None, help="output run directory")
    return p.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    overrides = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.fid_samples is not None:
        overrides["fid_samples"] = args.fid_samples
    if args.epochs is not None:
        overrides["ae_epochs"] = args.epochs
        overrides["diff_epochs"] = args.epochs
    if args.subset is not None:
        overrides["subset_size"] = args.subset
    if args.test_subset is not None:
        overrides["test_subset"] = args.test_subset
    config = merge_overrides(config, overrides)

    # apply the variant patch (matched control)
    config = variant_config(config, args.variant)

    seed = config.get("seed", 42)
    set_seed(seed)
    device = get_device(args.device)

    run_name = f"{config['dataset'].lower()}_{args.variant}_s{seed}"
    out_dir = args.out or os.path.join("runs", run_name)
    os.makedirs(out_dir, exist_ok=True)
    logger = JsonLogger(os.path.join(out_dir, "log.jsonl"))

    print(f"== LIQUOR train: variant={args.variant} dataset={config['dataset']} "
          f"seed={seed} device={device} ==")
    print(f"   mode={config.get('mode')} noise_type={config.get('noise_type')} "
          f"gamma={config.get('gamma')} spectral_norm={config.get('spectral_norm')}")

    train_loader, test_loader = get_dataloaders(config)

    timings = {}
    with timer(timings, "train_total"):
        ae, denoiser, ema, stats = train_full_pipeline(
            config, train_loader, device, logger=logger)

    results = {"variant": args.variant, "dataset": config["dataset"],
               "seed": seed, **stats}

    # clean reconstruction SSIM (cheap, always)
    ssim = compute_recon_ssim(ae, test_loader, device, max_batches=12)
    results["recon_ssim"] = ssim
    print(f"   recon SSIM = {ssim:.4f}")

    if not args.no_fid:
        with timer(timings, "fid"):
            fid = compute_fid(ae, denoiser, test_loader, config, device,
                              ema=ema, n_samples=config.get("fid_samples"))
        results["clean_fid"] = fid
        results["fid_samples"] = config.get("fid_samples")
        print(f"   clean FID ({config.get('fid_samples')} samples) = {fid:.3f}")

    results["timings_sec"] = timings
    ckpt = save_checkpoint(os.path.join(out_dir, "ckpt.pt"),
                           ae, denoiser, config, ema=ema, extra=results)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    logger.log({"final": results})
    print(f"   saved checkpoint -> {ckpt}")
    print(f"   results -> {os.path.join(out_dir, 'results.json')}")
    return results


if __name__ == "__main__":
    main()
