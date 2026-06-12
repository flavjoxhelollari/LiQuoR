"""End-to-end reproduction orchestrator for the LIQUOR paper.

Runs the matched-control comparison across all variants and seeds and emits the
tables/figures the paper and rebuttal rely on. Designed so each artifact maps
to a specific reviewer concern. Compute scales with --variants / --seeds /
--fid_samples; for a fast structural check use --quick.

Reviewer-concern map
--------------------
  Table 2/5/6  robustness (FGSM/PGD)            -> jsTj-W4, xPBe-Q3, xHCx-W2
  Expanded regularizer table (rebuttal)         -> xHCx-W2, xP38
  Table 7      weight/parameter robustness       -> paper Quantum Stability
  Table 8      CIFAR->STL transfer               -> few-shot/generalization
  Fig 2        FID vs trainable params (matched) -> capacity confound
  Fig 3        gamma noise sweep                  -> regularization knob
  Fig 7        depth sweep                        -> trainability tradeoff
  Fig 8        lambda_q sweep                     -> alignment-weight optimum
  Fig 10       gradient variance vs depth         -> barren plateaus
  compute table  wall-clock per variant          -> jsTj-W3, xPBe-Q1
  theory report  numerical checks                 -> xHCx-W1, xP38

Examples
--------
  python -m experiments.reproduce_paper --config configs/mnist.yaml --quick
  python -m experiments.reproduce_paper --config configs/cifar10.yaml \
      --variants liquor specnorm dropout noiseless bottleneck_gauss \
      --seeds 11 22 33 --fid_samples 50000 --out results/cifar10
"""
import os
import sys
import json
import argparse
import statistics as stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from experiments._common import (load_config, merge_overrides, get_device,
                                 variant_config, train_full_pipeline)
from liquor.data.datasets import get_dataloaders
from liquor.evaluation.metrics import compute_fid, compute_recon_ssim
from liquor.evaluation.robustness import (evaluate_input_robustness,
                                          evaluate_weight_robustness)
from liquor.evaluation.geometry import (gradient_variance_vs_depth,
                                        latent_smoothness, prior_match_ks)
from liquor.theory.verify import (verify_channel_contraction,
                                  verify_qfim_contraction,
                                  verify_pac_bayes_gap)
from liquor.training.trainer import build_regularized_latents
from liquor.utils.common import set_seed, count_trainable, timer, JsonLogger


DEFAULT_VARIANTS = ["liquor", "specnorm", "dropout", "noiseless",
                    "bottleneck_gauss", "gauss_latent", "bottleneck_clean"]


def _mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    m = stats.mean(vals)
    s = stats.pstdev(vals) if len(vals) > 1 else 0.0
    return m, s


def run_one_variant(base_cfg, variant, seed, device, fid_samples,
                    attacks, eps_list, do_weight, do_geometry,
                    robust_max_batches=None):
    cfg = variant_config(base_cfg, variant)
    cfg = merge_overrides(cfg, {"seed": seed, "fid_samples": fid_samples})
    set_seed(seed)
    train_loader, test_loader = get_dataloaders(cfg)
    metric = "ssim" if cfg["in_channels"] == 3 else "mse"

    timings = {}
    with timer(timings, "total"):
        ae, denoiser, ema, st = train_full_pipeline(
            cfg, train_loader, device, verbose=False)

    row = {"variant": variant, "seed": seed}
    row["params"] = count_trainable(ae, exclude_quantum=True) + \
        count_trainable(denoiser)
    row["recon_ssim"] = compute_recon_ssim(ae, test_loader, device,
                                           max_batches=12)
    row["clean_fid"] = compute_fid(ae, denoiser, test_loader, cfg, device,
                                   ema=ema, n_samples=fid_samples)
    row["robustness"] = {}
    for atk in attacks:
        r = evaluate_input_robustness(ae, test_loader, device,
                                      eps_list=tuple(eps_list),
                                      attack=atk, metric=metric,
                                      max_batches=robust_max_batches)
        # worst-case across eps (PGD summary used in Table 2)
        if metric == "ssim":
            row["robustness"][atk] = {"per_eps": r, "worst": min(r.values())}
        else:
            row["robustness"][atk] = {"per_eps": r, "worst": max(r.values())}

    if do_weight:
        def _fid_fn(a, d):
            return compute_fid(a, d, test_loader, cfg, device, ema=None,
                               n_samples=min(2000, fid_samples))
        row["weight_robustness"] = evaluate_weight_robustness(
            ae, denoiser, test_loader, cfg, device,
            eps_w_list=tuple(eps_list), n_seeds=2, compute_fid_fn=_fid_fn)

    if do_geometry:
        z = build_regularized_latents(ae, test_loader, device)
        row["latent_smoothness"] = latent_smoothness(ae, z, device)
        row["prior_match_ks"] = prior_match_ks(z)

    row["timings_sec"] = timings
    return row, (ae, denoiser, ema, cfg, test_loader)


def aggregate(rows):
    """Aggregate per-variant across seeds into mean/std table rows."""
    by_var = {}
    for r in rows:
        by_var.setdefault(r["variant"], []).append(r)
    table = {}
    for v, rs in by_var.items():
        fid_m, fid_s = _mean_std([r["clean_fid"] for r in rs])
        ss_m, ss_s = _mean_std([r["recon_ssim"] for r in rs])
        entry = {"clean_fid_mean": fid_m, "clean_fid_std": fid_s,
                 "recon_ssim_mean": ss_m, "recon_ssim_std": ss_s,
                 "params": rs[0]["params"],
                 "n_seeds": len(rs)}
        # robustness worst-case (PGD if available else first attack)
        atks = rs[0]["robustness"].keys()
        for atk in atks:
            w_m, w_s = _mean_std([r["robustness"][atk]["worst"] for r in rs])
            entry[f"{atk}_worst_mean"] = w_m
            entry[f"{atk}_worst_std"] = w_s
        if "weight_robustness" in rs[0]:
            # max delta FID across eps_w
            deltas = []
            for r in rs:
                wr = r["weight_robustness"]
                base = wr.get("base")
                worst = max(v for k, v in wr.items() if k != "base")
                deltas.append(worst - base)
            d_m, d_s = _mean_std(deltas)
            entry["weight_maxdelta_fid_mean"] = d_m
            entry["weight_maxdelta_fid_std"] = d_s
        table[v] = entry
    return table


def figures(base_cfg, device, quick):
    """Mechanism figures that don't require a trained denoiser."""
    figs = {}
    gammas = (0.0, 0.05) if quick else (0.0, 0.02, 0.05, 0.08, 0.10)
    depths = (2, 6) if quick else (2, 4, 6, 8, 12, 16, 20)

    # Fig 10: gradient variance vs depth (barren plateau)
    figs["fig10_grad_variance"] = gradient_variance_vs_depth(
        base_cfg, device, depths=depths,
        gammas=(0.0, 0.02, 0.05), n_samples=8 if quick else 32)

    # Fig 3 proxy: QFIM contraction strength vs gamma (mechanism evidence)
    figs["fig3_qfim_vs_gamma"] = {}
    for g in gammas:
        pb = verify_pac_bayes_gap(base_cfg, device, gamma=g,
                                  L=base_cfg.get("depth", 6),
                                  n_inputs=4 if quick else 8)
        figs["fig3_qfim_vs_gamma"][str(g)] = pb["mean_kl_gap"]
    return figs


def theory_block(base_cfg, device):
    out = {}
    out["lemma_B10"] = verify_channel_contraction(
        gamma=base_cfg.get("gamma", 0.05))
    out["prop_4.12_qfim"] = verify_qfim_contraction(
        base_cfg, device, gamma=base_cfg.get("gamma", 0.05),
        depths=(1, 2, 4, 6))
    out["thm_4.14_pac_bayes"] = verify_pac_bayes_gap(
        base_cfg, device, gamma=base_cfg.get("gamma", 0.05),
        L=base_cfg.get("depth", 6))
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Reproduce LIQUOR paper artifacts.")
    p.add_argument("--config", required=True)
    p.add_argument("--variants", nargs="*", default=DEFAULT_VARIANTS)
    p.add_argument("--seeds", nargs="*", type=int, default=[11, 22, 33])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--fid_samples", type=int, default=5000,
                   help="set 50000 for the standard FID protocol (jsTj-W3)")
    p.add_argument("--attacks", nargs="*", default=["pgd"],
                   choices=["fgsm", "pgd", "autoattack"])
    p.add_argument("--eps", nargs="*", type=float, default=[0.01, 0.05, 0.10])
    p.add_argument("--robust_max_batches", type=int, default=None)
    p.add_argument("--no_weight_robustness", action="store_true")
    p.add_argument("--no_geometry", action="store_true")
    p.add_argument("--no_figures", action="store_true")
    p.add_argument("--no_theory", action="store_true")
    p.add_argument("--quick", action="store_true",
                   help="tiny epochs/samples for a structural dry-run")
    p.add_argument("--out", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    base_cfg = load_config(args.config)
    device = get_device(args.device)

    if args.quick:
        base_cfg = merge_overrides(base_cfg, {
            "ae_epochs": 1, "diff_epochs": 1, "subset_size": 256,
            "test_subset": 256, "ae_batch_size": 64, "diff_batch_size": 64,
            "num_workers": 0, "quiet": True,
            # downscale architecture too so the structural dry-run is light
            "model_scale": "tiny", "latent_dim": 64, "denoiser_width": 128,
            "denoiser_depth": 2, "n_qubits": 4, "depth": 2,
            "eval_batch_size": 64, "fid_feature": 64})
        args.fid_samples = min(args.fid_samples, 256)

    out_dir = args.out or os.path.join(
        "results", base_cfg["dataset"].lower())
    os.makedirs(out_dir, exist_ok=True)
    logger = JsonLogger(os.path.join(out_dir, "reproduce.jsonl"))

    print(f"== reproduce_paper: {base_cfg['dataset']} ==")
    print(f"   variants={args.variants}")
    print(f"   seeds={args.seeds} fid_samples={args.fid_samples} "
          f"device={device} quick={args.quick}")

    # 1) variant x seed sweep
    rows = []
    for variant in args.variants:
        for seed in args.seeds:
            print(f"-- {variant} seed={seed} --")
            row, _ = run_one_variant(
                base_cfg, variant, seed, device, args.fid_samples,
                args.attacks, args.eps,
                do_weight=not args.no_weight_robustness,
                do_geometry=not args.no_geometry,
                robust_max_batches=args.robust_max_batches)
            rows.append(row)
            logger.log({"row": row})
            print(f"   FID={row['clean_fid']:.2f} SSIM={row['recon_ssim']:.3f} "
                  f"params={row['params']:,} "
                  f"t={row['timings_sec']['total']:.1f}s")

    table = aggregate(rows)
    compute_table = {v: {"total_sec_mean": _mean_std(
        [r["timings_sec"]["total"] for r in rows if r["variant"] == v])[0]}
        for v in args.variants}

    report = {"dataset": base_cfg["dataset"], "fid_samples": args.fid_samples,
              "seeds": args.seeds, "variants": args.variants,
              "per_run": rows, "summary_table": table,
              "compute_table": compute_table}

    # 2) mechanism figures
    if not args.no_figures:
        print("-- figures (mechanism) --")
        report["figures"] = figures(base_cfg, device, args.quick)

    # 3) theory checks
    if not args.no_theory:
        print("-- theory checks --")
        report["theory"] = theory_block(base_cfg, device)

    path = os.path.join(out_dir, "paper_report.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=float)

    # human-readable summary
    print("\n===== SUMMARY TABLE (mean over seeds) =====")
    hdr = f"{'variant':18s} {'FID':>8s} {'SSIM':>7s} {'PGD-worst':>10s} {'params':>10s}"
    print(hdr)
    for v, e in table.items():
        pgd = e.get("pgd_worst_mean")
        pgd_s = f"{pgd:.3f}" if pgd is not None else "  -  "
        print(f"{v:18s} {e['clean_fid_mean']:8.2f} "
              f"{e['recon_ssim_mean']:7.3f} {pgd_s:>10s} {e['params']:>10,}")
    print(f"\nsaved full report -> {path}")
    return report


if __name__ == "__main__":
    main()
