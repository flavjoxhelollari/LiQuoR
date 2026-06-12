#!/usr/bin/env bash
# Full CIFAR-10 reproduction (+ Table 8 CIFAR->STL transfer is computed inside
# the orchestrator when geometry is enabled). GPU strongly recommended.
set -e
python -m experiments.reproduce_paper --config configs/cifar10.yaml \
    --variants liquor specnorm dropout noiseless bottleneck_gauss \
               gauss_latent bottleneck_clean weight_decay classical_ldm \
    --seeds 11 22 33 \
    --attacks fgsm pgd autoattack \
    --fid_samples 50000 \
    --robust_max_batches 40 \
    --out results/cifar10
