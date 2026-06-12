#!/usr/bin/env bash
# Full MNIST reproduction (Tables 2/5/6, Figs 2/3/10, theory). Requires the real
# MNIST dataset (auto-downloaded by torchvision) and a GPU for reasonable speed.
set -e
python -m experiments.reproduce_paper --config configs/mnist.yaml \
    --variants liquor specnorm dropout noiseless bottleneck_gauss \
               gauss_latent bottleneck_clean weight_decay classical_ldm \
    --seeds 11 22 33 \
    --attacks fgsm pgd \
    --fid_samples 50000 \
    --robust_max_batches 40 \
    --out results/mnist
