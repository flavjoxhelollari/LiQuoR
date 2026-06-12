#!/usr/bin/env bash
# Fast offline structural check of the whole pipeline (no real data needed).
# Uses synthetic data + tiny subsets; finishes in a couple of minutes on CPU.
set -e
export LIQUOR_SYNTHETIC=1
echo "[1/3] train (liquor, 1 epoch, tiny subset)"
python -m experiments.train --config configs/mnist.yaml --variant liquor \
    --device cpu --epochs 1 --subset 128 --test_subset 128 --no_fid \
    --out runs/smoke
echo "[2/3] verify theory (with checkpoint)"
python -m experiments.verify_theory --config configs/mnist.yaml \
    --ckpt runs/smoke/ckpt.pt --device cpu --out runs/smoke/theory.json
echo "[3/3] evaluate (bounded robustness + offline FID)"
python -m experiments.evaluate --ckpt runs/smoke/ckpt.pt --device cpu \
    --attacks fgsm --eps 0.05 --fid_samples 128 --robust_max_batches 1 \
    --no_weight_robustness
echo "smoke OK"
