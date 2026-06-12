#!/usr/bin/env bash
# Run the numerical theory verification for both datasets' configs.
set -e
python -m experiments.verify_theory --config configs/mnist.yaml \
    --device cpu --out results/theory_mnist.json
python -m experiments.verify_theory --config configs/cifar10.yaml \
    --device cpu --out results/theory_cifar10.json
