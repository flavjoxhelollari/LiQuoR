"""Seeding, logging, parameter counting, and compute timing."""

from __future__ import annotations

import json
import os
import random
import time
import contextlib
import numpy as np
import torch


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_trainable(model, exclude_quantum=True):
    """Trainable parameter count. When exclude_quantum=True, PQC angles are
    excluded -- this is the 'capacity' budget reported in Fig. 2 (the noise
    regularizer adds no learned classical capacity)."""
    total = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if exclude_quantum and ("qblock.weights" in name):
            continue
        total += p.numel()
    return total


class JsonLogger:
    """Lightweight stand-in for wandb: append-only JSONL + in-memory history."""
    def __init__(self, path=None):
        self.path = path
        self.history = []
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def log(self, d):
        self.history.append(dict(d))
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(d) + "\n")

    def finish(self):
        pass


@contextlib.contextmanager
def timer(store, key):
    t0 = time.time()
    yield
    store[key] = time.time() - t0
