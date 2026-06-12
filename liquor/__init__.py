"""
LIQUOR: Latent Diffusion via Quantum Noise Regularization.

Reference implementation accompanying
"Can Quantum Noise Regularize Latent Diffusion Models?"
"""
__version__ = "3.0.0"

from .models import (LiquorAutoencoder, QuantumAutoencoder, LatentDenoiser,
                     QuantumBlock)
from .training import (train_autoencoder, train_diffusion,
                       build_regularized_latents, sample_images, sample_latents)
from .baselines import make_variant_config, ALL_VARIANTS

__all__ = ["LiquorAutoencoder", "QuantumAutoencoder", "LatentDenoiser",
           "QuantumBlock", "train_autoencoder", "train_diffusion",
           "build_regularized_latents", "sample_images", "sample_latents",
           "make_variant_config", "ALL_VARIANTS"]
