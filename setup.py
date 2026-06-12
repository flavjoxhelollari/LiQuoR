from setuptools import setup, find_packages

setup(
    name="liquor",
    version="3.0.0",
    description="Latent Diffusion via Quantum Noise Regularization "
                "(corrected, reproducible rebuild)",
    packages=find_packages(exclude=["tests", "experiments", "scripts"]),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.2,<3.0", "torchvision>=0.17", "pennylane>=0.41,<0.46",
        "torchmetrics>=1.4", "scipy>=1.11", "numpy>=1.26",
        "scikit-learn>=1.3", "pyyaml>=6.0", "tqdm>=4.66",
    ],
    extras_require={
        "fid": ["torch-fidelity>=0.3"],
        "dev": ["pytest>=8.0"],
    },
)
