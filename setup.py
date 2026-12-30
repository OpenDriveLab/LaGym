"""Build the LaGym distribution while preserving the navsim import paths."""

import os
from pathlib import Path

from setuptools import find_namespace_packages, setup


os.chdir(Path(__file__).resolve().parent)

setup(
    name="LaGym",
    version="0.1.0",
    author="LaGym contributors",
    description="Optimizing autonomous driving through closed-loop interaction with latent world models",
    project_urls={"Checkpoints": "https://huggingface.co/BobXie/LaGym-ckpts"},
    license="Apache-2.0",
    python_requires=">=3.10",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: Apache Software License",
    ],
    install_requires=Path("requirements.txt").read_text(encoding="utf-8").splitlines(),
    # Some NAVSIM modules and Hydra config directories have no __init__.py.
    packages=find_namespace_packages(include=("navsim", "navsim.*", "third_party")),
    package_data={
        "navsim": ["planning/script/config/**/*.yaml"],
        # Preserve the local Torch Hub layout without installing a global dinov2 package.
        "third_party": [
            "dinov2/hubconf.py",
            "dinov2/LICENSE*",
            "dinov2/dinov2/**/*.py",
            "dinov2/dinov2/**/*.yaml",
            "dinov2/dinov2/**/LICENSE",
        ],
    },
)
