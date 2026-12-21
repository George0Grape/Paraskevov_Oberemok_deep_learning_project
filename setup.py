#!/usr/bin/env python

from setuptools import find_packages, setup

setup(
    name="c1-tinystories",
    version="0.1.0",
    description="Reproducible TinyStories Transformer ablation on Google Colab",
    packages=find_packages(),
    install_requires=["lightning", "hydra-core"],
    entry_points={
        "console_scripts": [
            "train_command = src.train:main",
            "eval_command = src.eval:main",
        ]
    },
)
