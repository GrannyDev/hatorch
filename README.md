# HATorch

[![Latest Release](https://gitlab.inria.fr/romain-bouarah-phd/hatorch/-/badges/release.svg)](https://gitlab.inria.fr/romain-bouarah-phd/hatorch/-/releases) 
[![pipeline status](https://gitlab.inria.fr/romain-bouarah-phd/hatorch/badges/main/pipeline.svg)](https://gitlab.inria.fr/romain-bouarah-phd/hatorch/-/commits/main) 

## What is HATorch?

HATorch for _Hardware Aware PyTorch_ is a quantization-aware training framework built on top of PyTorch.

## WARNING

HATorch is still in the early stages of development. Important features are missing.

## Setup guide

### Dependencies
- Python >= 3.9
- torch
- torchvisionc
- torchaudio
- pytorchcv
- matplotlib
- tqdm

### PyPI
- Regular install `python -m pip install .`
- Editable install `python -m pip install -e .`

### Nix

This project uses nix flake:

- to enter the development shell, type `nix develop`.
- to enter a shell with HATorch built and available in a python environment, type `nix develop .\#runShell`.
- to build and test with CUDA: `nix build`
- to build and test without CUDA: `nix build .#hatorch-no-cuda`

## Getting Started

See `examples/`
