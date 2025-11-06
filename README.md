# HATorch

## What is HATorch?

HATorch for _Hardware Aware PyTorch_ is a quantization-aware training framework built on top of PyTorch.

## WARNING

HATorch is still in the early stages of development. Important features are missing.

## Setup guide

### Dependencies

You need:

- Python >= 3.9
- torch
- torchvision
- torchaudio
- pytorchcv
- matplotlib
- tqdm

#### Nix

This project uses nix flake:

- to enter the development shell, type `nix develop`.
- to enter a shell with HATorch built and available in a python environment, type `nix develop .\#runShell`.
- to build and test with CUDA: `nix build`
- to build and test without CUDA: `nix build .#hatorch-no-cuda`

## Getting Started

See `examples/`

## Todo list
- [ ] Add calibration methods
- [ ] Add per-channel quantization
- [ ] Add LSQ+ quantization (zero-point option)
- [ ] Add nuLSQ quantization
- [ ] Add LSQ on top of nuLSQ
- [ ] Tabulate all candidates RSCM
- [ ] Rounding to nearest RSCM
- [ ] Loss function with cost penalty
