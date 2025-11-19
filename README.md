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

## Todo list (in order) mardi + mercredi
- [x] Solve quantizer detached gradients computation
- [x] Create a QTensor class
- [ ] Rewrite QTensor compatible layers
- [ ] Write both graph transformations
- [x] Update interface
- [ ] Add universal quantizer
- [ ] Add per channel qat to universal quantizer
- [ ] Add zero point to universal quantizer
- [ ] Add custom fixed-point scaling support
- [ ] Handle batch-norm folding
- [ ] Handle bias quantization and fusion ??
- [ ] Add actual LUTs
- [x] Add calibration via observers
- [ ] Handle resnets
- [ ] Handle mobilenets

## Experiences
- ? jeudi + vendredi
- which ones ?
